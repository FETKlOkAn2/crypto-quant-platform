"""
execution.py -- Realistic order execution simulation
=====================================================

WHAT DOES THIS DO?
  The ExecutionEngine takes open orders from the OrderBook and
  decides WHEN and at WHAT PRICE they fill, simulating:
    - Bid/ask spread
    - Slippage (configurable per symbol or globally)
    - Trading fees (maker/taker model)
    - Partial fills
    - Fill latency (configurable delay)
    - Simplified order book impact

WHY IS REALISM IMPORTANT?
  A paper trading system that always fills at the exact price you want
  gives false confidence.  Real execution has:
    1. Spread: you buy at the ask, sell at the bid
    2. Slippage: large orders move the price against you
    3. Fees: 0.1% to 0.3% per trade (taker fees on Kraken)
    4. Latency: your order reaches the exchange 50-200ms later

  Our simulation models all of these to produce realistic PnL numbers.

CONFIGURATION:
  ExecutionConfig lets you tune every parameter:
    - fee_rate: 0.0026 (Kraken taker fee for < $50k volume)
    - slippage_bps: 5 bps default (0.05%)
    - spread_bps: 10 bps default (0.10%)
    - fill_delay_seconds: 0.0 for instant (backtesting) or 0.1 for paper
    - partial_fill_probability: 0.0 (all-or-nothing) to 1.0 (always partial)
"""

import logging
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from core.paper_trading.account import PaperAccount
from core.paper_trading.events import Event, EventBus, EventType
from core.paper_trading.order_book import (
    Order,
    OrderStatus,
    OrderType,
    PaperOrderBook,
)

logger = logging.getLogger(__name__)


@dataclass
class ExecutionConfig:
    """Configuration for the execution simulation.

    All rates are expressed as fractions (0.0026 = 0.26%).
    Basis points (bps): 1 bp = 0.01% = 0.0001.

    Attributes:
        fee_rate: Trading fee as a fraction of trade value.
                  Default 0.0026 = Kraken taker fee.
        maker_fee_rate: Fee for limit orders that add liquidity.
                        Default 0.0016 = Kraken maker fee.
        slippage_bps: Maximum random slippage in basis points.
                      0 = no slippage (deterministic for testing).
        spread_bps: Simulated bid-ask spread in basis points.
                    Applied symmetrically: bid = mid * (1 - spread/2),
                    ask = mid * (1 + spread/2).
        fill_delay_seconds: Simulated network/exchange latency.
                           0 = instant fills (good for backtesting).
        partial_fill_probability: Chance of a partial fill (0.0 to 1.0).
                                  0 = always fill completely.
        partial_fill_min_ratio: Minimum fraction of order to fill.
        deterministic: If True, disable randomness (use max slippage,
                       no partial fills). Essential for reproducible tests.
    """

    fee_rate: float = 0.0026
    maker_fee_rate: float = 0.0016
    slippage_bps: float = 5.0
    spread_bps: float = 10.0
    fill_delay_seconds: float = 0.0
    partial_fill_probability: float = 0.0
    partial_fill_min_ratio: float = 0.5
    deterministic: bool = False

    # Per-symbol overrides: symbol -> config overrides dict
    symbol_overrides: Dict[str, Dict] = field(default_factory=dict)

    def get_for_symbol(self, symbol: str) -> "ExecutionConfig":
        """Return config with per-symbol overrides applied."""
        if symbol not in self.symbol_overrides:
            return self

        overrides = self.symbol_overrides[symbol]
        # Create a copy with overrides
        return ExecutionConfig(
            fee_rate=overrides.get("fee_rate", self.fee_rate),
            maker_fee_rate=overrides.get("maker_fee_rate", self.maker_fee_rate),
            slippage_bps=overrides.get("slippage_bps", self.slippage_bps),
            spread_bps=overrides.get("spread_bps", self.spread_bps),
            fill_delay_seconds=overrides.get("fill_delay_seconds", self.fill_delay_seconds),
            partial_fill_probability=overrides.get(
                "partial_fill_probability", self.partial_fill_probability
            ),
            partial_fill_min_ratio=overrides.get(
                "partial_fill_min_ratio", self.partial_fill_min_ratio
            ),
            deterministic=self.deterministic,
        )


class PaperExecutionEngine:
    """Fills orders from the OrderBook against market prices.

    The engine is called on each price tick (or candle close) with
    the latest market prices.  It scans all open orders and fills
    those whose conditions are met.

    Flow:
        1. Strategy submits order -> OrderBook
        2. Market data arrives -> ExecutionEngine.on_price_update()
        3. Engine checks each open order:
           - MARKET: fill immediately
           - LIMIT BUY: fill if market price <= limit price
           - LIMIT SELL: fill if market price >= limit price
           - STOP: activate when stop price hit, then fill as market
        4. For each fill: apply spread, slippage, fees
        5. Send fill to PaperAccount.process_fill()
        6. Publish fill events

    Args:
        order_book: The order book to scan for fillable orders.
        account: The account to credit/debit on fills.
        event_bus: EventBus for publishing events.
        config: Execution simulation parameters.
    """

    def __init__(
        self,
        order_book: PaperOrderBook,
        account: PaperAccount,
        event_bus: Optional[EventBus] = None,
        config: Optional[ExecutionConfig] = None,
    ):
        self.order_book = order_book
        self.account = account
        self._event_bus = event_bus or EventBus()
        self.config = config or ExecutionConfig()

        # Track latest known prices for spread simulation
        self._last_prices: Dict[str, float] = {}
        self._rng = random.Random(42)  # seeded for reproducibility

    # ------------------------------------------------------------------
    # Price tick processing
    # ------------------------------------------------------------------

    def on_price_update(
        self,
        symbol: str,
        price: float,
        bid: Optional[float] = None,
        ask: Optional[float] = None,
        volume: Optional[float] = None,
    ) -> List[Order]:
        """Process a new price tick and fill eligible orders.

        Called whenever new market data arrives.  In live paper trading,
        this is called on every WebSocket tick.  In replay mode, on
        each historical candle.

        Args:
            symbol: Trading pair.
            price: Mid-market price (or last trade price).
            bid: Optional explicit bid price.
            ask: Optional explicit ask price.
            volume: Optional market volume (for impact modeling).

        Returns:
            List of orders that were filled (or partially filled).
        """
        self._last_prices[symbol] = price

        # Compute bid/ask if not provided
        cfg = self.config.get_for_symbol(symbol)
        spread_fraction = cfg.spread_bps / 10000.0
        if bid is None:
            bid = price * (1 - spread_fraction / 2)
        if ask is None:
            ask = price * (1 + spread_fraction / 2)

        # Update mark-to-market on account
        self.account.mark_to_market({symbol: price})

        # Check all open orders for this symbol
        filled_orders = []
        for order in self.order_book.get_open_orders(symbol):
            if self._try_fill(order, price, bid, ask, cfg):
                filled_orders.append(order)

        return filled_orders

    def process_candle(
        self,
        symbol: str,
        open_price: float,
        high: float,
        low: float,
        close: float,
        volume: float = 0.0,
    ) -> List[Order]:
        """Process a complete OHLCV candle for order filling.

        For candle-based strategies, this checks if any open orders
        would have been filled within the candle's price range.

        Uses conservative fill logic:
          - BUY LIMIT at price P fills if low <= P
          - SELL LIMIT at price P fills if high >= P
          - Fill price uses the order's limit price (not candle close)

        Args:
            symbol: Trading pair.
            open_price: Candle open.
            high: Candle high.
            low: Candle low.
            close: Candle close.
            volume: Candle volume.

        Returns:
            List of orders that were filled.
        """
        self._last_prices[symbol] = close

        cfg = self.config.get_for_symbol(symbol)
        spread_fraction = cfg.spread_bps / 10000.0

        # Compute bid/ask from close
        bid = close * (1 - spread_fraction / 2)
        ask = close * (1 + spread_fraction / 2)

        # Mark-to-market at close
        self.account.mark_to_market({symbol: close})

        filled_orders = []
        for order in self.order_book.get_open_orders(symbol):
            should_fill = False
            fill_price = close

            if order.order_type == OrderType.MARKET:
                should_fill = True
                fill_price = ask if order.side == "buy" else bid

            elif order.order_type == OrderType.LIMIT:
                if order.side == "buy" and order.price is not None:
                    # Buy limit fills if low touched the limit price
                    if low <= order.price:
                        should_fill = True
                        fill_price = order.price
                elif order.side == "sell" and order.price is not None:
                    # Sell limit fills if high touched the limit price
                    if high >= order.price:
                        should_fill = True
                        fill_price = order.price

            elif order.order_type == OrderType.STOP:
                if order.stop_price is not None:
                    # Stop buy triggers when price rises above stop
                    if order.side == "buy" and high >= order.stop_price:
                        should_fill = True
                        fill_price = max(order.stop_price, ask)
                    # Stop sell triggers when price falls below stop
                    elif order.side == "sell" and low <= order.stop_price:
                        should_fill = True
                        fill_price = min(order.stop_price, bid)

            if should_fill:
                self._execute_fill(order, fill_price, cfg)
                filled_orders.append(order)

        return filled_orders

    # ------------------------------------------------------------------
    # Fill execution (internal)
    # ------------------------------------------------------------------

    def _try_fill(
        self,
        order: Order,
        mid_price: float,
        bid: float,
        ask: float,
        cfg: ExecutionConfig,
    ) -> bool:
        """Check if an order should fill at the current tick price.

        Returns True if the order was (partially or fully) filled.
        """
        should_fill = False
        fill_price = mid_price

        if order.order_type == OrderType.MARKET:
            # Market orders always fill at bid (sell) or ask (buy)
            should_fill = True
            fill_price = ask if order.side == "buy" else bid

        elif order.order_type == OrderType.LIMIT:
            if order.side == "buy" and order.price is not None:
                # Buy limit: fill if ask <= limit price
                if ask <= order.price:
                    should_fill = True
                    fill_price = min(ask, order.price)
            elif order.side == "sell" and order.price is not None:
                # Sell limit: fill if bid >= limit price
                if bid >= order.price:
                    should_fill = True
                    fill_price = max(bid, order.price)

        elif order.order_type == OrderType.STOP:
            if order.stop_price is not None:
                if order.side == "buy" and ask >= order.stop_price:
                    should_fill = True
                    fill_price = ask
                elif order.side == "sell" and bid <= order.stop_price:
                    should_fill = True
                    fill_price = bid

        if should_fill:
            self._execute_fill(order, fill_price, cfg)
            return True

        return False

    def _execute_fill(
        self,
        order: Order,
        base_fill_price: float,
        cfg: ExecutionConfig,
    ) -> None:
        """Execute a fill on an order, applying slippage and fees.

        This is the core fill logic:
          1. Apply slippage to the base fill price
          2. Determine fill quantity (full or partial)
          3. Calculate fee
          4. Record fill on the order
          5. Process fill on the account
          6. Publish events
        """
        # 1. Apply slippage
        slippage_fraction = cfg.slippage_bps / 10000.0
        if cfg.deterministic or slippage_fraction == 0:
            slippage = slippage_fraction
        else:
            slippage = self._rng.uniform(0, slippage_fraction)

        if order.side == "buy":
            fill_price = base_fill_price * (1 + slippage)  # pay more
        else:
            fill_price = base_fill_price * (1 - slippage)  # receive less

        # 2. Determine fill quantity
        fill_qty = order.remaining_quantity

        if not cfg.deterministic and cfg.partial_fill_probability > 0:
            if self._rng.random() < cfg.partial_fill_probability:
                min_fill = fill_qty * cfg.partial_fill_min_ratio
                fill_qty = self._rng.uniform(min_fill, fill_qty)

        # 3. Calculate fee
        # Use maker fee for limit orders, taker for market
        if order.order_type == OrderType.LIMIT:
            fee_rate = cfg.maker_fee_rate
        else:
            fee_rate = cfg.fee_rate
        fee = fill_price * fill_qty * fee_rate

        # 4. Simulate fill delay
        if cfg.fill_delay_seconds > 0 and not cfg.deterministic:
            time.sleep(cfg.fill_delay_seconds)

        # 5. Pre-fill balance check for buys
        if order.side == "buy":
            total_cost = fill_price * fill_qty + fee
            if total_cost > self.account.cash_balance:
                # Reduce quantity to fit available balance
                available = self.account.cash_balance - fee
                if available <= 0:
                    logger.warning(
                        "Insufficient balance for order %s: need %.2f, have %.2f",
                        order.order_id[:8], total_cost, self.account.cash_balance,
                    )
                    order.status = OrderStatus.REJECTED
                    self._event_bus.publish(Event(
                        EventType.ORDER_REJECTED,
                        {
                            "order_id": order.order_id,
                            "reason": "insufficient_balance",
                            "required": total_cost,
                            "available": self.account.cash_balance,
                        },
                        source="PaperExecutionEngine",
                    ))
                    return
                fill_qty = available / fill_price
                fee = fill_price * fill_qty * fee_rate

        # 6. Record fill on order
        fill = order.add_fill(fill_price, fill_qty, fee)

        # 7. Process on account
        self.account.process_fill(
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            quantity=fill_qty,
            price=fill_price,
            fee=fee,
        )

        # 8. Publish fill event
        event_type = (
            EventType.ORDER_FILLED
            if order.status == OrderStatus.FILLED
            else EventType.ORDER_PARTIALLY_FILLED
        )

        self._event_bus.publish(Event(
            event_type,
            {
                "order_id": order.order_id,
                "fill_id": fill.fill_id,
                "symbol": order.symbol,
                "side": order.side,
                "price": fill_price,
                "quantity": fill_qty,
                "fee": fee,
                "remaining": order.remaining_quantity,
                "total_filled": order.filled_quantity,
                "avg_fill_price": order.avg_fill_price,
            },
            source="PaperExecutionEngine",
        ))

        logger.info(
            "FILL: %s %s %.6f @ %.2f (fee: %.4f, remaining: %.6f)",
            order.side.upper(),
            order.symbol,
            fill_qty,
            fill_price,
            fee,
            order.remaining_quantity,
        )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_last_price(self, symbol: str) -> Optional[float]:
        """Get the last known price for a symbol."""
        return self._last_prices.get(symbol)

    def get_spread(self, symbol: str, side: str) -> Optional[float]:
        """Get simulated bid or ask price for a symbol.

        This matches Kraken's get_recent_spreads() interface.

        Args:
            symbol: Trading pair.
            side: "buy" returns ask price, "sell" returns bid price.
        """
        mid = self._last_prices.get(symbol)
        if mid is None:
            return None

        cfg = self.config.get_for_symbol(symbol)
        spread_fraction = cfg.spread_bps / 10000.0

        if side == "buy":
            return mid * (1 + spread_fraction / 2)
        else:
            return mid * (1 - spread_fraction / 2)
