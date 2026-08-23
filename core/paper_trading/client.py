"""
client.py -- Drop-in replacement for Kraken wrapper
====================================================

WHAT DOES THIS DO?
  PaperClient has the EXACT SAME interface as the Kraken class.
  You can swap one for the other and Trade.buy(), Trade.sell(),
  Risk_Handler, and the entire trading pipeline works unchanged.

  Real Kraken:
    client = Kraken(granularity="ONE_HOUR")
    client.add_order("buy", "XXBTZUSD", 0.001, 50000)

  Paper Kraken:
    client = PaperClient(initial_balance=10000)
    client.add_order("buy", "XXBTZUSD", 0.001, 50000)  # same call!

HOW IT WORKS:
  - add_order() creates an Order in the PaperOrderBook
  - The ExecutionEngine fills it immediately (for market orders)
    or when the price condition is met (for limit orders)
  - get_account_balance() reads from PaperAccount
  - get_extended_balance() reads from PaperAccount.positions
  - any_open_orders() checks PaperOrderBook for unfilled orders

  The response format matches Kraken's JSON exactly:
    {"error": [], "result": {"txid": ["ORDER-ID-123"], ...}}

INTEGRATION:
  In __main__.py or LiveTrader, the only change needed is:

    # Before:
    self.kraken = Kraken(granularity="ONE_HOUR")

    # After:
    if mode == "paper":
        self.kraken = PaperClient(initial_balance=10000)
    else:
        self.kraken = Kraken(granularity="ONE_HOUR")

  Everything else works without modification.
"""

import logging
import time
import uuid
from typing import Any, Dict, List, Optional

from core.paper_trading.account import PaperAccount
from core.paper_trading.events import EventBus
from core.paper_trading.execution import ExecutionConfig, PaperExecutionEngine
from core.paper_trading.order_book import (
    Order,
    OrderType,
    PaperOrderBook,
)

logger = logging.getLogger(__name__)


class PaperClient:
    """Simulated exchange client with the same interface as Kraken.

    This is the main entry point for paper trading.  Create one of these
    instead of a Kraken instance and the entire trading pipeline works
    in simulation mode.

    Args:
        initial_balance: Starting USD cash balance.
        granularity: Candle timeframe (matches Kraken's granularity param).
        execution_config: Slippage, fees, spread configuration.
        event_bus: Shared event bus (created internally if not provided).

    Example:
        client = PaperClient(initial_balance=10000.0, granularity="ONE_HOUR")
        client.update_price("XXBTZUSD", 50000.0)  # feed market data
        order = client.add_order("buy", "XXBTZUSD", 0.001, 50000)
        balance = client.get_account_balance()  # 10000 - cost - fees
    """

    def __init__(
        self,
        initial_balance: float = 10_000.0,
        granularity: str = "ONE_HOUR",
        execution_config: Optional[ExecutionConfig] = None,
        event_bus: Optional[EventBus] = None,
    ):
        # Event system
        self.event_bus = event_bus or EventBus()

        # Core components
        self.account = PaperAccount(
            initial_balance=initial_balance,
            event_bus=self.event_bus,
        )
        self.order_book = PaperOrderBook(event_bus=self.event_bus)
        self.execution_engine = PaperExecutionEngine(
            order_book=self.order_book,
            account=self.account,
            event_bus=self.event_bus,
            config=execution_config or ExecutionConfig(),
        )

        # Kraken-compatible attributes
        self.granularity_map = {
            "ONE_MINUTE": 1,
            "FIVE_MINUTE": 5,
            "FIFTEEN_MINUTE": 15,
            "THIRTY_MINUTE": 30,
            "ONE_HOUR": 60,
            "FOUR_HOUR": 240,
            "ONE_DAY": 1440,
            "ONE_WEEK": 10080,
            "FIFTEEN_DAYS": 21600,
        }
        self.granularity = granularity
        self.time_to_wait = self.granularity_map.get(granularity, 60) * 60
        self.nonce_counter = 1

        # Simulated asset pair info (matches Kraken's cached response)
        self._asset_pair_info = {
            "XXBTZUSD": {"ordermin": "0.0001", "altname": "XBTUSD", "wsname": "XBT/USD"},
            "XETHZUSD": {"ordermin": "0.01", "altname": "ETHUSD", "wsname": "ETH/USD"},
            "XDGUSD": {"ordermin": "30", "altname": "DOGEUSD", "wsname": "DOGE/USD"},
            "SHIBUSD": {"ordermin": "200000", "altname": "SHIBUSD", "wsname": "SHIB/USD"},
            "AVAXUSD": {"ordermin": "0.1", "altname": "AVAXUSD", "wsname": "AVAX/USD"},
            "BCHUSD": {"ordermin": "0.01", "altname": "BCHUSD", "wsname": "BCH/USD"},
            "LINKUSD": {"ordermin": "0.2", "altname": "LINKUSD", "wsname": "LINK/USD"},
            "UNIUSD": {"ordermin": "0.5", "altname": "UNIUSD", "wsname": "UNI/USD"},
            "XLTCZUSD": {"ordermin": "0.05", "altname": "LTCUSD", "wsname": "LTC/USD"},
            "XXLMZUSD": {"ordermin": "40", "altname": "XLMUSD", "wsname": "XLM/USD"},
            "XETCZUSD": {"ordermin": "0.3", "altname": "ETCUSD", "wsname": "ETC/USD"},
            "AAVEUSD": {"ordermin": "0.03", "altname": "AAVEUSD", "wsname": "AAVE/USD"},
            "XTZUSD": {"ordermin": "4", "altname": "XTZUSD", "wsname": "XTZ/USD"},
            "COMPUSD": {"ordermin": "0.1", "altname": "COMPUSD", "wsname": "COMP/USD"},
        }
        self.symbols_to_trade = list(self._asset_pair_info.keys())
        self.all_products = self.symbols_to_trade

        # Internal price tracking
        self._prices: Dict[str, float] = {}

        logger.info(
            "PaperClient initialized: $%.2f balance, %s granularity",
            initial_balance,
            granularity,
        )

    # ==================================================================
    # MARKET DATA INPUT (not on Kraken, specific to paper trading)
    # ==================================================================

    def update_price(self, symbol: str, price: float) -> List[Order]:
        """Feed a new price tick to the execution engine.

        Call this whenever you have new market data.  The engine will
        check all open orders and fill any that meet their conditions.

        Args:
            symbol: Trading pair.
            price: Current market price.

        Returns:
            List of orders that were filled on this tick.
        """
        self._prices[symbol] = price
        return self.execution_engine.on_price_update(symbol, price)

    def update_candle(
        self,
        symbol: str,
        open_price: float,
        high: float,
        low: float,
        close: float,
        volume: float = 0.0,
    ) -> List[Order]:
        """Feed a complete OHLCV candle to the execution engine.

        Use this for candle-based strategies.

        Returns:
            List of orders filled within this candle's range.
        """
        self._prices[symbol] = close
        return self.execution_engine.process_candle(
            symbol, open_price, high, low, close, volume
        )

    # ==================================================================
    # KRAKEN-COMPATIBLE INTERFACE
    # These methods match the Kraken class exactly so Trade, Risk_Handler,
    # and the main loop work without any code changes.
    # ==================================================================

    def get_account_balance(self) -> float:
        """Get USD cash balance.

        Returns:
            Float of available cash (matches Kraken's ZUSD balance).
        """
        return self.account.cash_balance

    def get_extended_balance(self, symbol: str) -> float:
        """Get how much of an asset we own.

        Args:
            symbol: Kraken symbol (e.g. "XXBTZUSD").

        Returns:
            Float quantity of the asset held.
        """
        return self.account.get_position_quantity(symbol)

    def get_trade_balance(self) -> float:
        """Get total account equity (cash + positions).

        Returns:
            Total portfolio value.
        """
        return self.account.equity

    def get_minimum_order_size(self, symbol: str) -> float:
        """Get the minimum order size for a symbol.

        Reads from the simulated asset pair info (same data as Kraken).
        """
        pair_info = self._asset_pair_info.get(symbol, {})
        return float(pair_info.get("ordermin", 0))

    def add_order(
        self,
        type_of_order: str,
        symbol: str,
        volume: float,
        price: float,
        pickle: bool = False,
    ) -> Dict[str, Any]:
        """Place a simulated order.

        This is the KEY method.  It creates an order, immediately
        attempts to fill it (for limit orders at or better than
        current price), and returns a Kraken-format response.

        Args:
            type_of_order: "buy" or "sell".
            symbol: Trading pair.
            volume: Amount to trade.
            price: Limit price.
            pickle: Ignored (Kraken compatibility).

        Returns:
            Dict matching Kraken's add_order response format:
            {"error": [], "result": {"txid": ["ORDER-ID"], "descr": {...}}}
        """
        if type_of_order not in ("buy", "sell"):
            return {"error": ["Invalid order type"], "result": {}}

        # Ensure we have a price for this symbol
        if symbol not in self._prices:
            self._prices[symbol] = price

        # Determine if this should fill immediately.
        # On a real exchange, a limit buy at or above the ask fills instantly,
        # and a limit sell at or below the bid fills instantly.
        # We replicate that behavior by checking if the limit price is
        # "aggressive" relative to the current market.
        current_price = self._prices.get(symbol, price)
        is_aggressive = (
            (type_of_order == "buy" and price >= current_price) or
            (type_of_order == "sell" and price <= current_price)
        )

        if is_aggressive:
            # Treat as a market order so it fills immediately at the
            # order price (which is what Kraken does for aggressive limits).
            order = self.order_book.submit_order(
                symbol=symbol,
                side=type_of_order,
                order_type=OrderType.MARKET,
                quantity=volume,
                price=None,
                client_order_id=str(uuid.uuid4()),
            )
        else:
            # Passive limit order -- rests in the book until price reaches it
            order = self.order_book.submit_order(
                symbol=symbol,
                side=type_of_order,
                order_type=OrderType.LIMIT,
                quantity=volume,
                price=price,
                client_order_id=str(uuid.uuid4()),
            )

        # Trigger the execution engine to check fills
        self.execution_engine.on_price_update(symbol, current_price)

        logger.info(
            "PAPER %s: %s %.6f %s @ %.2f (id: %s, status: %s)",
            type_of_order.upper(),
            symbol,
            volume,
            "LIMIT",
            price,
            order.order_id[:8],
            order.status.value,
        )

        return order.to_kraken_response()

    def edit_order(
        self,
        order_id: str,
        symbol: str,
        volume: float,
        price: float,
        *,
        side: str | None = None,
        pickle: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Edit an existing order's price and volume.

        Args:
            order_id: The order ID to edit.
            symbol: Trading pair (for Kraken compatibility).
            volume: New volume.
            price: New price.
            side: Accepted for contract parity. The simulated book amends in
                place and keeps the original side, so it is not needed here.
            pickle: Ignored.

        Returns:
            Updated Kraken-format response, or None if edit failed.
        """
        edited = self.order_book.edit_order(
            order_id=order_id,
            new_price=price,
            new_quantity=volume,
        )

        if edited is None:
            logger.warning("Failed to edit order %s", order_id[:8])
            return None

        # Try to fill at new price
        current_price = self._prices.get(symbol, price)
        self.execution_engine.on_price_update(symbol, current_price)

        return edited.to_kraken_response()

    def any_open_orders(self, pickle: bool = False) -> bool:
        """Check if there are any unfilled orders.

        Returns:
            True if open orders exist, False otherwise.
        """
        return self.order_book.has_open_orders()

    def get_recent_spreads(self, symbol: str, type_of_order: str) -> float:
        """Get simulated bid/ask spread price.

        Args:
            symbol: Trading pair.
            type_of_order: "buy" returns ask, "sell" returns bid.

        Returns:
            Simulated price adjusted for spread.
        """
        price = self.execution_engine.get_spread(symbol, type_of_order)
        if price is not None:
            return price

        # Fallback: return last known price
        return self._prices.get(symbol, 0.0)

    def get_tradable_asset_pairs(self) -> List[str]:
        """Return list of all tradable symbols."""
        return list(self._asset_pair_info.keys())

    def get_nonce(self) -> str:
        """Generate a unique nonce (matches Kraken's nonce generation)."""
        if self.nonce_counter > 14:
            self.nonce_counter = 1
        base_nonce = int(time.time() * 10000)
        nonce = base_nonce + self.nonce_counter
        self.nonce_counter += 1
        return str(nonce)

    def get_historical_data(self, pair: str, days_ago: int = None) -> Dict:
        """Stub for historical data (use data feed instead)."""
        logger.warning("get_historical_data not supported in paper mode")
        return {}

    def get_order_book(self, symbol: str) -> None:
        """Stub for order book (not needed in paper mode)."""
        logger.debug("get_order_book is a no-op in paper mode")

    # ==================================================================
    # PAPER-TRADING-SPECIFIC METHODS
    # ==================================================================

    def get_summary(self) -> Dict[str, Any]:
        """Get comprehensive account summary.

        Includes all the data a trader would want to see:
        balances, positions, PnL, drawdown, etc.
        """
        return self.account.get_summary()

    def get_all_transactions(self) -> list:
        """Get the complete transaction history."""
        return self.account.transactions

    def get_open_orders_list(self) -> list:
        """Get all currently open orders."""
        return self.order_book.get_open_orders()

    def get_filled_orders_list(self, symbol: str = None) -> list:
        """Get all filled orders, optionally filtered by symbol."""
        return self.order_book.get_filled_orders(symbol)

    def reset(self) -> None:
        """Reset the paper trading system to initial state.

        Useful for running multiple backtests or restarting paper trading.
        """
        self.account.reset()
        self.order_book = PaperOrderBook(event_bus=self.event_bus)
        self.execution_engine = PaperExecutionEngine(
            order_book=self.order_book,
            account=self.account,
            event_bus=self.event_bus,
            config=self.execution_engine.config,
        )
        self._prices.clear()
        self.event_bus.clear_history()
        logger.info("PaperClient reset to initial state")
