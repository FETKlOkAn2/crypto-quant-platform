"""
account.py -- Virtual account simulation
==========================================

WHAT DOES THIS DO?
  Simulates an exchange account with:
    - USD cash balance
    - Per-asset positions (quantity held)
    - Realized and unrealized PnL tracking
    - Transaction history (every order fill is recorded)
    - Equity calculation (cash + mark-to-market value of all positions)

  This replaces the real balance queries that Kraken provides:
    get_account_balance()   -> self.cash_balance
    get_extended_balance()  -> self.positions[symbol]
    get_trade_balance()     -> self.equity (cash + unrealized)

THREAD SAFETY:
  All state mutations go through methods protected by a Lock.

DETERMINISM:
  No randomness is used.  Given the same sequence of fills, the account
  state is perfectly reproducible -- critical for testing.
"""

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from core.paper_trading.events import Event, EventBus, EventType

logger = logging.getLogger(__name__)


@dataclass
class Transaction:
    """A single fill record in the transaction history."""
    timestamp: float
    order_id: str
    symbol: str
    side: str            # "buy" or "sell"
    quantity: float
    price: float
    fee: float
    realized_pnl: float  # profit/loss realized on this fill (sells only)
    balance_after: float  # cash balance after this transaction


@dataclass
class Position:
    """Tracks a single asset position with cost basis."""
    symbol: str
    quantity: float = 0.0
    avg_entry_price: float = 0.0
    total_cost: float = 0.0       # sum of (qty * price) for all buys
    realized_pnl: float = 0.0     # accumulated realized PnL from sells
    unrealized_pnl: float = 0.0   # current mark-to-market PnL

    @property
    def market_value(self) -> float:
        """Current value at last known price."""
        return self.quantity * self._last_price if hasattr(self, '_last_price') else 0.0

    def update_unrealized(self, current_price: float) -> float:
        """Recalculate unrealized PnL at a given market price."""
        self._last_price = current_price
        if self.quantity > 0 and self.avg_entry_price > 0:
            self.unrealized_pnl = (current_price - self.avg_entry_price) * self.quantity
        else:
            self.unrealized_pnl = 0.0
        return self.unrealized_pnl


class PaperAccount:
    """Virtual exchange account with balance and position tracking.

    Designed to be a complete replacement for the balance-related
    methods of the Kraken wrapper.

    Args:
        initial_balance: Starting USD cash (default 10,000).
        event_bus: Optional EventBus for publishing account events.
    """

    def __init__(
        self,
        initial_balance: float = 10_000.0,
        event_bus: Optional[EventBus] = None,
    ):
        self._lock = threading.RLock()  # RLock allows the same thread to re-enter
        self._event_bus = event_bus or EventBus()

        # Cash
        self.initial_balance = initial_balance
        self.cash_balance = initial_balance

        # Positions: symbol -> Position
        self.positions: Dict[str, Position] = {}

        # Performance tracking
        self.high_watermark = initial_balance
        self.max_drawdown = 0.0
        self.total_realized_pnl = 0.0
        self.total_fees_paid = 0.0

        # Transaction history (append-only)
        self.transactions: List[Transaction] = []

    # ------------------------------------------------------------------
    # Balance queries (match Kraken interface)
    # ------------------------------------------------------------------

    @property
    def equity(self) -> float:
        """Total account value: cash + mark-to-market value of all positions."""
        with self._lock:
            position_value = sum(
                pos.quantity * getattr(pos, '_last_price', pos.avg_entry_price)
                for pos in self.positions.values()
                if pos.quantity > 0
            )
            return self.cash_balance + position_value

    @property
    def total_unrealized_pnl(self) -> float:
        """Sum of unrealized PnL across all open positions."""
        with self._lock:
            return sum(pos.unrealized_pnl for pos in self.positions.values())

    @property
    def current_drawdown(self) -> float:
        """Current drawdown as a fraction (0.0 to 1.0)."""
        eq = self.equity
        if self.high_watermark <= 0:
            return 0.0
        return max(0.0, 1.0 - eq / self.high_watermark)

    def get_position_quantity(self, symbol: str) -> float:
        """Get how much of an asset we currently hold."""
        with self._lock:
            pos = self.positions.get(symbol)
            return pos.quantity if pos else 0.0

    def get_position(self, symbol: str) -> Optional[Position]:
        """Get full position details for a symbol."""
        with self._lock:
            return self.positions.get(symbol)

    # ------------------------------------------------------------------
    # Fill processing -- the core of the account
    # ------------------------------------------------------------------

    def process_fill(
        self,
        order_id: str,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        fee: float = 0.0,
    ) -> Transaction:
        """Process an order fill and update account state.

        This is THE method that changes account state.  It handles:
          1. Updating cash balance (subtract for buys, add for sells)
          2. Updating position quantity and average entry price
          3. Calculating realized PnL for sells
          4. Recording the transaction
          5. Publishing events

        Args:
            order_id: Unique identifier for the order.
            symbol: Trading pair (e.g. "XXBTZUSD").
            side: "buy" or "sell".
            quantity: Amount of asset filled.
            price: Execution price per unit.
            fee: Trading fee in USD.

        Returns:
            Transaction record of this fill.
        """
        with self._lock:
            realized_pnl = 0.0

            # Ensure position exists
            if symbol not in self.positions:
                self.positions[symbol] = Position(symbol=symbol)
            pos = self.positions[symbol]

            if side == "buy":
                # Deduct cost + fee from cash
                cost = quantity * price + fee
                self.cash_balance -= cost

                # Update position: weighted average entry price
                total_qty = pos.quantity + quantity
                if total_qty > 0:
                    pos.avg_entry_price = (
                        (pos.total_cost + quantity * price) / total_qty
                    )
                pos.quantity = total_qty
                pos.total_cost += quantity * price

                logger.info(
                    "BUY FILL: %s %.6f @ %.2f (fee: %.4f, cash: %.2f)",
                    symbol, quantity, price, fee, self.cash_balance,
                )

            elif side == "sell":
                # Calculate realized PnL
                if pos.quantity > 0 and pos.avg_entry_price > 0:
                    realized_pnl = (price - pos.avg_entry_price) * quantity

                # Add proceeds - fee to cash
                proceeds = quantity * price - fee
                self.cash_balance += proceeds

                # Update position
                pos.quantity = max(0.0, pos.quantity - quantity)
                pos.realized_pnl += realized_pnl
                self.total_realized_pnl += realized_pnl

                # If fully closed, reset cost basis
                if pos.quantity <= 1e-12:
                    pos.quantity = 0.0
                    pos.total_cost = 0.0
                    pos.avg_entry_price = 0.0
                else:
                    pos.total_cost = pos.avg_entry_price * pos.quantity

                logger.info(
                    "SELL FILL: %s %.6f @ %.2f (fee: %.4f, PnL: %.2f, cash: %.2f)",
                    symbol, quantity, price, fee, realized_pnl, self.cash_balance,
                )

            # Track fees
            self.total_fees_paid += fee

            # Update high watermark and drawdown
            equity = self.equity
            if equity > self.high_watermark:
                self.high_watermark = equity
            if self.high_watermark > 0:
                dd = 1.0 - equity / self.high_watermark
                self.max_drawdown = max(self.max_drawdown, dd)

            # Create transaction record
            txn = Transaction(
                timestamp=time.time(),
                order_id=order_id,
                symbol=symbol,
                side=side,
                quantity=quantity,
                price=price,
                fee=fee,
                realized_pnl=realized_pnl,
                balance_after=self.cash_balance,
            )
            self.transactions.append(txn)

        # Publish events (outside lock)
        self._event_bus.publish(Event(
            EventType.BALANCE_UPDATED,
            {
                "cash_balance": self.cash_balance,
                "equity": self.equity,
                "symbol": symbol,
                "side": side,
            },
            source="PaperAccount",
        ))

        if realized_pnl != 0:
            self._event_bus.publish(Event(
                EventType.PNL_UPDATED,
                {
                    "symbol": symbol,
                    "realized_pnl": realized_pnl,
                    "total_realized_pnl": self.total_realized_pnl,
                    "unrealized_pnl": self.total_unrealized_pnl,
                },
                source="PaperAccount",
            ))

        return txn

    # ------------------------------------------------------------------
    # Mark-to-market
    # ------------------------------------------------------------------

    def mark_to_market(self, prices: Dict[str, float]) -> float:
        """Update unrealized PnL for all positions using current prices.

        Args:
            prices: Dict of symbol -> current price.

        Returns:
            Total equity after marking.
        """
        with self._lock:
            for symbol, price in prices.items():
                if symbol in self.positions:
                    self.positions[symbol].update_unrealized(price)

            equity = self.equity
            if equity > self.high_watermark:
                self.high_watermark = equity

            # Update max drawdown
            if self.high_watermark > 0:
                dd = 1.0 - equity / self.high_watermark
                self.max_drawdown = max(self.max_drawdown, dd)

            return equity

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def get_summary(self) -> Dict[str, Any]:
        """Return a snapshot of account state for display or logging."""
        return {
            "cash_balance": round(self.cash_balance, 2),
            "equity": round(self.equity, 2),
            "initial_balance": self.initial_balance,
            "total_return_pct": round(
                (self.equity / self.initial_balance - 1) * 100, 2
            )
            if self.initial_balance > 0
            else 0.0,
            "total_realized_pnl": round(self.total_realized_pnl, 2),
            "total_unrealized_pnl": round(self.total_unrealized_pnl, 2),
            "total_fees_paid": round(self.total_fees_paid, 4),
            "max_drawdown_pct": round(self.max_drawdown * 100, 2),
            "current_drawdown_pct": round(self.current_drawdown * 100, 2),
            "num_transactions": len(self.transactions),
            "open_positions": {
                sym: {
                    "quantity": round(pos.quantity, 8),
                    "avg_entry_price": round(pos.avg_entry_price, 2),
                    "unrealized_pnl": round(pos.unrealized_pnl, 2),
                    "realized_pnl": round(pos.realized_pnl, 2),
                }
                for sym, pos in self.positions.items()
                if pos.quantity > 0
            },
        }

    def reset(self) -> None:
        """Reset account to initial state. Useful for backtesting runs."""
        with self._lock:
            self.cash_balance = self.initial_balance
            self.positions.clear()
            self.transactions.clear()
            self.high_watermark = self.initial_balance
            self.max_drawdown = 0.0
            self.total_realized_pnl = 0.0
            self.total_fees_paid = 0.0
