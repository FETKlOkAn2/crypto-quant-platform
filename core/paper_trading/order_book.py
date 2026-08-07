"""
order_book.py -- Simulated order book and order management
==========================================================

WHAT DOES THIS DO?
  Manages the lifecycle of simulated orders:
    PENDING -> OPEN -> PARTIALLY_FILLED -> FILLED
                    -> CANCELLED
                    -> EXPIRED

  Unlike a real exchange order book that matches buyers and sellers,
  our simulated order book fills orders against market data.  This
  means:
    - Market orders fill immediately at the current price
    - Limit orders fill when the market price crosses the limit
    - Stop orders activate when the stop price is hit

WHY IS THIS SEPARATE FROM THE EXECUTION ENGINE?
  Separation of concerns:
    - OrderBook: stores and manages order state
    - ExecutionEngine: decides WHEN and at WHAT PRICE to fill

  This mirrors how real exchanges separate their matching engine
  from their order management system.

DESIGN NOTES:
  - Each order gets a unique ID (UUID)
  - Orders are immutable once submitted (modifications create edits)
  - Full audit trail: every state change is timestamped
"""

import enum
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from core.paper_trading.events import Event, EventBus, EventType

logger = logging.getLogger(__name__)


class OrderType(enum.Enum):
    """Supported order types."""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class OrderStatus(enum.Enum):
    """Order lifecycle states."""
    PENDING = "pending"         # Submitted, not yet accepted
    OPEN = "open"               # Active in the book
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"           # Completely executed
    CANCELLED = "cancelled"     # Cancelled by user
    REJECTED = "rejected"       # Rejected by system (e.g. insufficient funds)
    EXPIRED = "expired"         # Time-in-force expired


@dataclass
class Fill:
    """A single execution of an order (or part of one)."""
    fill_id: str
    timestamp: float
    price: float
    quantity: float
    fee: float


@dataclass
class Order:
    """Represents a trading order in the simulated book.

    Attributes:
        order_id: Unique identifier (UUID string).
        symbol: Trading pair (e.g. "XXBTZUSD").
        side: "buy" or "sell".
        order_type: MARKET, LIMIT, STOP, etc.
        quantity: Total requested quantity.
        price: Limit price (for LIMIT orders) or None for MARKET.
        stop_price: Trigger price (for STOP orders) or None.
        status: Current lifecycle state.
        filled_quantity: How much has been executed so far.
        avg_fill_price: Volume-weighted average fill price.
        fills: List of individual fill records.
        created_at: Timestamp when order was submitted.
        updated_at: Timestamp of last state change.
        client_order_id: Optional client-provided identifier.
        metadata: Optional dict for strategy-specific data.
    """

    order_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    symbol: str = ""
    side: str = ""            # "buy" or "sell"
    order_type: OrderType = OrderType.LIMIT
    quantity: float = 0.0
    price: Optional[float] = None
    stop_price: Optional[float] = None
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: float = 0.0
    avg_fill_price: float = 0.0
    fills: List[Fill] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    client_order_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def remaining_quantity(self) -> float:
        """How much quantity is still unfilled."""
        return max(0.0, self.quantity - self.filled_quantity)

    @property
    def is_active(self) -> bool:
        """Whether this order can still be filled."""
        return self.status in (OrderStatus.OPEN, OrderStatus.PARTIALLY_FILLED)

    @property
    def is_terminal(self) -> bool:
        """Whether this order is in a final state."""
        return self.status in (
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
            OrderStatus.EXPIRED,
        )

    def add_fill(self, price: float, quantity: float, fee: float = 0.0) -> Fill:
        """Record a fill against this order.

        Updates filled_quantity, avg_fill_price, and status.

        Args:
            price: Execution price.
            quantity: Quantity filled.
            fee: Fee charged for this fill.

        Returns:
            The Fill record.
        """
        fill = Fill(
            fill_id=str(uuid.uuid4()),
            timestamp=time.time(),
            price=price,
            quantity=quantity,
            fee=fee,
        )
        self.fills.append(fill)

        # Update aggregate fill stats
        prev_total = self.avg_fill_price * self.filled_quantity
        self.filled_quantity += quantity
        if self.filled_quantity > 0:
            self.avg_fill_price = (prev_total + price * quantity) / self.filled_quantity

        # Update status
        if self.filled_quantity >= self.quantity - 1e-12:
            self.status = OrderStatus.FILLED
            self.filled_quantity = self.quantity  # snap to avoid float dust
        else:
            self.status = OrderStatus.PARTIALLY_FILLED

        self.updated_at = time.time()
        return fill

    def to_kraken_response(self) -> Dict[str, Any]:
        """Format this order as a Kraken-style API response.

        This allows the PaperClient to return responses that look
        exactly like what Kraken returns, so Trade.buy() and Trade.sell()
        work without modification.
        """
        return {
            "error": [],
            "result": {
                "txid": [self.order_id],
                "descr": {
                    "order": (
                        f"{self.side} {self.quantity} {self.symbol} "
                        f"@ {'market' if self.order_type == OrderType.MARKET else f'limit {self.price}'}"
                    )
                },
            },
        }


class PaperOrderBook:
    """Manages all orders in the simulated trading system.

    Provides order submission, cancellation, editing, and querying.
    Works with the ExecutionEngine to fill orders against market data.

    Args:
        event_bus: EventBus for publishing order lifecycle events.
    """

    def __init__(self, event_bus: Optional[EventBus] = None):
        self._event_bus = event_bus or EventBus()
        self._orders: Dict[str, Order] = {}
        self._order_history: List[str] = []  # ordered list of order IDs

    # ------------------------------------------------------------------
    # Order submission
    # ------------------------------------------------------------------

    def submit_order(
        self,
        symbol: str,
        side: str,
        order_type: OrderType,
        quantity: float,
        price: Optional[float] = None,
        stop_price: Optional[float] = None,
        client_order_id: Optional[str] = None,
        metadata: Optional[Dict] = None,
    ) -> Order:
        """Submit a new order to the book.

        Args:
            symbol: Trading pair.
            side: "buy" or "sell".
            order_type: MARKET, LIMIT, etc.
            quantity: Amount to trade.
            price: Limit price (required for LIMIT orders).
            stop_price: Trigger price (required for STOP orders).
            client_order_id: Optional external reference.
            metadata: Optional strategy metadata.

        Returns:
            The created Order object.

        Raises:
            ValueError: If required parameters are missing.
        """
        # Validation
        if side not in ("buy", "sell"):
            raise ValueError(f"Side must be 'buy' or 'sell', got '{side}'")
        if quantity <= 0:
            raise ValueError(f"Quantity must be positive, got {quantity}")
        if order_type == OrderType.LIMIT and price is None:
            raise ValueError("Limit orders require a price")
        if order_type in (OrderType.STOP, OrderType.STOP_LIMIT) and stop_price is None:
            raise ValueError("Stop orders require a stop_price")

        order = Order(
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            price=price,
            stop_price=stop_price,
            status=OrderStatus.OPEN,
            client_order_id=client_order_id or str(uuid.uuid4()),
            metadata=metadata or {},
        )

        self._orders[order.order_id] = order
        self._order_history.append(order.order_id)

        logger.info(
            "Order submitted: %s %s %.6f %s @ %s (id: %s)",
            side.upper(),
            symbol,
            quantity,
            order_type.value,
            price or "market",
            order.order_id[:8],
        )

        self._event_bus.publish(Event(
            EventType.ORDER_SUBMITTED,
            {
                "order_id": order.order_id,
                "symbol": symbol,
                "side": side,
                "order_type": order_type.value,
                "quantity": quantity,
                "price": price,
            },
            source="PaperOrderBook",
        ))

        return order

    # ------------------------------------------------------------------
    # Order management
    # ------------------------------------------------------------------

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an open order.

        Returns True if the order was cancelled, False if it wasn't
        found or was already in a terminal state.
        """
        order = self._orders.get(order_id)
        if order is None:
            logger.warning("Cannot cancel unknown order: %s", order_id[:8])
            return False

        if order.is_terminal:
            logger.warning(
                "Cannot cancel order %s: already %s",
                order_id[:8], order.status.value,
            )
            return False

        order.status = OrderStatus.CANCELLED
        order.updated_at = time.time()

        logger.info("Order cancelled: %s", order_id[:8])

        self._event_bus.publish(Event(
            EventType.ORDER_CANCELLED,
            {"order_id": order_id, "symbol": order.symbol},
            source="PaperOrderBook",
        ))

        return True

    def edit_order(
        self,
        order_id: str,
        new_price: Optional[float] = None,
        new_quantity: Optional[float] = None,
    ) -> Optional[Order]:
        """Edit an open order's price or quantity.

        In real exchanges, editing creates a new order internally.
        Here we modify in-place for simplicity but still publish
        an ORDER_EDITED event.

        Returns the modified order, or None if the order can't be edited.
        """
        order = self._orders.get(order_id)
        if order is None or not order.is_active:
            logger.warning("Cannot edit order %s: not active", order_id[:8] if order_id else "None")
            return None

        if new_price is not None:
            order.price = new_price
        if new_quantity is not None:
            order.quantity = new_quantity
        order.updated_at = time.time()

        logger.debug(
            "Order edited: %s -> price=%.2f, qty=%.6f",
            order_id[:8], order.price or 0, order.quantity,
        )

        self._event_bus.publish(Event(
            EventType.ORDER_EDITED,
            {
                "order_id": order_id,
                "new_price": new_price,
                "new_quantity": new_quantity,
            },
            source="PaperOrderBook",
        ))

        return order

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_order(self, order_id: str) -> Optional[Order]:
        """Get an order by ID."""
        return self._orders.get(order_id)

    def get_open_orders(self, symbol: Optional[str] = None) -> List[Order]:
        """Get all active (open or partially filled) orders.

        Args:
            symbol: If provided, filter by symbol.
        """
        orders = [o for o in self._orders.values() if o.is_active]
        if symbol:
            orders = [o for o in orders if o.symbol == symbol]
        return orders

    def has_open_orders(self) -> bool:
        """Check if there are any open orders (matches Kraken any_open_orders)."""
        return any(o.is_active for o in self._orders.values())

    def get_filled_orders(self, symbol: Optional[str] = None) -> List[Order]:
        """Get all filled orders."""
        orders = [
            o for o in self._orders.values()
            if o.status == OrderStatus.FILLED
        ]
        if symbol:
            orders = [o for o in orders if o.symbol == symbol]
        return orders

    def get_all_orders(self) -> Dict[str, Order]:
        """Get all orders (for inspection/debugging)."""
        return dict(self._orders)
