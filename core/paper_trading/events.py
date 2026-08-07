"""
events.py -- Event system for the paper trading engine
======================================================

WHY EVENTS?
  Professional trading systems are event-driven.  Instead of polling
  for changes, components publish events (ORDER_FILLED, POSITION_OPENED)
  and other components subscribe to them.

  This decouples the execution engine from the account, the UI, the
  logging system, and any analytics.  Each component only knows about
  the EventBus, not about each other.

USAGE:
  bus = EventBus()

  # Subscribe to events
  def on_fill(event):
      print(f"Order {event.data['order_id']} filled at {event.data['price']}")
  bus.subscribe(EventType.ORDER_FILLED, on_fill)

  # Publish events
  bus.publish(Event(EventType.ORDER_FILLED, {"order_id": "123", "price": 50000}))

THREAD SAFETY:
  The EventBus uses a threading Lock so it is safe to publish events
  from multiple threads (e.g. a data feed thread and a strategy thread).
"""

import enum
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class EventType(enum.Enum):
    """All event types emitted by the paper trading engine."""

    # Order lifecycle
    ORDER_SUBMITTED = "order_submitted"
    ORDER_ACCEPTED = "order_accepted"
    ORDER_PARTIALLY_FILLED = "order_partially_filled"
    ORDER_FILLED = "order_filled"
    ORDER_CANCELLED = "order_cancelled"
    ORDER_REJECTED = "order_rejected"
    ORDER_EXPIRED = "order_expired"
    ORDER_EDITED = "order_edited"

    # Position lifecycle
    POSITION_OPENED = "position_opened"
    POSITION_INCREASED = "position_increased"
    POSITION_REDUCED = "position_reduced"
    POSITION_CLOSED = "position_closed"

    # Account updates
    BALANCE_UPDATED = "balance_updated"
    PNL_UPDATED = "pnl_updated"
    MARGIN_CALL = "margin_call"

    # Market data
    PRICE_UPDATE = "price_update"
    CANDLE_CLOSED = "candle_closed"

    # System
    ENGINE_STARTED = "engine_started"
    ENGINE_STOPPED = "engine_stopped"
    ERROR = "error"


@dataclass
class Event:
    """An immutable event carrying typed data through the system.

    Attributes:
        event_type: The category of event (ORDER_FILLED, etc.)
        data: Arbitrary payload -- typically a dict with event-specific keys.
        timestamp: Unix epoch seconds when the event was created.
        source: Optional label identifying the component that created it.
    """

    event_type: EventType
    data: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    source: Optional[str] = None

    def __repr__(self) -> str:
        return f"Event({self.event_type.value}, data_keys={list(self.data.keys())})"


# Type alias for event handler functions
EventHandler = Callable[[Event], None]


class EventBus:
    """Thread-safe publish/subscribe hub for trading events.

    Any component can subscribe to specific event types and will be
    called back synchronously when that event is published.  Handlers
    are called in the order they were registered.

    Error handling:
      If a handler raises an exception, the error is logged and the
      remaining handlers still execute.  This prevents one broken
      subscriber from crashing the entire system.
    """

    def __init__(self):
        self._subscribers: Dict[EventType, List[EventHandler]] = {}
        self._global_subscribers: List[EventHandler] = []
        self._lock = threading.Lock()
        self._event_history: List[Event] = []
        self._max_history = 10000  # ring buffer size

    def subscribe(self, event_type: EventType, handler: EventHandler) -> None:
        """Register a handler for a specific event type."""
        with self._lock:
            if event_type not in self._subscribers:
                self._subscribers[event_type] = []
            self._subscribers[event_type].append(handler)

    def subscribe_all(self, handler: EventHandler) -> None:
        """Register a handler that receives ALL event types."""
        with self._lock:
            self._global_subscribers.append(handler)

    def unsubscribe(self, event_type: EventType, handler: EventHandler) -> None:
        """Remove a handler from a specific event type."""
        with self._lock:
            if event_type in self._subscribers:
                try:
                    self._subscribers[event_type].remove(handler)
                except ValueError:
                    pass

    def publish(self, event: Event) -> None:
        """Publish an event to all matching subscribers.

        Handlers are called synchronously in registration order.
        Exceptions in handlers are caught and logged.
        """
        with self._lock:
            # Store in ring buffer
            self._event_history.append(event)
            if len(self._event_history) > self._max_history:
                self._event_history.pop(0)

            handlers = list(self._subscribers.get(event.event_type, []))
            global_handlers = list(self._global_subscribers)

        # Call outside lock to avoid deadlocks
        for handler in handlers + global_handlers:
            try:
                handler(event)
            except Exception as e:
                logger.error(
                    "Event handler %s failed on %s: %s",
                    handler.__name__,
                    event.event_type.value,
                    e,
                    exc_info=True,
                )

    def get_history(
        self,
        event_type: Optional[EventType] = None,
        limit: int = 100,
    ) -> List[Event]:
        """Return recent events, optionally filtered by type."""
        with self._lock:
            events = self._event_history
            if event_type is not None:
                events = [e for e in events if e.event_type == event_type]
            return events[-limit:]

    def clear_history(self) -> None:
        """Remove all stored events."""
        with self._lock:
            self._event_history.clear()
