"""
The exchange client contract.

Why this exists
---------------
The platform claimed a "unified exchange abstraction layer". There was no
abstraction: ``Kraken`` and ``PaperClient`` happened to expose the same
method names, and ``Trade`` happened to call them. Nothing stated the
contract, nothing checked it, and the only way to discover what a new venue
had to implement was to read the trading loop and find out by crashing.

This module states it. A venue that satisfies :class:`ExchangeClient` can be
handed to ``LiveTrader(client=...)`` and everything downstream — order
placement, risk sizing, stop-loss enforcement, reconciliation — works
without modification.

Units, stated once
------------------
Every implementation must agree on these, because the trading path does not
convert between them:

* **volume** — units of the base asset (0.05 BTC), never dollars.
* **price** — quote currency per unit of base (USD per BTC).
* **balance** — ``get_account_balance()`` is quote-currency cash;
  ``get_extended_balance(symbol)`` is base-asset units held.
* **symbol** — the venue's own identifier. Kraken says ``XXBTZUSD``,
  Coinbase says ``BTC-USD``. Translation is the client's job, not the
  caller's; the platform passes through whatever the client accepts.

A mismatch here does not raise, it silently sizes positions wrongly — which
is exactly what happened when position sizes were computed in dollars and
consumed as base units.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ExchangeClient(ABC):
    """What the trading path requires of a venue.

    Implement this to add an exchange. ``core/paper_trading/client.py``
    is a complete reference implementation, and the conformance tests in
    ``tests/test_exchange_clients.py`` run against every registered client.
    """

    #: Venue identifier, used in logs and status output.
    name: str = "unknown"

    #: Candle granularity this client is configured for.
    granularity: str = "ONE_HOUR"

    #: Symbols the venue supports. May be empty if discovery is unavailable.
    all_products: list

    #: Seconds a trading loop should wait between cycles at this granularity.
    time_to_wait: int = 3600

    # ── Balances ─────────────────────────────────────────────────

    @abstractmethod
    def get_account_balance(self) -> float:
        """Available quote-currency cash (USD), as a float.

        Called during ``Risk_Handler`` construction, so it must work before
        any order has been placed. Raise rather than return 0 on an
        authentication failure — a zero balance and a broken credential are
        very different conditions and the risk handler cannot tell them
        apart.
        """

    @abstractmethod
    def get_extended_balance(self, symbol: str) -> float:
        """Base-asset units currently held for *symbol*.

        Reconciliation compares this against the platform's own record, so
        it must reflect the venue's truth rather than anything cached
        locally.
        """

    # ── Market data ──────────────────────────────────────────────

    @abstractmethod
    def get_minimum_order_size(self, symbol: str) -> float:
        """Smallest order the venue will accept, in base units.

        A risk-based size below this causes the trade to be skipped rather
        than rounded up, so returning 0 when unknown is safer than guessing
        high.
        """

    @abstractmethod
    def get_recent_spreads(self, symbol: str, type_of_order: str) -> float:
        """Current price to work an order at.

        Args:
            symbol: Venue symbol.
            type_of_order: ``"buy"`` or ``"sell"``. A buy should return the
                ask side, a sell the bid side — returning mid for both
                makes every order look better filled than it was.
        """

    # ── Orders ───────────────────────────────────────────────────

    @abstractmethod
    def add_order(self, type_of_order: str, symbol: str, volume: float,
                  price: float, pickle: bool = False) -> dict:
        """Place an order.

        Args:
            type_of_order: ``"buy"`` or ``"sell"``.
            symbol: Venue symbol.
            volume: Base-asset units. Never dollars.
            price: Limit price in quote currency.
            pickle: Legacy flag for persisting the raw response; ignore it
                in new implementations.

        Returns:
            A dict shaped like Kraken's response, because that is what the
            trading path and the trade log parse::

                {"result": {"txid": ["ORDER-ID"],
                            "descr": {"order": "buy 0.05 BTC-USD @ limit 30000"}},
                 "error": []}

            Populate ``error`` rather than raising for a venue-level
            rejection; reserve exceptions for transport failures.
        """

    @abstractmethod
    def edit_order(self, order_id: str, symbol: str, volume: float,
                   price: float, *, side: str, pickle: bool = False) -> dict:
        """Amend a resting order, returning the same shape as
        :meth:`add_order`.

        Venues without native amend should cancel and replace, and must
        return the *new* order id.

        ``side`` is required and keyword-only. It is not optional and must
        not be inferred: a cancel-and-replace venue has to know which side
        to re-place, and every available signal is unreliable. Order ids are
        opaque (Coinbase client ids are bare UUIDs), and volume is always
        positive because :meth:`add_order` rejects anything else — so a
        guess resolves to "buy" every time. Amending a stop-loss sell then
        cancels the exit and opens *more* long exposure. Callers know the
        side; they must say it.
        """

    @abstractmethod
    def any_open_orders(self, pickle: bool = False) -> bool:
        """Whether any order is currently resting.

        The order-working loop calls this repeatedly, so it should be cheap
        and must not raise on a transient error — return False and log, or
        the loop exits early and leaves an order unmanaged.
        """


def missing_methods(client: Any) -> list[str]:
    """Return the contract methods *client* does not implement.

    For runtime checks against duck-typed clients that do not inherit from
    :class:`ExchangeClient` — which includes every client written before
    this contract existed.
    """
    required = [
        name for name, value in vars(ExchangeClient).items()
        if getattr(value, "__isabstractmethod__", False)
    ]
    return sorted(
        name for name in required if not callable(getattr(client, name, None))
    )


def check_conformance(client: Any) -> None:
    """Raise :class:`TypeError` if *client* cannot drive the trading path.

    Called when a client is injected into ``LiveTrader``, so an incomplete
    venue fails at construction with a list of what is missing rather than
    part-way through a trading cycle with an ``AttributeError``.
    """
    missing = missing_methods(client)
    if missing:
        raise TypeError(
            f"{type(client).__name__} cannot be used as an exchange client. "
            f"Missing: {', '.join(missing)}. See core/wrappers/base.py for "
            "the contract, and core/paper_trading/client.py for a reference "
            "implementation."
        )
