"""
Coinbase Advanced Trade execution client.

``coinbase_wrapper.py`` fetches candles and nothing else. This is the
execution half: an :class:`~core.wrappers.base.ExchangeClient` that
``LiveTrader`` can be pointed at, so "multi-exchange" describes the trading
path and not only the data path.

.. warning::
   **Not verified against the live venue.** The request and response
   mapping is written against Coinbase's documented Advanced Trade API and
   is covered by unit tests, but no order has been placed through it with
   real credentials. Run it in paper mode, then with the smallest size the
   venue accepts, before trusting it with size. Where behaviour is
   uncertain this module fails loudly rather than guessing — see
   :meth:`CoinbaseExecutionClient.edit_order`.

Design notes
------------
**Responses are translated to Kraken's shape.** The trading path and the
trade log parse ``{"result": {"txid": [...], "descr": {...}}, "error": []}``.
Rather than teach every consumer two response formats, each client
normalises to one. That shape is not elegant, but it is the one already
embedded in the code, and changing it is a separate piece of work from
adding a venue.

**Cancel-and-replace, not amend.** Coinbase's ``edit_order`` is limited to
certain order types and can silently leave the original resting. Getting
that wrong means two live orders instead of one, so it is not attempted
implicitly.
"""

from __future__ import annotations

import logging
import os
from decimal import ROUND_DOWN, Decimal

from core.config.constants import GRANULARITY_TO_SECONDS
from core.wrappers.base import ExchangeClient

logger = logging.getLogger(__name__)

_QUOTE_CURRENCY = "USD"


def _kraken_shaped(txid: str | None, description: str = "",
                   errors: list | None = None) -> dict:
    """Build the response shape the trading path expects."""
    return {
        "result": {
            "txid": [txid] if txid else [],
            "descr": {"order": description},
        },
        "error": errors or [],
    }


class CoinbaseExecutionClient(ExchangeClient):
    """Order execution on Coinbase Advanced Trade."""

    name = "coinbase"

    def __init__(self, granularity: str = "ONE_HOUR", client=None,
                 api_key: str | None = None, api_secret: str | None = None):
        """
        Args:
            granularity: Candle granularity the trading loop runs on.
            client: Pre-built ``coinbase.rest.RESTClient``, for tests.
            api_key / api_secret: Credentials. Default to
                ``API_KEY_COINBASE`` and ``API_PRIVATE_KEY_COINBASE``.

        Raises:
            RuntimeError: If credentials are missing. Failing here keeps a
                misconfigured deployment from reaching the trading loop and
                discovering it one order at a time.
        """
        self.granularity = granularity
        self.time_to_wait = GRANULARITY_TO_SECONDS.get(granularity, 3600)

        if client is not None:
            self.client = client
        else:
            key = api_key or os.environ.get("API_KEY_COINBASE")
            secret = api_secret or os.environ.get("API_PRIVATE_KEY_COINBASE")
            if not key or not secret:
                raise RuntimeError(
                    "Coinbase execution needs API_KEY_COINBASE and "
                    "API_PRIVATE_KEY_COINBASE. Set them in .env, or use "
                    "TRADING_MODE=paper, which needs no credentials."
                )
            from coinbase.rest import RESTClient
            self.client = RESTClient(api_key=key, api_secret=secret)

        self._product_cache: dict = {}
        self.all_products = self._load_products()

    # ── Products ─────────────────────────────────────────────────

    def _load_products(self) -> list:
        """Cache tradable product metadata; return the product ids."""
        try:
            response = self.client.get_products()
            products = getattr(response, "products", None) or response.get("products", [])
        except Exception as exc:
            logger.error("Could not load Coinbase products: %s", exc)
            return []

        ids = []
        for product in products:
            product_id = _attr(product, "product_id")
            if not product_id:
                continue
            self._product_cache[product_id] = product
            ids.append(product_id)
        logger.info("Coinbase: %d tradable products", len(ids))
        return ids

    def _product(self, symbol: str):
        if symbol not in self._product_cache:
            try:
                self._product_cache[symbol] = self.client.get_product(symbol)
            except Exception as exc:
                logger.error("Could not fetch Coinbase product %s: %s", symbol, exc)
                return None
        return self._product_cache[symbol]

    def _base_increment(self, symbol: str) -> Decimal:
        """Lot step for *symbol*, used to round order sizes down.

        Rounding *down* on purpose: rounding up can push a risk-sized order
        above the limit the sizing was calculated to respect.
        """
        product = self._product(symbol)
        raw = _attr(product, "base_increment") if product else None
        try:
            return Decimal(str(raw)) if raw else Decimal("0.00000001")
        except Exception:
            return Decimal("0.00000001")

    # ── Balances ─────────────────────────────────────────────────

    def _accounts(self) -> list:
        response = self.client.get_accounts()
        return getattr(response, "accounts", None) or response.get("accounts", [])

    def get_account_balance(self) -> float:
        """Available USD cash.

        Raises rather than returning 0 on failure: the risk handler cannot
        distinguish an empty account from a broken credential, and treating
        the second as the first silently disables trading.
        """
        try:
            for account in self._accounts():
                if _attr(account, "currency") == _QUOTE_CURRENCY:
                    return float(_nested(account, "available_balance", "value") or 0.0)
        except Exception as exc:
            raise RuntimeError(f"Could not read Coinbase account balance: {exc}") from exc

        logger.warning("No %s account found on Coinbase", _QUOTE_CURRENCY)
        return 0.0

    def get_extended_balance(self, symbol: str) -> float:
        """Base-asset units held for *symbol*, e.g. BTC for ``BTC-USD``."""
        base = symbol.split("-")[0].upper()
        try:
            for account in self._accounts():
                if _attr(account, "currency") == base:
                    return float(_nested(account, "available_balance", "value") or 0.0)
        except Exception as exc:
            logger.error("Could not read Coinbase balance for %s: %s", symbol, exc)
            return 0.0
        return 0.0

    # ── Market data ──────────────────────────────────────────────

    def get_minimum_order_size(self, symbol: str) -> float:
        """Venue minimum in base units, or 0.0 when unknown.

        Zero is the safe unknown: it lets a risk-sized order through rather
        than blocking every trade on a metadata lookup failure.
        """
        product = self._product(symbol)
        if product is None:
            return 0.0
        raw = _attr(product, "base_min_size") or _attr(product, "base_increment")
        try:
            return float(raw) if raw else 0.0
        except (TypeError, ValueError):
            return 0.0

    def get_recent_spreads(self, symbol: str, type_of_order: str) -> float:
        """Best ask for a buy, best bid for a sell.

        Using mid for both would make every fill look better than it was.
        """
        try:
            book = self.client.get_product_book(product_id=symbol, limit=1)
            pricebook = getattr(book, "pricebook", None) or book.get("pricebook", {})
            side = "asks" if type_of_order == "buy" else "bids"
            levels = _attr(pricebook, side) or []
            if levels:
                return float(_attr(levels[0], "price"))
        except Exception as exc:
            logger.error("Could not read Coinbase book for %s: %s", symbol, exc)

        # Fall back to the last trade rather than returning 0, which would
        # be interpreted as a valid price by the sizing code.
        try:
            product = self._product(symbol)
            return float(_attr(product, "price") or 0.0)
        except Exception:
            return 0.0

    # ── Orders ───────────────────────────────────────────────────

    def add_order(self, type_of_order: str, symbol: str, volume: float,
                  price: float, pickle: bool = False) -> dict:
        """Place a limit order, good-til-cancelled."""
        if type_of_order not in ("buy", "sell"):
            return _kraken_shaped(None, errors=[f"unknown side: {type_of_order}"])
        if volume <= 0:
            return _kraken_shaped(None, errors=["order volume must be positive"])

        increment = self._base_increment(symbol)
        size = Decimal(str(volume)).quantize(increment, rounding=ROUND_DOWN)
        if size <= 0:
            return _kraken_shaped(
                None,
                errors=[f"volume {volume} rounds to zero at a lot step of {increment}"],
            )

        client_order_id = _client_order_id()
        place = (self.client.limit_order_gtc_buy if type_of_order == "buy"
                 else self.client.limit_order_gtc_sell)

        try:
            response = place(
                client_order_id=client_order_id,
                product_id=symbol,
                base_size=str(size),
                limit_price=str(price),
            )
        except Exception as exc:
            logger.error("Coinbase order failed for %s: %s", symbol, exc)
            return _kraken_shaped(None, errors=[str(exc)])

        if not _attr(response, "success", True):
            reason = _nested(response, "error_response", "message") or "rejected"
            logger.error("Coinbase rejected order for %s: %s", symbol, reason)
            return _kraken_shaped(None, errors=[str(reason)])

        order_id = _nested(response, "success_response", "order_id") or client_order_id
        description = f"{type_of_order} {size} {symbol} @ limit {price}"
        logger.info("Coinbase order placed: %s (%s)", description, order_id)
        return _kraken_shaped(order_id, description)

    def edit_order(self, order_id: str, symbol: str, volume: float,
                   price: float, pickle: bool = False) -> dict:
        """Cancel *order_id* and place a replacement.

        Coinbase's native edit only applies to certain order types and can
        leave the original resting when it fails. Two live orders where one
        was intended is a worse outcome than a rejected amend, so the
        cancel is verified before the replacement is sent.
        """
        try:
            response = self.client.cancel_orders(order_ids=[order_id])
            results = getattr(response, "results", None) or response.get("results", [])
            cancelled = bool(results) and _attr(results[0], "success", False)
        except Exception as exc:
            logger.error("Coinbase cancel failed for %s: %s", order_id, exc)
            return _kraken_shaped(None, errors=[f"cancel failed: {exc}"])

        if not cancelled:
            reason = (_attr(results[0], "failure_reason", "unknown")
                      if results else "no result returned")
            logger.warning(
                "Coinbase would not cancel %s (%s); not placing a replacement, "
                "because doing so would leave two live orders.",
                order_id, reason,
            )
            return _kraken_shaped(None, errors=[f"cancel refused: {reason}"])

        side = "buy" if str(order_id).startswith("buy") else None
        if side is None:
            side = "buy" if volume > 0 else "sell"
        return self.add_order(side, symbol, abs(volume), price)

    def any_open_orders(self, pickle: bool = False) -> bool:
        """Whether any order is resting.

        Returns False on error rather than raising: the order-working loop
        calls this repeatedly, and an exception there aborts the loop and
        leaves an order unmanaged.
        """
        try:
            response = self.client.list_orders(order_status=["OPEN"])
            orders = getattr(response, "orders", None) or response.get("orders", [])
            return len(orders) > 0
        except Exception as exc:
            logger.error("Could not list Coinbase open orders: %s", exc)
            return False


# ---------------------------------------------------------------------------
# Response helpers
# ---------------------------------------------------------------------------
# The SDK returns typed objects in some places and plain dicts in others,
# and which one varies by version. Rather than branch at every call site,
# read through both shapes here.

def _attr(obj, name: str, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _nested(obj, *names, default=None):
    for name in names:
        obj = _attr(obj, name)
        if obj is None:
            return default
    return obj


def _client_order_id() -> str:
    import uuid
    return str(uuid.uuid4())
