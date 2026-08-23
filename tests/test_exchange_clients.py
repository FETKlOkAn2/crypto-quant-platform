"""
test_exchange_clients.py -- The exchange client contract.
=========================================================

The platform advertised a "unified exchange abstraction layer" while having
no abstraction: Kraken and PaperClient happened to expose the same method
names, and the trading loop happened to call them. Nothing stated the
contract and nothing checked it, so the only way to find out what a new
venue needed was to crash part-way through a trading cycle.

``TestEveryClientConforms`` runs against every registered client, so a venue
that drifts from the contract fails here rather than in production.

The Coinbase tests cover request and response *mapping* only. No order has
been placed through that client against the live venue — see the warning in
core/wrappers/coinbase_execution.py.
"""

from unittest.mock import MagicMock

import pytest

from core.wrappers.base import check_conformance, missing_methods

# ═════════════════════════════════════════════════════════════════
# The contract
# ═════════════════════════════════════════════════════════════════

def _paper_client():
    from core.paper_trading.client import PaperClient
    return PaperClient(initial_balance=10_000.0)


def _kraken_class():
    from core.wrappers.kraken_wrapper import Kraken
    return Kraken


def _coinbase_class():
    from core.wrappers.coinbase_execution import CoinbaseExecutionClient
    return CoinbaseExecutionClient


class TestEveryClientConforms:
    """Every venue must satisfy the same interface."""

    @pytest.mark.parametrize("factory,label", [
        (_paper_client, "PaperClient"),
        (_kraken_class, "Kraken"),
        (_coinbase_class, "CoinbaseExecutionClient"),
    ])
    def test_no_missing_methods(self, factory, label):
        assert missing_methods(factory()) == [], (
            f"{label} does not satisfy ExchangeClient — it cannot drive the "
            "trading path"
        )

    def test_an_incomplete_client_is_rejected(self):
        class Incomplete:
            def get_account_balance(self):
                return 0.0

        with pytest.raises(TypeError) as exc:
            check_conformance(Incomplete())

        message = str(exc.value)
        assert "add_order" in message
        assert "core/wrappers/base.py" in message, (
            "the error should point at the contract, not just complain"
        )

    def test_a_conforming_client_passes(self):
        check_conformance(_paper_client())      # must not raise

    def test_the_contract_is_not_silently_empty(self):
        """Guards against the ABC losing its abstract markers in a refactor,
        which would make every conformance check vacuously pass."""
        assert len(missing_methods(object())) >= 7


class TestLiveTraderChecksConformance:

    def test_an_incomplete_client_fails_at_construction(self, monkeypatch, tmp_path):
        """Not part-way through a trading cycle with an AttributeError."""
        monkeypatch.setenv("DATABASE_PATH", str(tmp_path))
        from core.trading.livetrader import LiveTrader

        class Incomplete:
            granularity = "ONE_HOUR"
            all_products: list = []

        with pytest.raises(TypeError, match="cannot be used as an exchange client"):
            LiveTrader(MagicMock(), strategy_name="RSI", client=Incomplete())

    def test_an_unknown_venue_names_the_alternatives(self, monkeypatch, tmp_path):
        monkeypatch.setenv("DATABASE_PATH", str(tmp_path))
        monkeypatch.setenv("TRADING_MODE", "live")
        monkeypatch.setenv("EXCHANGE", "definitely-not-a-venue")
        from core.trading.livetrader import LiveTrader

        with pytest.raises(ValueError) as exc:
            LiveTrader(MagicMock(), strategy_name="RSI", mode="live")
        assert "kraken, coinbase" in str(exc.value)


# ═════════════════════════════════════════════════════════════════
# Coinbase mapping
# ═════════════════════════════════════════════════════════════════

@pytest.fixture
def sdk():
    """A stand-in Coinbase SDK client returning documented response shapes."""
    client = MagicMock()
    client.get_products.return_value = {
        "products": [
            {"product_id": "BTC-USD", "base_increment": "0.00000001",
             "base_min_size": "0.0001", "price": "30000.00"},
            {"product_id": "ETH-USD", "base_increment": "0.0001",
             "base_min_size": "0.001", "price": "2000.00"},
        ]
    }
    client.get_accounts.return_value = {
        "accounts": [
            {"currency": "USD", "available_balance": {"value": "5000.25"}},
            {"currency": "BTC", "available_balance": {"value": "0.4"}},
        ]
    }
    client.get_product_book.return_value = {
        "pricebook": {"bids": [{"price": "29990.0"}],
                      "asks": [{"price": "30010.0"}]}
    }
    client.limit_order_gtc_buy.return_value = {
        "success": True, "success_response": {"order_id": "CB-ORDER-1"}
    }
    client.limit_order_gtc_sell.return_value = {
        "success": True, "success_response": {"order_id": "CB-ORDER-2"}
    }
    client.cancel_orders.return_value = {"results": [{"success": True}]}
    client.list_orders.return_value = {"orders": []}
    return client


@pytest.fixture
def coinbase(sdk):
    from core.wrappers.coinbase_execution import CoinbaseExecutionClient
    return CoinbaseExecutionClient(client=sdk)


class TestCoinbaseCredentials:

    def test_missing_credentials_fail_at_construction(self, monkeypatch):
        """Not one order at a time, once the loop is already running."""
        monkeypatch.delenv("API_KEY_COINBASE", raising=False)
        monkeypatch.delenv("API_PRIVATE_KEY_COINBASE", raising=False)
        from core.wrappers.coinbase_execution import CoinbaseExecutionClient

        with pytest.raises(RuntimeError, match="API_KEY_COINBASE"):
            CoinbaseExecutionClient()

    def test_the_error_points_at_paper_mode(self, monkeypatch):
        monkeypatch.delenv("API_KEY_COINBASE", raising=False)
        monkeypatch.delenv("API_PRIVATE_KEY_COINBASE", raising=False)
        from core.wrappers.coinbase_execution import CoinbaseExecutionClient

        with pytest.raises(RuntimeError, match="TRADING_MODE=paper"):
            CoinbaseExecutionClient()


class TestCoinbaseBalances:

    def test_reads_usd_cash(self, coinbase):
        assert coinbase.get_account_balance() == pytest.approx(5000.25)

    def test_reads_base_asset_units(self, coinbase):
        assert coinbase.get_extended_balance("BTC-USD") == pytest.approx(0.4)

    def test_an_unheld_asset_is_zero(self, coinbase):
        assert coinbase.get_extended_balance("ETH-USD") == 0.0

    def test_a_broken_credential_raises_rather_than_reading_zero(self, coinbase, sdk):
        """A zero balance and a broken credential are different conditions,
        and the risk handler cannot tell them apart."""
        sdk.get_accounts.side_effect = Exception("401 unauthorized")
        with pytest.raises(RuntimeError, match="Could not read"):
            coinbase.get_account_balance()


class TestCoinbaseMarketData:

    def test_buy_uses_the_ask_side(self, coinbase):
        assert coinbase.get_recent_spreads("BTC-USD", "buy") == pytest.approx(30010.0)

    def test_sell_uses_the_bid_side(self, coinbase):
        """Using mid for both would make every fill look better than it was."""
        assert coinbase.get_recent_spreads("BTC-USD", "sell") == pytest.approx(29990.0)

    def test_falls_back_to_last_price_when_the_book_fails(self, coinbase, sdk):
        sdk.get_product_book.side_effect = Exception("book unavailable")
        assert coinbase.get_recent_spreads("BTC-USD", "buy") == pytest.approx(30000.0)

    def test_reads_the_venue_minimum(self, coinbase):
        assert coinbase.get_minimum_order_size("BTC-USD") == pytest.approx(0.0001)

    def test_unknown_minimum_is_zero_not_a_guess(self, coinbase, sdk):
        """Zero lets a risk-sized order through; a guess could block every trade."""
        sdk.get_product.side_effect = Exception("no such product")
        assert coinbase.get_minimum_order_size("NOPE-USD") == 0.0


class TestCoinbaseOrders:

    def test_a_buy_returns_the_shape_the_trading_path_parses(self, coinbase):
        response = coinbase.add_order("buy", "BTC-USD", 0.05, 30000.0)
        assert response["result"]["txid"] == ["CB-ORDER-1"]
        assert response["error"] == []
        assert "buy" in response["result"]["descr"]["order"]

    def test_a_sell_uses_the_sell_endpoint(self, coinbase, sdk):
        coinbase.add_order("sell", "BTC-USD", 0.05, 30000.0)
        sdk.limit_order_gtc_sell.assert_called_once()
        sdk.limit_order_gtc_buy.assert_not_called()

    def test_volume_is_rounded_down_to_the_lot_step(self, coinbase, sdk):
        """Down, not nearest: rounding up can push an order above the risk
        limit the size was calculated to respect."""
        coinbase.add_order("buy", "ETH-USD", 1.23456789, 2000.0)
        assert sdk.limit_order_gtc_buy.call_args[1]["base_size"] == "1.2345"

    def test_a_volume_that_rounds_to_zero_is_refused(self, coinbase, sdk):
        response = coinbase.add_order("buy", "ETH-USD", 0.00001, 2000.0)
        assert response["result"]["txid"] == []
        assert "rounds to zero" in response["error"][0]
        sdk.limit_order_gtc_buy.assert_not_called()

    def test_a_rejection_is_reported_not_raised(self, coinbase, sdk):
        sdk.limit_order_gtc_buy.return_value = {
            "success": False,
            "error_response": {"message": "INSUFFICIENT_FUND"},
        }
        response = coinbase.add_order("buy", "BTC-USD", 0.05, 30000.0)
        assert response["result"]["txid"] == []
        assert "INSUFFICIENT_FUND" in response["error"][0]

    def test_a_transport_failure_is_reported_not_raised(self, coinbase, sdk):
        sdk.limit_order_gtc_buy.side_effect = Exception("connection reset")
        response = coinbase.add_order("buy", "BTC-USD", 0.05, 30000.0)
        assert response["error"] == ["connection reset"]

    def test_an_unknown_side_is_refused(self, coinbase, sdk):
        response = coinbase.add_order("sideways", "BTC-USD", 0.05, 30000.0)
        assert "unknown side" in response["error"][0]
        sdk.limit_order_gtc_buy.assert_not_called()

    def test_a_non_positive_volume_is_refused(self, coinbase):
        assert coinbase.add_order("buy", "BTC-USD", 0.0, 30000.0)["error"]
        assert coinbase.add_order("buy", "BTC-USD", -1.0, 30000.0)["error"]


class TestCoinbaseEditOrder:
    """Cancel-and-replace, and only when the cancel is confirmed."""

    def test_it_cancels_then_places(self, coinbase, sdk):
        response = coinbase.edit_order(
            "CB-ORDER-1", "BTC-USD", 0.05, 30500.0, side="buy")
        sdk.cancel_orders.assert_called_once_with(order_ids=["CB-ORDER-1"])
        assert response["result"]["txid"] == ["CB-ORDER-1"]

    def test_amending_a_sell_replaces_it_with_a_sell(self, coinbase, sdk):
        """The regression this contract change exists for.

        The side used to be inferred, and every signal it inferred from was
        unreliable: client order ids are bare UUIDs so the prefix test never
        matched, and volume is always positive because add_order rejects
        anything else. The guess resolved to "buy" every time, so amending a
        stop-loss sell cancelled the exit and opened more long exposure.
        """
        response = coinbase.edit_order(
            "CB-ORDER-1", "BTC-USD", 0.05, 29500.0, side="sell")

        sdk.limit_order_gtc_sell.assert_called_once()
        sdk.limit_order_gtc_buy.assert_not_called()
        # CB-ORDER-2 is what the sell mock returns, so this also proves the
        # replacement id is read from the sell that was actually placed.
        assert response["result"]["txid"] == ["CB-ORDER-2"]

    def test_the_side_must_be_stated(self, coinbase):
        """Inferring it is what caused the bug, so there is no default."""
        with pytest.raises(TypeError):
            coinbase.edit_order("CB-ORDER-1", "BTC-USD", 0.05, 30500.0)

    def test_a_refused_cancel_places_nothing(self, coinbase, sdk):
        """Two live orders where one was intended is worse than no amend."""
        sdk.cancel_orders.return_value = {
            "results": [{"success": False, "failure_reason": "ORDER_FILLED"}]
        }
        response = coinbase.edit_order(
            "CB-ORDER-1", "BTC-USD", 0.05, 30500.0, side="buy")

        assert response["result"]["txid"] == []
        assert "cancel refused" in response["error"][0]
        sdk.limit_order_gtc_buy.assert_not_called()

    def test_a_failed_cancel_places_nothing(self, coinbase, sdk):
        sdk.cancel_orders.side_effect = Exception("network error")
        response = coinbase.edit_order(
            "CB-ORDER-1", "BTC-USD", 0.05, 30500.0, side="buy")

        assert "cancel failed" in response["error"][0]
        sdk.limit_order_gtc_buy.assert_not_called()


class TestCoinbaseOpenOrders:

    def test_reports_none_when_empty(self, coinbase):
        assert coinbase.any_open_orders() is False

    def test_reports_some_when_resting(self, coinbase, sdk):
        sdk.list_orders.return_value = {"orders": [{"order_id": "X"}]}
        assert coinbase.any_open_orders() is True

    def test_an_error_returns_false_rather_than_raising(self, coinbase, sdk):
        """The order-working loop calls this repeatedly; an exception there
        aborts the loop and leaves an order unmanaged."""
        sdk.list_orders.side_effect = Exception("rate limited")
        assert coinbase.any_open_orders() is False


class TestCoinbaseResponseShapes:
    """The SDK returns typed objects in some places and dicts in others,
    and which one varies by version."""

    def test_object_style_responses_are_read(self, sdk):
        from types import SimpleNamespace

        from core.wrappers.coinbase_execution import CoinbaseExecutionClient

        sdk.get_products.return_value = SimpleNamespace(products=[
            SimpleNamespace(product_id="BTC-USD", base_increment="0.00000001",
                            base_min_size="0.0001", price="30000.00"),
        ])
        sdk.get_accounts.return_value = SimpleNamespace(accounts=[
            SimpleNamespace(currency="USD",
                            available_balance=SimpleNamespace(value="777.0")),
        ])

        client = CoinbaseExecutionClient(client=sdk)
        assert client.all_products == ["BTC-USD"]
        assert client.get_account_balance() == pytest.approx(777.0)

    def test_product_discovery_failure_is_not_fatal(self, sdk):
        from core.wrappers.coinbase_execution import CoinbaseExecutionClient

        sdk.get_products.side_effect = Exception("service unavailable")
        client = CoinbaseExecutionClient(client=sdk)
        assert client.all_products == []
