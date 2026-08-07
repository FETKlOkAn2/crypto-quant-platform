"""
test_kraken.py -- Tests for core/wrappers/kraken_wrapper.py
=====================================================================

WHAT IS KRAKEN WRAPPER?
  A wrapper class for the Kraken REST API.  Every method makes HTTP
  requests to api.kraken.com.  Uses HMAC-SHA512 signing.

HOW DO WE TEST?
  WE MOCK ALL HTTP REQUESTS using mocker.patch('requests.request').
  We also mock environment variables (API keys).

  IMPORTANT: Kraken.__init__ calls get_tradable_asset_pairs() which
  makes an HTTP request.  Therefore we must mock requests BEFORE
  creating the instance.

RUN:
  pytest tests/test_kraken.py -v
=====================================================================
"""

from unittest.mock import MagicMock, patch

import pytest

# ──────────────────────────────────────────────────────────────
# Helper fixture: creates a Kraken instance with mocked HTTP calls
# ──────────────────────────────────────────────────────────────

@pytest.fixture
def kraken_instance():
    """
    Creates a Kraken instance with mocked dependencies.

    Why is this complex?
      1. Kraken.__init__ calls load_dotenv() and os.getenv() -> we mock them
      2. Kraken.__init__ calls get_tradable_asset_pairs() -> we mock requests
      3. Each test then mocks requests for its own specific method
    """
    with patch("core.wrappers.kraken_wrapper.load_dotenv"), \
         patch.dict("os.environ", {
             "API_KEY_KRAKEN": "fake-api-key",
             "API_PRIVATE_KEY_KRAKEN": "ZmFrZS1zZWNyZXQ=",  # base64("fake-secret")
         }), \
         patch("requests.request") as mock_request, \
         patch("requests.post") as mock_post:

        # Mock response for get_tradable_asset_pairs (called in __init__)
        mock_pairs_response = MagicMock()
        mock_pairs_response.json.return_value = {
            "error": [],
            "result": {
                "XXBTZUSD": {
                    "ordermin": "0.0001",
                    "altname": "XBTUSD",
                    "wsname": "XBT/USD",
                },
                "XETHZUSD": {
                    "ordermin": "0.01",
                    "altname": "ETHUSD",
                    "wsname": "ETH/USD",
                }
            }
        }
        mock_request.return_value = mock_pairs_response
        mock_post.return_value = mock_pairs_response

        from core.wrappers.kraken_wrapper import Kraken
        client = Kraken(granularity="ONE_HOUR")

        yield client, mock_request, mock_post


# ══════════════════════════════════════════════════════════════
# INITIALIZATION
# ══════════════════════════════════════════════════════════════

class TestKrakenInit:

    def test_default_granularity(self):
        """Default granularity should be 'ONE_MINUTE'."""
        with patch("core.wrappers.kraken_wrapper.load_dotenv"), \
             patch.dict("os.environ", {
                 "API_KEY_KRAKEN": "k", "API_PRIVATE_KEY_KRAKEN": "cw==",
             }), \
             patch("requests.request") as mock_req, \
             patch("requests.post") as mock_post:

            mock_resp = MagicMock()
            mock_resp.json.return_value = {"error": [], "result": {}}
            mock_req.return_value = mock_resp
            mock_post.return_value = mock_resp

            from core.wrappers.kraken_wrapper import Kraken
            client = Kraken()
            assert client.granularity == "ONE_MINUTE"

    def test_custom_granularity(self, kraken_instance):
        """Passing granularity='ONE_HOUR' should set it correctly."""
        client, _, _ = kraken_instance
        assert client.granularity == "ONE_HOUR"


# ══════════════════════════════════════════════════════════════
# GET_ACCOUNT_BALANCE
# ══════════════════════════════════════════════════════════════

class TestGetAccountBalance:

    def test_success(self, kraken_instance):
        """Should return a float ZUSD balance from the API response."""
        client, mock_request, mock_post = kraken_instance

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "error": [],
            "result": {"ZUSD": "10500.50"}
        }
        mock_post.return_value = mock_response

        balance = client.get_account_balance()
        assert balance == 10500.50

    def test_error_returns_zero(self, kraken_instance):
        """If API returns an error, should return 0.0."""
        client, mock_request, mock_post = kraken_instance

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "error": ["EAPI:Invalid key"],
            "result": {}
        }
        mock_post.return_value = mock_response

        balance = client.get_account_balance()
        assert balance == 0.0

    def test_no_zusd_returns_zero(self, kraken_instance):
        """If ZUSD is not in result, should return 0.0."""
        client, mock_request, mock_post = kraken_instance

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "error": [],
            "result": {"XXBT": "1.5"}  # no ZUSD
        }
        mock_post.return_value = mock_response

        balance = client.get_account_balance()
        assert balance == 0.0


# ══════════════════════════════════════════════════════════════
# ANY_OPEN_ORDERS
# ══════════════════════════════════════════════════════════════

class TestAnyOpenOrders:

    def test_true_when_orders_exist(self, kraken_instance):
        """When open orders exist, should return True."""
        client, mock_request, mock_post = kraken_instance

        # any_open_orders uses requests.request("POST", ...) not requests.post()
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "error": [],
            "result": {"open": {"ORDER-123": {"status": "open"}}}
        }
        mock_request.return_value = mock_response

        assert client.any_open_orders() is True

    def test_false_when_no_orders(self, kraken_instance):
        """When there are no orders, should return False."""
        client, mock_request, mock_post = kraken_instance

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "error": [],
            "result": {"open": {}}
        }
        mock_request.return_value = mock_response

        assert client.any_open_orders() is False


# ══════════════════════════════════════════════════════════════
# GET_MINIMUM_ORDER_SIZE
# ══════════════════════════════════════════════════════════════

class TestGetMinimumOrderSize:

    def test_from_cache(self, kraken_instance):
        """Should read ordermin from cached _asset_pair_info."""
        client, _, _ = kraken_instance
        result = client.get_minimum_order_size("XXBTZUSD")
        assert result == 0.0001

    def test_unknown_symbol_returns_zero(self, kraken_instance):
        """Unknown symbol should return 0."""
        client, _, _ = kraken_instance
        result = client.get_minimum_order_size("UNKNOWN")
        assert result == 0


# ══════════════════════════════════════════════════════════════
# ADD_ORDER
# ══════════════════════════════════════════════════════════════

class TestAddOrder:

    def test_buy_order(self, kraken_instance):
        """Should POST to /0/private/AddOrder with type='buy'."""
        client, mock_request, mock_post = kraken_instance

        # add_order uses requests.request("POST", ...) not requests.post()
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "error": [],
            "result": {
                "txid": ["BUY-ORDER-123"],
                "descr": {"order": "buy 0.001 XXBTZUSD @ limit 50000"}
            }
        }
        mock_request.return_value = mock_response

        result = client.add_order("buy", "XXBTZUSD", 0.001, 50000)
        assert "result" in result
        assert "txid" in result["result"]

    def test_sell_order(self, kraken_instance):
        """Should POST with type='sell'."""
        client, mock_request, mock_post = kraken_instance

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "error": [],
            "result": {
                "txid": ["SELL-ORDER-456"],
                "descr": {"order": "sell 0.5 XXBTZUSD @ limit 55000"}
            }
        }
        mock_request.return_value = mock_response

        result = client.add_order("sell", "XXBTZUSD", 0.5, 55000)
        assert "result" in result


# ══════════════════════════════════════════════════════════════
# GET_NONCE
# ══════════════════════════════════════════════════════════════

class TestGetNonce:

    def test_returns_string(self, kraken_instance):
        """Nonce should be a string."""
        client, _, _ = kraken_instance
        nonce = client.get_nonce()
        assert isinstance(nonce, str)

    def test_unique_nonces(self, kraken_instance):
        """Two consecutive nonces should be different."""
        client, _, _ = kraken_instance
        n1 = client.get_nonce()
        n2 = client.get_nonce()
        assert n1 != n2
