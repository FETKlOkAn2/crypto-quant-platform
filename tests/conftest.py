"""
conftest.py -- Shared fixtures for the entire test suite.
=====================================================================

WHAT IS THIS FILE?
  pytest automatically discovers conftest.py and makes its fixtures
  available to every test file in the same directory (and subdirectories).
  You never need to import from it -- just name the fixture as a parameter
  in your test function and pytest handles the rest.

WHAT IS A FIXTURE?
  A fixture is a helper function decorated with @pytest.fixture that
  creates reusable test data or objects you need repeatedly.
  Think of it like a factory that builds ingredients for your tests.

WHAT IS A MOCK?
  A mock is a fake object that replaces a real thing (e.g. Kraken API).
  In tests we never want to call real APIs because:
    1. Tests would be slow (network calls)
    2. Tests would be flaky (API might be down)
    3. Tests might spend real money!

USAGE:
  # in your test file just write:
  def test_something(sample_ohlcv_df, mock_client):
      # sample_ohlcv_df and mock_client are automatically injected by pytest
      assert len(sample_ohlcv_df) == 200
=====================================================================
"""

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

# ──────────────────────────────────────────────────────────────
# SAMPLE DATAFRAMES
# Used by Strategy, Utils, and DF_Manager tests.
# ──────────────────────────────────────────────────────────────

@pytest.fixture
def sample_ohlcv_df():
    """
    Creates a realistic OHLCV DataFrame with 200 rows.

    Strategy, Utils, and DF_Manager all expect DataFrames with
    columns: open, high, low, close, volume indexed by datetime.
    """
    n = 200
    # pd.date_range creates 200 timestamps, one per hour
    idx = pd.date_range("2024-01-01", periods=n, freq="1h")

    # Seed (42) guarantees every run generates the same "random" numbers
    rng = np.random.default_rng(42)

    # Simulated BTC price: starts at ~30000 and moves randomly
    close = 30000 + rng.standard_normal(n).cumsum() * 100

    return pd.DataFrame({
        "open":   close * 0.999,
        "high":   close * 1.002,
        "low":    close * 0.997,
        "close":  close,
        "volume": rng.uniform(1, 10, n),
    }, index=idx)


@pytest.fixture
def sample_dict_df(sample_ohlcv_df):
    """
    Wraps the sample DataFrame in the dict format Strategy expects:
    {"XXBTZUSD": DataFrame}

    This fixture DEPENDS ON sample_ohlcv_df -- pytest sees the parameter
    name, calls the sample_ohlcv_df fixture first, then passes the
    result into this function.  This is called "fixture chaining."
    """
    return {"XXBTZUSD": sample_ohlcv_df}


@pytest.fixture
def small_ohlcv_df():
    """A small 30-row DataFrame for quick edge-case tests."""
    n = 30
    idx = pd.date_range("2024-06-01", periods=n, freq="15min")
    rng = np.random.default_rng(99)
    close = 50000 + rng.standard_normal(n).cumsum() * 50
    return pd.DataFrame({
        "open":   close * 0.999,
        "high":   close * 1.002,
        "low":    close * 0.997,
        "close":  close,
        "volume": rng.uniform(1, 10, n),
    }, index=idx)


# ──────────────────────────────────────────────────────────────
# MOCK CLIENT -- simulates the Kraken API
# ──────────────────────────────────────────────────────────────

@pytest.fixture
def mock_client():
    """
    Creates a fake Kraken client using MagicMock.

    Each method has a pre-programmed return value so that tests
    can call e.g. mock_client.get_account_balance() and get
    10000.0 without any real API call.
    """
    client = MagicMock()
    client.__class__.__name__ = "Kraken"

    # Pre-programmed return values
    client.get_account_balance.return_value = 10000.0
    client.get_extended_balance.return_value = 0.5  # we own 0.5 BTC
    client.get_minimum_order_size.return_value = 0.0001
    client.any_open_orders.return_value = False     # no open orders
    client.get_recent_spreads.return_value = 50000.0

    # Simulated order response
    client.add_order.return_value = {
        "result": {
            "txid": ["ORDER-ID-123"],
            "descr": {"order": "buy 0.001 XXBTZUSD @ limit 50000"}
        }
    }
    client.edit_order.return_value = client.add_order.return_value

    return client


# ──────────────────────────────────────────────────────────────
# RISK HANDLER -- pre-configured for tests
# ──────────────────────────────────────────────────────────────

@pytest.fixture
def risk_handler(mock_client):
    """
    Creates a Risk_Handler with a mock client and a known balance.

    This fixture DEPENDS ON mock_client -- pytest sees the parameter
    name, calls mock_client first, then passes the result here.
    """
    from core.trading.risk import Risk_Handler
    handler = Risk_Handler(
        client=mock_client,
        risk_percent=0.02,      # 2% risk per trade
        max_drawdown=0.15,      # 15% maximum drawdown
        max_open_trades=3,      # max 3 concurrent trades
    )
    return handler


# ──────────────────────────────────────────────────────────────
# MOCK SOCKETIO -- captures emit calls without actually sending
# ──────────────────────────────────────────────────────────────

@pytest.fixture
def mock_socketio():
    """Fake SocketIO that records emit calls."""
    return MagicMock()


# ──────────────────────────────────────────────────────────────
# MOCK STRATEGY -- for Trade class tests
# ──────────────────────────────────────────────────────────────

@pytest.fixture
def mock_strategy(sample_ohlcv_df):
    """
    Fake strategy object with .close, .symbol, .signals attributes.
    The Trade class accesses these attributes in __init__.
    """
    strat = MagicMock()
    strat.symbol = "XXBTZUSD"
    strat.close = sample_ohlcv_df["close"]
    strat.signals = np.array([0] * 199 + [1])  # last signal is BUY
    return strat


# ──────────────────────────────────────────────────────────────
# MOCK LOGBOOK -- fake LinkedList
# ──────────────────────────────────────────────────────────────

@pytest.fixture
def mock_logbook():
    """Fake logbook (LinkedList)."""
    return MagicMock()
