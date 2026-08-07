"""
test_df_manager.py -- Tests for core/utils/dataframe_manager.py
=====================================================================

WHAT IS DF_MANAGER?
  DF_Manager manages OHLCV DataFrames for live trading.
  It downloads candle data from Coinbase, manages update timing,
  and provides the latest data to strategies.

HOW DO WE TEST?
  DF_Manager needs a Scanner object which contains:
    - coinbase (Coinbase_Wrapper)
    - client (Kraken)
    - granularity (string)
    - kraken_crypto (list of symbols)
  We mock everything.

RUN:
  pytest tests/test_df_manager.py -v
=====================================================================
"""

import datetime as dt
from unittest.mock import MagicMock

import pandas as pd
import pytest

from core.utils.dataframe_manager import DF_Manager


@pytest.fixture
def mock_scanner():
    """
    Fake Scanner object with all required attributes.
    Scanner is normally created in __main__.py and contains
    references to exchange wrappers.
    """
    scanner = MagicMock()
    scanner.granularity = "ONE_HOUR"
    scanner.kraken_crypto = ["XXBTZUSD", "XETHZUSD"]
    scanner.coinbase = MagicMock()
    scanner.client = MagicMock()
    return scanner


# ══════════════════════════════════════════════════════════════
# INITIALIZATION
# ══════════════════════════════════════════════════════════════

class TestDFManagerInit:

    def test_init_without_data(self, mock_scanner):
        """Without data= parameter, dict_df should be empty."""
        mgr = DF_Manager(mock_scanner)
        assert mgr.dict_df == {}

    def test_init_with_data(self, mock_scanner, sample_ohlcv_df):
        """With data= parameter, dict_df should contain the data."""
        data = {"XXBTZUSD": sample_ohlcv_df}
        mgr = DF_Manager(mock_scanner, data=data)
        assert "XXBTZUSD" in mgr.dict_df

    def test_init_sets_products(self, mock_scanner):
        """products_to_trade should contain symbols from scanner."""
        mgr = DF_Manager(mock_scanner)
        assert mgr.products_to_trade == ["XXBTZUSD", "XETHZUSD"]

    def test_init_time_map(self, mock_scanner):
        """time_map should map granularity strings to Timedelta."""
        mgr = DF_Manager(mock_scanner)
        assert mgr.time_map["ONE_HOUR"] == pd.Timedelta(hours=1)
        assert mgr.time_map["FIVE_MINUTE"] == pd.Timedelta(minutes=5)


# ══════════════════════════════════════════════════════════════
# ADD_TO_MANAGER
# ══════════════════════════════════════════════════════════════

class TestAddToManager:

    def test_first_data(self, mock_scanner, sample_ohlcv_df):
        """First call should set dict_df."""
        mgr = DF_Manager(mock_scanner)
        data = {"XXBTZUSD": sample_ohlcv_df}
        mgr.add_to_manager(data)
        assert "XXBTZUSD" in mgr.dict_df

    def test_appends_new_keys(self, mock_scanner, sample_ohlcv_df):
        """Subsequent calls should add new keys."""
        mgr = DF_Manager(mock_scanner)
        mgr.add_to_manager({"XXBTZUSD": sample_ohlcv_df})
        mgr.add_to_manager({"XETHZUSD": sample_ohlcv_df})
        assert "XXBTZUSD" in mgr.dict_df
        assert "XETHZUSD" in mgr.dict_df


# ══════════════════════════════════════════════════════════════
# SET_NEXT_UPDATE
# ══════════════════════════════════════════════════════════════

class TestSetNextUpdate:

    def test_initial_sets_past_time(self, mock_scanner):
        """With initial=True, next update should be in the past (immediate update)."""
        mgr = DF_Manager(mock_scanner)
        mgr.set_next_update("XXBTZUSD", initial=True)
        # next_update_time should be in the past
        assert mgr.next_update_time["XXBTZUSD"] < dt.datetime.now()

    def test_normal_sets_future_time(self, mock_scanner):
        """Without initial, next update should be in the future."""
        mgr = DF_Manager(mock_scanner)
        mgr.set_next_update("XXBTZUSD", initial=False)
        # next_update_time should be in the future (granularity - 20s)
        assert mgr.next_update_time["XXBTZUSD"] > dt.datetime.now()


# ══════════════════════════════════════════════════════════════
# DATA_FOR_LIVE_TRADE
# ══════════════════════════════════════════════════════════════

class TestDataForLiveTrade:

    def test_calls_coinbase(self, mock_scanner, sample_ohlcv_df):
        """Should call coinbase.get_basic_candles()."""
        mgr = DF_Manager(mock_scanner)
        # Mock coinbase methods
        mock_scanner.coinbase._get_unix_times.return_value = [(1000, 2000)]
        mock_scanner.coinbase.get_basic_candles.return_value = {
            "BTC-USD": sample_ohlcv_df
        }

        mgr.data_for_live_trade("XXBTZUSD")

        mock_scanner.coinbase.get_basic_candles.assert_called_once()

    def test_with_resampling(self, mock_scanner, sample_ohlcv_df):
        """Passing resampling='1h' should convert to 'ONE_HOUR'."""
        mgr = DF_Manager(mock_scanner)
        mock_scanner.coinbase._get_unix_times.return_value = [(1000, 2000)]
        mock_scanner.coinbase.get_basic_candles.return_value = {
            "BTC-USD": sample_ohlcv_df
        }

        mgr.data_for_live_trade("XXBTZUSD", resampling="1h")

        # Verify that get_basic_candles was called with ONE_HOUR granularity
        call_args = mock_scanner.coinbase.get_basic_candles.call_args
        assert call_args.kwargs.get('granularity') == 'ONE_HOUR' or \
               (len(call_args.args) > 2 and call_args.args[2] == 'ONE_HOUR')
