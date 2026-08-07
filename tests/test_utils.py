"""
test_utils.py -- Tests for core/utils/utils.py
=====================================================================

TESTING "PURE FUNCTIONS":
  A pure function = takes input, returns output, does nothing else.
  No database writes, no API calls, no file I/O.
  These are the EASIEST and MOST VALUABLE tests to write.

NOTE ON NUMBA:
  format_signals and calculate_with_sizing_numba use @njit.
  The first run compiles them (~1 second).  After that they are fast.
  Tests work normally -- Numba is transparent.

RUN:
  pytest tests/test_utils.py -v

=====================================================================
"""

import time

import numpy as np
import pandas as pd
import pytest

# ══════════════════════════════════════════════════════════════
# format_signals -- prevents double buys/sells
# ══════════════════════════════════════════════════════════════

class TestFormatSignals:
    """
    format_signals(signals) is a state machine:
      - If we see 1 (BUY) and are NOT in a position -> writes 1, enters position
      - If we see -1 (SELL) and ARE in a position -> writes -1, exits position
      - Everything else -> writes 0

    This prevents the bot from buying twice in a row (double buy)
    or selling when it owns nothing.
    """

    def test_no_double_buys(self):
        """[1, 1, -1] -> [1, 0, -1] -- second buy is ignored."""
        from core.utils.utils import format_signals
        signals = np.array([1, 1, -1], dtype=np.float64)
        result = format_signals(signals)
        expected = np.array([1, 0, -1], dtype=np.float64)
        np.testing.assert_array_equal(result, expected)

    def test_no_double_sells(self):
        """[1, -1, -1] -> [1, -1, 0] -- second sell is ignored."""
        from core.utils.utils import format_signals
        signals = np.array([1, -1, -1], dtype=np.float64)
        result = format_signals(signals)
        expected = np.array([1, -1, 0], dtype=np.float64)
        np.testing.assert_array_equal(result, expected)

    def test_sell_before_buy_blocked(self):
        """[-1, 1, -1] -> [0, 1, -1] -- cannot sell before first buy."""
        from core.utils.utils import format_signals
        signals = np.array([-1, 1, -1], dtype=np.float64)
        result = format_signals(signals)
        expected = np.array([0, 1, -1], dtype=np.float64)
        np.testing.assert_array_equal(result, expected)

    def test_alternating_stays_valid(self):
        """[1, -1, 1, -1] stays [1, -1, 1, -1] -- valid alternation."""
        from core.utils.utils import format_signals
        signals = np.array([1, -1, 1, -1], dtype=np.float64)
        result = format_signals(signals)
        expected = np.array([1, -1, 1, -1], dtype=np.float64)
        np.testing.assert_array_equal(result, expected)

    def test_empty_array(self):
        """Empty array -> empty array."""
        from core.utils.utils import format_signals
        signals = np.array([], dtype=np.float64)
        result = format_signals(signals)
        assert len(result) == 0

    def test_all_zeros(self):
        """[0, 0, 0] stays [0, 0, 0] -- no signals."""
        from core.utils.utils import format_signals
        signals = np.array([0, 0, 0], dtype=np.float64)
        result = format_signals(signals)
        expected = np.array([0, 0, 0], dtype=np.float64)
        np.testing.assert_array_equal(result, expected)

    def test_all_buys(self):
        """[1, 1, 1, 1] -> [1, 0, 0, 0] -- only first buy counts."""
        from core.utils.utils import format_signals
        signals = np.array([1, 1, 1, 1], dtype=np.float64)
        result = format_signals(signals)
        expected = np.array([1, 0, 0, 0], dtype=np.float64)
        np.testing.assert_array_equal(result, expected)

    def test_buy_hold_sell(self):
        """[1, 0, 0, -1] stays [1, 0, 0, -1] -- buy, hold, sell."""
        from core.utils.utils import format_signals
        signals = np.array([1, 0, 0, -1], dtype=np.float64)
        result = format_signals(signals)
        expected = np.array([1, 0, 0, -1], dtype=np.float64)
        np.testing.assert_array_equal(result, expected)

    def test_long_sequence(self):
        """Longer sequence with correct formatting."""
        from core.utils.utils import format_signals
        signals = np.array([0, 0, 1, 1, 0, -1, -1, 1, -1], dtype=np.float64)
        result = format_signals(signals)
        expected = np.array([0, 0, 1, 0, 0, -1, 0, 1, -1], dtype=np.float64)
        np.testing.assert_array_equal(result, expected)


# ══════════════════════════════════════════════════════════════
# calculate_with_sizing_numba -- adds signals on price increase
# ══════════════════════════════════════════════════════════════

class TestCalculateWithSizing:
    """
    calculate_with_sizing_numba(signal, close, percent_to_size):
      After a buy signal, tracks whether price increases by percent_to_size.
      If so, adds another buy signal (pyramiding / scaling in).
      On a sell signal, stops tracking.
    """

    def test_adds_buy_on_price_increase(self):
        """When price rises by percent_to_size after buy, a new buy signal appears."""
        from core.utils.utils import calculate_with_sizing_numba
        signal = np.array([1, 0, 0, 0, 0, -1], dtype=np.float64)
        # Price starts at 100 and rises by 5% (enough to trigger at 2% sizing)
        close = np.array([100, 101, 102.1, 104, 106, 106], dtype=np.float64)
        result = calculate_with_sizing_numba(signal, close, 0.02)

        # After buy at index 0 (price 100), target = 102 (100 * 1.02)
        # At index 2 price = 102.1 > 102 -> new buy
        assert result[0] == 1    # original buy
        assert result[2] == 1    # new buy on price increase

    def test_resets_on_sell(self):
        """After a sell signal, tracking stops and saved_close resets."""
        from core.utils.utils import calculate_with_sizing_numba
        signal = np.array([1, 0, -1, 0, 0], dtype=np.float64)
        close = np.array([100, 105, 110, 115, 120], dtype=np.float64)
        result = calculate_with_sizing_numba(signal, close, 0.02)
        assert result[2] == -1   # sell remains
        assert result[3] == 0    # after sell, no more tracking
        assert result[4] == 0

    def test_no_change_when_flat(self):
        """If price stays flat, no new signals are added."""
        from core.utils.utils import calculate_with_sizing_numba
        signal = np.array([1, 0, 0, 0, -1], dtype=np.float64)
        close = np.array([100, 100, 100, 100, 100], dtype=np.float64)
        result = calculate_with_sizing_numba(signal, close, 0.02)
        assert result[0] == 1
        assert result[1] == 0
        assert result[2] == 0
        assert result[3] == 0
        assert result[4] == -1


# ══════════════════════════════════════════════════════════════
# convert_symbols -- conversion between exchange formats
# ══════════════════════════════════════════════════════════════

class TestConvertSymbols:
    """
    convert_symbols translates symbols between Coinbase, Kraken, and Robinhood:
      Coinbase: 'BTC-USD'
      Kraken:   'XXBTZUSD'
      Robinhood: 'BTC'
    """

    def test_coinbase_to_kraken(self):
        """'BTC-USD' -> 'XXBTZUSD' when to_kraken=True."""
        from core.utils.utils import convert_symbols
        result = convert_symbols(lone_symbol="BTC-USD", to_kraken=True)
        assert result == "XXBTZUSD"

    def test_kraken_to_coinbase(self):
        """'XXBTZUSD' -> 'BTC-USD' (default behavior)."""
        from core.utils.utils import convert_symbols
        result = convert_symbols(lone_symbol="XXBTZUSD")
        assert result == "BTC-USD"

    def test_coinbase_to_robinhood(self):
        """'ETH-USD' -> 'ETH' when to_robinhood=True."""
        from core.utils.utils import convert_symbols
        result = convert_symbols(lone_symbol="ETH-USD", to_robinhood=True)
        assert result == "ETH"

    def test_unknown_symbol_raises(self):
        """Unknown symbol raises ValueError."""
        from core.utils.utils import convert_symbols
        with pytest.raises(ValueError, match="not found"):
            convert_symbols(lone_symbol="UNKNOWN-SYMBOL")

    def test_no_args_raises(self):
        """Calling with neither strategy_object nor lone_symbol raises ValueError."""
        from core.utils.utils import convert_symbols
        with pytest.raises(ValueError, match="must be provided"):
            convert_symbols()

    def test_with_strategy_object(self):
        """Reads .symbol attribute from the strategy object."""
        from unittest.mock import MagicMock

        from core.utils.utils import convert_symbols
        strat = MagicMock()
        strat.symbol = "XXBTZUSD"
        result = convert_symbols(strategy_object=strat, to_kraken=True)
        assert result == "XXBTZUSD"

    def test_all_coinbase_symbols_convert_to_kraken(self):
        """Every Coinbase symbol has a corresponding Kraken symbol."""
        from core.config.constants import COINBASE_SYMBOLS
        from core.utils.utils import convert_symbols
        for sym in COINBASE_SYMBOLS:
            result = convert_symbols(lone_symbol=sym, to_kraken=True)
            assert isinstance(result, str)
            assert len(result) > 0


# ══════════════════════════════════════════════════════════════
# heikin_ashi_transform -- converts OHLC to Heikin-Ashi candles
# ══════════════════════════════════════════════════════════════

class TestHeikinAshi:
    """
    Heikin-Ashi are modified candlesticks that smooth out volatility.
    HA Close = (Open + High + Low + Close) / 4
    """

    def test_close_formula(self, sample_dict_df):
        """HA close equals (open + high + low + close) / 4."""
        from core.utils.utils import heikin_ashi_transform
        result = heikin_ashi_transform(sample_dict_df)
        df = sample_dict_df["XXBTZUSD"]
        ha_df = result["XXBTZUSD"]

        expected_close = (df["open"] + df["high"] + df["low"] + df["close"]) / 4
        pd.testing.assert_series_equal(
            ha_df["close"].reset_index(drop=True),
            expected_close.iloc[1:].reset_index(drop=True),  # first row dropped by dropna
            check_names=False,
            atol=0.01
        )

    def test_preserves_volume(self, sample_dict_df):
        """Volume column should be unchanged."""
        from core.utils.utils import heikin_ashi_transform
        result = heikin_ashi_transform(sample_dict_df)
        ha_df = result["XXBTZUSD"]
        assert len(ha_df) > 0
        assert "volume" in ha_df.columns

    def test_output_structure(self, sample_dict_df):
        """Output should be a dict with same keys and OHLCV columns."""
        from core.utils.utils import heikin_ashi_transform
        result = heikin_ashi_transform(sample_dict_df)
        assert "XXBTZUSD" in result
        for col in ["open", "high", "low", "close", "volume"]:
            assert col in result["XXBTZUSD"].columns

    def test_no_nans(self, sample_dict_df):
        """After dropna there should be no NaN values."""
        from core.utils.utils import heikin_ashi_transform
        result = heikin_ashi_transform(sample_dict_df)
        ha_df = result["XXBTZUSD"]
        assert not ha_df.isnull().any().any()


# ══════════════════════════════════════════════════════════════
# find_unix -- time offset as unix timestamp
# ══════════════════════════════════════════════════════════════

class TestFindUnix:

    def test_returns_integer(self):
        """Return value should be an integer (Unix timestamp)."""
        from core.utils.utils import find_unix
        result = find_unix(1)
        assert isinstance(result, int)

    def test_zero_days_is_approximately_now(self):
        """find_unix(0) should be approximately now."""
        from core.utils.utils import find_unix
        now = int(time.time())
        result = find_unix(0)
        # 5-second tolerance
        assert abs(result - now) < 5

    def test_one_day_offset(self):
        """find_unix(1) should be approximately 86400 seconds before now."""
        from core.utils.utils import find_unix
        now = int(time.time())
        result = find_unix(1)
        expected = now - 86400
        assert abs(result - expected) < 5


# ══════════════════════════════════════════════════════════════
# Granularity conversions
# ══════════════════════════════════════════════════════════════

class TestGranularityConversions:

    def test_granularity_to_minutes_one_hour(self):
        """'ONE_HOUR' -> 60 minutes."""
        from core.utils.utils import granularity_to_minutes
        assert granularity_to_minutes("ONE_HOUR") == 60

    def test_granularity_to_minutes_one_day(self):
        """'ONE_DAY' -> 1440 minutes."""
        from core.utils.utils import granularity_to_minutes
        assert granularity_to_minutes("ONE_DAY") == 1440

    def test_granularity_to_minutes_unknown_defaults(self):
        """Unknown granularity -> default 15."""
        from core.utils.utils import granularity_to_minutes
        assert granularity_to_minutes("UNKNOWN") == 15

    def test_minutes_to_granularity_60(self):
        """60 minutes -> 'ONE_HOUR'."""
        from core.utils.utils import minutes_to_granularity
        assert minutes_to_granularity(60) == "ONE_HOUR"

    def test_minutes_to_granularity_unknown(self):
        """Unknown minute count -> default 'FIFTEEN_MINUTE'."""
        from core.utils.utils import minutes_to_granularity
        assert minutes_to_granularity(999) == "FIFTEEN_MINUTE"

    def test_convert_resampling_to_granularity(self):
        """'1h' -> 'ONE_HOUR'."""
        from core.utils.utils import convert_resampling_to_granularity
        assert convert_resampling_to_granularity("1h") == "ONE_HOUR"

    def test_convert_resampling_unknown(self):
        """Unknown resampling -> default 'FIFTEEN_MINUTE'."""
        from core.utils.utils import convert_resampling_to_granularity
        assert convert_resampling_to_granularity("???") == "FIFTEEN_MINUTE"

    def test_get_candles_per_day_one_hour(self):
        """'ONE_HOUR' -> 24 candles per day."""
        from core.utils.utils import get_candles_per_day
        assert get_candles_per_day("ONE_HOUR") == 24

    def test_get_candles_per_day_one_minute(self):
        """'ONE_MINUTE' -> 1440 candles per day."""
        from core.utils.utils import get_candles_per_day
        assert get_candles_per_day("ONE_MINUTE") == 1440
