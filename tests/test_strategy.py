"""
test_strategy.py -- Tests for core/strategies/strategy.py
=====================================================================

WHAT IS STRATEGY?
  Strategy is the base class that all trading strategies inherit from.
  It takes market data (OHLCV), computes technical indicators, and
  generates trading signals (1=buy, -1=sell, 0=hold).

WHAT WE TEST:
  - Initialization (__init__) -- correct data loading
  - custom_indicator -- basic MA crossover
  - update -- data refresh
  - generate_signals -- formatted signal generation
  - combine_signals -- combining multiple signals
  - set_granularity -- automatic timeframe detection
  - ensure_series -- conversion to pd.Series

FIXTURES (from conftest.py):
  - sample_ohlcv_df: 200-row OHLCV DataFrame
  - sample_dict_df: {"XXBTZUSD": sample_ohlcv_df}
  - small_ohlcv_df: 30-row DataFrame

RUN:
  pytest tests/test_strategy.py -v
=====================================================================
"""

import numpy as np
import pandas as pd
import pytest

from core.strategies.strategy import Strategy

# ══════════════════════════════════════════════════════════════
# INITIALIZATION
# ══════════════════════════════════════════════════════════════

class TestStrategyInit:

    def test_valid_dict_df(self, sample_dict_df):
        """Strategy should extract symbol, df, and OHLCV columns from dict_df."""
        strat = Strategy(sample_dict_df)
        assert strat.symbol == "XXBTZUSD"
        assert len(strat.df) == 200
        assert len(strat.close) == 200

    def test_bare_dataframe_raises(self, sample_ohlcv_df):
        """Passing a DataFrame instead of dict should raise TypeError."""
        with pytest.raises(TypeError, match="dict"):
            Strategy(sample_ohlcv_df)

    def test_none_dict_df(self):
        """Strategy(None) should work without crashing."""
        strat = Strategy(None)
        assert strat.granularity is None

    def test_numpy_arrays_created(self, sample_dict_df):
        """close_np, high_np, low_np, open_np should be numpy arrays."""
        strat = Strategy(sample_dict_df)
        assert isinstance(strat.close_np, np.ndarray)
        assert isinstance(strat.high_np, np.ndarray)
        assert isinstance(strat.low_np, np.ndarray)
        assert isinstance(strat.open_np, np.ndarray)
        assert isinstance(strat.volume_np, np.ndarray)
        assert len(strat.close_np) == 200

    def test_no_gpu_arrays_for_cpu_class(self, sample_dict_df):
        """A CPU Strategy should NOT create GPU arrays."""
        strat = Strategy(sample_dict_df)
        assert not hasattr(strat, 'close_gpu')

    def test_initial_attributes(self, sample_dict_df):
        """entries, exits, ti_data, osc_data should be None."""
        strat = Strategy(sample_dict_df)
        assert strat.entries is None
        assert strat.exits is None
        assert strat.ti1_data is None
        assert strat.portfolio is None

    def test_sets_granularity(self, sample_dict_df):
        """Granularity should be auto-detected from the index."""
        strat = Strategy(sample_dict_df)
        # sample_ohlcv_df has freq="1h" -> ONE_HOUR
        assert strat.granularity == "ONE_HOUR"


# ══════════════════════════════════════════════════════════════
# CUSTOM_INDICATOR
# ══════════════════════════════════════════════════════════════

class TestCustomIndicator:
    """
    custom_indicator is a basic MA (Moving Average) crossover.
    When fast MA crosses above slow -> BUY (1)
    When fast MA crosses below slow -> SELL (-1)
    """

    def test_output_length(self, sample_dict_df):
        """Output signal array should have the same length as close."""
        strat = Strategy(sample_dict_df)
        signals = strat.custom_indicator(strat.close)
        assert len(signals) == len(strat.close)

    def test_values_valid(self, sample_dict_df):
        """All values should be in {-1, 0, 1}."""
        strat = Strategy(sample_dict_df)
        signals = strat.custom_indicator(strat.close)
        unique_values = set(np.unique(signals))
        assert unique_values.issubset({-1.0, 0.0, 1.0})

    def test_stores_ti_data(self, sample_dict_df):
        """ti1_data and ti2_data should be set to (name, series) tuples."""
        strat = Strategy(sample_dict_df)
        strat.custom_indicator(strat.close)
        assert strat.ti1_data is not None
        assert strat.ti1_data[0] == "Fast MA"
        assert strat.ti2_data is not None
        assert strat.ti2_data[0] == "Slow MA"

    def test_sets_entries_exits(self, sample_dict_df):
        """entries and exits should be set after calling."""
        strat = Strategy(sample_dict_df)
        strat.custom_indicator(strat.close)
        assert strat.entries is not None
        assert strat.exits is not None

    def test_custom_windows(self, sample_dict_df):
        """Passing fast_window=10, slow_window=50 should use those values."""
        strat = Strategy(sample_dict_df)
        strat.custom_indicator(strat.close, fast_window=10, slow_window=50)
        assert strat.fast_window == 10
        assert strat.slow_window == 50


# ══════════════════════════════════════════════════════════════
# UPDATE
# ══════════════════════════════════════════════════════════════

class TestUpdate:

    def test_replaces_data(self, sample_dict_df, small_ohlcv_df):
        """After update(), self.df should be the new DataFrame."""
        strat = Strategy(sample_dict_df)
        new_dict = {"XXBTZUSD": small_ohlcv_df}
        strat.update(new_dict)
        assert len(strat.df) == 30

    def test_refreshes_numpy_arrays(self, sample_dict_df, small_ohlcv_df):
        """close_np should match the new close column."""
        strat = Strategy(sample_dict_df)
        new_dict = {"XXBTZUSD": small_ohlcv_df}
        strat.update(new_dict)
        assert len(strat.close_np) == 30
        np.testing.assert_array_almost_equal(
            strat.close_np,
            small_ohlcv_df["close"].values
        )


# ══════════════════════════════════════════════════════════════
# GENERATE_SIGNALS
# ══════════════════════════════════════════════════════════════

class TestGenerateSignals:

    def test_formats_by_default(self, sample_dict_df):
        """With with_formating=True (default), no double buy should exist."""
        strat = Strategy(sample_dict_df)
        n = len(strat.close)
        buy_signal = np.zeros(n, dtype=bool)
        sell_signal = np.zeros(n, dtype=bool)
        buy_signal[10] = True
        buy_signal[11] = True   # double buy -> should be removed
        sell_signal[50] = True

        signals = strat.generate_signals(buy_signal, sell_signal)
        # After formatting: only the first buy remains
        assert signals[10] == 1
        assert signals[11] == 0   # double buy removed
        assert signals[50] == -1

    def test_no_formatting(self, sample_dict_df):
        """With with_formating=False, raw signals should pass through."""
        strat = Strategy(sample_dict_df)
        n = len(strat.close)
        buy_signal = np.zeros(n, dtype=bool)
        sell_signal = np.zeros(n, dtype=bool)
        buy_signal[10] = True
        buy_signal[11] = True
        sell_signal[50] = True

        signals = strat.generate_signals(buy_signal, sell_signal, with_formating=False)
        assert signals[10] == 1
        assert signals[11] == 1   # unformatted -> remains
        assert signals[50] == -1

    def test_sets_entries_exits(self, sample_dict_df):
        """entries and exits should be pd.Series of booleans."""
        strat = Strategy(sample_dict_df)
        n = len(strat.close)
        buy_signal = np.zeros(n, dtype=bool)
        sell_signal = np.zeros(n, dtype=bool)
        buy_signal[10] = True
        sell_signal[50] = True
        strat.generate_signals(buy_signal, sell_signal)

        assert isinstance(strat.entries, pd.Series)
        assert isinstance(strat.exits, pd.Series)
        assert strat.entries.dtype == bool
        assert strat.exits.dtype == bool


# ══════════════════════════════════════════════════════════════
# COMBINE_SIGNALS
# ══════════════════════════════════════════════════════════════

class TestCombineSignals:

    def test_and_logic(self, sample_dict_df):
        """Buy only when ALL signals agree on 1."""
        strat = Strategy(sample_dict_df, with_sizing=False)
        n = len(strat.close)
        sig1 = np.zeros(n, dtype=int)
        sig2 = np.zeros(n, dtype=int)

        sig1[10] = 1;  sig2[10] = 1    # both agree -> BUY
        sig1[50] = -1; sig2[50] = -1   # both agree -> SELL
        sig1[20] = 1;  sig2[20] = 0    # disagree -> 0

        result = strat.combine_signals(sig1, sig2)
        assert result[10] == 1
        assert result[50] == -1
        assert result[20] == 0

    def test_disagreement_is_zero(self, sample_dict_df):
        """When signals disagree, result is 0."""
        strat = Strategy(sample_dict_df, with_sizing=False)
        n = len(strat.close)
        sig1 = np.zeros(n, dtype=int)
        sig2 = np.zeros(n, dtype=int)

        sig1[10] = 1;  sig2[10] = -1   # contradiction
        result = strat.combine_signals(sig1, sig2)
        assert result[10] == 0


# ══════════════════════════════════════════════════════════════
# SET_GRANULARITY
# ══════════════════════════════════════════════════════════════

class TestSetGranularity:

    def test_one_hour(self):
        """1-hour spacing -> 'ONE_HOUR'."""
        n = 200
        idx = pd.date_range("2024-01-01", periods=n, freq="1h")
        rng = np.random.default_rng(42)
        close = 30000 + rng.standard_normal(n).cumsum() * 100
        df = pd.DataFrame({
            "open": close, "high": close, "low": close,
            "close": close, "volume": np.ones(n)
        }, index=idx)
        strat = Strategy({"TEST": df})
        assert strat.granularity == "ONE_HOUR"

    def test_fifteen_minutes(self):
        """15-minute spacing -> 'FIFTEEN_MINUTE'."""
        n = 200
        idx = pd.date_range("2024-01-01", periods=n, freq="15min")
        rng = np.random.default_rng(42)
        close = 30000 + rng.standard_normal(n).cumsum() * 100
        df = pd.DataFrame({
            "open": close, "high": close, "low": close,
            "close": close, "volume": np.ones(n)
        }, index=idx)
        strat = Strategy({"TEST": df})
        assert strat.granularity == "FIFTEEN_MINUTE"


# ══════════════════════════════════════════════════════════════
# ENSURE_SERIES
# ══════════════════════════════════════════════════════════════

class TestEnsureSeries:

    def test_from_array(self, sample_dict_df):
        """Numpy array should be converted to pd.Series."""
        strat = Strategy(sample_dict_df)
        arr = np.ones(len(strat.close))
        result = strat.ensure_series(arr, strat.close.index)
        assert isinstance(result, pd.Series)
        assert len(result) == len(strat.close)

    def test_already_series(self, sample_dict_df):
        """pd.Series input should be returned as-is."""
        strat = Strategy(sample_dict_df)
        series = pd.Series(np.ones(len(strat.close)), index=strat.close.index)
        result = strat.ensure_series(series, strat.close.index)
        assert isinstance(result, pd.Series)
        pd.testing.assert_series_equal(result, series)

    def test_wrong_length_returns_none(self, sample_dict_df):
        """Array with wrong length returns None."""
        strat = Strategy(sample_dict_df)
        arr = np.ones(5)  # wrong length
        result = strat.ensure_series(arr, strat.close.index)
        assert result is None
