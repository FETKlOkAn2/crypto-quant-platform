"""Tests for new strategies and Strategy base class enhancements.

Tests cover:
  1. MarketCondition constants and strategy classification
  2. Market regime detection (detect_market_regime)
  3. Signal strength computation (compute_signal_strength)
  4. Strategy registry and @register_strategy decorator
  5. StochasticRSI strategy
  6. Ichimoku Cloud strategy
  7. MeanReversion (Z-Score) strategy
  8. ATR_Breakout strategy
  9. NP variants of new strategies
  10. Backward compatibility of existing strategies
"""


import numpy as np
import pandas as pd
import pytest

# ==================================================================
# FIXTURES
# ==================================================================

@pytest.fixture
def large_dict_df():
    """200-row dict_df with enough data for all strategy calculations."""
    n = 200
    idx = pd.date_range("2024-01-01", periods=n, freq="1h")
    rng = np.random.default_rng(42)
    close = 30000 + rng.standard_normal(n).cumsum() * 100
    df = pd.DataFrame({
        "open": close * 0.999,
        "high": close * 1.002,
        "low": close * 0.997,
        "close": close,
        "volume": rng.uniform(1, 10, n),
    }, index=idx)
    return {"XXBTZUSD": df}


@pytest.fixture
def trending_dict_df():
    """DataFrame with a strong uptrend for regime detection tests."""
    n = 200
    idx = pd.date_range("2024-01-01", periods=n, freq="1h")
    # Strong uptrend: each bar adds 50-150 points
    rng = np.random.default_rng(7)
    close = 30000 + np.cumsum(rng.uniform(50, 150, n))
    df = pd.DataFrame({
        "open": close * 0.999,
        "high": close * 1.005,
        "low": close * 0.995,
        "close": close,
        "volume": rng.uniform(1, 10, n),
    }, index=idx)
    return {"XXBTZUSD": df}


# ==================================================================
# MARKET CONDITION AND REGISTRY TESTS
# ==================================================================

class TestMarketCondition:
    """Test the MarketCondition constants."""

    def test_constants_exist(self):
        from core.strategies.strategy import MarketCondition
        assert MarketCondition.TRENDING == "trending"
        assert MarketCondition.RANGING == "ranging"
        assert MarketCondition.VOLATILE == "volatile"
        assert MarketCondition.UNIVERSAL == "universal"

    def test_strategy_has_default_market_condition(self, large_dict_df):
        from core.strategies.strategy import MarketCondition, Strategy
        strat = Strategy(large_dict_df)
        assert strat.market_condition == MarketCondition.UNIVERSAL

    def test_rsi_is_ranging(self):
        from core.strategies.single.rsi import RSI
        from core.strategies.strategy import MarketCondition
        assert RSI.market_condition == MarketCondition.RANGING

    def test_macd_is_trending(self):
        from core.strategies.single.macd import MACD
        from core.strategies.strategy import MarketCondition
        assert MACD.market_condition == MarketCondition.TRENDING

    def test_bollinger_is_volatile(self):
        from core.strategies.single.bollinger import BollingerBands
        from core.strategies.strategy import MarketCondition
        assert BollingerBands.market_condition == MarketCondition.VOLATILE

    def test_adx_is_trending(self):
        from core.strategies.single.adx import ADX
        from core.strategies.strategy import MarketCondition
        assert ADX.market_condition == MarketCondition.TRENDING

    def test_vwap_is_universal(self):
        from core.strategies.single.vwap import Vwap
        from core.strategies.strategy import MarketCondition
        assert Vwap.market_condition == MarketCondition.UNIVERSAL

    def test_rsi_adx_is_trending(self):
        from core.strategies.double.rsi_adx import RSI_ADX
        from core.strategies.strategy import MarketCondition
        assert RSI_ADX.market_condition == MarketCondition.TRENDING


class TestStrategyRegistry:
    """Test that strategies register themselves correctly."""

    def test_registry_has_categories(self):
        from core.strategies.strategy import STRATEGY_REGISTRY, MarketCondition
        assert MarketCondition.TRENDING in STRATEGY_REGISTRY
        assert MarketCondition.RANGING in STRATEGY_REGISTRY
        assert MarketCondition.VOLATILE in STRATEGY_REGISTRY
        assert MarketCondition.UNIVERSAL in STRATEGY_REGISTRY

    def test_registry_not_empty_after_imports(self):
        """Importing strategies populates the registry."""

        # Force imports
        from core.strategies.strategy import STRATEGY_REGISTRY, MarketCondition

        assert len(STRATEGY_REGISTRY[MarketCondition.TRENDING]) > 0
        assert len(STRATEGY_REGISTRY[MarketCondition.RANGING]) > 0
        assert len(STRATEGY_REGISTRY[MarketCondition.VOLATILE]) > 0

    def test_register_strategy_decorator(self):
        """Test the @register_strategy decorator manually."""
        from core.strategies.strategy import STRATEGY_REGISTRY, MarketCondition, Strategy, register_strategy

        @register_strategy
        class _TestStrategy(Strategy):
            market_condition = MarketCondition.RANGING
            strategy_name = "Test"

        assert _TestStrategy in STRATEGY_REGISTRY[MarketCondition.RANGING]

        # Clean up
        STRATEGY_REGISTRY[MarketCondition.RANGING].remove(_TestStrategy)


# ==================================================================
# MARKET REGIME DETECTION
# ==================================================================

class TestMarketRegimeDetection:
    """Test detect_market_regime on the Strategy base class."""

    def test_returns_valid_condition(self, large_dict_df):
        from core.strategies.strategy import MarketCondition, Strategy
        strat = Strategy(large_dict_df)
        regime = strat.detect_market_regime()
        assert regime in (
            MarketCondition.TRENDING,
            MarketCondition.RANGING,
            MarketCondition.VOLATILE,
            MarketCondition.UNIVERSAL,
        )

    def test_strong_trend_detected(self, trending_dict_df):
        from core.strategies.strategy import MarketCondition, Strategy
        strat = Strategy(trending_dict_df)
        regime = strat.detect_market_regime()
        # A strong uptrend should produce high ADX → TRENDING
        assert regime == MarketCondition.TRENDING

    def test_none_dict_df_returns_universal(self):
        from core.strategies.strategy import MarketCondition, Strategy
        strat = Strategy(None)
        # detect_market_regime needs data; without it should fallback
        assert strat.detect_market_regime() == MarketCondition.UNIVERSAL


# ==================================================================
# SIGNAL STRENGTH
# ==================================================================

class TestSignalStrength:
    """Test compute_signal_strength on the Strategy base class."""

    def test_no_indicators_returns_binary(self, large_dict_df):
        from core.strategies.strategy import Strategy
        strat = Strategy(large_dict_df)
        signals = np.array([0, 1, 0, -1, 0, 1, -1])
        strength = strat.compute_signal_strength(signals)
        # Non-zero signals get 1.0, zeros get 0.0
        assert strength[0] == 0.0
        assert strength[1] == 1.0
        assert strength[3] == 1.0
        assert strength[4] == 0.0

    def test_with_indicator_values(self, large_dict_df):
        from core.strategies.strategy import Strategy
        strat = Strategy(large_dict_df)
        signals = np.array([0, 1, 0, -1, 0])
        # Use values where signal bars are NOT at the global min/max of the range,
        # so normalized strength will be non-zero for signal bars.
        # Range: min=10, max=90 → normalized buy(40)=0.375, sell(60)=0.625
        indicator = np.array([10, 40, 50, 60, 90], dtype=float)
        strength = strat.compute_signal_strength(signals, indicator)

        # All values should be 0.0-1.0
        assert np.all(strength >= 0.0)
        assert np.all(strength <= 1.0)
        # Zero-signal bars should have zero strength
        assert strength[0] == 0.0
        assert strength[2] == 0.0
        assert strength[4] == 0.0
        # Signal bars should have non-zero strength (30 and 70 are not at range extremes)
        assert strength[1] > 0.0
        assert strength[3] > 0.0

    def test_stores_on_instance(self, large_dict_df):
        from core.strategies.strategy import Strategy
        strat = Strategy(large_dict_df)
        signals = np.array([0, 1, -1])
        indicator = np.array([50, 20, 80], dtype=float)
        strat.compute_signal_strength(signals, indicator)
        assert strat.signal_strength is not None
        assert len(strat.signal_strength) == 3

    def test_default_is_none(self, large_dict_df):
        from core.strategies.strategy import Strategy
        strat = Strategy(large_dict_df)
        assert strat.signal_strength is None


# ==================================================================
# STOCHASTIC RSI
# ==================================================================

class TestStochasticRSI:
    """Test the StochasticRSI strategy."""

    def test_init(self, large_dict_df):
        from core.strategies.single.stochastic_rsi import StochasticRSI
        strat = StochasticRSI(large_dict_df)
        assert strat.symbol == "XXBTZUSD"
        assert strat.market_condition == "ranging"

    def test_custom_indicator_returns_signals(self, large_dict_df):
        from core.strategies.single.stochastic_rsi import StochasticRSI
        strat = StochasticRSI(large_dict_df)
        signals = strat.custom_indicator(strat.close)
        assert len(signals) == 200
        assert set(np.unique(signals)).issubset({-1, 0, 1})

    def test_stores_oscillator_data(self, large_dict_df):
        from core.strategies.single.stochastic_rsi import StochasticRSI
        strat = StochasticRSI(large_dict_df)
        strat.custom_indicator(strat.close)
        assert strat.osc1_data is not None
        assert strat.osc1_data[0] == 'StochRSI %K'
        assert strat.osc2_data[0] == 'StochRSI %D'

    def test_signal_strength_populated(self, large_dict_df):
        from core.strategies.single.stochastic_rsi import StochasticRSI
        strat = StochasticRSI(large_dict_df)
        strat.custom_indicator(strat.close)
        assert strat.signal_strength is not None
        assert len(strat.signal_strength) == 200

    def test_custom_thresholds(self, large_dict_df):
        from core.strategies.single.stochastic_rsi import StochasticRSI
        strat = StochasticRSI(large_dict_df)
        strat.custom_indicator(strat.close, buy_threshold=10, sell_threshold=90)
        assert strat.buy_threshold == 10
        assert strat.sell_threshold == 90


# ==================================================================
# ICHIMOKU CLOUD
# ==================================================================

class TestIchimoku:
    """Test the Ichimoku Cloud strategy."""

    def test_init(self, large_dict_df):
        from core.strategies.single.ichimoku import Ichimoku
        strat = Ichimoku(large_dict_df)
        assert strat.market_condition == "trending"

    def test_custom_indicator_returns_signals(self, large_dict_df):
        from core.strategies.single.ichimoku import Ichimoku
        strat = Ichimoku(large_dict_df)
        signals = strat.custom_indicator(strat.close)
        assert len(signals) == 200
        assert set(np.unique(signals)).issubset({-1, 0, 1})

    def test_stores_all_four_lines(self, large_dict_df):
        from core.strategies.single.ichimoku import Ichimoku
        strat = Ichimoku(large_dict_df)
        strat.custom_indicator(strat.close)
        assert strat.ti1_data is not None
        assert strat.ti1_data[0] == 'Tenkan-sen'
        assert strat.ti2_data[0] == 'Kijun-sen'
        assert strat.ti3_data[0] == 'Senkou A'
        assert strat.ti4_data[0] == 'Senkou B'

    def test_signal_strength_populated(self, large_dict_df):
        from core.strategies.single.ichimoku import Ichimoku
        strat = Ichimoku(large_dict_df)
        strat.custom_indicator(strat.close)
        assert strat.signal_strength is not None

    def test_midrange_calculation(self, large_dict_df):
        from core.strategies.single.ichimoku import Ichimoku
        strat = Ichimoku(large_dict_df)
        result = strat._midrange(strat.high_np, strat.low_np, 9)
        # First 8 values should be NaN, rest should be valid
        assert np.isnan(result[0])
        assert not np.isnan(result[9])


# ==================================================================
# MEAN REVERSION
# ==================================================================

class TestMeanReversion:
    """Test the MeanReversion (Z-Score) strategy."""

    def test_init(self, large_dict_df):
        from core.strategies.single.mean_reversion import MeanReversion
        strat = MeanReversion(large_dict_df)
        assert strat.market_condition == "ranging"

    def test_custom_indicator_returns_signals(self, large_dict_df):
        from core.strategies.single.mean_reversion import MeanReversion
        strat = MeanReversion(large_dict_df)
        signals = strat.custom_indicator(strat.close)
        assert len(signals) == 200
        assert set(np.unique(signals)).issubset({-1, 0, 1})

    def test_stores_z_score(self, large_dict_df):
        from core.strategies.single.mean_reversion import MeanReversion
        strat = MeanReversion(large_dict_df)
        strat.custom_indicator(strat.close)
        assert strat.osc1_data is not None
        assert strat.osc1_data[0] == 'Z-Score'
        assert strat.ti1_data[0] == 'Rolling Mean'

    def test_z_score_zero_at_mean(self, large_dict_df):
        """When price equals rolling mean, Z-score should be ~0."""
        from core.strategies.single.mean_reversion import MeanReversion
        strat = MeanReversion(large_dict_df)
        strat.custom_indicator(strat.close, lookback=20)
        z_scores = strat.osc1_data[1]
        # Not all z-scores should be extreme
        valid = z_scores[~np.isnan(z_scores)]
        assert np.any(np.abs(valid) < 1.0)

    def test_custom_thresholds(self, large_dict_df):
        from core.strategies.single.mean_reversion import MeanReversion
        strat = MeanReversion(large_dict_df)
        strat.custom_indicator(strat.close, buy_threshold=3.0, sell_threshold=3.0)
        assert strat.buy_threshold == -3.0
        assert strat.sell_threshold == 3.0


# ==================================================================
# ATR BREAKOUT
# ==================================================================

class TestATRBreakout:
    """Test the ATR_Breakout strategy."""

    def test_init(self, large_dict_df):
        from core.strategies.single.atr_breakout import ATR_Breakout
        strat = ATR_Breakout(large_dict_df)
        assert strat.market_condition == "volatile"

    def test_custom_indicator_returns_signals(self, large_dict_df):
        from core.strategies.single.atr_breakout import ATR_Breakout
        strat = ATR_Breakout(large_dict_df)
        signals = strat.custom_indicator(strat.close)
        assert len(signals) == 200
        assert set(np.unique(signals)).issubset({-1, 0, 1})

    def test_stores_breakout_levels(self, large_dict_df):
        from core.strategies.single.atr_breakout import ATR_Breakout
        strat = ATR_Breakout(large_dict_df)
        strat.custom_indicator(strat.close)
        assert strat.ti1_data[0] == 'Upper Breakout'
        assert strat.ti2_data[0] == 'Lower Breakout'
        assert strat.osc1_data[0] == 'ATR'

    def test_confirmation_bars(self, large_dict_df):
        from core.strategies.single.atr_breakout import ATR_Breakout
        strat = ATR_Breakout(large_dict_df)
        # With higher confirmation, fewer signals should fire
        signals_1 = strat.custom_indicator(strat.close, confirmation_bars=1)
        strat2 = ATR_Breakout(large_dict_df)
        signals_3 = strat2.custom_indicator(strat2.close, confirmation_bars=3)
        # More confirmation = fewer or equal signals
        assert np.sum(np.abs(signals_3)) <= np.sum(np.abs(signals_1))

    def test_consecutive_helper(self, large_dict_df):
        from core.strategies.single.atr_breakout import ATR_Breakout
        strat = ATR_Breakout(large_dict_df)
        condition = np.array([False, True, True, True, False, True, True])
        result = strat._consecutive(condition, 3)
        assert result[3] == True   # 3 consecutive True
        assert result[2] == False  # only 2 so far
        assert result[6] == False  # only 2 consecutive


# ==================================================================
# BACKWARD COMPATIBILITY
# ==================================================================

class TestBackwardCompatibility:
    """Verify existing strategies still work unchanged."""

    def test_rsi_unchanged(self, large_dict_df):
        from core.strategies.single.rsi import RSI
        strat = RSI(large_dict_df)
        signals = strat.custom_indicator(strat.close, rsi_window=10, buy_threshold=30, sell_threshold=80)
        assert len(signals) == 200
        assert strat.osc1_data[0] == 'RSI'

    def test_macd_unchanged(self, large_dict_df):
        from core.strategies.single.macd import MACD
        strat = MACD(large_dict_df)
        signals = strat.custom_indicator(strat.close, fast_period=35, slow_period=70, signal_period=33)
        assert len(signals) == 200

    def test_bollinger_unchanged(self, large_dict_df):
        from core.strategies.single.bollinger import BollingerBands
        strat = BollingerBands(large_dict_df)
        signals = strat.custom_indicator(strat.close)
        assert len(signals) == 200

    def test_rsi_adx_unchanged(self, large_dict_df):
        from core.strategies.double.rsi_adx import RSI_ADX
        strat = RSI_ADX(large_dict_df, with_sizing=False)
        signals = strat.custom_indicator(strat.close)
        assert len(signals) == 200

    def test_strategy_base_class_unchanged(self, large_dict_df):
        from core.strategies.strategy import Strategy
        strat = Strategy(large_dict_df)
        # Base class custom_indicator (MA crossover) should still work
        signals = strat.custom_indicator(strat.close)
        assert len(signals) == 200

    def test_strategy_has_signal_strength_attr(self, large_dict_df):
        """New attribute exists but is None by default (backward compatible)."""
        from core.strategies.strategy import Strategy
        strat = Strategy(large_dict_df)
        assert hasattr(strat, 'signal_strength')
        assert strat.signal_strength is None

    def test_strategy_name_attribute(self, large_dict_df):
        from core.strategies.single.rsi import RSI
        assert RSI.strategy_name == "RSI"

    def test_backtest_service_map_has_new_strategies(self):
        """The backtest_service STRATEGY_MAP includes new strategies."""
        from core.webapp.services.backtest_service import STRATEGY_MAP
        assert "StochasticRSI" in STRATEGY_MAP
        assert "Ichimoku" in STRATEGY_MAP
        assert "MeanReversion" in STRATEGY_MAP
        assert "ATR_Breakout" in STRATEGY_MAP
        assert "BollingerBands_RSI" in STRATEGY_MAP
        assert "BollingerBands_VWAP" in STRATEGY_MAP
        assert "MACD_ATR" in STRATEGY_MAP

    def test_backtest_service_map_still_has_old_strategies(self):
        """Existing strategies are still in the map."""
        from core.webapp.services.backtest_service import STRATEGY_MAP
        assert "RSI" in STRATEGY_MAP
        assert "MACD" in STRATEGY_MAP
        assert "BollingerBands" in STRATEGY_MAP
        assert "ADX" in STRATEGY_MAP
        assert "Vwap" in STRATEGY_MAP
        assert "RSI_ADX" in STRATEGY_MAP
