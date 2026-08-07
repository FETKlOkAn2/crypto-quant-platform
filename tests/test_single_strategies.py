"""Tests for the 9 core single-indicator strategies.

Each strategy class has 4 tests:
  1. test_init           — symbol, market_condition, strategy_name
  2. test_custom_indicator_returns_signals — length == 200, values in {-1, 0, 1}
  3. test_stores_indicator_data — osc1_data / ti1_data names are correct
  4. test_custom_parameters — custom params stored after call

Uses the shared `sample_dict_df` fixture from conftest.py.
"""

import numpy as np

# ==================================================================
# RSI
# ==================================================================

class TestRSI:

    def test_init(self, sample_dict_df):
        from core.strategies.single.rsi import RSI
        strat = RSI(sample_dict_df)
        assert strat.symbol == "XXBTZUSD"
        assert strat.market_condition == "ranging"
        assert strat.strategy_name == "RSI"

    def test_custom_indicator_returns_signals(self, sample_dict_df):
        from core.strategies.single.rsi import RSI
        strat = RSI(sample_dict_df)
        signals = strat.custom_indicator(strat.close)
        assert len(signals) == 200
        assert set(np.unique(signals)).issubset({-1, 0, 1})

    def test_stores_indicator_data(self, sample_dict_df):
        from core.strategies.single.rsi import RSI
        strat = RSI(sample_dict_df)
        strat.custom_indicator(strat.close)
        assert strat.osc1_data is not None
        assert strat.osc1_data[0] == "RSI"

    def test_custom_parameters(self, sample_dict_df):
        from core.strategies.single.rsi import RSI
        strat = RSI(sample_dict_df)
        strat.custom_indicator(strat.close, rsi_window=14, buy_threshold=25, sell_threshold=75)
        assert strat.rsi_window == 14
        assert strat.buy_threshold == 25
        assert strat.sell_threshold == 75


# ==================================================================
# MACD
# ==================================================================

class TestMACD:

    def test_init(self, sample_dict_df):
        from core.strategies.single.macd import MACD
        strat = MACD(sample_dict_df)
        assert strat.symbol == "XXBTZUSD"
        assert strat.market_condition == "trending"
        assert strat.strategy_name == "MACD"

    def test_custom_indicator_returns_signals(self, sample_dict_df):
        from core.strategies.single.macd import MACD
        strat = MACD(sample_dict_df)
        signals = strat.custom_indicator(strat.close)
        assert len(signals) == 200
        assert set(np.unique(signals)).issubset({-1, 0, 1})

    def test_stores_indicator_data(self, sample_dict_df):
        from core.strategies.single.macd import MACD
        strat = MACD(sample_dict_df)
        strat.custom_indicator(strat.close)
        assert strat.osc1_data is not None
        assert strat.osc1_data[0] == "MACD"
        assert strat.osc2_data[0] == "MACD Signal"

    def test_custom_parameters(self, sample_dict_df):
        from core.strategies.single.macd import MACD
        strat = MACD(sample_dict_df)
        strat.custom_indicator(strat.close, fast_period=12, slow_period=26, signal_period=9)
        assert strat.fast_period == 12
        assert strat.slow_period == 26
        assert strat.signal_period == 9


# ==================================================================
# BollingerBands
# ==================================================================

class TestBollingerBands:

    def test_init(self, sample_dict_df):
        from core.strategies.single.bollinger import BollingerBands
        strat = BollingerBands(sample_dict_df)
        assert strat.symbol == "XXBTZUSD"
        assert strat.market_condition == "volatile"
        assert strat.strategy_name == "Bollinger Bands"

    def test_custom_indicator_returns_signals(self, sample_dict_df):
        from core.strategies.single.bollinger import BollingerBands
        strat = BollingerBands(sample_dict_df)
        signals = strat.custom_indicator(strat.close)
        assert len(signals) == 200
        assert set(np.unique(signals)).issubset({-1, 0, 1})

    def test_stores_indicator_data(self, sample_dict_df):
        from core.strategies.single.bollinger import BollingerBands
        strat = BollingerBands(sample_dict_df)
        strat.custom_indicator(strat.close)
        assert strat.osc1_data is not None
        assert strat.osc1_data[0] == "BollingerBands"

    def test_custom_parameters(self, sample_dict_df):
        from core.strategies.single.bollinger import BollingerBands
        strat = BollingerBands(sample_dict_df)
        strat.custom_indicator(strat.close, time_period=30, nbdevup=3, nbdevdn=3)
        assert strat.signal_period == 30


# ==================================================================
# StochasticOscillator
# ==================================================================

class TestStochasticOscillator:

    def test_init(self, sample_dict_df):
        from core.strategies.single.stochastic import StochasticOscillator
        strat = StochasticOscillator(sample_dict_df)
        assert strat.symbol == "XXBTZUSD"
        assert strat.market_condition == "ranging"
        assert strat.strategy_name == "Stochastic Oscillator"

    def test_custom_indicator_returns_signals(self, sample_dict_df):
        from core.strategies.single.stochastic import StochasticOscillator
        strat = StochasticOscillator(sample_dict_df)
        signals = strat.custom_indicator(strat.close)
        assert len(signals) == 200
        assert set(np.unique(signals)).issubset({-1, 0, 1})

    def test_stores_indicator_data(self, sample_dict_df):
        from core.strategies.single.stochastic import StochasticOscillator
        strat = StochasticOscillator(sample_dict_df)
        strat.custom_indicator(strat.close)
        assert strat.osc1_data is not None
        assert strat.osc1_data[0] == "StochasticOscillator"

    def test_custom_parameters(self, sample_dict_df):
        from core.strategies.single.stochastic import StochasticOscillator
        strat = StochasticOscillator(sample_dict_df)
        strat.custom_indicator(strat.close, fastk_period=21, slowk_period=5, slowd_period=5)
        assert strat.signal_period == 21


# ==================================================================
# WilliamsR
# ==================================================================

class TestWilliamsR:

    def test_init(self, sample_dict_df):
        from core.strategies.single.williams import WilliamsR
        strat = WilliamsR(sample_dict_df)
        assert strat.symbol == "XXBTZUSD"
        assert strat.market_condition == "ranging"
        assert strat.strategy_name == "Williams %R"

    def test_custom_indicator_returns_signals(self, sample_dict_df):
        from core.strategies.single.williams import WilliamsR
        strat = WilliamsR(sample_dict_df)
        signals = strat.custom_indicator(strat.close)
        assert len(signals) == 200
        assert set(np.unique(signals)).issubset({-1, 0, 1})

    def test_stores_indicator_data(self, sample_dict_df):
        from core.strategies.single.williams import WilliamsR
        strat = WilliamsR(sample_dict_df)
        strat.custom_indicator(strat.close)
        assert strat.osc1_data is not None
        assert strat.osc1_data[0] == "WilliamsR"

    def test_custom_parameters(self, sample_dict_df):
        from core.strategies.single.williams import WilliamsR
        strat = WilliamsR(sample_dict_df)
        strat.custom_indicator(strat.close, time_period=21)
        assert strat.signal_period == 21


# ==================================================================
# EFratio
# ==================================================================

class TestEFratio:

    def test_init(self, sample_dict_df):
        from core.strategies.single.efratio import EFratio
        strat = EFratio(sample_dict_df)
        assert strat.symbol == "XXBTZUSD"
        assert strat.market_condition == "trending"
        assert strat.strategy_name == "Efficiency Ratio"

    def test_custom_indicator_returns_signals(self, sample_dict_df):
        from core.strategies.single.efratio import EFratio
        strat = EFratio(sample_dict_df)
        signals = strat.custom_indicator(strat.close)
        assert len(signals) == 200
        assert set(np.unique(signals)).issubset({-1, 0, 1})

    def test_stores_indicator_data(self, sample_dict_df):
        from core.strategies.single.efratio import EFratio
        strat = EFratio(sample_dict_df)
        strat.custom_indicator(strat.close)
        assert strat.osc1_data is not None
        assert strat.osc1_data[0] == "Efficiency Ratio"

    def test_custom_parameters(self, sample_dict_df):
        from core.strategies.single.efratio import EFratio
        strat = EFratio(sample_dict_df)
        strat.custom_indicator(strat.close, efratio_window=20, buy_threshold=0.5, sell_threshold=-0.5)
        assert strat.efratio_window == 20
        assert strat.buy_threshold == 0.5
        assert strat.sell_threshold == -0.5


# ==================================================================
# Kama
# ==================================================================

class TestKama:

    def test_init(self, sample_dict_df):
        from core.strategies.single.kama import Kama
        strat = Kama(sample_dict_df)
        assert strat.symbol == "XXBTZUSD"
        assert strat.market_condition == "trending"
        assert strat.strategy_name == "KAMA"

    def test_custom_indicator_returns_signals(self, sample_dict_df):
        from core.strategies.single.kama import Kama
        strat = Kama(sample_dict_df)
        signals = strat.custom_indicator(strat.close)
        assert len(signals) == 200
        assert set(np.unique(signals)).issubset({-1, 0, 1})

    def test_stores_indicator_data(self, sample_dict_df):
        from core.strategies.single.kama import Kama
        strat = Kama(sample_dict_df)
        strat.custom_indicator(strat.close)
        assert strat.osc1_data is not None
        assert strat.osc1_data[0] == "Efficiency Ratio"
        assert strat.ti1_data[0] == "KAMA"

    def test_custom_parameters(self, sample_dict_df):
        from core.strategies.single.kama import Kama
        strat = Kama(sample_dict_df)
        strat.custom_indicator(strat.close, fast_window=5, slow_window=50, efratio_window=20)
        assert strat.fast_window == 5
        assert strat.slow_window == 50
        assert strat.efratio_window == 20


# ==================================================================
# Vwap
# ==================================================================

class TestVwap:

    def test_init(self, sample_dict_df):
        from core.strategies.single.vwap import Vwap
        strat = Vwap(sample_dict_df)
        assert strat.symbol == "XXBTZUSD"
        assert strat.market_condition == "universal"
        assert strat.strategy_name == "VWAP"

    def test_custom_indicator_returns_signals(self, sample_dict_df):
        from core.strategies.single.vwap import Vwap
        strat = Vwap(sample_dict_df)
        signals = strat.custom_indicator(strat.close)
        assert len(signals) == 200
        assert set(np.unique(signals)).issubset({-1, 0, 1})

    def test_stores_indicator_data(self, sample_dict_df):
        from core.strategies.single.vwap import Vwap
        strat = Vwap(sample_dict_df)
        strat.custom_indicator(strat.close)
        assert strat.ti1_data is not None
        assert strat.ti1_data[0] == "VWAP"
        assert strat.osc1_data[0] == "Volume"

    def test_custom_parameters(self, sample_dict_df):
        from core.strategies.single.vwap import Vwap
        strat = Vwap(sample_dict_df)
        strat.custom_indicator(strat.close, vwap_window=5)
        assert strat.vwap_window == 5


# ==================================================================
# ADX
# ==================================================================

class TestADX:

    def test_init(self, sample_dict_df):
        from core.strategies.single.adx import ADX
        strat = ADX(sample_dict_df)
        assert strat.symbol == "XXBTZUSD"
        assert strat.market_condition == "trending"
        assert strat.strategy_name == "ADX"

    def test_custom_indicator_returns_signals(self, sample_dict_df):
        from core.strategies.single.adx import ADX
        strat = ADX(sample_dict_df)
        signals = strat.custom_indicator(strat.close)
        assert len(signals) == 200
        assert set(np.unique(signals)).issubset({-1, 0, 1})

    def test_stores_indicator_data(self, sample_dict_df):
        from core.strategies.single.adx import ADX
        strat = ADX(sample_dict_df)
        strat.custom_indicator(strat.close)
        assert strat.osc1_data is not None
        assert strat.osc1_data[0] == "ADX"

    def test_custom_parameters(self, sample_dict_df):
        from core.strategies.single.adx import ADX
        strat = ADX(sample_dict_df)
        strat.custom_indicator(strat.close, adx_threshold=40, time_period=21)
        assert strat.adx_threshold == 40
        assert strat.signal_period == 21
