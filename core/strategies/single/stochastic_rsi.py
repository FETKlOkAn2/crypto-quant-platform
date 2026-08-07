"""Stochastic RSI Strategy — Ranging market strategy.

Combines RSI with Stochastic Oscillator applied to the RSI values.
This creates a more sensitive indicator that oscillates between 0 and 1,
helping identify oversold/overbought conditions in range-bound markets.

Signals:
    BUY:  Stochastic RSI K-line crosses above D-line while both are below oversold level
    SELL: Stochastic RSI K-line crosses below D-line while both are above overbought level
"""

import numpy as np
import talib as ta

from core.strategies.strategy import MarketCondition, Strategy, register_strategy


@register_strategy
class StochasticRSI(Strategy):
    market_condition = MarketCondition.RANGING
    strategy_name = "Stochastic RSI"

    def __init__(self, dict_df, risk_object=None, with_sizing=False):
        super().__init__(dict_df=dict_df, risk_object=risk_object, with_sizing=with_sizing)

    def custom_indicator(self, close=None, rsi_period=14, stoch_period=14,
                         k_period=3, d_period=3,
                         buy_threshold=20, sell_threshold=80):
        """Compute Stochastic RSI and generate signals.

        Args:
            close: Ignored (uses self.close for compatibility).
            rsi_period: Lookback for the underlying RSI.
            stoch_period: Lookback for the Stochastic applied to RSI.
            k_period: Smoothing for %K line.
            d_period: Smoothing for %D line (signal line).
            buy_threshold: Buy when StochRSI < this value.
            sell_threshold: Sell when StochRSI > this value.

        Returns:
            np.ndarray: Signal array {-1, 0, 1}.
        """
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold

        # Step 1: Calculate RSI
        rsi = ta.RSI(self.close, timeperiod=rsi_period)

        # Step 2: Apply Stochastic to RSI values
        stoch_rsi_k, stoch_rsi_d = self.calculate_stoch_rsi(
            rsi, stoch_period, k_period, d_period
        )

        self.osc1_data = ('StochRSI %K', stoch_rsi_k)
        self.osc2_data = ('StochRSI %D', stoch_rsi_d)

        # Step 3: Generate signals — K crosses D in oversold/overbought zones
        buy_signal = (stoch_rsi_k < buy_threshold) & (stoch_rsi_k > stoch_rsi_d)
        sell_signal = (stoch_rsi_k > sell_threshold) & (stoch_rsi_k < stoch_rsi_d)

        self.signals = self.generate_signals(buy_signal, sell_signal)

        # Signal strength: how deep into the zone the StochRSI is
        self.compute_signal_strength(self.signals, stoch_rsi_k)

        return self.signals

    def calculate_stoch_rsi(self, rsi, stoch_period, k_period, d_period):
        """Apply Stochastic formula to RSI values.

        StochRSI = (RSI - lowest RSI) / (highest RSI - lowest RSI) * 100
        Then smooth with %K and %D moving averages.
        """
        rsi_np = np.array(rsi, dtype=np.float64)
        n = len(rsi_np)
        stoch_rsi_raw = np.full(n, np.nan)

        for i in range(stoch_period - 1, n):
            window = rsi_np[i - stoch_period + 1:i + 1]
            valid = window[~np.isnan(window)]
            if len(valid) == 0:
                continue
            low = valid.min()
            high = valid.max()
            if high - low < 1e-10:
                stoch_rsi_raw[i] = 50.0  # Flat RSI — neutral
            else:
                stoch_rsi_raw[i] = (rsi_np[i] - low) / (high - low) * 100

        # Smooth %K
        stoch_rsi_k = self._sma(stoch_rsi_raw, k_period)

        # Smooth %D (signal line of %K)
        stoch_rsi_d = self._sma(stoch_rsi_k, d_period)

        return stoch_rsi_k, stoch_rsi_d

    def _sma(self, data, period):
        """Simple moving average that handles NaN values."""
        result = np.full_like(data, np.nan)
        for i in range(period - 1, len(data)):
            window = data[i - period + 1:i + 1]
            valid = window[~np.isnan(window)]
            if len(valid) >= period // 2:  # At least half the window is valid
                result[i] = valid.mean()
        return result
