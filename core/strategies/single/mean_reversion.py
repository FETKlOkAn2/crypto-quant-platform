"""Mean Reversion (Z-Score) Strategy — Ranging market strategy.

Uses a Z-score to measure how far the current price deviates from its
rolling mean.  In range-bound markets, extreme deviations tend to revert
to the mean, providing buy-low / sell-high opportunities.

Z-score = (price - rolling_mean) / rolling_std

Signals:
    BUY:  Z-score drops below -buy_threshold (price is oversold)
    SELL: Z-score rises above +sell_threshold (price is overbought)
"""

import numpy as np
import talib as ta

from core.strategies.strategy import MarketCondition, Strategy, register_strategy


@register_strategy
class MeanReversion(Strategy):
    market_condition = MarketCondition.RANGING
    strategy_name = "Mean Reversion (Z-Score)"

    def __init__(self, dict_df, risk_object=None, with_sizing=False):
        super().__init__(dict_df=dict_df, risk_object=risk_object, with_sizing=with_sizing)

    def custom_indicator(self, close=None, lookback=20, buy_threshold=2.0,
                         sell_threshold=2.0, exit_threshold=0.5,
                         adx_max=25):
        """Compute Z-score and generate mean-reversion signals.

        Enhancement: Added ADX regime filter. Mean reversion works best in
        ranging markets (low ADX). High ADX indicates a trend where
        "oversold" readings are actually trend continuation, not reversals.

        Args:
            close: Ignored (uses self.close for compatibility).
            lookback: Rolling window for mean and std calculation.
            buy_threshold: Z-score magnitude to trigger buy (negative Z).
            sell_threshold: Z-score magnitude to trigger sell (positive Z).
            exit_threshold: Z-score magnitude at which positions exit
                (revert to mean).
            adx_max: Maximum ADX value to allow mean-reversion trades.
                Markets with ADX > this value are trending and mean
                reversion is contraindicated.

        Returns:
            np.ndarray: Signal array {-1, 0, 1}.
        """
        self.buy_threshold = -buy_threshold
        self.sell_threshold = sell_threshold

        close_np = self.close_np.astype(np.float64)

        # Rolling mean and standard deviation
        rolling_mean = self._rolling_mean(close_np, lookback)
        rolling_std = self._rolling_std(close_np, lookback)

        # Z-score calculation
        z_score = np.where(
            rolling_std > 1e-10,
            (close_np - rolling_mean) / rolling_std,
            0.0
        )

        # ADX regime filter — only trade mean reversion in ranging markets
        adx = ta.ADX(self.high, self.low, self.close, timeperiod=lookback)
        adx_np = np.array(adx, dtype=np.float64)
        ranging = adx_np < adx_max  # Low ADX = ranging market

        self.ti1_data = ('Rolling Mean', rolling_mean)
        self.osc1_data = ('Z-Score', z_score)

        # BUY when Z-score drops below negative threshold in ranging market
        buy_signal = (z_score < -buy_threshold) & ranging

        # SELL when Z-score rises above positive threshold in ranging market
        sell_signal = (z_score > sell_threshold) & ranging

        self.signals = self.generate_signals(buy_signal, sell_signal)

        # Signal strength: deeper Z-score = stronger signal
        self.compute_signal_strength(self.signals, np.abs(z_score))

        return self.signals

    def _rolling_mean(self, data, window):
        """Calculate rolling mean using convolution."""
        result = np.full_like(data, np.nan)
        kernel = np.ones(window) / window
        conv = np.convolve(data, kernel, mode='valid')
        result[window - 1:] = conv
        return result

    def _rolling_std(self, data, window):
        """Calculate rolling standard deviation."""
        result = np.full_like(data, np.nan)
        for i in range(window - 1, len(data)):
            result[i] = np.std(data[i - window + 1:i + 1])
        return result
