import numpy as np
import talib as ta

from core.strategies.strategy import MarketCondition, Strategy, register_strategy


@register_strategy
class Vwap(Strategy):
    """Rolling VWAP Crossover Strategy.

    FIX: The original used cumulative VWAP which diverges on multi-day
    data (VWAP is designed for intraday use with daily resets).  Now uses
    a rolling VWAP over a configurable window, with crossover detection
    and volume confirmation for cleaner signals.

    Signals:
      BUY  — price crosses above rolling VWAP with above-average volume.
      SELL — price crosses below rolling VWAP with above-average volume.
    """

    market_condition = MarketCondition.UNIVERSAL
    strategy_name = "VWAP"

    def __init__(self, dict_df, risk_object=None, with_sizing=False):
        super().__init__(dict_df, risk_object=risk_object, with_sizing=with_sizing)
        self.vwap_values = None

    def custom_indicator(self, close=None, vwap_window=20):
        """Generate VWAP crossover signals with volume confirmation.

        Args:
            close: Unused (kept for interface compatibility).
            vwap_window: Rolling window for VWAP calculation.

        Returns:
            np.ndarray: Signal array {-1, 0, 1}.
        """
        self.vwap_window = vwap_window

        # Rolling VWAP (not cumulative)
        self.vwap_values = self._calculate_rolling_vwap(vwap_window)
        self.ti1_data = ('VWAP', self.vwap_values)
        self.osc1_data = ('Volume', self.volume)

        close_arr = np.array(self.close, dtype=float)
        vwap_arr = np.array(self.vwap_values, dtype=float)

        # Volume confirmation: above its SMA
        vol_arr = np.array(self.volume, dtype=float)
        vol_sma = ta.SMA(self.volume, vwap_window)
        vol_sma_arr = np.array(vol_sma, dtype=float)
        vol_confirm = vol_arr > vol_sma_arr

        # Crossover detection
        above = close_arr > vwap_arr
        prev_above = np.roll(above, 1)
        prev_above[0] = False

        below = close_arr < vwap_arr
        prev_below = np.roll(below, 1)
        prev_below[0] = False

        buy_signal = above & ~prev_above & vol_confirm   # bullish crossover + volume
        sell_signal = below & ~prev_below & vol_confirm   # bearish crossover + volume

        self.signals = self.generate_signals(buy_signal, sell_signal)

        return self.signals

    def _calculate_rolling_vwap(self, window):
        """Calculate rolling VWAP over a fixed window.

        Rolling VWAP = sum(typical_price * volume, window) / sum(volume, window)
        """
        high = np.array(self.high, dtype=float)
        low = np.array(self.low, dtype=float)
        close = np.array(self.close, dtype=float)
        volume = np.array(self.volume, dtype=float)

        typical_price = (high + low + close) / 3.0
        tp_vol = typical_price * volume

        n = len(close)
        vwap = np.full(n, np.nan)
        for i in range(window - 1, n):
            start = i - window + 1
            sum_tp_vol = np.sum(tp_vol[start:i + 1])
            sum_vol = np.sum(volume[start:i + 1])
            if sum_vol > 0:
                vwap[i] = sum_tp_vol / sum_vol

        return vwap

    # Keep the old method for backward compatibility
    def calculate_vwap(self):
        """Legacy cumulative VWAP — prefer _calculate_rolling_vwap()."""
        high = np.array(self.high)
        low = np.array(self.low)
        close = np.array(self.close)
        volume = np.array(self.volume)
        typical_price = (high + low + close) / 3
        cumulative_price_volume = np.cumsum(typical_price * volume)
        cumulative_volume = np.cumsum(volume)
        return cumulative_price_volume / cumulative_volume
