import numpy as np
import talib

from core.strategies.strategy import MarketCondition, Strategy, register_strategy


@register_strategy
class ATR(Strategy):
    """ATR Channel Breakout Strategy.

    FIX: The original returned raw ATR values instead of trading signals,
    making it useless as a standalone strategy.  Now generates signals
    based on ATR channel breakouts (EMA +/- multiplier * ATR).

    Signals:
      BUY  — price crosses above EMA + multiplier * ATR (upside breakout).
      SELL — price crosses below EMA - multiplier * ATR (downside breakout).
    """

    market_condition = MarketCondition.VOLATILE
    strategy_name = "ATR"

    def __init__(self, dict_df, risk_object=None, with_sizing=False):
        super().__init__(dict_df=dict_df, risk_object=risk_object, with_sizing=with_sizing)

    def custom_indicator(self, close=None, atr_period=14, multiplier=2.0):
        """Generate ATR channel breakout signals.

        Args:
            close: Unused (kept for interface compatibility).
            atr_period: ATR lookback period.
            multiplier: Number of ATR units above/below EMA for channel.

        Returns:
            np.ndarray: Signal array {-1, 0, 1}.
        """
        close_arr = self.close_np.astype(np.float64)

        atr = self.calculate_atr(atr_period)
        atr_arr = np.array(atr, dtype=np.float64)

        # EMA as the channel centre
        ema = talib.EMA(self.close, timeperiod=atr_period)
        ema_arr = np.array(ema, dtype=np.float64)

        upper_channel = ema_arr + multiplier * atr_arr
        lower_channel = ema_arr - multiplier * atr_arr

        self.ti1_data = ('Upper ATR Channel', upper_channel)
        self.ti2_data = ('Lower ATR Channel', lower_channel)
        self.osc1_data = ('ATR', atr_arr)

        # Crossover detection
        above_upper = close_arr > upper_channel
        prev_above = np.roll(above_upper, 1)
        prev_above[0] = False

        below_lower = close_arr < lower_channel
        prev_below = np.roll(below_lower, 1)
        prev_below[0] = False

        buy_signal = above_upper & ~prev_above   # breakout above upper channel
        sell_signal = below_lower & ~prev_below   # breakout below lower channel

        self.signals = self.generate_signals(buy_signal, sell_signal)

        return self.signals

    def calculate_atr(self, atr_period):
        atr = talib.ATR(self.high, self.low, self.close, timeperiod=atr_period)
        return atr
