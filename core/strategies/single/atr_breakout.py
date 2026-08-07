"""ATR Breakout Strategy — Volatile market strategy.

Detects breakouts by checking whether the price has moved more than a
multiple of ATR from the previous close.  High ATR breakouts often signal
the start of a strong directional move in volatile markets.

Signals:
    BUY:  Close breaks above previous close + ATR * multiplier
    SELL: Close breaks below previous close - ATR * multiplier
"""

import numpy as np
import talib as ta

from core.strategies.strategy import MarketCondition, Strategy, register_strategy


@register_strategy
class ATR_Breakout(Strategy):
    market_condition = MarketCondition.VOLATILE
    strategy_name = "ATR Breakout"

    def __init__(self, dict_df, risk_object=None, with_sizing=False):
        super().__init__(dict_df=dict_df, risk_object=risk_object, with_sizing=with_sizing)

    def custom_indicator(self, close=None, atr_period=14, multiplier=1.5,
                         confirmation_bars=1, adx_threshold=25):
        """Compute ATR breakout levels and generate signals.

        Enhancement: Added ADX regime filter. Breakouts in non-trending
        markets (low ADX) are more likely to be false. Requiring ADX > threshold
        filters out noise in ranging conditions.

        Args:
            close: Ignored (uses self.close for compatibility).
            atr_period: Period for ATR calculation.
            multiplier: How many ATR units above/below previous close
                constitutes a breakout.
            confirmation_bars: Number of consecutive bars that must
                confirm the breakout (default 1 = immediate).
            adx_threshold: Minimum ADX value to confirm a trending
                regime (default 25).

        Returns:
            np.ndarray: Signal array {-1, 0, 1}.
        """
        close_np = self.close_np.astype(np.float64)
        n = len(close_np)

        # ATR via TA-Lib
        atr = ta.ATR(self.high, self.low, self.close, timeperiod=atr_period)
        atr_np = np.array(atr, dtype=np.float64)

        # ADX regime filter
        adx = ta.ADX(self.high, self.low, self.close, timeperiod=atr_period)
        adx_np = np.array(adx, dtype=np.float64)
        trending = adx_np > adx_threshold

        # Breakout levels: previous close +/- multiplier * ATR
        upper_breakout = np.full(n, np.nan)
        lower_breakout = np.full(n, np.nan)

        for i in range(1, n):
            if not np.isnan(atr_np[i]):
                upper_breakout[i] = close_np[i - 1] + multiplier * atr_np[i]
                lower_breakout[i] = close_np[i - 1] - multiplier * atr_np[i]

        self.ti1_data = ('Upper Breakout', upper_breakout)
        self.ti2_data = ('Lower Breakout', lower_breakout)
        self.osc1_data = ('ATR', atr_np)

        # Raw breakout detection
        raw_buy = close_np > upper_breakout
        raw_sell = close_np < lower_breakout

        # Apply confirmation (N consecutive bars above/below)
        if confirmation_bars > 1:
            buy_confirmed = self._consecutive(raw_buy, confirmation_bars)
            sell_confirmed = self._consecutive(raw_sell, confirmation_bars)
        else:
            buy_confirmed = raw_buy
            sell_confirmed = raw_sell

        # Apply ADX regime filter — only trade breakouts in trending markets
        buy_signal = buy_confirmed & trending
        sell_signal = sell_confirmed & trending

        self.signals = self.generate_signals(buy_signal, sell_signal)

        # Signal strength: how far above/below the breakout level
        breakout_distance = np.zeros(n)
        for i in range(n):
            if buy_signal[i] and not np.isnan(upper_breakout[i]):
                breakout_distance[i] = close_np[i] - upper_breakout[i]
            elif sell_signal[i] and not np.isnan(lower_breakout[i]):
                breakout_distance[i] = lower_breakout[i] - close_np[i]
        self.compute_signal_strength(self.signals, np.abs(breakout_distance))

        return self.signals

    def _consecutive(self, condition, count):
        """Return True only when condition has been True for `count` consecutive bars."""
        n = len(condition)
        result = np.zeros(n, dtype=bool)
        streak = 0
        for i in range(n):
            if condition[i]:
                streak += 1
            else:
                streak = 0
            if streak >= count:
                result[i] = True
        return result
