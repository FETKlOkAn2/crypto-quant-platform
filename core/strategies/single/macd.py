import numpy as np
import talib as ta

from core.strategies.strategy import MarketCondition, Strategy, register_strategy


@register_strategy
class MACD(Strategy):
    market_condition = MarketCondition.TRENDING
    strategy_name = "MACD"

    def __init__(self, dict_df, risk_object=None, with_sizing=False):
        super().__init__(dict_df=dict_df, risk_object=risk_object, with_sizing=with_sizing)

    def custom_indicator(self, close=None, fast_period=12, slow_period=26, signal_period=9):
        """MACD crossover strategy with histogram confirmation.

        Signals:
          BUY  — MACD histogram crosses from negative to positive
                 (MACD line crosses above signal line).
          SELL — MACD histogram crosses from positive to negative
                 (MACD line crosses below signal line).

        FIX: Original used non-standard defaults (35/70/33) that were
        likely curve-fitted.  Now uses the standard 12/26/9 and adds
        histogram zero-line crossover for cleaner entry/exit timing.
        """
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period

        # Calculate MACD components
        macd, macd_signal, macd_hist = self.calculate_macd(fast_period, slow_period, signal_period)
        self.osc1_data = ('MACD', macd)
        self.osc2_data = ('MACD Signal', macd_signal)

        # Histogram crossover detection (more precise than raw MACD > signal)
        hist = np.array(macd_hist, dtype=float)

        hist_positive = hist > 0
        hist_prev_positive = np.roll(hist_positive, 1)
        hist_prev_positive[0] = False

        hist_negative = hist < 0
        hist_prev_negative = np.roll(hist_negative, 1)
        hist_prev_negative[0] = False

        # Histogram turns positive (MACD crosses above signal)
        buy_signal = hist_positive & ~hist_prev_positive
        # Histogram turns negative (MACD crosses below signal)
        sell_signal = hist_negative & ~hist_prev_negative

        self.signals = self.generate_signals(buy_signal, sell_signal)

        return self.signals

    def calculate_macd(self, fastperiod, slowperiod, signalperiod):
        """Calculate MACD, signal line and histogram."""
        macd, macd_signal, macdhist = ta.MACD(
            self.close,
            fastperiod=fastperiod,
            slowperiod=slowperiod,
            signalperiod=signalperiod,
        )
        return macd, macd_signal, macdhist
