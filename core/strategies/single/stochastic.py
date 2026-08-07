import numpy as np
import talib as ta

from core.strategies.strategy import MarketCondition, Strategy, register_strategy


@register_strategy
class StochasticOscillator(Strategy):
    market_condition = MarketCondition.RANGING
    strategy_name = "Stochastic Oscillator"

    def __init__(self, dict_df, risk_object=None, with_sizing=False):
        super().__init__(dict_df=dict_df, risk_object=risk_object, with_sizing=with_sizing)

    def custom_indicator(self, close=None, fastk_period=14, slowk_period=3,
                         slowd_period=3, buy_threshold=20, sell_threshold=80):
        """Stochastic Oscillator with K/D crossover in extreme zones.

        FIX: Original used level-only signals (K < 20 = buy, K > 80 = sell)
        which fire continuously while in the zone.  Now uses K/D crossover
        detection within oversold/overbought zones for precise entry timing.

        Signals:
          BUY  — %K crosses above %D while both are below buy_threshold.
          SELL — %K crosses below %D while both are above sell_threshold.
        """
        self.signal_period = fastk_period

        slowk, slowd = self.calculate_stochastic(fastk_period, slowk_period, slowd_period)
        self.osc1_data = ('StochasticOscillator', slowk, slowd)

        k_arr = np.array(slowk, dtype=float)
        d_arr = np.array(slowd, dtype=float)

        # K/D crossover detection
        k_above_d = k_arr > d_arr
        k_was_below_d = np.roll(~k_above_d, 1)
        k_was_below_d[0] = False
        k_crosses_above_d = k_above_d & k_was_below_d

        k_below_d = k_arr < d_arr
        k_was_above_d = np.roll(~k_below_d, 1)
        k_was_above_d[0] = False
        k_crosses_below_d = k_below_d & k_was_above_d

        # Crossover must happen in the extreme zone
        in_oversold = k_arr < buy_threshold
        in_overbought = k_arr > sell_threshold

        buy_signal = k_crosses_above_d & in_oversold
        sell_signal = k_crosses_below_d & in_overbought

        self.signals = self.generate_signals(buy_signal, sell_signal, with_formating=False)

        return self.signals

    def calculate_stochastic(self, fastk_period, slowk_period, slowd_period):
        slowk, slowd = ta.STOCH(
            self.high, self.low, self.close,
            fastk_period, slowk_period, 0, slowd_period, 0,
        )
        return slowk, slowd
