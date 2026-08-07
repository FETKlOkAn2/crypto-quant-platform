import talib as ta

from core.strategies.strategy import MarketCondition, Strategy, register_strategy


@register_strategy
class WilliamsR(Strategy):
    market_condition = MarketCondition.RANGING
    strategy_name = "Williams %R"

    def __init__(self, dict_df, risk_object=None, with_sizing=False):
        super().__init__(dict_df=dict_df, risk_object=risk_object, with_sizing=with_sizing)

    def custom_indicator(self, close=None, time_period=14,
                         buy_threshold=-80, sell_threshold=-20):
        """Williams %R with zone-exit crossover detection.

        FIX: Original used level-based signals (willr < -80 = buy) which
        fire continuously while in the extreme zone.  Now uses crossover
        detection: signals fire when %R **exits** the extreme zone,
        indicating the reversal has actually begun.

        Signals:
          BUY  — %R crosses above buy_threshold from below (leaving oversold).
          SELL — %R crosses below sell_threshold from above (leaving overbought).
        """
        import numpy as np

        self.signal_period = time_period

        willr = self.calculate_williams_r(time_period)
        self.osc1_data = ('WilliamsR', willr)

        willr_arr = np.array(willr, dtype=float)

        # Zone-exit crossover: signal when %R leaves the extreme zone
        was_oversold = np.roll(willr_arr < buy_threshold, 1)
        was_oversold[0] = False
        buy_signal = (willr_arr >= buy_threshold) & was_oversold

        was_overbought = np.roll(willr_arr > sell_threshold, 1)
        was_overbought[0] = False
        sell_signal = (willr_arr <= sell_threshold) & was_overbought

        self.signals = self.generate_signals(buy_signal, sell_signal, with_formating=False)

        return self.signals

    def calculate_williams_r(self, time_period):
        willr = ta.WILLR(self.high, self.low, self.close, time_period)
        return willr
