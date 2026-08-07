import numpy as np
import talib as ta

from core.strategies.strategy import MarketCondition, Strategy, register_strategy


@register_strategy
class RSI(Strategy):
    market_condition = MarketCondition.RANGING
    strategy_name = "RSI"

    def __init__(self, dict_df, risk_object=None, with_sizing=False):
        super().__init__(dict_df=dict_df, risk_object=risk_object, with_sizing=with_sizing)

    def custom_indicator(self, close=None, rsi_window=14, buy_threshold=30, sell_threshold=70):
        """RSI mean-reversion strategy with zone-exit crossover detection.

        FIX: Changed rsi_window from 10 to 14 (standard).
        Changed sell_threshold from 80 to 70 (standard symmetric with 30).
        Added crossover detection: signals fire when RSI **exits** the
        extreme zone, not while it sits inside — this gives better entries
        because it waits for the reversal to begin.

        Signals:
          BUY  — RSI crosses back above buy_threshold from below (leaving oversold).
          SELL — RSI crosses back below sell_threshold from above (leaving overbought).
        """
        self.rsi_window = rsi_window
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold

        rsi = self.calculate_rsi(self.close, rsi_window)
        self.osc1_data = ('RSI', rsi)

        rsi_arr = np.array(rsi, dtype=float)

        # Zone-exit crossover: more precise than level-based
        was_oversold = np.roll(rsi_arr < buy_threshold, 1)
        was_oversold[0] = False
        buy_signal = (rsi_arr >= buy_threshold) & was_oversold

        was_overbought = np.roll(rsi_arr > sell_threshold, 1)
        was_overbought[0] = False
        sell_signal = (rsi_arr <= sell_threshold) & was_overbought

        self.signals = self.generate_signals(buy_signal, sell_signal)

        return self.signals

    def calculate_rsi(self, close, rsi_window):
        rsi = ta.RSI(close, timeperiod=rsi_window)
        return rsi
