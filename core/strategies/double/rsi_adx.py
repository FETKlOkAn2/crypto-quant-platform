import numpy as np
import talib as ta

from core.strategies.strategy import MarketCondition, Strategy, register_strategy


@register_strategy
class RSI_ADX(Strategy):
    """RSI + ADX Combined Strategy.

    FIX: The original used ADX alone for direction (ADX > threshold = buy),
    but ADX only measures trend **strength**.  Also used RSI 40/60 thresholds
    which are too tight for a mean-reversion signal.

    Correct usage:
      - +DI > -DI determines uptrend direction, -DI > +DI determines downtrend.
      - ADX > threshold confirms the trend is strong enough to trade.
      - RSI provides timing: oversold (< 30) for buys, overbought (> 70) for sells.

    Signals:
      BUY  — RSI < buy_threshold AND +DI > -DI AND ADX > adx_threshold
      SELL — RSI > sell_threshold AND -DI > +DI AND ADX > adx_threshold
    """

    market_condition = MarketCondition.TRENDING
    strategy_name = "RSI + ADX"

    def __init__(self, dict_df, risk_object=None, with_sizing=False, hyper=False):
        super().__init__(dict_df=dict_df, risk_object=risk_object, with_sizing=with_sizing)

    def custom_indicator(self, close=None, rsi_window=14, buy_threshold=30,
                         sell_threshold=70, adx_threshold=25, adx_time_period=14):
        """Generate combined RSI + ADX signals.

        Args:
            close: Unused (kept for interface compatibility).
            rsi_window: RSI lookback period.
            buy_threshold: RSI level below which market is oversold.
            sell_threshold: RSI level above which market is overbought.
            adx_threshold: Minimum ADX to confirm trend strength.
            adx_time_period: ADX/DI lookback period.
        """
        self.rsi_window = rsi_window
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold
        self.adx_threshold = adx_threshold
        self.adx_time_period = adx_time_period

        # RSI
        rsi = ta.RSI(self.close, timeperiod=rsi_window)
        self.osc1_data = ('RSI', rsi)

        # ADX + Directional Indicators
        adx = ta.ADX(self.high, self.low, self.close, timeperiod=adx_time_period)
        plus_di = ta.PLUS_DI(self.high, self.low, self.close, timeperiod=adx_time_period)
        minus_di = ta.MINUS_DI(self.high, self.low, self.close, timeperiod=adx_time_period)
        self.osc2_data = ('ADX', adx)

        rsi_arr = np.array(rsi, dtype=float)
        adx_arr = np.array(adx, dtype=float)
        pdi_arr = np.array(plus_di, dtype=float)
        mdi_arr = np.array(minus_di, dtype=float)

        # Direction from +DI / -DI
        uptrend = pdi_arr > mdi_arr
        downtrend = mdi_arr > pdi_arr

        # Strength from ADX
        strong_trend = adx_arr > adx_threshold

        # RSI timing
        oversold = rsi_arr < buy_threshold
        overbought = rsi_arr > sell_threshold

        # BUY: RSI oversold + uptrend direction + strong trend
        buy_signal = oversold & uptrend & strong_trend
        # SELL: RSI overbought + downtrend direction + strong trend
        sell_signal = overbought & downtrend & strong_trend

        self.signals = self.generate_signals(buy_signal, sell_signal)

        return self.signals
