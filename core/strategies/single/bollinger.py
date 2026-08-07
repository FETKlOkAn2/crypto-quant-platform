import numpy as np
import talib as ta

from core.strategies.strategy import MarketCondition, Strategy, register_strategy


@register_strategy
class BollingerBands(Strategy):
    market_condition = MarketCondition.VOLATILE
    strategy_name = "Bollinger Bands"

    def __init__(self, dict_df, risk_object=None, with_sizing=False):
        super().__init__(dict_df=dict_df, risk_object=risk_object, with_sizing=with_sizing)

    def custom_indicator(self, close=None, time_period=20, nbdevup=2, nbdevdn=2):
        """Bollinger Bands mean-reversion with reversal-bar confirmation.

        FIX: Original bought any time close < lower band (and sold when
        close > upper band).  This can trigger during strong trends when
        the price keeps walking along the band.  Now requires a reversal
        candle (bullish or bearish) for confirmation that momentum is
        actually turning.

        Signals:
          BUY  — close < lower band AND bullish reversal candle (close > open).
          SELL — close > upper band AND bearish reversal candle (close < open).
        """
        self.signal_period = time_period

        upperband, middleband, lowerband = self.calculate_bollinger_bands(
            time_period, nbdevup, nbdevdn,
        )
        self.osc1_data = ('BollingerBands', upperband, middleband, lowerband)

        close_arr = np.array(self.close, dtype=float)
        open_arr = np.array(self.open, dtype=float)
        upper = np.array(upperband, dtype=float)
        lower = np.array(lowerband, dtype=float)
        middle = np.array(middleband, dtype=float)

        # Reversal candle confirmation
        bullish_candle = close_arr > open_arr  # green candle
        bearish_candle = close_arr < open_arr  # red candle

        buy_signal = (close_arr < lower) & bullish_candle
        sell_signal = (close_arr > upper) & bearish_candle

        self.signals = self.generate_signals(buy_signal, sell_signal)

        # Signal strength: how far outside the bands
        band_width = upper - lower
        distance = np.where(
            band_width > 0,
            np.maximum(lower - close_arr, close_arr - upper) / band_width,
            0.0,
        )
        self.compute_signal_strength(self.signals, np.abs(distance))

        return self.signals

    def calculate_bollinger_bands(self, time_period, nbdevup, nbdevdn):
        upperband, middleband, lowerband = ta.BBANDS(
            self.close, time_period, nbdevup, nbdevdn,
        )
        return upperband, middleband, lowerband
