import numpy as np
import talib as ta

from core.strategies.strategy import MarketCondition, Strategy, register_strategy


@register_strategy
class ADX(Strategy):
    """Average Directional Index strategy using +DI/-DI for direction.

    FIX: The original used ADX alone as a directional signal (buy when
    ADX > threshold).  ADX only measures trend **strength**, not direction.
    A high ADX can occur in both uptrends and downtrends.

    Correct usage:
      - +DI > -DI → uptrend direction → buy
      - -DI > +DI → downtrend direction → sell
      - ADX > threshold → trend is strong enough to trade (confirmation)
      - ADX ≤ threshold → ranging / weak trend → stay flat (0)
    """

    market_condition = MarketCondition.TRENDING
    strategy_name = "ADX"

    def __init__(self, dict_df, risk_object=None, with_sizing=False):
        super().__init__(dict_df=dict_df, risk_object=risk_object, with_sizing=with_sizing)

    def custom_indicator(self, close=None, adx_threshold=25, time_period=14):
        """Generate signals based on +DI/-DI direction with ADX confirmation.

        Args:
            close: Unused (kept for interface compatibility).
            adx_threshold: Minimum ADX value to confirm trend strength.
                Default 25 is the standard threshold separating
                trending from ranging markets.
            time_period: Lookback period for ADX / +DI / -DI.
        """
        self.signal_period = time_period
        self.adx_threshold = adx_threshold

        # Calculate ADX, +DI, -DI
        adx = ta.ADX(self.high, self.low, self.close, time_period)
        plus_di = ta.PLUS_DI(self.high, self.low, self.close, time_period)
        minus_di = ta.MINUS_DI(self.high, self.low, self.close, time_period)

        self.osc1_data = ('ADX', adx)
        self.osc2_data = ('+DI / -DI', plus_di)  # For graphing

        # Convert to numpy for clean boolean operations
        adx_arr = np.array(adx, dtype=float)
        pdi_arr = np.array(plus_di, dtype=float)
        mdi_arr = np.array(minus_di, dtype=float)

        # Direction from +DI / -DI
        uptrend = pdi_arr > mdi_arr
        downtrend = mdi_arr > pdi_arr

        # Strength confirmation from ADX
        strong_trend = adx_arr > adx_threshold

        # Crossover detection for +DI/-DI
        prev_uptrend = np.roll(uptrend, 1)
        prev_uptrend[0] = False
        prev_downtrend = np.roll(downtrend, 1)
        prev_downtrend[0] = False

        # Buy: +DI crosses above -DI while ADX confirms strength
        buy_signal = uptrend & ~prev_uptrend & strong_trend
        # Sell: -DI crosses above +DI while ADX confirms strength
        sell_signal = downtrend & ~prev_downtrend & strong_trend

        self.signals = self.generate_signals(buy_signal, sell_signal, with_formating=False)

        return self.signals
