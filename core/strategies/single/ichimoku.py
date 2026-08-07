"""Ichimoku Cloud Strategy — Trending market strategy.

Uses the five Ichimoku Cloud lines to identify trend direction and strength:
  - Tenkan-sen (Conversion Line): 9-period mid-range
  - Kijun-sen (Base Line): 26-period mid-range
  - Senkou Span A (Leading Span A): midpoint of Tenkan & Kijun
  - Senkou Span B (Leading Span B): 52-period mid-range
  - Chikou Span (Lagging Span): close shifted 26 periods back

Signals:
    BUY:  Price above cloud AND Tenkan crosses above Kijun
    SELL: Price below cloud AND Tenkan crosses below Kijun
"""

import numpy as np

from core.strategies.strategy import MarketCondition, Strategy, register_strategy


@register_strategy
class Ichimoku(Strategy):
    market_condition = MarketCondition.TRENDING
    strategy_name = "Ichimoku Cloud"

    def __init__(self, dict_df, risk_object=None, with_sizing=False):
        super().__init__(dict_df=dict_df, risk_object=risk_object, with_sizing=with_sizing)

    def custom_indicator(self, close=None, tenkan_period=9, kijun_period=26,
                         senkou_b_period=52, displacement=26):
        """Compute Ichimoku Cloud lines and generate signals.

        Args:
            close: Ignored (uses self.close for compatibility).
            tenkan_period: Conversion line period (default 9).
            kijun_period: Base line period (default 26).
            senkou_b_period: Leading Span B period (default 52).
            displacement: Cloud and Chikou displacement (default 26).

        Returns:
            np.ndarray: Signal array {-1, 0, 1}.
        """
        high_np = self.high_np
        low_np = self.low_np
        close_np = self.close_np
        n = len(close_np)

        # Tenkan-sen (Conversion Line): (highest high + lowest low) / 2 over tenkan_period
        tenkan = self._midrange(high_np, low_np, tenkan_period)

        # Kijun-sen (Base Line): same formula over kijun_period
        kijun = self._midrange(high_np, low_np, kijun_period)

        # Senkou Span A (Leading Span A): midpoint of Tenkan and Kijun
        senkou_a_raw = (tenkan + kijun) / 2

        # Senkou Span B (Leading Span B): midrange over senkou_b_period
        senkou_b_raw = self._midrange(high_np, low_np, senkou_b_period)

        # FIX: Apply displacement — Senkou spans are plotted *forward* by
        # `displacement` bars.  For signal generation at bar i, we compare
        # the current price against the cloud that was projected from
        # `displacement` bars ago.
        senkou_a = np.full(n, np.nan)
        senkou_b = np.full(n, np.nan)
        if displacement < n:
            senkou_a[displacement:] = senkou_a_raw[:n - displacement]
            senkou_b[displacement:] = senkou_b_raw[:n - displacement]

        # Chikou Span (Lagging Span): current close plotted displacement
        # bars back.  For confirmation we check whether the close from
        # displacement bars ago is above/below current price.
        chikou_bullish = close_np > np.roll(close_np, displacement)
        chikou_bearish = close_np < np.roll(close_np, displacement)

        # Store for graphing
        self.ti1_data = ('Tenkan-sen', tenkan)
        self.ti2_data = ('Kijun-sen', kijun)
        self.ti3_data = ('Senkou A', senkou_a)
        self.ti4_data = ('Senkou B', senkou_b)

        # Cloud top and bottom (displaced)
        cloud_top = np.maximum(senkou_a, senkou_b)
        cloud_bottom = np.minimum(senkou_a, senkou_b)

        # TK crossover detection (more precise than level comparison)
        tk_above = tenkan > kijun
        tk_prev = np.roll(tk_above, 1)
        tk_prev[0] = False
        tk_cross_up = tk_above & ~tk_prev

        tk_below = tenkan < kijun
        tk_prev_below = np.roll(tk_below, 1)
        tk_prev_below[0] = False
        tk_cross_down = tk_below & ~tk_prev_below

        # BUY: TK cross up AND price above cloud AND Chikou bullish
        above_cloud = close_np > cloud_top
        buy_signal = tk_cross_up & above_cloud & chikou_bullish

        # SELL: TK cross down AND price below cloud AND Chikou bearish
        below_cloud = close_np < cloud_bottom
        sell_signal = tk_cross_down & below_cloud & chikou_bearish

        self.signals = self.generate_signals(buy_signal, sell_signal)

        # Signal strength based on distance from cloud
        cloud_mid = (cloud_top + cloud_bottom) / 2
        distance = np.abs(close_np - cloud_mid)
        self.compute_signal_strength(self.signals, distance)

        return self.signals

    def _midrange(self, high, low, period):
        """Calculate (highest high + lowest low) / 2 over a rolling window.

        This is the core Ichimoku calculation used for all five lines.
        """
        n = len(high)
        result = np.full(n, np.nan)
        for i in range(period - 1, n):
            highest = np.max(high[i - period + 1:i + 1])
            lowest = np.min(low[i - period + 1:i + 1])
            result[i] = (highest + lowest) / 2
        return result
