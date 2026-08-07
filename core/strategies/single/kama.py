import numpy as np

from core.strategies.single.efratio import EFratio
from core.strategies.strategy import MarketCondition, register_strategy


@register_strategy
class Kama(EFratio):
    market_condition = MarketCondition.TRENDING
    strategy_name = "KAMA"

    def __init__(self, dict_df, risk_object=None, with_sizing=False):
        super().__init__(dict_df=dict_df, risk_object=risk_object, with_sizing=with_sizing)

    def custom_indicator(self,close=None, fast_window=2, slow_window=30, efratio_window=15):
        self.efratio_window = efratio_window
        self.efratios = self.calculate_efratios(self.efratio_window)
        self.osc1_data = ("Efficiency Ratio", self.efratios)

        self.fast_window = fast_window
        self.slow_window = slow_window
        
        self.kama = self.calculate_kama(self.fast_window, self.slow_window, self.efratio_window)
        self.kama = np.array([np.nan if x == 0 else float(x) for x in self.kama])
        self.ti1_data = ("KAMA", self.kama)

        # Crossover detection — buy when price crosses ABOVE KAMA (bullish),
        # sell when price crosses BELOW KAMA (bearish).
        # FIX: Original had inverted logic (kama > close = buy).
        close_arr = np.array(self.close, dtype=float)

        above_now = close_arr > self.kama
        above_prev = np.roll(above_now, 1)
        above_prev[0] = False

        below_now = close_arr < self.kama
        below_prev = np.roll(below_now, 1)
        below_prev[0] = False

        buy_signal = above_now & ~above_prev   # bullish crossover
        sell_signal = below_now & ~below_prev   # bearish crossover

        self.signals = self.generate_signals(buy_signal, sell_signal, with_formating=False)

        return self.signals


    def calculate_sc(self, fast_window=2, slow_window=30):

        """Calculate smoothing constants (SC) based on efficiency ratios."""
        fastest_SC = 2 / (fast_window + 1)
        slowest_SC = 2 / (slow_window + 1)
        
        sc = []
        for er in self.efratios:
            sc_value = (er * (fastest_SC - slowest_SC) + slowest_SC) ** 2
            sc.append(sc_value)
        return sc

    def calculate_kama(self, fast_window=2, slow_window=30, efratio_window=10):
        """Calculate Kaufman's Adaptive Moving Average (KAMA)."""
        sc = self.calculate_sc(fast_window, slow_window)
        close = self.close
        kama = []
        
        # Start index for valid KAMA calculation
        start_index = efratio_window - 1
        kama_length = len(close)
        
        # Initialize KAMA with zeros up to start_index
        for _ in range(start_index):
            kama.append(0)
        
        # Initial KAMA value is the price at start_index - 1
        initial_kama = close.iloc[start_index - 1]

        kama.append(initial_kama)

        # Calculate KAMA from start_index onwards
        for i in range(start_index + 1, kama_length):
            sc_i = sc[i]
            kama_prev = kama[i - 1]
            price_i = close.iloc[i]  # Use .iloc for positional indexing
            kama_i = kama_prev + sc_i * (price_i - kama_prev)
            kama.append(kama_i)

        return kama
