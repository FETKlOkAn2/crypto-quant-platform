import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.subplots as sp
import talib as ta
import vectorbt as vbt

import core.utils.utils as utils
from core.config import annualisation

logger = logging.getLogger(__name__)

# Pin vectorbt's annualisation to ours rather than trusting its default,
# which is another library's global setting and can move under a version bump.
annualisation.apply_to_vectorbt()


# ---------------------------------------------------------------------------
# Market condition enum — every strategy declares which regime it targets.
# Used by auto_select_strategy() to pick the right strategy at runtime.
# ---------------------------------------------------------------------------
class MarketCondition:
    """Constants for market regime classification.

    Strategies declare their preferred regime via the class-level
    ``market_condition`` attribute.  The detect_market_regime() helper
    on Strategy returns one of these values based on live OHLCV data.
    """
    TRENDING = "trending"
    RANGING = "ranging"
    VOLATILE = "volatile"
    UNIVERSAL = "universal"


class Strategy:
    """Base class for all trading strategies.

    Every strategy inherits from this class and overrides
    ``custom_indicator()`` to compute its own buy/sell signals.

    Class-level attributes (override in subclasses):
        market_condition (str): One of MarketCondition.TRENDING / RANGING /
            VOLATILE / UNIVERSAL.  Declares which market regime the
            strategy is designed for.
        strategy_name (str): Human-readable name shown in logs and UI.
    """

    # -- Subclasses should override these two ---------------------------------
    market_condition: str = MarketCondition.UNIVERSAL
    strategy_name: str = "Base Strategy"

    def __init__(self, dict_df, risk_object=None, with_sizing=None):
        self.granularity = None
        if dict_df is not None:
            if not isinstance(dict_df, dict):
                raise TypeError(
                    "Strategy expects a dict {symbol: DataFrame}, not a bare DataFrame."
                )
            for key, value in dict_df.items():
                self.symbol = key
                self.df = value
            self.with_sizing = with_sizing

            self.open = self.df['open']
            self.high = self.df['high']
            self.low = self.df['low']
            self.close = self.df['close']
            self.volume = self.df['volume']

            self.close_np = np.array(self.close)
            self.high_np = np.array(self.high)
            self.low_np = np.array(self.low)
            self.open_np = np.array(self.open)
            self.volume_np = np.array(self.volume)

            self.granularity = self.set_granularity()
        self.risk_object = risk_object


        self.entries = None
        self.exits = None

        # technical indicator data assigned in custom_indicator
        #
        self.ti1_data = None
        self.ti2_data = None
        self.ti3_data = None
        self.ti4_data = None

        # oscilator data assigned in custom_indicator
        self.osc1_data = None
        self.osc2_data = None
        self.osc3_data = None
        self.osc4_data = None

        self.buy_threshold = None
        self.sell_threshold = None

        self.portfolio = None

        # Signal strength: float array 0.0–1.0 alongside binary signals.
        # Populated by subclasses that support confidence-weighted signals.
        # None means the strategy only produces binary {-1, 0, 1} signals.
        self.signal_strength = None

    # ==================================================================
    # MARKET REGIME DETECTION
    # ==================================================================

    def detect_market_regime(self, adx_period=14, adx_trending_threshold=25,
                             bb_period=20, bb_dev=2, atr_period=14,
                             atr_percentile=75):
        """Analyze current OHLCV data and return the detected market regime.

        Uses three indicators to classify the market:
          - ADX > threshold  → trending
          - Bollinger Band width < median → ranging
          - ATR > percentile → volatile

        Falls back to 'universal' when no strong signal is detected.

        Returns:
            str: One of MarketCondition constants.
        """
        close_np = getattr(self, 'close_np', None)
        if close_np is None or len(close_np) < max(adx_period, bb_period, atr_period) + 10:
            return MarketCondition.UNIVERSAL

        # ADX — measures trend strength
        adx = ta.ADX(self.high, self.low, self.close, timeperiod=adx_period)
        latest_adx = adx.iloc[-1] if not np.isnan(adx.iloc[-1]) else 0.0

        # Bollinger Band width — narrow bands = ranging
        upper, middle, lower = ta.BBANDS(self.close, timeperiod=bb_period,
                                         nbdevup=bb_dev, nbdevdn=bb_dev)
        bb_width = (upper - lower) / middle
        bb_width = bb_width.dropna()
        latest_bb_width = bb_width.iloc[-1] if len(bb_width) > 0 else 0.0
        median_bb_width = bb_width.median() if len(bb_width) > 0 else 0.0

        # ATR — measures volatility
        atr = ta.ATR(self.high, self.low, self.close, timeperiod=atr_period)
        atr_values = atr.dropna()
        latest_atr = atr_values.iloc[-1] if len(atr_values) > 0 else 0.0
        atr_threshold = np.percentile(atr_values, atr_percentile) if len(atr_values) > 0 else 0.0

        # Classification logic
        if latest_adx > adx_trending_threshold:
            return MarketCondition.TRENDING
        elif latest_atr > atr_threshold:
            return MarketCondition.VOLATILE
        elif latest_bb_width < median_bb_width:
            return MarketCondition.RANGING
        else:
            return MarketCondition.UNIVERSAL

    @classmethod
    def auto_select_strategy(cls, dict_df, risk_object=None, with_sizing=None):
        """Pick the best strategy for the current market regime.

        Creates a temporary Strategy to detect the regime, then looks up
        the STRATEGY_REGISTRY (populated via @register_strategy decorator)
        for strategies that match the detected condition.

        Args:
            dict_df: The {symbol: DataFrame} data.
            risk_object: Risk_Handler instance.
            with_sizing: Whether to use position sizing.

        Returns:
            An instantiated strategy object ready for custom_indicator().
        """
        # Detect regime using a temporary base instance
        detector = Strategy(dict_df, risk_object=risk_object, with_sizing=with_sizing)
        regime = detector.detect_market_regime()
        logger.info("Detected market regime: %s", regime)

        # Look up registered strategies for this regime
        candidates = STRATEGY_REGISTRY.get(regime, [])

        # Also include universal strategies as fallback
        if regime != MarketCondition.UNIVERSAL:
            candidates = candidates + STRATEGY_REGISTRY.get(MarketCondition.UNIVERSAL, [])

        if not candidates:
            logger.warning("No strategies registered for regime '%s', using RSI_ADX", regime)
            # Fallback to RSI_ADX which is always available
            from core.strategies.double.rsi_adx import RSI_ADX
            return RSI_ADX(dict_df, risk_object=risk_object, with_sizing=with_sizing)

        chosen = candidates[0]
        logger.info("Selected strategy: %s", chosen.__name__)
        return chosen(dict_df, risk_object=risk_object, with_sizing=with_sizing)

    # ==================================================================
    # SIGNAL STRENGTH
    # ==================================================================

    def compute_signal_strength(self, signals, *indicator_values):
        """Compute signal strength (0.0–1.0) from indicator extremes.

        A simple default implementation that normalizes each indicator
        to [0, 1] based on its recent range, then averages them.
        Subclasses can override for more sophisticated confidence scoring.

        Args:
            signals: The binary signal array {-1, 0, 1}.
            *indicator_values: One or more numpy arrays of indicator values
                (e.g. RSI, ADX).  Each contributes equally to strength.

        Returns:
            np.ndarray: Float array of same length as signals, values 0.0–1.0.
            Non-signal bars (signal == 0) get strength 0.0.
        """
        if len(indicator_values) == 0:
            # No indicators provided — return binary 1.0 for any signal
            strength = np.zeros(len(signals), dtype=np.float64)
            strength[np.array(signals) != 0] = 1.0
            return strength

        n = len(signals)
        contributions = []

        for values in indicator_values:
            arr = np.array(values, dtype=np.float64)
            # Pad or trim to match signal length
            if len(arr) < n:
                arr = np.concatenate([np.full(n - len(arr), np.nan), arr])
            elif len(arr) > n:
                arr = arr[-n:]

            # Normalize to [0, 1] based on recent range (ignore NaN)
            valid = arr[~np.isnan(arr)]
            if len(valid) == 0:
                contributions.append(np.zeros(n))
                continue

            vmin, vmax = valid.min(), valid.max()
            if vmax - vmin < 1e-10:
                contributions.append(np.ones(n) * 0.5)
            else:
                normalized = (arr - vmin) / (vmax - vmin)
                normalized = np.nan_to_num(normalized, nan=0.5)
                contributions.append(normalized)

        # Average all indicator contributions
        avg_strength = np.mean(contributions, axis=0)

        # Zero out strength for bars with no signal
        signals_arr = np.array(signals)
        avg_strength[signals_arr == 0] = 0.0

        self.signal_strength = avg_strength
        return avg_strength

    # ==================================================================
    # CORE METHODS (unchanged interface)
    # ==================================================================

    def custom_indicator(self, close,  fast_window=5, slow_window=30):
        self.fast_window = fast_window
        self.slow_window = slow_window

        fast_ma = vbt.MA.run(close, fast_window)
        slow_ma = vbt.MA.run(close, slow_window)

        self.ti1_data = ("Fast MA", fast_ma.ma)
        self.ti2_data = ("Slow MA", slow_ma.ma)

        self.entries = fast_ma.ma_crossed_above(slow_ma)
        self.exits = fast_ma.ma_crossed_below(slow_ma)

        signals =np.zeros_like(close)
        signals[self.entries] = 1
        signals[self.exits] = -1
        self.signals = signals

        return self.signals

    def update(self, dict_df):
        for key, value in dict_df.items():
            self.symbol = key
            self.df = value

        self.open = self.df['open']
        self.high = self.df['high']
        self.low = self.df['low']
        self.close = self.df['close']
        self.volume = self.df['volume']

        self.close_np = np.array(self.close)
        self.high_np = np.array(self.high)
        self.low_np = np.array(self.low)
        self.open_np = np.array(self.open)
        self.volume_np = np.array(self.volume)

        self.granularity = self.set_granularity()

    def generate_signals(self, buy_signal, sell_signal, with_formating=True):
        """Common method to generate and format buy/sell signals"""
        signals = np.zeros_like(self.close, dtype=int)
        signals[buy_signal] = 1
        signals[sell_signal] = -1

        if with_formating:
            signals = np.array(signals)
            signals = utils.format_signals(signals)

        # For graphing
        self.entries = np.zeros_like(signals, dtype=bool)
        self.exits = np.zeros_like(signals, dtype=bool)

        self.entries[signals == 1] = True
        self.exits[signals == -1] = True

        self.entries = pd.Series(self.entries, index=self.close.index)
        self.exits = pd.Series(self.exits, index=self.close.index)
        return signals


    def combine_signals(self, *signals):

        signals_array = np.array(signals)

        all_ones = np.all(signals_array == 1, axis=0)

        all_neg_ones = np.all(signals_array == -1, axis=0)

        combined_signals = np.zeros(signals_array.shape[1], dtype=int)

        combined_signals[all_ones] = 1

        combined_signals[all_neg_ones] = -1

        combined_signals = utils.format_signals(combined_signals)
        if self.with_sizing:
            percent_to_size = self.risk_object.percent_to_size
            close_array = self.close.to_numpy(dtype=np.float64)
            signal_array = np.array(combined_signals)
            combined_signals = utils.calculate_with_sizing_numba(signal_array, close_array, percent_to_size)

        self.entries = np.zeros_like(self.close, dtype=bool)
        self.exits = np.zeros_like(self.close, dtype=bool)

        self.entries[combined_signals == 1] = True
        self.exits[combined_signals == -1] = True

        self.entries = pd.Series(self.entries, index=self.close.index)
        self.exits = pd.Series(self.exits, index=self.close.index)

        return combined_signals

    def ensure_series(self, data, index):
        if isinstance(data, pd.Series):
            return data
        return pd.Series(data, index=index) if len(data) == len(index) else None


    def graph(self, graph_callback=None):
        """Graphs the strategy with technical indicators and signals"""
        try:
            # Initialize the candlestick figure
            fig1 = go.Figure(data=[go.Candlestick(
                x=self.close.index,
                open=self.open,
                high=self.high,
                low=self.low,
                close=self.close
            )])
            fig2 = None
            param_number = 0

            # Add technical indicators
            while True:
                param_number += 1
                ti_data_attr = getattr(self, f"ti{param_number}_data", None)
                if ti_data_attr:
                    if isinstance(ti_data_attr, tuple) and len(ti_data_attr) >= 2:
                        ti_data_name, *ti_data_list = ti_data_attr
                        for i, ti_data in enumerate(ti_data_list):
                            ti_data_series = self.ensure_series(ti_data, self.close.index)
                            if ti_data_series is not None:
                                fig1 = ti_data_series.vbt.plot(
                                    trace_kwargs=dict(name=f"{ti_data_name}_{i+1}"), fig=fig1
                                )
                            else:
                                logger.debug("Skipping %s_%d: incompatible data.", ti_data_name, i+1)

                osc_data_attr = getattr(self, f"osc{param_number}_data", None)
                if osc_data_attr:
                    if isinstance(osc_data_attr, tuple) and len(osc_data_attr) >= 2:
                        osc_data_name, *osc_data_list = osc_data_attr
                        for i, osc_data in enumerate(osc_data_list):
                            osc_data_series = self.ensure_series(osc_data, self.close.index)
                            if osc_data_series is not None:
                                if fig2 is None:
                                    fig2 = osc_data_series.vbt.plot(trace_kwargs=dict(name=f"{osc_data_name}_{i+1}"))
                                else:
                                    fig2 = osc_data_series.vbt.plot(trace_kwargs=dict(name=f"{osc_data_name}_{i+1}"), fig=fig2)

                if not ti_data_attr and not osc_data_attr:
                    break

            # Add entry/exit markers
            if self.entries is not None:
                self.entries = self.ensure_series(self.entries, self.close.index)
                if self.entries is not None:
                    fig1 = self.entries.vbt.signals.plot_as_entry_markers(self.close, fig=fig1)
                else:
                    logger.warning("Entries are incompatible with graphing.")

            if self.exits is not None:
                self.exits = self.ensure_series(self.exits, self.close.index)
                if self.exits is not None:
                    fig1 = self.exits.vbt.signals.plot_as_exit_markers(self.close, fig=fig1)
                else:
                    logger.warning("Exits are incompatible with graphing.")

            # Combine subplots
            rows = 1 + (1 if fig2 else 0)
            fig_combined = sp.make_subplots(rows=rows, cols=1)

            for trace in fig1['data']:
                fig_combined.add_trace(trace, row=1, col=1)
            if fig2:
                for trace in fig2['data']:
                    fig_combined.add_trace(trace, row=2, col=1)
                if self.buy_threshold is not None:
                    fig_combined.add_hline(y=self.buy_threshold, line_color='green', row=2, col=1)
                if self.sell_threshold is not None:
                    fig_combined.add_hline(y=self.sell_threshold, line_color='red', row=2, col=1)

            fig_combined.update_layout(
                height=800,
                title_text=f"{self.__class__.__name__} strategy for {self.symbol} on {self.granularity}",
                xaxis_rangeslider_visible=False
            )

            # Final check for combined figure
            if not fig_combined or len(fig_combined.data) == 0:
                logger.error("Combined figure is empty.")
                return None

            # Mark that we're handling this graph
            setattr(fig_combined, '_sent_to_client', False)

            # Display or call callback
            if graph_callback:
                logger.debug("Graph callback is being called with a figure.")
                result = graph_callback(fig_combined)
                # Mark if the callback successfully handled the graph
                if result:
                    setattr(fig_combined, '_sent_to_client', True)
            else:
                logger.debug("Displaying the figure directly.")
                fig_combined.show()

            # Return the figure
            return fig_combined

        except Exception as e:
            logger.error("Error while graphing: %s", e, exc_info=True)
            return None



    def generate_backtest(self):
        """Performs backtest and returns the stats"""
        init_cash = self.risk_object.total_balance
        size = None
        size_type = None
        accumulate = False

        if self.with_sizing:
            size = pd.Series(index=self.close.index, dtype='float')
            size[self.entries] = self.risk_object.risk_percent
            size[self.exits] = np.inf

            size_type = 'value'
            accumulate = True

        self.portfolio = vbt.Portfolio.from_signals(
            close = self.close,
            entries = self.entries,
            exits = self.exits,
            size = size,
            size_type= size_type,
            accumulate= accumulate,
            init_cash= init_cash)

        return self.portfolio


    def set_granularity(self):
        # Retrieves multiple dates and compares then gets the most frequest
        time_differences = []
        for i in range(20):
            if i == 0:
                pass
            time_diff = self.df.index[i] - self.df.index[i-1]
            if time_diff < pd.Timedelta(minutes=4):
                time_diff = pd.Timedelta(minutes=1)
            time_differences.append(time_diff)
        time_diff = max(time_differences, key=time_differences.count)
        time_map = {
            pd.Timedelta(minutes=1): 'ONE_MINUTE',
            pd.Timedelta(minutes=5): 'FIVE_MINUTE',
            pd.Timedelta(minutes=15): 'FIFTEEN_MINUTE',
            pd.Timedelta(minutes=30): 'THIRTY_MINUTE',
            pd.Timedelta(hours=1): 'ONE_HOUR',
            pd.Timedelta(hours=2): 'TWO_HOUR',
            pd.Timedelta(hours=6): 'SIX_HOUR',
            pd.Timedelta(days=1): 'ONE_DAY'
        }
        # Return the corresponding string or 'Unknown' if not found
        return  time_map.get(time_diff, 'Unknown')


    def add_adx(self, adx_buy_threshold, time_period):
        adx = ta.ADX(self.high, self.low, self.close, time_period)

        #adds signal to oscilator data for graphing by finding the first None
        for i in range(4):
            osc_string = f'osc{i}_data'
            if getattr(self, osc_string, None) is None:
                setattr(self, osc_string, ('ADX', adx))

        buy_signal = adx > adx_buy_threshold
        sell_signal = ~buy_signal

        adx_signals = self.generate_signals(buy_signal, sell_signal, with_formating=False)

        return adx_signals


# ==================================================================
# STRATEGY REGISTRY
# ==================================================================
# Strategies register themselves here via the @register_strategy
# decorator.  auto_select_strategy() uses this to find the best
# strategy for the detected market regime.
# ==================================================================

STRATEGY_REGISTRY: dict[str, list] = {
    MarketCondition.TRENDING: [],
    MarketCondition.RANGING: [],
    MarketCondition.VOLATILE: [],
    MarketCondition.UNIVERSAL: [],
}


def register_strategy(cls):
    """Class decorator — registers a Strategy subclass in the global registry.

    Usage:
        @register_strategy
        class MyStrategy(Strategy):
            market_condition = MarketCondition.TRENDING
            ...

    The strategy will be appended to STRATEGY_REGISTRY[cls.market_condition].
    """
    condition = getattr(cls, 'market_condition', MarketCondition.UNIVERSAL)
    if condition not in STRATEGY_REGISTRY:
        STRATEGY_REGISTRY[condition] = []
    STRATEGY_REGISTRY[condition].append(cls)
    logger.debug("Registered strategy %s for condition %s", cls.__name__, condition)
    return cls
