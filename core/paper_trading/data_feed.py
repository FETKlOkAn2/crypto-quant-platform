"""
data_feed.py -- Market data abstraction layer
==============================================

WHAT DOES THIS DO?
  Provides a unified interface for market data regardless of source:
    - LiveDataFeed: wraps your existing Coinbase/Kraken data pipeline
    - ReplayDataFeed: replays historical OHLCV data tick-by-tick

  The execution engine doesn't care where prices come from.  It just
  calls feed.get_latest_price(symbol) or iterates candles.

WHY AN ABSTRACTION?
  Mode switching.  In PAPER mode you use LiveDataFeed (real prices,
  fake orders).  In BACKTEST mode you use ReplayDataFeed (historical
  prices, fake orders).  In LIVE mode you bypass the feed entirely
  and use Kraken directly.

  Same strategy code runs in all three modes.

USAGE:
  # Live data (paper trading)
  feed = LiveDataFeed(coinbase_wrapper=scanner.coinbase)
  price = feed.get_latest_price("XXBTZUSD")

  # Historical replay (backtesting)
  feed = ReplayDataFeed(historical_data={"XXBTZUSD": df})
  for candle in feed.iterate():
      engine.process_candle(candle.symbol, candle.open, ...)
"""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Generator, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class Candle:
    """A single OHLCV candle."""
    symbol: str
    timestamp: float      # unix epoch
    open: float
    high: float
    low: float
    close: float
    volume: float


class MarketDataFeed(ABC):
    """Abstract base class for market data sources.

    All data feeds must implement these methods so the execution
    engine can query prices regardless of the source.
    """

    @abstractmethod
    def get_latest_price(self, symbol: str) -> Optional[float]:
        """Get the most recent price for a symbol."""
        ...

    @abstractmethod
    def get_latest_candle(self, symbol: str) -> Optional[Candle]:
        """Get the most recent complete candle for a symbol."""
        ...

    @abstractmethod
    def get_bid_ask(self, symbol: str) -> tuple:
        """Get current bid and ask prices.

        Returns:
            (bid, ask) tuple, or (None, None) if unavailable.
        """
        ...

    @abstractmethod
    def get_available_symbols(self) -> List[str]:
        """List all symbols this feed provides data for."""
        ...


class LiveDataFeed(MarketDataFeed):
    """Wraps existing exchange wrappers for real-time price data.

    Uses Coinbase for candle data and Kraken for spread data,
    matching your existing architecture.

    Args:
        coinbase_wrapper: Your existing Coinbase_Wrapper instance.
        kraken_wrapper: Optional Kraken instance for spread queries.
        symbol_map: Kraken symbol -> Coinbase symbol mapping.
    """

    def __init__(
        self,
        coinbase_wrapper=None,
        kraken_wrapper=None,
        symbol_map: Optional[Dict[str, str]] = None,
    ):
        self._coinbase = coinbase_wrapper
        self._kraken = kraken_wrapper
        self._last_prices: Dict[str, float] = {}

        # Default Kraken -> Coinbase symbol mapping
        self._symbol_map = symbol_map or {
            "XXBTZUSD": "BTC-USD",
            "XETHZUSD": "ETH-USD",
            "XDGUSD": "DOGE-USD",
            "SHIBUSD": "SHIB-USD",
            "AVAXUSD": "AVAX-USD",
            "BCHUSD": "BCH-USD",
            "LINKUSD": "LINK-USD",
            "UNIUSD": "UNI-USD",
            "XLTCZUSD": "LTC-USD",
            "XXLMZUSD": "XLM-USD",
            "XETCZUSD": "ETC-USD",
            "AAVEUSD": "AAVE-USD",
            "XTZUSD": "XTZ-USD",
            "COMPUSD": "COMP-USD",
        }

    def get_latest_price(self, symbol: str) -> Optional[float]:
        """Get latest price from Kraken spread data."""
        if self._kraken is not None:
            try:
                price = self._kraken.get_recent_spreads(symbol, 'buy')
                self._last_prices[symbol] = float(price)
                return float(price)
            except Exception as e:
                logger.debug("Failed to get price from Kraken: %s", e)

        return self._last_prices.get(symbol)

    def get_latest_candle(self, symbol: str) -> Optional[Candle]:
        """Get latest candle from Coinbase data."""
        if self._coinbase is None:
            return None

        try:
            coinbase_symbol = self._symbol_map.get(symbol, symbol)
            timestamps = self._coinbase._get_unix_times(
                "FIVE_MINUTE", days=0.01
            )
            data = self._coinbase.get_basic_candles(
                symbols=[coinbase_symbol],
                timestamps=timestamps,
                granularity="FIVE_MINUTE",
            )
            df = data.get(coinbase_symbol)
            if df is not None and len(df) > 0:
                row = df.iloc[-1]
                return Candle(
                    symbol=symbol,
                    timestamp=df.index[-1].timestamp(),
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row["volume"]),
                )
        except Exception as e:
            logger.error("Failed to get candle from Coinbase: %s", e)

        return None

    def get_bid_ask(self, symbol: str) -> tuple:
        """Get bid/ask from Kraken."""
        if self._kraken is None:
            return (None, None)

        try:
            bid = float(self._kraken.get_recent_spreads(symbol, 'sell'))
            ask = float(self._kraken.get_recent_spreads(symbol, 'buy'))
            return (bid, ask)
        except Exception:
            return (None, None)

    def get_available_symbols(self) -> List[str]:
        """Return all symbols we have a mapping for."""
        return list(self._symbol_map.keys())

    def update_price(self, symbol: str, price: float) -> None:
        """Manually set a price (useful when data comes from outside)."""
        self._last_prices[symbol] = price


class ReplayDataFeed(MarketDataFeed):
    """Replays historical OHLCV data for backtesting.

    Takes pre-loaded DataFrames and yields candles one by one,
    simulating the passage of time.

    Args:
        historical_data: Dict of symbol -> OHLCV DataFrame.
                        DataFrames must have datetime index and
                        columns: open, high, low, close, volume.
        speed_multiplier: How fast to replay.
                         1.0 = real-time, 0.0 = instant, 10.0 = 10x.
    """

    def __init__(
        self,
        historical_data: Optional[Dict[str, pd.DataFrame]] = None,
        speed_multiplier: float = 0.0,
    ):
        self._data = historical_data or {}
        self._speed_multiplier = speed_multiplier
        self._current_index: Dict[str, int] = {}
        self._current_candles: Dict[str, Candle] = {}
        self._last_prices: Dict[str, float] = {}

        # Initialize indices
        for symbol in self._data:
            self._current_index[symbol] = 0

    def add_data(self, symbol: str, df: pd.DataFrame) -> None:
        """Add or replace data for a symbol."""
        self._data[symbol] = df
        self._current_index[symbol] = 0

    def get_latest_price(self, symbol: str) -> Optional[float]:
        """Return close of the current candle."""
        return self._last_prices.get(symbol)

    def get_latest_candle(self, symbol: str) -> Optional[Candle]:
        """Return the current candle for a symbol."""
        return self._current_candles.get(symbol)

    def get_bid_ask(self, symbol: str) -> tuple:
        """Simulate bid/ask from last price."""
        price = self._last_prices.get(symbol)
        if price is None:
            return (None, None)
        # Use a tight spread for historical data
        spread = price * 0.0005  # 5 bps
        return (price - spread / 2, price + spread / 2)

    def get_available_symbols(self) -> List[str]:
        """Return symbols with loaded data."""
        return list(self._data.keys())

    def iterate(self) -> Generator[Candle, None, None]:
        """Yield candles in chronological order across all symbols.

        Interleaves candles from different symbols by timestamp.
        This is the main method used by the backtesting loop.

        Yields:
            Candle objects in timestamp order.
        """
        # Build list of (timestamp, symbol, row_index) sorted by time
        timeline = []
        for symbol, df in self._data.items():
            for i, (idx, row) in enumerate(df.iterrows()):
                ts = idx.timestamp() if hasattr(idx, 'timestamp') else float(idx)
                timeline.append((ts, symbol, i))

        timeline.sort(key=lambda x: x[0])

        prev_ts = None
        for ts, symbol, row_idx in timeline:
            df = self._data[symbol]
            row = df.iloc[row_idx]

            candle = Candle(
                symbol=symbol,
                timestamp=ts,
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
            )

            self._current_candles[symbol] = candle
            self._last_prices[symbol] = candle.close
            self._current_index[symbol] = row_idx

            # Simulate time passing
            if self._speed_multiplier > 0 and prev_ts is not None:
                delay = (ts - prev_ts) / self._speed_multiplier
                if delay > 0:
                    time.sleep(min(delay, 1.0))  # cap at 1 second
            prev_ts = ts

            yield candle

    def iterate_symbol(self, symbol: str) -> Generator[Candle, None, None]:
        """Yield candles for a single symbol in order.

        Simpler than iterate() when you only need one symbol.
        """
        df = self._data.get(symbol)
        if df is None:
            return

        for idx, row in df.iterrows():
            ts = idx.timestamp() if hasattr(idx, 'timestamp') else float(idx)
            candle = Candle(
                symbol=symbol,
                timestamp=ts,
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
            )
            self._current_candles[symbol] = candle
            self._last_prices[symbol] = candle.close
            yield candle

    def reset(self) -> None:
        """Reset all replay state to the beginning."""
        self._current_index = {s: 0 for s in self._data}
        self._current_candles.clear()
        self._last_prices.clear()
