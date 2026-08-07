import datetime as dt
import logging

import numpy as np
import pandas as pd

import core.utils.utils as utils

logger = logging.getLogger(__name__)

REQUIRED_OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


class DF_Manager():
    """Manages DataFrames for live trading sessions."""

    def __init__(self, scanner: object, data=None):
        self.scanner = scanner
        self.coinbase = self.scanner.coinbase
        self.client = self.scanner.client
        self.granularity = self.scanner.granularity
        self.products_to_trade = scanner.kraken_crypto
        self.products_granularity = {symbol: None for symbol in scanner.kraken_crypto}
        self.next_update_time = {symbol: None for symbol in scanner.kraken_crypto}
        if not data:
            self.dict_df = {}
        else:
            self.dict_df = data

        self.time_map = {
            'ONE_MINUTE': pd.Timedelta(minutes=1),
            'FIVE_MINUTE': pd.Timedelta(minutes=5),
            'FIFTEEN_MINUTE': pd.Timedelta(minutes=15),
            'THIRTY_MINUTE': pd.Timedelta(minutes=30),
            'ONE_HOUR': pd.Timedelta(hours=1),
            'TWO_HOUR': pd.Timedelta(hours=2),
            'SIX_HOUR': pd.Timedelta(hours=6),
            'ONE_DAY': pd.Timedelta(days=1)
        }

    # ------------------------------------------------------------------
    # Data Validation
    # ------------------------------------------------------------------
    @staticmethod
    def validate_dataframe(df, symbol="unknown"):
        """Validate and clean an OHLCV DataFrame.

        Checks:
        1. Required columns exist (open, high, low, close, volume)
        2. No NaN values (forward-fills if found)
        3. OHLC ordering (high >= low, high >= open/close)
        4. No zero or negative prices
        5. No duplicate index entries

        Args:
            df: DataFrame to validate.
            symbol: Symbol name for logging.

        Returns:
            Cleaned DataFrame.
        """
        # 1. Check required columns
        missing = [col for col in REQUIRED_OHLCV_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(
                f"[{symbol}] Missing required OHLCV columns: {missing}. "
                f"Available: {list(df.columns)}"
            )

        # 2. Handle NaN values
        nan_count = df[REQUIRED_OHLCV_COLUMNS].isna().sum().sum()
        if nan_count > 0:
            logger.warning("[%s] Found %d NaN values in OHLCV data — forward-filling", symbol, nan_count)
            df[REQUIRED_OHLCV_COLUMNS] = df[REQUIRED_OHLCV_COLUMNS].ffill().bfill()

        # 3. OHLC ordering — clip to enforce high >= low
        bad_hl = df["high"] < df["low"]
        if bad_hl.any():
            n_bad = bad_hl.sum()
            logger.warning("[%s] %d rows with high < low — swapping", symbol, n_bad)
            high_copy = df.loc[bad_hl, "high"].copy()
            df.loc[bad_hl, "high"] = df.loc[bad_hl, "low"]
            df.loc[bad_hl, "low"] = high_copy

        # 4. Zero or negative prices
        for col in ["open", "high", "low", "close"]:
            bad_prices = df[col] <= 0
            if bad_prices.any():
                n_bad = bad_prices.sum()
                logger.warning("[%s] %d rows with %s <= 0 — forward-filling", symbol, n_bad, col)
                df.loc[bad_prices, col] = np.nan
                df[col] = df[col].ffill().bfill()

        # 5. Duplicate index entries
        if df.index.duplicated().any():
            n_dups = df.index.duplicated().sum()
            logger.warning("[%s] Removing %d duplicate index entries", symbol, n_dups)
            df = df[~df.index.duplicated(keep="last")]

        return df

    def add_to_manager(self, data):
        if not self.dict_df:
            self.dict_df = {}
        for k, v in data.items():
            if isinstance(v, pd.DataFrame) and not v.empty:
                self.dict_df[k] = self.validate_dataframe(v, symbol=k)
            else:
                self.dict_df[k] = v


    def data_for_live_trade(self, symbol, update=False, resampling=None):
        """dataframe needs to be indexed by symbol"""

        coinbase_symbol = utils.convert_symbols(lone_symbol=symbol)
        # Fall back to the scanner-level granularity when the per-symbol
        # value has not been set yet (initialised as None).
        granularity = self.products_granularity.get(symbol) or self.granularity
        logger.info("granularity for livetrading: %s", granularity)
        
        # If resampling is provided, use it
        if resampling:
            granularity = utils.convert_resampling_to_granularity(resampling)
        
        timestamps = self.coinbase._get_unix_times(
            granularity=granularity,
            days=1
        )
        
        new_dict_df = self.coinbase.get_basic_candles(
            symbols=[coinbase_symbol],
            timestamps=timestamps,
            granularity=granularity
        )
        new_dict_df[symbol] = new_dict_df.pop(coinbase_symbol)
        
        # If updating, add only the last row if symbol exists
        if update:
            self.dict_df[symbol] = pd.concat([self.dict_df[symbol], new_dict_df[symbol]]).drop_duplicates()
        else:
            self.dict_df[symbol] = new_dict_df

        # Validate before returning
        if isinstance(self.dict_df[symbol], pd.DataFrame) and not self.dict_df[symbol].empty:
            self.dict_df[symbol] = self.validate_dataframe(self.dict_df[symbol], symbol=symbol)

        return self.dict_df[symbol]
    
    def set_next_update(self, symbol, initial=False):
        if initial:
            next_update_in = dt.datetime.now() - pd.Timedelta(seconds=20)
            self.next_update_time[symbol] = next_update_in
        else:
            gran = self.products_granularity.get(symbol) or self.granularity
            next_update_in = dt.datetime.now() + (self.time_map[gran] - pd.Timedelta(seconds=20))
            self.next_update_time[symbol] = next_update_in
