import datetime as dt
import logging
import sys
import time

import numpy as np
import pandas as pd
from numba import njit

from core.config.constants import COINBASE_SYMBOLS, KRAKEN_SYMBOLS, ROBIN_SYMBOLS

pd.set_option('future.no_silent_downcasting', True)

logger = logging.getLogger(__name__)

def convert_symbols(strategy_object: object = None, lone_symbol: str = None, to_kraken: bool = False, to_robinhood: bool = False):
    # Define symbol mappings
    coinbase_crypto = COINBASE_SYMBOLS
    robinhood_crypto = ROBIN_SYMBOLS
    kraken_crypto = KRAKEN_SYMBOLS

    # Determine the current symbol
    if strategy_object is not None:
        current_symbol = strategy_object.symbol
    elif lone_symbol is not None:
        current_symbol = lone_symbol
    else:
        raise ValueError("Either a strategy_object or lone_symbol must be provided.")

    # Determine the source symbol list
    if current_symbol in coinbase_crypto:
        source_list = coinbase_crypto
    elif current_symbol in robinhood_crypto:
        source_list = robinhood_crypto
    elif current_symbol in kraken_crypto:
        source_list = kraken_crypto
    else:
        raise ValueError(f"Symbol '{current_symbol}' not found in any known lists.")

    # Get the index of the current symbol
    try:
        symbol_index = source_list.index(current_symbol)
    except ValueError:
        raise ValueError(f"Symbol '{current_symbol}' not found in the source list.")

    # Convert to the target symbol
    if to_kraken:
        return kraken_crypto[symbol_index]
    elif to_robinhood:
        return robinhood_crypto[symbol_index]
    else:
        return coinbase_crypto[symbol_index]

@njit
def format_signals(signals):
    """
    Formats signals to avoid double buys or sells.
    Optimized using NumPy arrays with a loop.
    """
    formatted_signals = np.zeros_like(signals)
    in_position = False

    for i in range(len(signals)):
        if signals[i] == 1 and not in_position:
            formatted_signals[i] = 1
            in_position = True
        elif signals[i] == -1 and in_position:
            formatted_signals[i] = -1
            in_position = False
        # Else, no change; formatted_signals[i] remains 0
        # in_position remains the same

    return formatted_signals

@njit
def calculate_with_sizing_numba(signal, close, percent_to_size):
    n = len(signal)
    new_signal = signal.copy()
    saved_close = 0.0
    tracking = False

    for i in range(n):
        if signal[i] == 1 and not tracking:
            saved_close = close[i]
            tracking = True
        elif tracking:
            target_close = saved_close * (1 + percent_to_size)

            if signal[i] == 0:
                if close[i] >= target_close:
                    new_signal[i] = 1
                    saved_close = close[i]
                elif close[i] <= target_close * (1 - (percent_to_size * 2)):
                    saved_close = close[i]

            if signal[i] == -1:
                tracking = False
                saved_close = 0.0
    return new_signal


def progress_bar_with_eta(progress, data, start_time, socketio=None, symbol=None, start_date=None, end_date=None, socket_invoker="progress_update"):
    total = len(data)
    progress += 1

    elapsed_time = time.time() - start_time  
    avg_time_per_item = elapsed_time / progress if progress > 0 else 0
    eta = avg_time_per_item * (total - progress)

    eta_minutes = int(eta // 60)
    eta_seconds = int(eta % 60)

    percent = int((progress / total) * 100) if total > 0 else 100

    if socketio:
        socketio.emit(socket_invoker, {
            "symbol": symbol,
            "progress": percent,
            "eta": f"{eta_minutes:02d}:{eta_seconds:02d}"
        })

    # ✅ Print everything on one line
    sys.stdout.write(
        f"\r[{symbol}] {percent:3d}% | ETA: {eta_minutes:02d}:{eta_seconds:02d} | Range {progress}/{total} ({start_date} → {end_date})"
    )
    sys.stdout.flush()

    if progress == total:
        sys.stdout.write("\n")


def find_unix(days_ago: int):
    now = dt.datetime.now()
    start = now - dt.timedelta(days=days_ago)
    unix_start_time = int(round(start.timestamp(),0))
    return unix_start_time

def heikin_ashi_transform(dict_df):
    ha_dict = {}

    for symbol, df in dict_df.items():
        ha_df = pd.DataFrame(index=df.index)

        ha_df['close'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4

        ha_df.loc[ha_df.index[0], 'open'] = (df['open'].iloc[0] + df['close'].iloc[0]) / 2

        ha_df['high'] = pd.NA
        ha_df['low'] = pd.NA


        for i in range(1, len(df)):
            # Heikin-Ashi Open: midpoint of previous HA_Open and HA_Close
            ha_df.loc[ha_df.index[i], 'open'] = (ha_df.loc[ha_df.index[i-1], 'open'] + ha_df.loc[ha_df.index[i-1], 'close']) / 2

            # Heikin-Ashi High: maximum of the High, HA_Open, and HA_Close of the current bar
            ha_df.loc[ha_df.index[i], 'high'] = max(df['high'].iloc[i], ha_df.loc[ha_df.index[i], 'open'], ha_df.loc[ha_df.index[i], 'close'])

            # Heikin-Ashi Low: minimum of the Low, HA_Open, and HA_Close of the current bar
            ha_df.loc[ha_df.index[i], 'low'] = min(df['low'].iloc[i], ha_df.loc[ha_df.index[i], 'open'], ha_df.loc[ha_df.index[i], 'close'])

        ha_df['volume'] = df['volume']
        ha_df.dropna(inplace=True)


        ha_dict[symbol] = ha_df

    return ha_dict

def to_df(data_dict: dict):
    if not data_dict:
        print("No data available.")
        return pd.DataFrame()  # Return empty DataFrame if data_dict is empty
    key = next(iter(data_dict))  # gets the first key
    df = pd.DataFrame(data_dict[key])  # converts to df
    if key == 'candles':
        if not df.empty:
            df.columns = ['start', 'low', 'high', 'open', 'close', 'volume']
            df['start'] = pd.to_datetime(df['start'].astype(float), unit='s')
            df = df.rename(columns={'start': 'date'})  # renames the start column to date
            df.loc[:, df.columns != 'date'] = df.loc[:, df.columns != 'date'].apply(pd.to_numeric, errors='coerce')
            df = df.ffill()

        else:
            pass
            #print(f"No candle data available.")
    return df
 

# In utils.py
def convert_resampling_to_granularity(resampling):
    """Convert resampling string to granularity format"""
    # Map resampling formats to granularity formats
    resampling_map = {
        '1m': 'ONE_MINUTE',
        '5m': 'FIVE_MINUTE',
        '15m': 'FIFTEEN_MINUTE',
        '30m': 'THIRTY_MINUTE',
        '1h': 'ONE_HOUR',
        '2h': 'TWO_HOUR',
        '6h': 'SIX_HOUR',
        '1d': 'ONE_DAY'
    }
    
    return resampling_map.get(resampling, 'FIFTEEN_MINUTE')  # Default to 15 minutes

def granularity_to_minutes(granularity: str) -> int:
    """
    Convert granularity string to number of minutes.
    
    Args:
        granularity: Granularity string like 'ONE_HOUR', 'FIVE_MINUTE', etc.
    
    Returns:
        int: Number of minutes in that granularity
    
    Examples:
        >>> granularity_to_minutes('ONE_MINUTE')
        1
        >>> granularity_to_minutes('ONE_HOUR')
        60
        >>> granularity_to_minutes('ONE_DAY')
        1440
    """
    granularity_map = {
        'ONE_MINUTE': 1,
        'FIVE_MINUTE': 5,
        'FIFTEEN_MINUTE': 15,
        'THIRTY_MINUTE': 30,
        'ONE_HOUR': 60,
        'TWO_HOUR': 120,
        'SIX_HOUR': 360,
        'ONE_DAY': 1440,  # 24 * 60
    }
    
    # Try exact match first
    if granularity in granularity_map:
        return granularity_map[granularity]
    
    # Try uppercase version
    granularity_upper = granularity.upper()
    if granularity_upper in granularity_map:
        return granularity_map[granularity_upper]
    
    # Try with underscores replaced
    granularity_cleaned = granularity.replace('-', '_').upper()
    if granularity_cleaned in granularity_map:
        return granularity_map[granularity_cleaned]
    
    # Default to 15 minutes if not found
    logging.warning(f"Unknown granularity '{granularity}', defaulting to 15 minutes")
    return 15


def minutes_to_granularity(minutes: int) -> str:
    """
    Convert minutes to granularity string.
    
    Args:
        minutes: Number of minutes
    
    Returns:
        str: Granularity string
    
    Examples:
        >>> minutes_to_granularity(1)
        'ONE_MINUTE'
        >>> minutes_to_granularity(60)
        'ONE_HOUR'
    """
    minutes_map = {
        1: 'ONE_MINUTE',
        5: 'FIVE_MINUTE',
        15: 'FIFTEEN_MINUTE',
        30: 'THIRTY_MINUTE',
        60: 'ONE_HOUR',
        120: 'TWO_HOUR',
        360: 'SIX_HOUR',
        1440: 'ONE_DAY',
    }
    
    return minutes_map.get(minutes, 'FIFTEEN_MINUTE')


def get_candles_per_day(granularity: str) -> int:
    """
    Get the number of candles per day for a given granularity.
    
    Args:
        granularity: Granularity string
    
    Returns:
        int: Number of candles in a 24-hour period
    
    Examples:
        >>> get_candles_per_day('ONE_MINUTE')
        1440
        >>> get_candles_per_day('ONE_HOUR')
        24
    """
    minutes_per_candle = granularity_to_minutes(granularity)
    return 1440 // minutes_per_candle