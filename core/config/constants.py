# List of trading symbols for testing
COINBASE_SYMBOLS = [
    'BTC-USD', 'ETH-USD', 'DOGE-USD', 'SHIB-USD', 'AVAX-USD',
    'BCH-USD', 'LINK-USD', 'UNI-USD', 'LTC-USD', 'XLM-USD',
    'ETC-USD', 'AAVE-USD', 'XTZ-USD', 'COMP-USD'
]

ROBIN_SYMBOLS = [
    'BTC', 'ETH', 'DOGE', 'SHIB', 'AVAX', 'BCH',
    'LINK', 'UNI', 'LTC', 'XLM', 'ETC', 'AAVE',
    'XTZ', 'COMP']

KRAKEN_SYMBOLS = [
    'XXBTZUSD', 'XETHZUSD', 'XDGUSD', 'SHIBUSD',
    'AVAXUSD', 'BCHUSD', 'LINKUSD', 'UNIUSD', 
    'XLTCZUSD', 'XXLMZUSD', 'XETCZUSD', 'AAVEUSD',
    'XTZUSD', 'COMPUSD']

# Common timeframes for backtesting
TIMEFRAMES = [
    'ONE_MINUTE', 'FIVE_MINUTE', 'FIFTEEN_MINUTE', 'THIRTY_MINUTE',
    'ONE_HOUR', 'TWO_HOUR', 'SIX_HOUR', 'ONE_DAY'
]

# Map each granularity to the pandas offset alias used to set the
# frequency on OHLCV indexes and vectorbt portfolios.
GRANULARITY_TO_FREQ: dict[str, str] = {
    'ONE_MINUTE':     '1min',
    'FIVE_MINUTE':    '5min',
    'FIFTEEN_MINUTE': '15min',
    'THIRTY_MINUTE':  '30min',
    'ONE_HOUR':       '1h',
    'TWO_HOUR':       '2h',
    'SIX_HOUR':       '6h',
    'ONE_DAY':        '1D',
}

# Fallback when a granularity is not recognised.
DEFAULT_FREQ: str = '1h'

# Fallback parameters per strategy class, used when no optimisation
# results exist yet. Each tuple unpacks positionally into that
# strategy's ``custom_indicator()`` signature.
STRATEGY_DEFAULT_PARAMS: dict[str, tuple] = {
    # rsi_window, buy_threshold, sell_threshold, adx_buy_threshold, adx_time_period
    'RSI_ADX':   (14, 40, 60, 23, 20),
    # rsi_window, buy_threshold, sell_threshold
    'RSI':       (10, 30, 80),
    # window, num_std
    'Bollinger': (20, 2),
    # fast, slow, signal
    'MACD':      (12, 26, 9),
}

# Seconds per candle, keyed by granularity. Used to size history
# requests and to compute purge gaps in walk-forward analysis.
GRANULARITY_TO_SECONDS: dict[str, int] = {
    'ONE_MINUTE':     60,
    'FIVE_MINUTE':    300,
    'FIFTEEN_MINUTE': 900,
    'THIRTY_MINUTE':  1800,
    'ONE_HOUR':       3600,
    'TWO_HOUR':       7200,
    'SIX_HOUR':       21600,
    'ONE_DAY':        86400,
}
