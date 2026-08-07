# mypy: disable-error-code=import-untyped
# pylint: disable=C0114

import datetime as dt
import logging
import os
import sqlite3 as sql
import time

import pandas as pd
from coinbase.rest import RESTClient
from dotenv import load_dotenv
from requests.exceptions import RequestException

import core.db_manipulation as database_interaction
import core.utils.utils as utils
from core.config.constants import COINBASE_SYMBOLS

logger = logging.getLogger(__name__)


class Coinbase_Wrapper():
    def __init__(self, socketio=None):
        load_dotenv(override=True)

        self.socketio = socketio

        self.db_path = os.getenv('DATABASE_PATH', 'database')
        self.api_key = os.getenv('API_KEY_COINBASE')
        self.api_secret = os.getenv('API_PRIVATE_KEY_COINBASE')

        logger.debug("Database path: %s", self.db_path)

        # Create a client - use direct API access if keys are not available
        if self.api_key and self.api_secret:
            self.client = RESTClient(api_key=self.api_key, api_secret=self.api_secret)
            logger.info("Coinbase client initialized with API credentials")
        else:
            logger.warning("API keys not set, using unauthenticated client")
            self.client = RESTClient()

        self.coinbase_robin_crypto = COINBASE_SYMBOLS

        # Create database directory if it doesn't exist
        if not os.path.exists(self.db_path):
            os.makedirs(self.db_path)
            logger.info("Created database directory: %s", self.db_path)

    
    def _get_unix_times(self, granularity: str, days: int = 1):
        # Mapping each timeframe to its equivalent seconds value
        timeframe_seconds = {
            'ONE_MINUTE': 60,
            'FIVE_MINUTE': 300,
            'FIFTEEN_MINUTE': 900,
            'THIRTY_MINUTE': 1800,
            'ONE_HOUR': 3600,
            'TWO_HOUR': 7200,
            'SIX_HOUR': 21600,
            'ONE_DAY': 86400
        }

        # Check if the granularity provided is valid
        if granularity not in timeframe_seconds:
            raise ValueError(f"Invalid granularity '{granularity}'. Must be one of {list(timeframe_seconds.keys())}")

        # Get the current timestamp
        now = int(dt.datetime.now().timestamp())
        limit = 350  # Max number of candles we can fetch
        granularity_seconds = timeframe_seconds[granularity]  # Get the seconds per timeframe unit

        # Calculate max time range for the given granularity
        max_time_range_seconds = limit * granularity_seconds

        # If days are specified, we need to generate pairs of (now, timestamp_max_range) until the number of days is covered
        if days:
            results = []
            seconds_in_day = 86400  # 1 day in seconds
            total_seconds_to_cover = days * seconds_in_day
            remaining_seconds = total_seconds_to_cover

            # Loop until we cover the requested number of days
            while remaining_seconds > 0:
                # Calculate how much time we can cover in this iteration
                current_time_range_seconds = min(max_time_range_seconds, remaining_seconds)

                # Calculate the new timestamp range
                timestamp_max_range = now - current_time_range_seconds

                # Append the pair (timestamp_max_range, now) to the results
                results.append((timestamp_max_range, now))

                # Update 'now' and the remaining seconds
                now = timestamp_max_range
                remaining_seconds -= current_time_range_seconds  # Corrected decrement

            return results[::-1]

        # If no days are specified, return a single pair of (now - max_time_range_seconds, now)
        timestamp_max_range = now - max_time_range_seconds
        return [(timestamp_max_range, now)]


    def _get_data_from_db(self, symbol, granularity):
        """Retrieve existing data for a symbol from the database."""
        conn = sql.connect(f'{self.db_path}/{granularity}.db')
        print(f"Connected to database: {self.db_path}/{granularity}.db to fetch data for {symbol}")
        cursor = conn.cursor()
        symbol_for_table = symbol.replace('-', '_')
        print(f"Looking for tables matching: {symbol_for_table}_%")
        # Get the list of tables that contain the symbol
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE ?", (f'{symbol_for_table}_%',))
        tables = cursor.fetchall()
        combined_df = pd.DataFrame()
        for table in tables:
            table_name = table[0]
            data = pd.read_sql_query(f'SELECT * FROM "{table_name}"', conn)
            #print(data.head())
            data['date'] = pd.to_datetime(data['date'])
            data.set_index('date', inplace=True)
            combined_df = pd.concat([combined_df, data])
        conn.close()
        if not combined_df.empty:
            combined_df = combined_df.sort_index()
        return combined_df

    def _fetch_data(self, symbol, start_unix, end_unix, granularity):
        # max_retries = 4
        
        # Convert Unix timestamps to readable dates for better debugging
        # start_date = dt.datetime.fromtimestamp(start_unix)
        # end_date = dt.datetime.fromtimestamp(end_unix)
        # print(f"Attempting to fetch {symbol} data from {start_date} to {end_date}")
        
        for attempt in range(10):
            try:
                response = self.client.get_candles(
                    product_id=symbol,
                    start=str(start_unix),
                    end=str(end_unix),
                    granularity=granularity
                )
                
                # Debug the response structure
                # print(f"Response type: {type(response)}")
                # if hasattr(response, 'candles'):
                #     print(f"Number of candles: {len(response.candles)}")
                #     if response.candles:
                        # Print the first candle to see its structure
                        # print(f"First candle structure: {type(response.candles[0])}")
                        # print(f"First candle data: {response.candles[0]}")
                # else:
                #     print("Response has no 'candles' attribute")
                #     print(f"Response attributes: {dir(response)}")
                
                # Now let's create a DataFrame directly from the response
                if hasattr(response, 'candles') and response.candles:
                    # Create a list of dictionaries from the candles
                    candle_data = []
                    for candle in response.candles:
                        # Extract data from the candle object - adjust this based on the actual structure
                        candle_dict = {
                            'start': getattr(candle, 'start', None),
                            'low': getattr(candle, 'low', None),
                            'high': getattr(candle, 'high', None),
                            'open': getattr(candle, 'open', None),
                            'close': getattr(candle, 'close', None),
                            'volume': getattr(candle, 'volume', None)
                        }
                        candle_data.append(candle_dict)
                    
                    # Create DataFrame directly
                    df = pd.DataFrame(candle_data)
                    
                    if not df.empty:
                        # Process the date column
                        df['start'] = pd.to_datetime(df['start'].astype(float), unit='s')
                        df = df.rename(columns={'start': 'date'})
                        
                        # Convert numeric columns
                        for col in ['low', 'high', 'open', 'close', 'volume']:
                            df[col] = pd.to_numeric(df[col], errors='coerce')
                        
                        # Fill forward any missing values
                        df = df.ffill()
                        
                        # print(f"Successfully created DataFrame with {len(df)} rows")
                        return df
                    else:
                        print(f"No data found for {symbol} in time range")
                        return pd.DataFrame()
                else:
                    print(f"No valid candles data found for {symbol}")
                    return pd.DataFrame()
                
            except RequestException as e:
                print(f"RequestException: {e}")
            
            except Exception as e:
                print(f"Unexpected error fetching data for {symbol}: {e}")
                print(f"Error type: {type(e)}")
                import traceback
                traceback.print_exc()
                return pd.DataFrame()


    def _get_missing_unix_range(self, desired_start_unix, desired_end_unix, existing_start_unix, existing_end_unix):
        """Determine missing unix time ranges not covered by existing data."""
        missing_ranges = []

        # If desired range is entirely before existing data
        if desired_end_unix < existing_start_unix:
            missing_ranges.append((desired_start_unix, desired_end_unix))

        # If desired range is entirely after existing data
        elif desired_start_unix > existing_end_unix:
            missing_ranges.append((desired_start_unix, desired_end_unix))

        else:
            # Missing range before existing data
            if desired_start_unix < existing_start_unix:
                missing_ranges.append((desired_start_unix, existing_start_unix - 1))

            # Missing range after existing data
            if desired_end_unix > existing_end_unix:
                missing_ranges.append((existing_end_unix + 1, desired_end_unix))

        return missing_ranges

    def get_candles_for_db(self, symbols: list, granularity: str, days: int = 1, callback=None, socketio=None):
        """
        Optimized version with better memory management and batch processing.
        """
        if not symbols:
            print("No symbols provided.")
            return
            
        # Make sure database directory exists
        if not os.path.exists(self.db_path):
            os.makedirs(self.db_path)
            print(f"Created database directory: {self.db_path}")
            
        # Generate time ranges to fetch
        timestamps = self._get_unix_times(granularity, days=days)
        print(f"Generated {len(timestamps)} time ranges to fetch")
        
        # Process symbols in batches to reduce memory usage
        BATCH_SIZE = 3  # Process 3 symbols at a time
        
        for batch_start in range(0, len(symbols), BATCH_SIZE):
            batch_symbols = symbols[batch_start:batch_start + BATCH_SIZE]
            combined_data_batch = {}
            
            for symbol in batch_symbols:
                if callback:
                    callback(f"..getting data for {symbol}")
                if socketio:
                    socketio.emit("log_update", {"message": f"Fetching data for {symbol}"})
                print(f"\nFetching data for {symbol}")
                
                # Get existing data from database
                existing_data = self._get_data_from_db(symbol, granularity)
                
                if not existing_data.empty:
                    print(f"Found existing data for {symbol} with {len(existing_data)} rows")
                    existing_start_unix = int(existing_data.index.min().timestamp())
                    existing_end_unix = int(existing_data.index.max().timestamp())
                else:
                    print(f"No existing data found for {symbol}")
                    existing_start_unix = None
                    existing_end_unix = None

                # Determine which time ranges we need to fetch
                missing_date_ranges = []
                for desired_start_unix, desired_end_unix in timestamps:
                    if existing_start_unix is not None and existing_end_unix is not None:
                        missing_ranges = self._get_missing_unix_range(
                            desired_start_unix, desired_end_unix, existing_start_unix, existing_end_unix
                        )
                    else:
                        missing_ranges = [(desired_start_unix, desired_end_unix)]
                    missing_date_ranges.extend(missing_ranges)

                if not missing_date_ranges:
                    print(f"All data for {symbol} is already up to date.")
                    if socketio:
                        socketio.emit("log_update", {"message": f"All data for {symbol} is already up to date."})
                    continue

                print(f"Need to fetch {len(missing_date_ranges)} time ranges for {symbol}")
                
                # Fetch the missing data with rate limiting
                new_data_frames = []
                start_time = time.time()

                # in get_candles_for_db, replace the silent loop with:
                for i, (start_unix, end_unix) in enumerate(missing_date_ranges):
                    df = self._fetch_data(symbol, start_unix, end_unix, granularity)
                    if not df.empty:
                        new_data_frames.append(df)
                    if i % 100 == 0:
                        pct = (i / len(missing_date_ranges)) * 100
                        eta = (time.time() - start_time) / max(i, 1) * (len(missing_date_ranges) - i)
                        print(f"\r  [{symbol}] {i}/{len(missing_date_ranges)} ({pct:.0f}%) ETA: {eta/60:.1f}min", end="", flush=True)
                    time.sleep(0.1)

                # Process the fetched data
                if new_data_frames:
                    # Concatenate all new data at once
                    combined_new_df = pd.concat(new_data_frames, ignore_index=True)
                    
                    # Sort and clean data
                    combined_new_df = combined_new_df.sort_values(by="date", ascending=True).reset_index(drop=True)
                    columns_to_convert = ['low', 'high', 'open', 'close', 'volume']
                    for col in columns_to_convert:
                        combined_new_df[col] = pd.to_numeric(combined_new_df[col], errors='coerce')
                    
                    # Handle NaN values
                    if combined_new_df.isna().any().any():
                        combined_new_df = combined_new_df.interpolate(method='linear')
                    
                    combined_new_df.set_index("date", inplace=True)
                    combined_new_df = combined_new_df[~combined_new_df.index.duplicated(keep="first")]
                    
                    # Merge with existing data if available
                    if not existing_data.empty:
                        final_df = pd.concat([existing_data, combined_new_df])
                        final_df = final_df[~final_df.index.duplicated(keep="last")]
                        final_df = final_df.sort_index()
                    else:
                        final_df = combined_new_df
                    
                    combined_data_batch[symbol] = final_df
                    print(f"Prepared {len(final_df)} rows of data for {symbol}")

            # Save batch to database
            if combined_data_batch:
                print(f"Saving batch of {len(combined_data_batch)} symbols to database...")
                if socketio:
                    socketio.emit("log_update", {"message": f"Saving batch to database..."})
                
                database_interaction.export_historical_to_db(combined_data_batch, granularity=granularity)
                print("Batch saved successfully")
                
                # Clear memory
                del combined_data_batch

        # Resample data in the database to create higher timeframes
        print("\nResampling data to higher timeframes...")
        database_interaction.resample_dataframe_from_db(granularity=granularity, callback=callback, socketio=self.socketio)
        print("Resampling completed.")
        if socketio:
            socketio.emit("log_update", {"message": "Resampling database completed."})


    def _get_existing_data(self, symbol: str, granularity: str):
        """Retrieve existing data from the database and get its date range."""
        existing_data = self._get_data_from_db(symbol, granularity)
        if not existing_data.empty:
            existing_start_unix = int(existing_data.index.min().timestamp())
            existing_end_unix = int(existing_data.index.max().timestamp())
        else:
            existing_start_unix = None
            existing_end_unix = None
        return existing_data, existing_start_unix, existing_end_unix

    def _determine_missing_date_ranges(self, timestamps, existing_start_unix, existing_end_unix, fetch_older_data):
        """Determine which date ranges are missing from the existing data."""
        missing_date_ranges = []
        for desired_start_unix, desired_end_unix in timestamps:
            if existing_start_unix is not None and existing_end_unix is not None:
                missing_ranges = self._get_missing_unix_range(
                    desired_start_unix,
                    desired_end_unix,
                    existing_start_unix,
                    existing_end_unix
                )
            else:
                missing_ranges = [(desired_start_unix, desired_end_unix)]
            missing_date_ranges.extend(missing_ranges)
        return missing_date_ranges

    def _fetch_missing_data(self, symbol: str, missing_date_ranges: list, granularity: str):
        """Fetch data for the missing date ranges."""
        combined_df = pd.DataFrame()
        data_found = False
        start_time = time.time()
        for i, (start_unix, end_unix) in enumerate(missing_date_ranges):
            df = self._fetch_data(symbol, start_unix, end_unix, granularity)
            if not df.empty:
                data_found = True
                combined_df = pd.concat([combined_df, df], ignore_index=True)
            utils.progress_bar_with_eta(
                progress=i,
                data=missing_date_ranges,
                start_time=start_time)
        if data_found:
            return combined_df
        else:
            return pd.DataFrame()

    def _combine_and_process_data(self, existing_data: pd.DataFrame, new_data: pd.DataFrame):
        """Combine existing and new data, sort, clean, and remove duplicates."""
        if not new_data.empty:
            if not existing_data.empty:
                combined_df = pd.concat([new_data, existing_data.reset_index()], ignore_index=True)
            else:
                combined_df = new_data
            sorted_df = combined_df.sort_values(by='date', ascending=True).reset_index(drop=True)
            columns_to_convert = ['low', 'high', 'open', 'close', 'volume']
            for col in columns_to_convert:
                sorted_df[col] = pd.to_numeric(sorted_df[col], errors='coerce')
            sorted_df.set_index('date', inplace=True)
            # Remove duplicates based on index
            sorted_df = sorted_df[~sorted_df.index.duplicated(keep='first')]
            return sorted_df
        else:
            return existing_data

    def _export_data_to_db(self, combined_data: dict, granularity: str):
        """Export the combined data to the database."""
        database_interaction.export_historical_to_db(combined_data, granularity=granularity)

    def _resample_data_in_db(self, granularity: str):
        """Resample data in the database."""
        database_interaction.resample_dataframe_from_db(granularity=granularity)

    def get_basic_candles(self, symbols:list,timestamps,granularity):
        combined_data = {}
        for symbol in symbols:
            combined_df = pd.DataFrame()
            for start, end in timestamps:
                df = self._fetch_data(symbol, start, end, granularity)

                combined_df = pd.concat([combined_df, df])

            combined_df = combined_df.sort_values(by='date', ascending=True).reset_index(drop=True)
            columns_to_convert = ['low', 'high', 'open', 'close', 'volume']

            for col in columns_to_convert:
                combined_df[col] = pd.to_numeric(combined_df[col], errors='coerce')

            combined_df.set_index('date', inplace=True)
            combined_data[symbol] = combined_df
        return combined_data
                
def debug_times():
    timestamps = coinbase._get_unix_times('ONE_MINUTE', days=10)
    print(f"Number of time ranges: {len(timestamps)}")
    for i, (start, end) in enumerate(timestamps[:3]):
        start_dt = dt.datetime.fromtimestamp(start)
        end_dt = dt.datetime.fromtimestamp(end)
        print(f"Range {i}: {start_dt} to {end_dt} (duration: {(end_dt - start_dt).total_seconds()/3600} hours)")

    if timestamps:
        overall_start = dt.datetime.fromtimestamp(timestamps[0][0])
        overall_end = dt.datetime.fromtimestamp(timestamps[-1][1])
        print(f"Total span: {overall_start} to {overall_end} ({(overall_end - overall_start).days} days)")


if __name__ == "__main__":
    coinbase = Coinbase_Wrapper()
    debug_times()
    granularity = 'ONE_MINUTE'
    coinbase.get_candles_for_db(
        symbols=["BTC-USD", "ETH-USD"],
        granularity=granularity,
        days=720
    )