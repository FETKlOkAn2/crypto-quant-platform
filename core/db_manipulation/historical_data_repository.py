"""
Historical Data Repository

Handles reading, writing, and resampling of OHLCV (candlestick) market data.
This is the only place in the codebase that should know about granularity
naming conventions and the rows-per-day estimation table.

Usage:
    from core.db_manipulation.historical_data_repository import HistoricalDataRepository

    repo = HistoricalDataRepository(db_type="sqlite")

    # Read
    data = repo.get_historical_from_db("ONE_MINUTE", symbols=["BTC-USD"], num_days=30)

    # Write
    repo.export_historical_to_db(data, granularity="ONE_MINUTE")

    # Resample ONE_MINUTE → all coarser timeframes
    repo.resample_dataframe_from_db(granularity="ONE_MINUTE")
"""

import logging
import time

import pandas as pd

from core.config.db_config import DatabaseConfigFactory
from core.db_manipulation.db_connector import (
    PostgreSQLConnector,
    SQLiteConnector,
)
from core.db_manipulation.db_operations import DatabaseOperations

logger = logging.getLogger(__name__)


def table_name_for(symbol: str, granularity: str) -> str:
    """The table a symbol's OHLCV lands in. Inverse of :func:`symbol_from_table`."""
    return f"{symbol.replace('-', '_')}_{granularity.lower()}"


def symbol_from_table(table: str, granularity: str) -> str | None:
    """Recover the symbol from a table name, or None if it is not this granularity.

    Strips the known granularity suffix rather than guessing where the symbol
    ends. The previous implementation took the first two underscore-separated
    parts, which silently assumed every symbol looks like ``BASE-QUOTE``:

        BTC-USD + ONE_DAY -> BTC_USD_one_day -> "BTC-USD"   correct
        CC      + ONE_DAY -> CC_one_day      -> "CC-one"    wrong

    A single-token symbol was therefore written successfully and then became
    permanently unreachable, because the name it was stored under never
    matched the name it was looked up by. The caller reports "no historical
    data, seed it first" while the rows sit in the database.
    """
    suffix = f"_{granularity.lower()}"
    if not table.endswith(suffix):
        return None
    return table[: -len(suffix)].replace("_", "-")

# How many candles fit in a single calendar day for each granularity.
ROWS_PER_DAY: dict = {
    "ONE_MINUTE": 1440,
    "FIVE_MINUTE": 288,
    "FIFTEEN_MINUTE": 96,
    "THIRTY_MINUTE": 48,
    "ONE_HOUR": 24,
    "TWO_HOUR": 12,
    "SIX_HOUR": 4,
    "ONE_DAY": 1,
}

# Pandas resample rule for each granularity.
RESAMPLE_RULES: dict = {
    "FIVE_MINUTE": "5min",
    "FIFTEEN_MINUTE": "15min",
    "THIRTY_MINUTE": "30min",
    "ONE_HOUR": "1h",
    "TWO_HOUR": "2h",
    "SIX_HOUR": "6h",
    "ONE_DAY": "1d",
}


class HistoricalDataRepository:
    """Handles historical OHLCV trading data stored in per-granularity databases."""

    def __init__(self, db_type: str = "sqlite"):
        """
        Args:
            db_type: One of 'sqlite', 'mssql', 'postgresql'.
        """
        self.db_type = db_type.lower()

    # ------------------------------------------------------------------
    # Internal factory
    # ------------------------------------------------------------------

    def _get_db_operations(self, granularity: str) -> DatabaseOperations:
        """
        Build a DatabaseOperations instance connected to the database that
        stores data for the given granularity.

        SQLite uses one file per granularity (e.g. ONE_MINUTE.db).
        MSSQL / PostgreSQL use one catalog/database with the granularity name.
        """
        db_name = f"{granularity}.db" if self.db_type == "sqlite" else granularity

        if self.db_type == "sqlite":
            config = DatabaseConfigFactory.get_sqlite_config(db_name)
            connector = SQLiteConnector(config)
        elif self.db_type == "mssql":
            raise ValueError(
                "MSSQL support was removed. Use db_type='sqlite' (default) "
                "or 'postgresql'."
            )
        elif self.db_type == "postgresql":
            config = DatabaseConfigFactory.get_postgresql_config(db_name)
            connector = PostgreSQLConnector(config)
        else:
            raise ValueError(f"Unsupported db_type: {self.db_type}")

        return DatabaseOperations(connector)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_historical_from_db(
        self,
        granularity: str,
        symbols: list = None,
        num_days: int = None,
        convert: bool = False,
    ) -> dict:
        """
        Retrieve OHLCV data from the database.

        Args:
            granularity: Database / granularity name (e.g. 'ONE_MINUTE').
            symbols: List of symbol strings to retrieve.  Empty / None → all.
            num_days: If set, only return data from the most recent N days.
            convert: If True, attempt to convert symbols via utils.convert_symbols.

        Returns:
            Dict mapping clean symbol names to DataFrames indexed by datetime.
        """
        if symbols is None:
            symbols = []

        original_symbols = symbols

        if convert:
            try:
                import utils
                symbols = utils.convert_symbols(lone_symbol=symbols)
            except ImportError:
                logger.warning("utils module not found, skipping symbol conversion")
            except Exception as exc:
                logger.warning("Error converting symbols: %s", exc)

        db = self._get_db_operations(granularity)

        try:
            tables = db.get_table_names()
            if not tables:
                logger.warning("No tables found in %s", granularity)
                return {}

            logger.info("Found %d tables in %s", len(tables), granularity)

            # Filter to the requested symbols
            tables_to_process = []
            for table in tables:
                # Table names look like  BTC_USD_one_minute  →  clean = 'BTC-USD'
                clean_name = symbol_from_table(table, granularity)
                if clean_name is None:
                    logger.debug(
                        "Skipping %s: not a %s table", table, granularity
                    )
                    continue
                if not symbols or clean_name in symbols:
                    tables_to_process.append((table, clean_name))

            if not tables_to_process:
                logger.warning("No matching tables for symbols: %s", symbols)
                return {}

            logger.info("Processing %d tables", len(tables_to_process))

            tables_data = {}
            for table, clean_name in tables_to_process:
                try:
                    data = self._fetch_table(db, table, granularity, num_days)
                    if data is None:
                        continue

                    key = original_symbols if (convert and original_symbols) else clean_name
                    tables_data[key] = data

                except Exception as exc:
                    logger.error("Error processing table %s: %s", table, exc)

            if not tables_data:
                logger.warning("No data found for %s in %s", symbols, granularity)
            else:
                for sym, df in tables_data.items():
                    logger.info("Retrieved %d rows for %s", len(df), sym)

            return tables_data

        except Exception as exc:
            logger.error("Error in get_historical_from_db: %s", exc)
            return {}
        finally:
            try:
                db.close()
            except Exception:
                pass

    def _fetch_table(
        self,
        db: DatabaseOperations,
        table: str,
        granularity: str,
        num_days: int = None,
    ) -> pd.DataFrame | None:
        """
        Fetch a single table, apply an optional row limit, parse the date
        column, and filter to the requested date window.

        Returns a datetime-indexed DataFrame, or None if the table is empty
        or the date column cannot be parsed.
        """
        # Build a DB-type-appropriate SELECT with optional pre-filter LIMIT/TOP
        if self.db_type == "mssql":
            quote_open, quote_close = "[", "]"
        else:
            quote_open, quote_close = '"', '"'

        if num_days is not None:
            estimated_rows = ROWS_PER_DAY.get(granularity.upper(), 1440) * num_days * 2
            if self.db_type == "mssql":
                query = (
                    f"SELECT TOP {estimated_rows} * "
                    f"FROM {quote_open}{table}{quote_close} ORDER BY date DESC"
                )
            else:
                query = (
                    f"SELECT * FROM {quote_open}{table}{quote_close} "
                    f"ORDER BY date DESC LIMIT {estimated_rows}"
                )
        else:
            query = (
                f"SELECT * FROM {quote_open}{table}{quote_close} ORDER BY date DESC"
            )

        data = db.read_sql_query(query)
        if data.empty:
            logger.warning("Table %s is empty", table)
            return None

        logger.info("Retrieved %d rows from %s", len(data), table)

        # Locate and parse the date column
        date_col = self._find_date_column(data)
        if date_col:
            data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
            data = data.dropna(subset=[date_col])
            data = data.set_index(date_col)
        else:
            if not isinstance(data.index, pd.DatetimeIndex):
                logger.warning(
                    "No date column in %s — attempting to parse index", table
                )
                try:
                    data.index = pd.to_datetime(data.index, errors="coerce")
                    data = data.dropna()
                except Exception as exc:
                    logger.error(
                        "Could not convert index to datetime for %s: %s", table, exc
                    )
                    return None

        data = data.sort_index()

        # Apply precise date window after loading
        if num_days is not None:
            cutoff = data.index.max() - pd.Timedelta(days=num_days)
            data = data.loc[data.index >= cutoff]
            logger.info(
                "Filtered to last %d days → %d rows remain", num_days, len(data)
            )

        return data

    @staticmethod
    def _find_date_column(df: pd.DataFrame) -> str | None:
        """Return the first column whose name matches a known date-column pattern."""
        candidates = ["date", "timestamp", "datetime", "time"]
        lower_cols = {c.lower(): c for c in df.columns}
        for candidate in candidates:
            if candidate in lower_cols:
                return lower_cols[candidate]
        return None

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def export_historical_to_db(self, data_dict: dict, granularity: str):
        """
        Persist a dict of OHLCV DataFrames to the database.

        Args:
            data_dict: {symbol: DataFrame} mapping.
            granularity: Target granularity / database name.
        """
        db = self._get_db_operations(granularity)
        try:
            for symbol, df in data_dict.items():
                if df.empty:
                    logger.warning("Skipping empty DataFrame for %s", symbol)
                    continue

                table_name = table_name_for(symbol, granularity)
                try:
                    db.to_sql(df, table_name, if_exists="replace", index=True)
                    logger.info(
                        "Exported %d rows for %s → %s", len(df), symbol, table_name
                    )
                except Exception as exc:
                    logger.error("Error exporting %s: %s", symbol, exc)

        except Exception as exc:
            logger.error("Error in export_historical_to_db: %s", exc)
            raise
        finally:
            try:
                db.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Resample
    # ------------------------------------------------------------------

    def resample_dataframe_from_db(
        self,
        granularity: str = "ONE_MINUTE",
        callback=None,
        socketio=None,
    ):
        """
        Read the source granularity and write resampled versions of every
        coarser timeframe defined in RESAMPLE_RULES.

        Args:
            granularity: The fine-grained source (default 'ONE_MINUTE').
            callback: Optional callable(message) for progress updates.
            socketio: Optional SocketIO instance for real-time progress events.
        """
        if callback:
            callback("...Resampling Database")
        print("\n...Resampling Database")

        source_data = self.get_historical_from_db(granularity=granularity)
        if not source_data:
            logger.warning("No source data found for granularity %s", granularity)
            return

        start_time = time.time()

        for i, (target_granularity, rule) in enumerate(RESAMPLE_RULES.items()):
            resampled: dict = {}

            for symbol, df in source_data.items():
                print(f"  Resampling {symbol} → {target_granularity} ({len(df)} rows)")
                df = df.sort_index()

                df_resampled = df.resample(rule).agg(
                    {
                        "open": "first",
                        "high": "max",
                        "low": "min",
                        "close": "last",
                        "volume": "sum",
                    }
                )
                df_resampled.dropna(inplace=True)
                resampled[symbol] = df_resampled

            self.export_historical_to_db(resampled, granularity=target_granularity)

            try:
                import utils
                utils.progress_bar_with_eta(
                    i,
                    data=RESAMPLE_RULES.keys(),
                    start_time=start_time,
                    socketio=socketio,
                    symbol=target_granularity,
                    socket_invoker="resampling_progress",
                )
            except ImportError:
                print(
                    f"  Completed {target_granularity} "
                    f"({i + 1}/{len(RESAMPLE_RULES)})"
                )