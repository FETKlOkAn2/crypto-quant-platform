"""
core.db_manipulation — unified public API
==========================================

This package replaces the old monolithic ``flexible_db.py``.  All public
functions are re-exported here so that existing call sites only need to
change their import line::

    # OLD
    import core.db_manipulation.flexible_db as database_interaction

    # NEW
    import core.db_manipulation as database_interaction

Every function listed below keeps the same signature and behaviour.
"""

# ── Historical data (read / write / resample) ───────────────────────
from core.db_manipulation.historical_data_repository import HistoricalDataRepository as _HistRepo

# Module-level singleton so callers don't have to instantiate the class.
_hist_repo = _HistRepo(db_type="sqlite")


def get_historical_from_db(granularity, symbols=None, num_days=None,
                           convert=False, db_type="sqlite"):
    """Retrieve OHLCV data — delegates to HistoricalDataRepository."""
    repo = _hist_repo if db_type == "sqlite" else _HistRepo(db_type=db_type)
    # Preserve the old list-default convention
    if symbols is None:
        symbols = []
    return repo.get_historical_from_db(granularity, symbols=symbols,
                                       num_days=num_days, convert=convert)


def export_historical_to_db(data_dict, granularity, db_type="sqlite"):
    """Persist OHLCV DataFrames — delegates to HistoricalDataRepository."""
    repo = _hist_repo if db_type == "sqlite" else _HistRepo(db_type=db_type)
    return repo.export_historical_to_db(data_dict, granularity)


def resample_dataframe_from_db(granularity="ONE_MINUTE", callback=None,
                               socketio=None, db_type="sqlite"):
    """Resample fine-grained data into coarser timeframes."""
    repo = _hist_repo if db_type == "sqlite" else _HistRepo(db_type=db_type)
    return repo.resample_dataframe_from_db(granularity, callback=callback,
                                           socketio=socketio)


# ── Trading / hyper / backtest / optimization ────────────────────────
# ── Re-export for any direct imports of lower-level classes ──────────
from core.db_manipulation.db_connector import (  # noqa: E402
    DatabaseConnector,
    PostgreSQLConnector,
    SQLiteConnector,
)
from core.db_manipulation.db_operations import DatabaseOperations  # noqa: E402
from core.db_manipulation.trading_repository import (  # noqa: E402
    export_backtest_to_db,
    export_hyper_to_db,
    export_optimization_results,
    get_best_params,
    trade_export,
)

__all__ = [
    # Historical data
    "get_historical_from_db",
    "export_historical_to_db",
    "resample_dataframe_from_db",
    # Trading / hyper / backtest
    "trade_export",
    "export_hyper_to_db",
    "get_best_params",
    "export_backtest_to_db",
    "export_optimization_results",
    # Low-level classes
    "DatabaseConnector",
    "SQLiteConnector",
    "PostgreSQLConnector",
    "DatabaseOperations",
]
