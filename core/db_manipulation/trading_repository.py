"""
Trading Repository

High-level functions for persisting trade logs, hyperparameter results,
backtest statistics, and optimization outputs.  Each function creates its
own short-lived DatabaseOperations instance so callers don't need to manage
connections.

Usage:
    from core.db_manipulation.trading_repository import trade_export, get_best_params

    trade_export(order_response, balance=1234.56)
    params = get_best_params(strategy_obj)
"""

import logging

import pandas as pd

from core.config.constants import STRATEGY_DEFAULT_PARAMS
from core.config.db_config import DatabaseConfigFactory
from core.db_manipulation.db_connector import (
    PostgreSQLConnector,
    SQLiteConnector,
)
from core.db_manipulation.db_operations import DatabaseOperations

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Internal helper
# ------------------------------------------------------------------

def _get_db_operations(db_name: str, db_type: str = "sqlite") -> DatabaseOperations:
    """
    Build a DatabaseOperations connected to *db_name*.

    SQLite databases are stored as ``database/<db_name>``; for MSSQL /
    PostgreSQL the name is interpreted as the catalog / database name.
    """
    db_type = db_type.lower()

    if db_type == "sqlite":
        config = DatabaseConfigFactory.get_sqlite_config(db_name)
        connector = SQLiteConnector(config)
    elif db_type == "mssql":
        raise ValueError(
            "MSSQL support was removed. Use db_type='sqlite' (default) "
            "or 'postgresql'."
        )
    elif db_type == "postgresql":
        config = DatabaseConfigFactory.get_postgresql_config(db_name)
        connector = PostgreSQLConnector(config)
    else:
        raise ValueError(f"Unsupported db_type: {db_type}")

    return DatabaseOperations(connector)


# ------------------------------------------------------------------
# Trade export
# ------------------------------------------------------------------

def trade_export(order_response, balance=None, db_type="sqlite"):
    """
    Export a completed trade (buy or sell order) to the trades database.

    Args:
        order_response: The JSON response dict from the exchange API
                        (e.g. Kraken's AddOrder response).
        balance: Current account balance after the trade (optional).
        db_type: Database type ('sqlite', 'mssql', 'postgresql')
    """
    db_file = "trades.db" if db_type == "sqlite" else "trades"
    db = _get_db_operations(db_file, db_type)

    try:
        result = order_response.get('result', {})
        error = order_response.get('error', [])

        txid_list = result.get('txid', [])
        txid = txid_list[0] if txid_list else 'unknown'

        descr = result.get('descr', {})
        order_description = descr.get('order', '') if isinstance(descr, dict) else str(descr)

        parts = order_description.split() if order_description else []
        order_type = parts[0] if len(parts) > 0 else 'unknown'
        volume = parts[1] if len(parts) > 1 else '0'
        symbol = parts[2] if len(parts) > 2 else 'unknown'
        price = parts[-1] if len(parts) > 4 else '0'

        trade_data = pd.DataFrame([{
            'txid': txid,
            'order_type': order_type,
            'symbol': symbol,
            'volume': float(volume) if volume.replace('.', '', 1).isdigit() else 0,
            'price': float(price) if price.replace('.', '', 1).isdigit() else 0,
            'order_description': order_description,
            'balance_after': float(balance) if balance is not None else None,
            'errors': str(error) if error else None,
            'timestamp': pd.Timestamp.now(),
            'raw_response': str(order_response)
        }])

        db.to_sql(trade_data, 'trade_log', if_exists='append', index=False)
        logger.info("Trade exported: %s %s %s @ %s (txid: %s)",
                     order_type, volume, symbol, price, txid)

    except Exception as e:
        logger.error("Error in trade_export: %s", e)
        print(f"Warning: Failed to export trade to database: {e}")
    finally:
        try:
            db.close()
        except Exception:
            pass


# ------------------------------------------------------------------
# Hyperparameter results
# ------------------------------------------------------------------

def _fitted_range(strategy):
    """Return ``(first, last)`` timestamps of the data a strategy was fitted on.

    Returns ``(None, None)`` when the strategy carries no usable index —
    callers treat that as "provenance unknown", which is safer than
    assuming the parameters are fresh.
    """
    df = getattr(strategy, "df", None)
    if df is None or not hasattr(df, "index") or len(df.index) == 0:
        return None, None
    try:
        return pd.Timestamp(df.index[0]), pd.Timestamp(df.index[-1])
    except Exception:
        return None, None


def export_hyper_to_db(strategy, hyper, db_type="sqlite"):
    """
    Export hyperparameter optimization results to the database.

    Stores the full parameter grid with their returns so that
    ``get_best_params`` can later retrieve the best-performing set.

    Args:
        strategy: Strategy object (needs .symbol, .granularity, .__class__.__name__)
        hyper: Hyper object (needs .returns — a pd.Series indexed by param combos,
               and .params — dict of param_name -> array of tested values)
        db_type: Database type ('sqlite', 'mssql', 'postgresql')
    """
    db_file = "hyper_results.db" if db_type == "sqlite" else "hyper_results"
    db = _get_db_operations(db_file, db_type)

    try:
        strategy_name = strategy.__class__.__name__
        symbol = strategy.symbol
        granularity = getattr(strategy, 'granularity', 'Unknown')

        returns = hyper.returns

        if returns is None or (hasattr(returns, '__len__') and len(returns) == 0):
            logger.warning("No returns data to export for %s / %s", symbol, strategy_name)
            return

        if isinstance(returns, pd.Series):
            if isinstance(returns.index, pd.MultiIndex):
                results_df = returns.reset_index()
                results_df.columns = list(results_df.columns[:-1]) + ['total_return']
            else:
                results_df = pd.DataFrame({
                    'param_value': returns.index,
                    'total_return': returns.values
                })
        else:
            results_df = pd.DataFrame({
                'total_return': [float(returns)]
            })

        results_df['strategy'] = strategy_name
        results_df['symbol'] = symbol
        results_df['granularity'] = granularity
        results_df['timestamp'] = pd.Timestamp.now()

        # Record *which data* these parameters were fitted on, not just when
        # the run happened. Without it there is no way to ask for parameters
        # that predate a test period, and every read is a potential leak.
        data_start, data_end = _fitted_range(strategy)
        results_df['data_start'] = data_start
        results_df['data_end'] = data_end

        if hasattr(hyper, 'pf'):
            try:
                stats = hyper.pf.stats(silence_warnings=True)
                if isinstance(stats, pd.Series):
                    results_df['total_trades'] = stats.get('Total Trades', 0)
                elif isinstance(stats, pd.DataFrame):
                    if 'Total Trades' in stats.index:
                        results_df['total_trades'] = stats.loc['Total Trades'].values
                    else:
                        results_df['total_trades'] = 0
            except Exception:
                results_df['total_trades'] = 0

        table_name = f"{strategy_name}_{symbol.replace('-', '_')}_hyper"
        db.to_sql(results_df, table_name, if_exists='append', index=False)
        logger.info(
            "Exported %d hyper results for %s / %s / %s",
            len(results_df), strategy_name, symbol, granularity
        )

    except Exception as e:
        logger.error("Error in export_hyper_to_db: %s", e)
        raise
    finally:
        try:
            db.close()
        except Exception:
            pass


def get_best_params(strategy, df_manager=None, live_trading=False,
                    best_of_all_granularities=False, minimum_trades=1,
                    db_type="sqlite", fitted_before=None):
    """
    Retrieve the best stored hyperparameter set for a strategy/symbol.

    .. warning::
       Without *fitted_before*, this returns the best row **ever written**
       for this strategy and symbol, including parameters fitted on the
       very period you are about to evaluate. Any backtest scored with
       those parameters is in-sample, whatever it is labelled.

       This is the same defect that made the old walk-forward meaningless.
       It is retained here because live trading legitimately wants "the
       best parameters we have found so far" — but a *measurement* must
       pass *fitted_before*, and :func:`core.backtesting.backtest.Backtest.
       run_basic_backtest` now does.

    Args:
        strategy: Strategy object (needs .symbol, .__class__.__name__,
                  and optionally .granularity)
        df_manager: DF_Manager instance (used in live_trading mode to set
                    the granularity on the manager). Can be None.
        live_trading: If True, also writes the winning granularity into
                      df_manager.products_granularity for the symbol.
        best_of_all_granularities: If True, search across all granularities
                                   instead of only the strategy's current one.
        minimum_trades: Minimum number of trades a result must have to qualify.
        db_type: Database type ('sqlite', 'postgresql')
        fitted_before: Only consider parameters fitted on data ending strictly
                       before this timestamp. Rows written before provenance
                       was recorded have a null ``data_end`` and are excluded,
                       because unknown provenance cannot be shown to be safe.

    Returns:
        tuple: Parameter values that can be unpacked directly into
               ``strategy.custom_indicator(close, *params)``.
    """
    db_file = "hyper_results.db" if db_type == "sqlite" else "hyper_results"
    db = _get_db_operations(db_file, db_type)

    try:
        strategy_name = strategy.__class__.__name__
        symbol = strategy.symbol
        granularity = getattr(strategy, 'granularity', None)

        table_name = f"{strategy_name}_{symbol.replace('-', '_')}_hyper"

        if not db.table_exists(table_name):
            logger.warning("Hyper table '%s' does not exist. Returning default params.",
                           table_name)
            return _get_default_params(strategy_name)

        query = f'SELECT * FROM "{table_name}" WHERE 1=1'
        params_dict = {}

        if not best_of_all_granularities and granularity:
            query += " AND granularity = :granularity"
            params_dict['granularity'] = granularity

        if minimum_trades > 0:
            query += " AND COALESCE(total_trades, 0) >= :min_trades"
            params_dict['min_trades'] = minimum_trades

        if fitted_before is not None:
            if 'data_end' not in db.get_column_names(table_name):
                logger.warning(
                    "Table '%s' predates provenance tracking, so no row can be "
                    "shown to have been fitted before %s. Returning defaults "
                    "rather than risking in-sample parameters.",
                    table_name, fitted_before,
                )
                return _get_default_params(strategy_name)
            query += " AND data_end IS NOT NULL AND data_end < :fitted_before"
            # Bound as an ISO string, not a Timestamp: sqlite3 cannot bind a
            # pandas Timestamp and raises InterfaceError. That error was
            # swallowed by the surrounding handler, so the scoping silently
            # returned defaults every time — fail-safe, but useless, and
            # indistinguishable from "no qualifying parameters".
            # pandas writes datetimes to SQLite in this format, so string
            # comparison is also the correct ordering.
            params_dict['fitted_before'] = pd.Timestamp(fitted_before).isoformat(sep=" ")

        query += " ORDER BY total_return DESC LIMIT 1"

        result = db.read_sql_query(query, params_dict if params_dict else None)

        if result.empty:
            logger.warning(
                "No qualifying hyper results for %s / %s (min_trades=%d). "
                "Returning defaults.",
                strategy_name, symbol, minimum_trades
            )
            return _get_default_params(strategy_name)

        row = result.iloc[0]

        if live_trading and df_manager is not None and 'granularity' in row.index:
            best_granularity = row['granularity']
            if hasattr(df_manager, 'products_granularity'):
                df_manager.products_granularity[symbol] = best_granularity
                logger.info("Set %s granularity to %s for live trading",
                            symbol, best_granularity)

        metadata_cols = {
            'strategy', 'symbol', 'granularity', 'timestamp',
            'total_return', 'total_trades', 'param_value',
            'data_start', 'data_end',
        }
        param_cols = [c for c in row.index if c not in metadata_cols]

        if param_cols:
            params = tuple(row[c] for c in param_cols)
        elif 'param_value' in row.index:
            params = (row['param_value'],)
        else:
            logger.warning("Could not extract params from row, returning defaults")
            return _get_default_params(strategy_name)

        logger.info("Best params for %s / %s: %s", strategy_name, symbol, params)
        return params

    except Exception as e:
        # Logged at error level with the traceback: a swallowed failure here
        # is indistinguishable from "no qualifying parameters", which is how
        # a broken query parameter binding went unnoticed.
        logger.error("Error in get_best_params: %s", e, exc_info=True)
        return _get_default_params(strategy.__class__.__name__)
    finally:
        try:
            db.close()
        except Exception:
            pass


def _get_default_params(strategy_name):
    """
    Return sensible default parameters when no hyper results are available.

    These defaults match the default values in each strategy's
    ``custom_indicator()`` signature.
    """
    params = STRATEGY_DEFAULT_PARAMS.get(strategy_name, (14, 30, 70, 25, 14))
    logger.info("Using default params for %s: %s", strategy_name, params)
    return params


# ------------------------------------------------------------------
# Backtest results
# ------------------------------------------------------------------

def export_backtest_to_db(strategy, is_combined=False, db_type="sqlite"):
    """
    Export backtest results (portfolio stats) for a strategy to the database.

    Args:
        strategy: Strategy object with a .portfolio attribute,
                  plus .symbol, .granularity, .__class__.__name__
        is_combined: Whether this is a combined multi-indicator strategy.
        db_type: Database type ('sqlite', 'mssql', 'postgresql')
    """
    db_file = "backtest_results.db" if db_type == "sqlite" else "backtest_results"
    db = _get_db_operations(db_file, db_type)

    try:
        strategy_name = strategy.__class__.__name__
        symbol = getattr(strategy, 'symbol', 'unknown')
        granularity = getattr(strategy, 'granularity', 'Unknown')

        if not hasattr(strategy, 'portfolio') or strategy.portfolio is None:
            logger.warning("Strategy %s has no portfolio. Skipping export.",
                           strategy_name)
            return

        stats = strategy.portfolio.stats(silence_warnings=True)
        if isinstance(stats, pd.Series):
            stats_dict = stats.to_dict()
        else:
            stats_dict = {}

        record = {
            'strategy': strategy_name,
            'symbol': symbol,
            'granularity': granularity,
            'is_combined': is_combined,
            'timestamp': pd.Timestamp.now(),
        }
        for key, value in stats_dict.items():
            clean_key = (key.replace(' ', '_').replace('[', '')
                         .replace(']', '').replace('%', 'pct').lower())
            record[clean_key] = value

        param_attrs = [
            'rsi_window', 'buy_threshold', 'sell_threshold',
            'adx_buy_threshold', 'adx_time_period',
            'fast_window', 'slow_window'
        ]
        for attr in param_attrs:
            if hasattr(strategy, attr):
                record[attr] = getattr(strategy, attr)

        results_df = pd.DataFrame([record])

        table_name = "combined_backtest_results" if is_combined else "backtest_results"
        db.to_sql(results_df, table_name, if_exists='append', index=False)
        logger.info(
            "Exported backtest for %s / %s / %s (combined=%s)",
            strategy_name, symbol, granularity, is_combined
        )

    except Exception as e:
        logger.error("Error in export_backtest_to_db: %s", e)
        raise
    finally:
        try:
            db.close()
        except Exception:
            pass


# ------------------------------------------------------------------
# Walk-forward optimization results
# ------------------------------------------------------------------

def export_optimization_results(results_df, db_type="sqlite"):
    """
    Export walk-forward optimization results DataFrame to the database.

    Args:
        results_df: pd.DataFrame containing optimization results.
        db_type: Database type ('sqlite', 'mssql', 'postgresql')
    """
    db_file = "optimization_results.db" if db_type == "sqlite" else "optimization_results"
    db = _get_db_operations(db_file, db_type)

    try:
        if results_df is None or results_df.empty:
            logger.warning("No optimization results to export.")
            return

        clean_columns = {}
        for col in results_df.columns:
            clean_col = (col.replace(' ', '_').replace('[', '').replace(']', '')
                         .replace('%', 'pct').replace('/', '_').lower())
            clean_columns[col] = clean_col
        results_df = results_df.rename(columns=clean_columns)

        results_df['exported_at'] = pd.Timestamp.now()

        table_name = "optimization_results"
        db.to_sql(results_df, table_name, if_exists='append', index=False)
        logger.info("Exported %d optimization results to database.", len(results_df))

    except Exception as e:
        logger.error("Error in export_optimization_results: %s", e)
        raise
    finally:
        try:
            db.close()
        except Exception:
            pass
