"""
test_parameter_provenance.py -- Stored parameters must not leak forward.
========================================================================

The walk-forward rewrite fixed one instance of this bug. The same defect
survived in two other paths that still read stored parameters:

    run_basic_backtest(best_params=True)   # the default backtest
    LiveTrader.load_strategy_params_for_strategy

``get_best_params`` ran an unscoped ``ORDER BY total_return DESC LIMIT 1``
across every row ever written for a strategy and symbol, so a backtest
could be scored with parameters that had been fitted on the exact period
it was measuring.

The fix has two halves and both are tested here:

1. ``export_hyper_to_db`` records *which data* the parameters were fitted
   on (``data_start`` / ``data_end``), not just when the run happened.
2. ``get_best_params(fitted_before=...)`` refuses anything fitted on data
   that extends into the period being evaluated — including rows written
   before provenance existed, because unknown provenance cannot be shown
   to be safe.
"""

from types import SimpleNamespace

import pandas as pd
import pytest

import core.db_manipulation as database_interaction
from core.db_manipulation.trading_repository import _fitted_range


@pytest.fixture(autouse=True)
def isolated_db(monkeypatch, tmp_path):
    """Point the storage layer at a throwaway directory."""
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path))
    yield tmp_path


def _strategy(name="RSI", symbol="BTC-USD", granularity="ONE_HOUR",
              start="2024-01-01", periods=200):
    """A minimal stand-in carrying the attributes the repository reads.

    The class *name* matters: the hyper table is named after it.
    """
    index = pd.date_range(start, periods=periods, freq="1h")
    strategy = type(name, (), {})()
    strategy.symbol = symbol
    strategy.granularity = granularity
    strategy.df = pd.DataFrame({"close": range(periods)}, index=index)
    return strategy


def _hyper(returns_by_param: dict):
    """A stand-in Hyper carrying a returns Series indexed by parameter value."""
    series = pd.Series(list(returns_by_param.values()),
                       index=list(returns_by_param))
    return SimpleNamespace(returns=series)


def _export(strategy, hyper):
    database_interaction.export_hyper_to_db(strategy=strategy, hyper=hyper)


# ═════════════════════════════════════════════════════════════════
# Provenance is recorded
# ═════════════════════════════════════════════════════════════════

class TestProvenanceIsRecorded:

    def test_fitted_range_reads_the_data_window(self):
        strategy = _strategy(start="2024-03-01", periods=48)
        first, last = _fitted_range(strategy)
        assert first == pd.Timestamp("2024-03-01 00:00")
        assert last == pd.Timestamp("2024-03-02 23:00")

    def test_missing_dataframe_is_unknown_not_assumed(self):
        """Unknown provenance must read as unknown, never as fresh."""
        assert _fitted_range(SimpleNamespace()) == (None, None)
        assert _fitted_range(SimpleNamespace(df=None)) == (None, None)

    def test_export_writes_the_data_window(self, isolated_db):
        strategy = _strategy(start="2024-01-01", periods=100)
        _export(strategy, _hyper({10: 1.0, 14: 2.0}))

        from core.config.db_config import DatabaseConfigFactory
        from core.db_manipulation.db_connector import SQLiteConnector
        from core.db_manipulation.db_operations import DatabaseOperations

        db = DatabaseOperations(SQLiteConnector(
            DatabaseConfigFactory.get_sqlite_config("hyper_results.db")))
        columns = db.get_column_names("RSI_BTC_USD_hyper")
        assert "data_start" in columns
        assert "data_end" in columns

        rows = db.read_sql_query('SELECT * FROM "RSI_BTC_USD_hyper"')
        assert pd.Timestamp(rows["data_end"].iloc[0]) == pd.Timestamp("2024-01-05 03:00")


# ═════════════════════════════════════════════════════════════════
# The leak
# ═════════════════════════════════════════════════════════════════

class TestNoForwardLeak:

    def test_unscoped_read_still_returns_the_global_best(self, isolated_db):
        """Establishes the hazard before testing the guard.

        Live trading legitimately wants the best parameters found so far,
        so this behaviour is retained — but a *measurement* must not use it.
        """
        _export(_strategy(start="2024-06-01"), _hyper({99: 500.0}))
        params = database_interaction.get_best_params(_strategy(), minimum_trades=0)
        assert params, "unscoped read should still find the stored row"

    def test_parameters_fitted_on_the_test_period_are_refused(self, isolated_db):
        """The bug, directly.

        Parameters are fitted on June data; a backtest covering June asks
        for parameters. Returning the June-fitted set would make that
        backtest in-sample while looking out-of-sample.
        """
        _export(_strategy(start="2024-06-01", periods=720), _hyper({99: 500.0}))

        from core.config.constants import STRATEGY_DEFAULT_PARAMS

        params = database_interaction.get_best_params(
            _strategy(), minimum_trades=0,
            fitted_before=pd.Timestamp("2024-06-15"),
        )
        assert params == STRATEGY_DEFAULT_PARAMS["RSI"], (
            "returned parameters fitted on data extending past the cutoff — "
            "this is exactly the forward leak the scoping prevents"
        )

    def test_parameters_fitted_earlier_are_allowed(self, isolated_db):
        """The guard must not be so strict it refuses everything."""
        _export(_strategy(start="2024-01-01", periods=100), _hyper({7: 42.0}))

        from core.config.constants import STRATEGY_DEFAULT_PARAMS

        params = database_interaction.get_best_params(
            _strategy(), minimum_trades=0,
            fitted_before=pd.Timestamp("2024-09-01"),
        )
        assert params != STRATEGY_DEFAULT_PARAMS["RSI"], (
            "refused parameters that were genuinely fitted before the cutoff"
        )

    def test_the_boundary_is_strict(self, isolated_db):
        """Fitted data ending exactly at the cutoff still overlaps."""
        _export(_strategy(start="2024-01-01", periods=100), _hyper({7: 42.0}))
        _, data_end = _fitted_range(_strategy(start="2024-01-01", periods=100))

        from core.config.constants import STRATEGY_DEFAULT_PARAMS

        params = database_interaction.get_best_params(
            _strategy(), minimum_trades=0, fitted_before=data_end,
        )
        assert params == STRATEGY_DEFAULT_PARAMS["RSI"]

    def test_rows_without_provenance_are_refused(self, isolated_db):
        """A table written before provenance tracking cannot be shown safe."""
        from core.config.constants import STRATEGY_DEFAULT_PARAMS
        from core.config.db_config import DatabaseConfigFactory
        from core.db_manipulation.db_connector import SQLiteConnector
        from core.db_manipulation.db_operations import DatabaseOperations

        legacy = pd.DataFrame([{
            "param_value": 7, "total_return": 999.0, "strategy": "RSI",
            "symbol": "BTC-USD", "granularity": "ONE_HOUR",
            "timestamp": pd.Timestamp.now(), "total_trades": 50,
        }])
        db = DatabaseOperations(SQLiteConnector(
            DatabaseConfigFactory.get_sqlite_config("hyper_results.db")))
        db.to_sql(legacy, "RSI_BTC_USD_hyper", if_exists="replace", index=False)

        params = database_interaction.get_best_params(
            _strategy(), minimum_trades=0,
            fitted_before=pd.Timestamp("2030-01-01"),
        )
        assert params == STRATEGY_DEFAULT_PARAMS["RSI"], (
            "used a row whose provenance is unknown; unknown is not safe"
        )

    def test_missing_table_returns_defaults(self, isolated_db):
        from core.config.constants import STRATEGY_DEFAULT_PARAMS
        params = database_interaction.get_best_params(
            _strategy(), fitted_before=pd.Timestamp("2024-01-01"))
        assert params == STRATEGY_DEFAULT_PARAMS["RSI"]


# ═════════════════════════════════════════════════════════════════
# The default backtest path
# ═════════════════════════════════════════════════════════════════

class TestBacktestScopesItsParameters:

    def test_it_passes_the_window_start_as_the_cutoff(self, isolated_db, monkeypatch):
        """run_basic_backtest(best_params=True) must scope its lookup.

        Left unscoped, the default backtest reports an in-sample number
        while presenting it as a backtest result.
        """
        from core.backtesting.backtest import Backtest

        index = pd.date_range("2024-05-01", periods=200, freq="1h")
        frame = pd.DataFrame({
            "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0,
        }, index=index)

        monkeypatch.setattr(
            database_interaction, "get_historical_from_db",
            lambda **_: {"BTC-USD": frame},
        )

        seen = {}

        def _capture(strategy, **kwargs):
            seen.update(kwargs)
            return (14, 30, 70)

        monkeypatch.setattr(database_interaction, "get_best_params", _capture)

        class _Strategy:
            def __init__(self, dict_df=None, risk_object=None, with_sizing=None):
                self.portfolio = None

            def custom_indicator(self, *_args):
                raise RuntimeError("stop here — parameter loading is the subject")

            def graph(self, *_a, **_k):
                pass

            def generate_backtest(self):
                pass

        Backtest().run_basic_backtest(
            symbol=["BTC-USD"], granularity="ONE_HOUR",
            strategy_obj=_Strategy, num_days=10, sizing=False,
            best_params=True, graph_callback=None,
        )

        assert seen.get("fitted_before") == index[0], (
            "the backtest did not scope its parameter lookup to data "
            "preceding the window it is measuring"
        )
