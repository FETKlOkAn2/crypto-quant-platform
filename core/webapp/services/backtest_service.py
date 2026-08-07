"""
Backtest service layer.

Maps strategy names to their class implementations and delegates
backtest execution to ``core.backtesting.backtest.Backtest``.

Strategy discovery is automatic: any ``Strategy`` subclass decorated
with ``@register_strategy`` is available via ``STRATEGY_MAP`` without
manual registration in this module.

NOTE: No AI / ML module references.  All strategies below are
deterministic technical-indicator strategies (single or combined).
"""

import importlib
import logging
import sys

from core.backtesting.backtest import Backtest
from core.strategies.strategy import STRATEGY_REGISTRY

logger = logging.getLogger(__name__)


# ── Strategy auto-discovery ──────────────────────────────────────────────

def discover_strategies():
    """Walk ``core/strategies/`` and import every module to trigger
    ``@register_strategy`` decorators.

    Modules that fail to import (e.g. missing optional GPU dependencies)
    are silently skipped so the service remains functional.
    """
    import pkgutil

    try:
        import core.strategies as strategies_pkg
    except ImportError:
        logger.warning("Could not import core.strategies package for discovery")
        return

    for _importer, modname, _ispkg in pkgutil.walk_packages(
        strategies_pkg.__path__, prefix="core.strategies."
    ):
        if modname in sys.modules:
            continue  # already imported
        try:
            importlib.import_module(modname)
            logger.debug("Discovered strategy module: %s", modname)
        except Exception as exc:
            logger.debug("Skipping strategy module %s: %s", modname, exc)


def _build_strategy_map():
    """Build a ``{class_name: class}`` lookup from ``STRATEGY_REGISTRY``.

    Called once at module load time after :func:`discover_strategies`
    has imported every strategy module it can find.
    """
    discover_strategies()
    result = {}
    for classes in STRATEGY_REGISTRY.values():
        for cls in classes:
            result[cls.__name__] = cls
    return result


# ---------------------------------------------------------------------------
# Strategy map — auto-built from all @register_strategy classes
# ---------------------------------------------------------------------------

STRATEGY_MAP = _build_strategy_map()


def get_strategy_class(strategy_name):
    """Look up a strategy class by name.  Returns None if not found."""
    return STRATEGY_MAP.get(strategy_name)


def get_combined_strategy_class():
    """Return the ``Combined_Strategy`` class (lazy import).

    ``Combined_Strategy`` is not registered via ``@register_strategy``
    because it is a meta-strategy that wraps N sub-strategies.  It's
    imported on demand here so the webapp can expose it through a
    dedicated endpoint.
    """
    from core.strategies.combined_strategy import Combined_Strategy
    return Combined_Strategy


# ---------------------------------------------------------------------------
# Backtest runners
# ---------------------------------------------------------------------------

def run_backtest(symbol, granularity, strategy_obj, num_days, sizing,
                 best_params, graph_callback):
    """Run a backtest and return ``(stats_dict, graph_base64)``."""
    if not isinstance(symbol, list):
        symbol = [symbol]

    backtest = Backtest()
    stats, graph_base64 = backtest.run_basic_backtest(
        symbol=symbol,
        granularity=granularity,
        strategy_obj=strategy_obj,
        num_days=num_days,
        sizing=sizing,
        best_params=best_params,
        graph_callback=graph_callback,
    )
    return stats, graph_base64


def run_optimization(symbol, granularity, strategy_cls, num_days, n_trials,
                     risk_params=None):
    """Run Bayesian optimization and return ``(best_params, best_value, n_completed)``.

    Wraps ``BacktestWithBayesian.optimize_symbol`` so that the webapp
    layer never imports the Bayesian module directly.

    Args:
        symbol: Trading symbol (e.g. ``"BTC-USD"``).
        granularity: Candle granularity string.
        strategy_cls: Strategy **class** (not instance).
        num_days: Historical window in days.
        n_trials: Number of Optuna trials.
        risk_params: Optional dict of risk overrides.

    Returns:
        tuple: ``(best_params_dict, best_score, trials_completed)``

    Raises:
        RuntimeError: If optimisation produces no valid trials.
    """
    from core.backtesting.Bayesian_Optimization import BacktestWithBayesian

    optimizer = BacktestWithBayesian(max_workers=1, checkpoint_interval=max(1, n_trials // 5))
    study = optimizer.optimize_symbol(
        symbol=symbol,
        granularity=granularity,
        strategy_class=strategy_cls,
        num_days=num_days,
        n_trials=n_trials,
        risk_params=risk_params,
    )

    if study is None or len(study.trials) == 0:
        raise RuntimeError("Optimization produced no valid trials")

    return study.best_params, study.best_value, len(study.trials)


def run_walk_forward(symbol, granularity, strategy_cls, num_days=365,
                     param_ranges=None, mode="rolling",
                     selection_metric="sharpe", with_sizing=False,
                     train_bars=None, test_bars=None, purge_bars=None):
    """Run leakage-free walk-forward analysis.

    Delegates to :mod:`core.backtesting.walk_forward`, which selects
    parameters in memory from each training window. The previous
    implementation wrote candidate parameters to a shared table and read
    the globally best row back, so an "out-of-sample" window could be
    scored with parameters fitted on the test period itself.

    Args:
        symbol: Trading symbol (e.g. ``"BTC-USD"``).
        granularity: Candle granularity string.
        strategy_cls: Strategy **class** (not instance).
        num_days: Historical window in days.
        param_ranges: ``{param: values}`` searched on each training window.
        mode: ``"rolling"`` or ``"anchored"``.
        selection_metric: Metric used to pick parameters in-sample.
        with_sizing: Apply risk-based position sizing.
        train_bars, test_bars, purge_bars: Explicit window geometry.
            Sensible defaults are derived from the granularity.

    Returns:
        WalkForwardReport: Per-window results plus aggregate diagnostics
        (in-sample/out-of-sample degradation, parameter stability, verdict).

    Raises:
        ValueError: If there is not enough data for a single window.
    """
    from core.backtesting.walk_forward import run_walk_forward as _run

    return _run(
        symbol=symbol,
        granularity=granularity,
        strategy_cls=strategy_cls,
        param_ranges=param_ranges or {},
        num_days=num_days,
        mode=mode,
        selection_metric=selection_metric,
        with_sizing=with_sizing,
        train_bars=train_bars,
        test_bars=test_bars,
        purge_bars=purge_bars,
    )


def run_combined_backtest(symbol, granularity, strategy_names, num_days,
                          sizing, mode="unanimity", weights=None,
                          graph_callback=None):
    """Run a backtest using ``Combined_Strategy`` with multiple sub-strategies.

    ``Combined_Strategy`` has a different lifecycle from regular strategies
    (``generate_combined_signals`` instead of ``custom_indicator``), so this
    function orchestrates data fetching, instantiation, signal generation,
    and backtest evaluation directly rather than delegating to
    ``Backtest.run_basic_backtest``.

    Args:
        symbol: Trading symbol (e.g. ``"BTC-USD"``).
        granularity: Candle granularity string.
        strategy_names: List of strategy class names to combine
            (must be ≥ 2).
        num_days: Historical window in days.
        sizing: Whether to use position sizing.
        mode: Voting mode — ``"unanimity"``, ``"majority"``, or
              ``"weighted"``.
        weights: Optional list of floats for weighted voting.  Must be
              the same length as *strategy_names*.
        graph_callback: Callable for rendering Plotly figures.

    Returns:
        tuple: ``(stats_dict, graph_base64)``

    Raises:
        ValueError: If any strategy name is unknown or the weights
            length doesn't match.
        RuntimeError: If the backtest produces no results.
    """
    import core.db_manipulation as database_interaction
    from core.trading.risk import Risk_Handler

    # Resolve each sub-strategy to its class
    sub_classes = []
    for name in strategy_names:
        cls = get_strategy_class(name)
        if cls is None:
            raise ValueError(f"Unknown sub-strategy: {name}")
        sub_classes.append(cls)

    if weights is not None and len(weights) != len(sub_classes):
        raise ValueError(
            f"weights length ({len(weights)}) must match "
            f"number of strategies ({len(sub_classes)})"
        )

    Combined_Strategy = get_combined_strategy_class()

    if not isinstance(symbol, list):
        symbol = [symbol]

    # Fetch historical data
    dict_df = database_interaction.get_historical_from_db(
        granularity=granularity,
        symbols=symbol,
        num_days=num_days,
    )
    if not dict_df:
        raise RuntimeError("No historical data found for the given parameters")

    stats = {}
    graph_base64 = None

    for key, value in dict_df.items():
        current_dict = {key: value}
        risk = Risk_Handler()

        # Instantiate the Combined_Strategy with sub-strategy classes
        combined = Combined_Strategy(
            current_dict,
            risk_object=risk,
            with_sizing=sizing,
            *sub_classes,
            mode=mode,
            weights=weights,
        )

        # Generate combined signals (not custom_indicator)
        combined.generate_combined_signals()

        # Run the backtest
        combined.generate_backtest()

        if combined.portfolio is not None:
            stats = combined.portfolio.stats().to_dict()

        # Generate graph
        if graph_callback:
            try:
                pf = combined.portfolio
                if pf is not None:
                    fig = pf.plot(subplots=['orders'])
                    graph_base64 = graph_callback(fig)
            except Exception as exc:
                logger.error("Error generating combined graph: %s", exc)

    if not stats:
        raise RuntimeError("Combined backtest produced no results")

    return stats, graph_base64
