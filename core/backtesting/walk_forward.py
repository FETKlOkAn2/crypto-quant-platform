"""
Walk-forward analysis — does this strategy work on data it was not fitted to?

Why this module exists
----------------------
The previous implementation optimised parameters on each training window,
wrote every result to a shared ``<Strategy>_<SYMBOL>_hyper`` table, then
selected parameters by reading the globally best row back out:

    export_hyper_to_db(strategy=strat_train, hyper=hyper)
    best_params = get_best_params(strat_train)      # SELECT ... ORDER BY total_return DESC LIMIT 1

That query had no window, date or run filter. Window 3's "out-of-sample"
test could therefore run with parameters fitted on window 20 — or, if a
full-history optimisation had ever been run, on the entire dataset
including the test period. The measurement leaked the very thing it
existed to detect.

This module never round-trips through the database. Parameters are
chosen in memory from the training slice alone, and the chosen set is
evaluated once on data the search never saw.

What it reports
---------------
A total return number on its own says nothing about robustness. What
distinguishes a strategy with an edge from one that was curve-fitted is
the *relationship* between in-sample and out-of-sample results, so each
run reports:

* per-window in-sample and out-of-sample metrics
* the degradation between them (the core overfitting signal)
* parameter stability across windows — parameters that jump around
  every window are fitting noise, however good the returns look
* a buy-and-hold benchmark per window, because beating zero is not
  the relevant bar

Methodology
-----------
* **Purge gap.** A configurable embargo sits between the end of training
  and the start of testing, so a position or indicator window that spans
  the boundary cannot leak information forward.
* **Anchored or rolling.** Anchored keeps the training start fixed and
  grows the window; rolling slides a fixed-width window.
* **Selection metric.** Defaults to Sharpe rather than total return.
  Selecting on raw return reliably picks the most over-fitted corner of
  the parameter grid.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import pandas as pd

from core.backtesting import deflated_sharpe
from core.config import annualisation
from core.config.constants import GRANULARITY_TO_SECONDS

logger = logging.getLogger(__name__)

# Metric used to pick parameters on the training slice.
SELECTION_METRICS = ("sharpe", "total_return", "calmar", "sortino")
DEFAULT_SELECTION_METRIC = "sharpe"

# Annualisation lives in core/config/annualisation.py, not here. It used to
# be a private constant in this module, with vectorbt and _trial_sharpes
# each deciding the same thing independently; see that module for why that
# was a trap rather than a tidiness problem.
_TRADING_PERIODS_PER_YEAR = annualisation.TRADING_PERIODS_PER_YEAR


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Window:
    """One train / purge / test split, in positional indices."""

    index: int
    train_start: int
    train_end: int          # exclusive
    test_start: int
    test_end: int           # exclusive
    mode: str

    @property
    def purge_bars(self) -> int:
        return self.test_start - self.train_end

    @property
    def train_bars(self) -> int:
        return self.train_end - self.train_start

    @property
    def test_bars(self) -> int:
        return self.test_end - self.test_start


@dataclass
class Metrics:
    """Performance of one parameter set over one slice of data."""

    total_return: float = 0.0
    sharpe: float = 0.0
    sortino: float = 0.0
    calmar: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    total_trades: int = 0
    profit_factor: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class WindowResult:
    """Everything learned from a single walk-forward window."""

    window: Window
    params: dict
    in_sample: Metrics
    out_of_sample: Metrics
    benchmark: Metrics
    train_start_date: str | None = None
    train_end_date: str | None = None
    test_start_date: str | None = None
    test_end_date: str | None = None
    deflation: "deflated_sharpe.DeflationAnalysis | None" = None

    @property
    def excess_return(self) -> float:
        """Out-of-sample return minus buy-and-hold over the same window."""
        return self.out_of_sample.total_return - self.benchmark.total_return

    def as_dict(self) -> dict:
        return {
            "window": self.window.index,
            "mode": self.window.mode,
            "params": self.params,
            "train_start": self.train_start_date,
            "train_end": self.train_end_date,
            "test_start": self.test_start_date,
            "test_end": self.test_end_date,
            "train_bars": self.window.train_bars,
            "purge_bars": self.window.purge_bars,
            "test_bars": self.window.test_bars,
            "in_sample": self.in_sample.as_dict(),
            "out_of_sample": self.out_of_sample.as_dict(),
            "benchmark": self.benchmark.as_dict(),
            "excess_return": round(self.excess_return, 4),
            "deflation": self.deflation.as_dict() if self.deflation else None,
        }


@dataclass
class WalkForwardReport:
    """Aggregate verdict across every window."""

    symbol: str
    granularity: str
    strategy: str
    windows: list[WindowResult] = field(default_factory=list)
    selection_metric: str = DEFAULT_SELECTION_METRIC
    warnings: list[str] = field(default_factory=list)
    deflation: "deflated_sharpe.DeflationAnalysis | None" = None

    # ── aggregates ───────────────────────────────────────────

    @property
    def num_windows(self) -> int:
        return len(self.windows)

    # Every aggregate below filters non-finite values. vectorbt emits ±inf
    # for ratios with a zero denominator (a window with no losing trade, or
    # none at all), and a single one of those otherwise turns the whole
    # report — including the plain-language verdict — into "inf".

    @staticmethod
    def _finite(values: list[float]) -> list[float]:
        return [v for v in values if math.isfinite(v)]

    @staticmethod
    def _mean(values: list[float]) -> float:
        finite = [v for v in values if math.isfinite(v)]
        return sum(finite) / len(finite) if finite else 0.0

    def _oos(self, attr: str) -> list[float]:
        return [getattr(w.out_of_sample, attr) for w in self.windows]

    def _is(self, attr: str) -> list[float]:
        return [getattr(w.in_sample, attr) for w in self.windows]

    @property
    def mean_oos_return(self) -> float:
        return self._mean(self._oos("total_return"))

    @property
    def mean_benchmark_return(self) -> float:
        return self._mean([w.benchmark.total_return for w in self.windows])

    @property
    def mean_excess_return(self) -> float:
        return self.mean_oos_return - self.mean_benchmark_return

    @property
    def windows_profitable(self) -> int:
        return sum(1 for v in self._oos("total_return")
                   if math.isfinite(v) and v > 0)

    @property
    def windows_beating_benchmark(self) -> int:
        return sum(1 for w in self.windows
                   if math.isfinite(w.excess_return) and w.excess_return > 0)

    @property
    def degradation(self) -> float:
        """Mean in-sample metric minus mean out-of-sample metric.

        The headline overfitting number. A strategy with a real edge
        degrades a little; a curve-fitted one falls off a cliff.
        """
        metric = self.selection_metric
        is_vals = self._finite(self._is(metric))
        oos_vals = self._finite(self._oos(metric))
        if not is_vals or not oos_vals:
            return 0.0
        return (sum(is_vals) / len(is_vals)) - (sum(oos_vals) / len(oos_vals))

    @property
    def parameter_stability(self) -> dict:
        """How much each selected parameter moved between windows.

        Reported as the coefficient of variation (stdev / |mean|) per
        parameter. Values near 0 mean the search kept landing on the
        same answer; large values mean it was chasing noise.
        """
        if not self.windows:
            return {}

        stability: dict = {}
        keys = set().union(*(w.params.keys() for w in self.windows))
        for key in sorted(keys):
            values = [
                w.params[key] for w in self.windows
                if isinstance(w.params.get(key), (int, float))
            ]
            if len(values) < 2:
                continue
            mean = sum(values) / len(values)
            variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
            stdev = math.sqrt(variance)
            stability[key] = {
                "mean": round(mean, 4),
                "stdev": round(stdev, 4),
                "coefficient_of_variation": (
                    round(stdev / abs(mean), 4) if mean else None
                ),
                "values": values,
            }
        return stability

    @property
    def verdict(self) -> dict:
        """A plain-language read on whether this survived the test.

        Deliberately conservative. The default answer to "does this
        strategy have an edge?" is no, and the burden of proof is on
        the results.
        """
        if not self.windows:
            return {"rating": "no_data",
                    "summary": "No windows completed — not enough history."}

        n = self.num_windows
        beat = self.windows_beating_benchmark
        beat_rate = beat / n
        excess = self.mean_excess_return
        degradation = self.degradation

        reasons = []
        if excess <= 0:
            reasons.append(
                f"mean out-of-sample return trails buy-and-hold by "
                f"{abs(excess):.2f} percentage points per window"
            )
        if beat_rate < 0.5:
            reasons.append(f"beat the benchmark in only {beat}/{n} windows")
        if degradation > 0.5:
            reasons.append(
                f"{self.selection_metric} degrades by {degradation:.2f} from "
                "in-sample to out-of-sample, which is the signature of a "
                "curve-fitted parameter search"
            )

        unstable = [
            k for k, v in self.parameter_stability.items()
            if (v.get("coefficient_of_variation") or 0) > 0.5
        ]
        if unstable:
            reasons.append(
                "selected parameters are unstable across windows "
                f"({', '.join(unstable)}) — the optimiser is fitting noise"
            )

        # Multiple testing. Worth stating even when the returns look good:
        # searching a large grid produces a good-looking result whether or
        # not there is an edge, and this is the number that separates them.
        if self.deflation and self.deflation.n_trials > 1:
            if self.deflation.sharpe > 0 and not self.deflation.survives_deflation:
                reasons.append(
                    f"does not survive deflation — only "
                    f"{self.deflation.deflated_sharpe * 100:.0f}% probability the "
                    f"Sharpe is real once you account for having searched "
                    f"{self.deflation.n_trials} parameter combinations"
                )

        if not reasons:
            if excess > 0 and beat_rate >= 0.6 and degradation < 0.3:
                rating = "promising"
                summary = (
                    f"Beat buy-and-hold in {beat}/{n} windows with "
                    f"{excess:+.2f}pp mean excess return and limited "
                    "in-sample/out-of-sample degradation. Worth more testing — "
                    "not proof of an edge."
                )
                if self.deflation and self.deflation.survives_deflation:
                    summary += (
                        f" It also survives deflation "
                        f"({self.deflation.deflated_sharpe * 100:.0f}% probability "
                        "the Sharpe is not just the best of the search)."
                    )
            else:
                rating = "inconclusive"
                summary = ("No disqualifying signal, but the evidence is not "
                           "strong enough to call this an edge.")
        elif len(reasons) >= 2:
            rating = "no_edge"
            summary = "This does not show an edge out of sample: " + "; ".join(reasons) + "."
        else:
            rating = "weak"
            summary = "Marginal at best: " + reasons[0] + "."

        return {
            "rating": rating,
            "summary": summary,
            "concerns": reasons,
            "windows_beating_benchmark": f"{beat}/{n}",
            "mean_excess_return": round(excess, 4),
            "degradation": round(degradation, 4),
            "survives_deflation": (
                self.deflation.survives_deflation if self.deflation else None
            ),
        }

    def as_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "granularity": self.granularity,
            "strategy": self.strategy,
            "selection_metric": self.selection_metric,
            "num_windows": self.num_windows,
            "windows": [w.as_dict() for w in self.windows],
            "summary": {
                "mean_oos_return": round(self.mean_oos_return, 4),
                "mean_benchmark_return": round(self.mean_benchmark_return, 4),
                "mean_excess_return": round(self.mean_excess_return, 4),
                "windows_profitable": self.windows_profitable,
                "windows_beating_benchmark": self.windows_beating_benchmark,
                "degradation": round(self.degradation, 4),
            },
            "parameter_stability": self.parameter_stability,
            "deflation": self.deflation.as_dict() if self.deflation else None,
            "verdict": self.verdict,
            "warnings": self.warnings,
        }


# ---------------------------------------------------------------------------
# Window generation
# ---------------------------------------------------------------------------

def generate_windows(
    n_bars: int,
    train_bars: int,
    test_bars: int,
    step_bars: int | None = None,
    purge_bars: int = 0,
    mode: str = "rolling",
) -> Iterator[Window]:
    """Yield successive train/purge/test splits.

    Args:
        n_bars: Total number of candles available.
        train_bars: Training window width (the initial width when anchored).
        test_bars: Out-of-sample width per window.
        step_bars: How far to advance each window. Defaults to *test_bars*,
            which makes the out-of-sample periods contiguous and
            non-overlapping — overlapping test windows would double-count
            the same bars and inflate confidence.
        purge_bars: Embargo between train and test.
        mode: ``"rolling"`` (fixed-width training) or ``"anchored"``
            (training start pinned, window grows).

    Raises:
        ValueError: If the parameters cannot produce a single window.
    """
    if mode not in ("rolling", "anchored"):
        raise ValueError(f"mode must be 'rolling' or 'anchored', got {mode!r}")
    if train_bars < 1 or test_bars < 1:
        raise ValueError("train_bars and test_bars must both be >= 1")

    step = step_bars or test_bars
    if step < 1:
        raise ValueError("step_bars must be >= 1")

    needed = train_bars + purge_bars + test_bars
    if n_bars < needed:
        raise ValueError(
            f"Not enough data: {n_bars} bars available, but a single window "
            f"needs {needed} (train {train_bars} + purge {purge_bars} + "
            f"test {test_bars}). Request more days, use a finer granularity, "
            f"or shorten the training window."
        )

    index = 0
    offset = 0
    while True:
        train_start = 0 if mode == "anchored" else offset
        train_end = offset + train_bars
        test_start = train_end + purge_bars
        test_end = test_start + test_bars

        if test_end > n_bars:
            break

        yield Window(
            index=index,
            train_start=train_start,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
            mode=mode,
        )
        index += 1
        offset += step


def purge_bars_for(granularity: str, holding_periods: int = 1,
                   bars_per_holding_period: int = 24) -> int:
    """Suggest an embargo width for *granularity*.

    Defaults to roughly one day of bars, which covers the typical
    indicator lookback and holding period for an intraday-to-multi-day
    strategy. Callers with a known holding period should pass it.
    """
    seconds = GRANULARITY_TO_SECONDS.get(granularity)
    if not seconds:
        return bars_per_holding_period
    bars_per_day = max(1, int(86_400 / seconds))
    return max(1, bars_per_day * holding_periods)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _annualisation_factor(granularity: str) -> float:
    return annualisation.annualisation_factor(granularity)


def metrics_from_portfolio(pf, granularity: str) -> Metrics:
    """Extract a :class:`Metrics` from a vectorbt portfolio.

    vectorbt's stats vary by version and by whether any trade occurred,
    so every field is read defensively: a strategy that never traded
    should report zeros, not raise.
    """
    try:
        stats = pf.stats(silence_warnings=True)
    except Exception as exc:                      # pragma: no cover - vbt internals
        logger.debug("pf.stats() failed: %s", exc)
        return Metrics()

    def get(*names, default=0.0):
        """Read a stat, treating NaN and ±inf as "no result".

        vectorbt returns inf for ratios whose denominator is zero — a
        window with no losing trade gives an infinite profit factor, and
        one with no trades at all gives an undefined Sharpe. Letting
        those through poisons every downstream mean and makes the
        aggregate report read as ±inf.
        """
        for name in names:
            if name in stats.index:
                value = stats[name]
                if value is None or pd.isna(value):
                    continue
                value = float(value)
                if not math.isfinite(value):
                    continue
                return value
        return default

    return Metrics(
        total_return=get("Total Return [%]"),
        sharpe=get("Sharpe Ratio"),
        sortino=get("Sortino Ratio"),
        calmar=get("Calmar Ratio"),
        max_drawdown=get("Max Drawdown [%]"),
        win_rate=get("Win Rate [%]"),
        total_trades=int(get("Total Trades")),
        profit_factor=get("Profit Factor"),
    )


def buy_and_hold_metrics(close: pd.Series, granularity: str) -> Metrics:
    """Benchmark: hold the asset for the whole slice.

    Computed directly rather than through vectorbt — it is three lines
    of arithmetic and avoids constructing a portfolio just to measure
    the thing every strategy has to beat.
    """
    if close is None or len(close) < 2:
        return Metrics()

    prices = np.asarray(close, dtype=float)
    total_return = (prices[-1] / prices[0] - 1.0) * 100.0

    returns = np.diff(prices) / prices[:-1]
    running_max = np.maximum.accumulate(prices)
    drawdowns = (prices - running_max) / running_max
    max_dd = abs(drawdowns.min()) * 100.0

    if returns.std() > 0:
        sharpe = (returns.mean() / returns.std()) * _annualisation_factor(granularity)
    else:
        sharpe = 0.0

    downside = returns[returns < 0]
    if downside.size and downside.std() > 0:
        sortino = (returns.mean() / downside.std()) * _annualisation_factor(granularity)
    else:
        sortino = 0.0

    return Metrics(
        total_return=total_return,
        sharpe=sharpe,
        sortino=sortino,
        calmar=(total_return / max_dd) if max_dd else 0.0,
        max_drawdown=max_dd,
        win_rate=float((returns > 0).mean() * 100.0) if returns.size else 0.0,
        total_trades=1,
        profit_factor=0.0,
    )


# ---------------------------------------------------------------------------
# Parameter selection
# ---------------------------------------------------------------------------

def _metric_series(hyper, metric: str) -> pd.Series:
    """Pull the per-parameter-combination score for *metric* out of a Hyper run."""
    if metric == "total_return":
        return hyper.pf.total_return()

    accessor = {
        "sharpe": "sharpe_ratio",
        "sortino": "sortino_ratio",
        "calmar": "calmar_ratio",
    }[metric]

    try:
        value = getattr(hyper.pf, accessor)()
    except Exception as exc:
        logger.warning(
            "Could not compute %s (%s) — falling back to total return", metric, exc
        )
        return hyper.pf.total_return()

    if isinstance(value, pd.Series):
        return value.replace([np.inf, -np.inf], np.nan).fillna(-np.inf)
    return pd.Series([float(value)])


def _trial_sharpes(hyper, granularity: str) -> list[float]:
    """Per-period Sharpe of every configuration the search evaluated.

    The spread of these is what the expected-maximum calculation needs: a
    wide spread across trials means a higher best-by-chance, because there
    is more room for one of them to land high.

    **vectorbt annualises `sharpe_ratio()`**, and the deflation formulas
    take a per-period Sharpe alongside a count of periods. Feeding the
    annualised numbers straight in inflates their variance by the
    annualisation factor squared — with hourly bars that is 8,760× — and
    produces an expected maximum Sharpe of around 3.0 per bar, which is
    not a possible number. De-annualise here, at the boundary.
    """
    try:
        values = hyper.pf.sharpe_ratio()
    except Exception as exc:      # pragma: no cover - vbt internals
        logger.debug("Could not read per-trial Sharpes: %s", exc)
        return []

    seconds = GRANULARITY_TO_SECONDS.get(granularity, 3600)
    periods_per_year = annualisation.periods_per_year(granularity)

    if isinstance(values, pd.Series):
        raw = [float(v) for v in values.values]
    else:
        try:
            raw = [float(values)]
        except (TypeError, ValueError):
            return []

    return [
        deflated_sharpe.deannualise(v, periods_per_year)
        for v in raw if math.isfinite(v)
    ]


def select_parameters(
    hyper,
    param_names: Sequence[str],
    metric: str = DEFAULT_SELECTION_METRIC,
) -> dict:
    """Choose the best parameter combination from an in-memory Hyper run.

    This function is the whole point of the module: selection happens
    here, from this training window's own results, and the value never
    touches a shared table.
    """
    scores = _metric_series(hyper, metric)

    if scores is None or len(scores) == 0:
        return {}

    try:
        best = scores.idxmax()
    except (ValueError, TypeError):
        return {}

    if not isinstance(best, tuple):
        best = (best,)

    # vectorbt prefixes parameter levels with the indicator short name.
    names = list(param_names)
    if len(best) != len(names):
        logger.debug(
            "Parameter arity mismatch: %d index levels vs %d names",
            len(best), len(names),
        )
        names = names[: len(best)]

    return {name: _coerce(value) for name, value in zip(names, best)}


def _coerce(value):
    """Convert numpy scalars to plain Python so results are JSON-safe."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _evaluate(strategy_cls, symbol: str, slice_df: pd.DataFrame, params: dict,
              risk, granularity: str, with_sizing: bool,
              want_returns: bool = False):
    """Run *strategy_cls* with fixed *params* over *slice_df* and score it.

    Returns ``Metrics``, or ``(Metrics, returns)`` when *want_returns* is
    set. The return series is what the deflated-Sharpe analysis needs —
    summary statistics alone cannot give you skew and kurtosis.
    """
    strat = strategy_cls(
        dict_df={symbol: slice_df}, risk_object=risk, with_sizing=with_sizing
    )
    if params:
        strat.custom_indicator(strat.close, *params.values())
    else:
        strat.custom_indicator()

    strat.generate_backtest()
    if strat.portfolio is None:
        return (Metrics(), []) if want_returns else Metrics()

    metrics = metrics_from_portfolio(strat.portfolio, granularity)
    if not want_returns:
        return metrics

    try:
        returns = list(strat.portfolio.returns().values)
    except Exception as exc:      # pragma: no cover - vbt internals
        logger.debug("Could not extract returns: %s", exc)
        returns = []
    return metrics, returns


def run_walk_forward(
    symbol: str,
    granularity: str,
    strategy_cls,
    param_ranges: dict | None = None,
    num_days: int = 365,
    train_bars: int | None = None,
    test_bars: int | None = None,
    step_bars: int | None = None,
    purge_bars: int | None = None,
    mode: str = "rolling",
    selection_metric: str = DEFAULT_SELECTION_METRIC,
    with_sizing: bool = False,
    risk_factory: Callable[[], Any] | None = None,
    max_windows: int = 50,
    data: pd.DataFrame | None = None,
) -> WalkForwardReport:
    """Run leakage-free walk-forward analysis and return a report.

    Args:
        symbol: Trading symbol, e.g. ``"BTC-USD"``.
        granularity: Candle granularity, e.g. ``"ONE_HOUR"``.
        strategy_cls: Strategy class (not an instance).
        param_ranges: ``{param_name: sequence_of_values}`` to search on
            each training window. When empty, the strategy's defaults are
            used and no search happens — still a valid out-of-sample test,
            just without parameter selection.
        num_days: How much history to pull when *data* is not supplied.
        train_bars: Training width. Defaults to 60% of available bars
            when there are few, or 180 days' worth for longer histories.
        test_bars: Out-of-sample width. Defaults to a quarter of
            *train_bars*.
        step_bars: Window advance. Defaults to *test_bars* so that
            out-of-sample periods do not overlap.
        purge_bars: Embargo between train and test. Defaults to roughly
            one day of bars for the granularity.
        mode: ``"rolling"`` or ``"anchored"``.
        selection_metric: One of :data:`SELECTION_METRICS`.
        with_sizing: Apply risk-based position sizing.
        risk_factory: Callable returning a fresh risk handler per window.
            A fresh handler per window matters: reusing one would carry
            drawdown state across windows and change later sizing.
        max_windows: Safety cap on how many windows to evaluate.
        data: Pre-loaded OHLCV, primarily for testing. When None the
            data is read from the configured database.

    Raises:
        ValueError: On an unknown selection metric, or when there is not
            enough data to build a single window.
    """
    if selection_metric not in SELECTION_METRICS:
        raise ValueError(
            f"selection_metric must be one of {SELECTION_METRICS}, "
            f"got {selection_metric!r}"
        )

    if risk_factory is None:
        from core.trading.risk import Risk_Handler
        risk_factory = Risk_Handler

    # ── Data ────────────────────────────────────────────────
    if data is None:
        import core.db_manipulation as database_interaction
        loaded = database_interaction.get_historical_from_db(
            granularity=granularity, symbols=[symbol], num_days=num_days
        )
        if not loaded or symbol not in loaded:
            raise ValueError(
                f"No historical data for {symbol} at {granularity}. "
                "Seed it first: python -m scripts.seed_data"
            )
        data = loaded[symbol]

    n_bars = len(data)
    warnings: list[str] = []

    # ── Window geometry ─────────────────────────────────────
    if train_bars is None:
        seconds = GRANULARITY_TO_SECONDS.get(granularity, 3600)
        bars_in_180_days = int(180 * 86_400 / seconds)
        train_bars = min(bars_in_180_days, int(n_bars * 0.6))
    if test_bars is None:
        test_bars = max(1, train_bars // 4)
    if purge_bars is None:
        purge_bars = purge_bars_for(granularity)

    windows = list(generate_windows(
        n_bars=n_bars, train_bars=train_bars, test_bars=test_bars,
        step_bars=step_bars, purge_bars=purge_bars, mode=mode,
    ))

    if len(windows) > max_windows:
        warnings.append(
            f"{len(windows)} windows generated; evaluating the most recent "
            f"{max_windows}. Raise max_windows or increase step_bars to cover more."
        )
        windows = windows[-max_windows:]

    logger.info(
        "Walk-forward %s %s: %d bars, %d windows (train=%d, purge=%d, test=%d, %s)",
        symbol, granularity, n_bars, len(windows),
        train_bars, purge_bars, test_bars, mode,
    )

    report = WalkForwardReport(
        symbol=symbol, granularity=granularity,
        strategy=strategy_cls.__name__,
        selection_metric=selection_metric, warnings=warnings,
    )

    param_ranges = param_ranges or {}
    param_names = list(param_ranges.keys())

    # Grid size: the number of configurations the search chooses between.
    # This is the multiple-testing count the deflation corrects for.
    grid_size = 1
    for values in param_ranges.values():
        grid_size *= max(1, len(values))

    pooled_returns: list[float] = []
    all_trial_sharpes: list[float] = []

    for window in windows:
        n_trials = grid_size
        trial_sharpes: list[float] = []
        train_df = data.iloc[window.train_start:window.train_end]
        test_df = data.iloc[window.test_start:window.test_end]

        try:
            # ── Select parameters on the training slice only ──
            params: dict = {}
            if param_ranges:
                from core.backtesting.hyper import Hyper

                train_strat = strategy_cls(
                    dict_df={symbol: train_df},
                    risk_object=risk_factory(),
                    with_sizing=with_sizing,
                )
                hyper = Hyper(
                    strategy_object=train_strat,
                    close=train_strat.close,
                    **param_ranges,
                )
                params = select_parameters(hyper, param_names, selection_metric)
                trial_sharpes = _trial_sharpes(hyper, granularity)
                n_trials = max(n_trials, len(trial_sharpes) or 1)
                del hyper, train_strat

            # ── Score the chosen parameters in and out of sample ──
            in_sample = _evaluate(strategy_cls, symbol, train_df, params,
                                  risk_factory(), granularity, with_sizing)
            out_of_sample, oos_returns = _evaluate(
                strategy_cls, symbol, test_df, params, risk_factory(),
                granularity, with_sizing, want_returns=True,
            )
            benchmark = buy_and_hold_metrics(test_df["close"], granularity)

            # How much of this window's result is just the best of N tries?
            deflation = deflated_sharpe.analyse(
                oos_returns, n_trials=n_trials, trial_sharpes=trial_sharpes,
            ) if oos_returns else None

            if oos_returns:
                pooled_returns.extend(oos_returns)
            all_trial_sharpes.extend(trial_sharpes)

            report.windows.append(WindowResult(
                window=window,
                params=params,
                in_sample=in_sample,
                out_of_sample=out_of_sample,
                benchmark=benchmark,
                deflation=deflation,
                train_start_date=str(train_df.index[0]),
                train_end_date=str(train_df.index[-1]),
                test_start_date=str(test_df.index[0]),
                test_end_date=str(test_df.index[-1]),
            ))

        except Exception as exc:
            logger.error("Window %d failed: %s", window.index, exc, exc_info=True)
            warnings.append(f"Window {window.index} failed: {exc}")

    if not report.windows:
        raise ValueError(
            "Every walk-forward window failed. Check the server log for the "
            "underlying error, and confirm the strategy runs on a plain backtest first."
        )

    # One verdict over the whole out-of-sample record, rather than a
    # per-window number that is noisy by construction. The trial count is
    # the grid size: that is how many configurations the search chose
    # between to arrive at what is being reported.
    if pooled_returns:
        report.deflation = deflated_sharpe.analyse(
            pooled_returns, n_trials=grid_size,
            trial_sharpes=all_trial_sharpes or None,
        )

    return report
