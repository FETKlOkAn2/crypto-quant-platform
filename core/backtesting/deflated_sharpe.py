"""
Deflated Sharpe ratio — how much of this result is just the best of N tries?

The problem
-----------
Search 40 parameter combinations, report the best Sharpe, and that number
is biased upward whether or not the strategy has any edge. With 40 coin
flips you will find a good-looking one. The reported Sharpe is a *maximum*
over trials, but it gets presented as if it were a single measurement.

The walk-forward already flags this qualitatively — parameter instability,
in-sample/out-of-sample degradation. This makes it a number: given how many
combinations were tried and how the returns are actually distributed, what
is the probability the observed Sharpe reflects skill rather than selection?

What is computed
----------------
**PSR** — Probabilistic Sharpe Ratio. Probability the true Sharpe exceeds a
benchmark, correcting for track-record length and for the non-normality of
returns. Trading returns are skewed and fat-tailed, and both inflate a naive
Sharpe.

**E[max SR]** — the Sharpe you would expect from the *best* of N trials when
every one of them has zero true edge. This is the bar the observed Sharpe
actually has to clear.

**DSR** — Deflated Sharpe Ratio: PSR measured against E[max SR] instead of
against zero. A DSR of 0.95 means a 95% probability the result is not
explained by having searched a lot. Below ~0.5 the result is more likely
selection than skill.

**MinTRL** — the track-record length that *would* make the result
significant. Answers "how much more data do I need?" rather than only
"not enough".

Reference
---------
Bailey & López de Prado, "The Deflated Sharpe Ratio: Correcting for
Selection Bias, Backtest Overfitting and Non-Normality" (2014), and
"The Probabilistic Sharpe Ratio" (2012).

A note on units
---------------
Every function here expects a **per-period** Sharpe alongside the number of
periods — not an annualised Sharpe with a count of days. Mixing the two is
the usual way these formulas get implemented wrong, so :func:`deannualise`
exists to make the conversion explicit at the call site.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist

_NORMAL = NormalDist()
_EULER_MASCHERONI = 0.5772156649015329

# Below this many observations the moment estimates are too noisy to mean
# anything, and the formulas start producing confident nonsense.
MIN_OBSERVATIONS = 10


def _cdf(x: float) -> float:
    if not math.isfinite(x):
        return 1.0 if x > 0 else 0.0
    return _NORMAL.cdf(x)


def _inv_cdf(p: float) -> float:
    """Inverse normal CDF, clamped away from the asymptotes."""
    return _NORMAL.inv_cdf(min(max(p, 1e-12), 1 - 1e-12))


def deannualise(annual_sharpe: float, periods_per_year: float) -> float:
    """Convert an annualised Sharpe to per-period.

    The deflation formulas relate a Sharpe to the number of observations
    behind it, so both have to be on the same clock.
    """
    if periods_per_year <= 0:
        return annual_sharpe
    return annual_sharpe / math.sqrt(periods_per_year)


def _finite_values(returns) -> list[float]:
    """Drop None, NaN and ±inf, which appear routinely in vectorbt output."""
    values = []
    for r in returns:
        if r is None:
            continue
        try:
            value = float(r)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    return values


def _is_degenerate(stdev: float, mean: float) -> bool:
    """Whether the spread is indistinguishable from zero.

    ``stdev <= 0`` is not sufficient. A constant series like ``[0.01] * 100``
    has a mathematically zero variance, but 0.01 is not exactly representable
    in binary, so the deviations are ~1e-18 rather than 0 and the computed
    standard deviation comes out around 1e-18. Dividing the mean by that
    yields a Sharpe of ~1e15 for a series that never moved.

    Compare against the scale of the data instead of against zero.
    """
    if stdev <= 0:
        return True
    scale = max(abs(mean), 1.0)
    return stdev < scale * 1e-12


def returns_moments(returns) -> tuple[float, float, float, float]:
    """Return ``(mean, stdev, skew, kurtosis)`` for *returns*.

    Kurtosis is **non-excess** (3.0 for a normal distribution), which is
    what the Bailey / López de Prado formulas take. Use
    :func:`observation_count` when you also need how many points were used.
    """
    values = _finite_values(returns)
    n = len(values)
    if n < 3:
        return 0.0, 0.0, 0.0, 3.0

    mean = sum(values) / n
    deviations = [v - mean for v in values]
    variance = sum(d * d for d in deviations) / (n - 1)
    stdev = math.sqrt(variance)

    if _is_degenerate(stdev, mean):
        return mean, 0.0, 0.0, 3.0

    population_sd = math.sqrt(sum(d * d for d in deviations) / n)
    m3 = sum(d ** 3 for d in deviations) / n
    m4 = sum(d ** 4 for d in deviations) / n

    skew = m3 / (population_sd ** 3)
    kurtosis = m4 / (population_sd ** 4)
    return mean, stdev, skew, kurtosis


def observation_count(returns) -> int:
    """Number of usable observations in *returns*."""
    return len(_finite_values(returns))


def sharpe_from_returns(returns) -> tuple[float, int]:
    """Per-period Sharpe of *returns*, with the observation count."""
    mean, stdev, _skew, _kurt = returns_moments(returns)
    n = observation_count(returns)
    if stdev <= 0:
        return 0.0, n
    return mean / stdev, n


# ---------------------------------------------------------------------------
# Core statistics
# ---------------------------------------------------------------------------

def probabilistic_sharpe_ratio(
    sharpe: float,
    n_observations: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    benchmark_sharpe: float = 0.0,
) -> float:
    """Probability that the true per-period Sharpe exceeds *benchmark_sharpe*.

    Args:
        sharpe: Observed **per-period** Sharpe.
        n_observations: Number of return observations behind it.
        skew: Skewness of the returns. Negative skew — the usual shape for
            a strategy that wins small and loses big — reduces the PSR.
        kurtosis: Non-excess kurtosis (3.0 = normal). Fat tails reduce it.
        benchmark_sharpe: The bar to clear. Zero asks "is there any edge";
            :func:`expected_max_sharpe` asks the harder question.

    Returns:
        Probability in [0, 1]. Returns 0.0 when there is too little data
        to say anything, rather than a confident-looking number.
    """
    if n_observations < MIN_OBSERVATIONS:
        return 0.0
    if not all(math.isfinite(v) for v in (sharpe, skew, kurtosis)):
        return 0.0

    # Variance of the Sharpe estimator under non-normal returns.
    variance = 1.0 - skew * sharpe + ((kurtosis - 1.0) / 4.0) * sharpe ** 2
    if variance <= 0:
        # Extreme moments; the estimator variance is not usable.
        return 0.0

    z = ((sharpe - benchmark_sharpe) * math.sqrt(n_observations - 1)
         / math.sqrt(variance))
    return _cdf(z)


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected best per-period Sharpe from *n_trials* strategies with no edge.

    This is the selection-bias bar. With enough attempts, something will
    look good; this says how good, purely by chance.

    Args:
        n_trials: Independent configurations evaluated.
        sharpe_variance: Variance of the Sharpe estimates *across* those
            trials. A wide spread means a higher expected maximum, because
            there is more room for one to land high.
    """
    if n_trials <= 1 or sharpe_variance <= 0:
        return 0.0
    if not math.isfinite(sharpe_variance):
        return 0.0

    sigma = math.sqrt(sharpe_variance)
    # Expected maximum of N standard normals (Gumbel approximation).
    a = _inv_cdf(1.0 - 1.0 / n_trials)
    b = _inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return sigma * ((1.0 - _EULER_MASCHERONI) * a + _EULER_MASCHERONI * b)


def minimum_track_record_length(
    sharpe: float,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    benchmark_sharpe: float = 0.0,
    confidence: float = 0.95,
) -> float | None:
    """Observations needed for the PSR to reach *confidence*.

    Turns "not statistically significant" into "significant after roughly
    this much more data", which is actionable rather than merely
    discouraging.

    Returns None when the observed Sharpe does not exceed the benchmark at
    all — no amount of additional data rescues a result that is on the
    wrong side of the bar.
    """
    edge = sharpe - benchmark_sharpe
    if edge <= 0 or not all(math.isfinite(v) for v in (sharpe, skew, kurtosis)):
        return None

    variance = 1.0 - skew * sharpe + ((kurtosis - 1.0) / 4.0) * sharpe ** 2
    if variance <= 0:
        return None

    return 1.0 + variance * (_inv_cdf(confidence) / edge) ** 2


# ---------------------------------------------------------------------------
# Combined analysis
# ---------------------------------------------------------------------------

@dataclass
class DeflationAnalysis:
    """The multiple-testing verdict on one set of results."""

    sharpe: float = 0.0                 # observed, per-period
    n_observations: int = 0
    n_trials: int = 1
    skew: float = 0.0
    kurtosis: float = 3.0
    expected_max_sharpe: float = 0.0
    probabilistic_sharpe: float = 0.0   # against zero
    deflated_sharpe: float = 0.0        # against expected_max_sharpe
    min_track_record: float | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def survives_deflation(self) -> bool:
        """Whether the result is more likely skill than selection.

        0.95 is the conventional bar in the literature. Anything below is
        reported as not surviving, because the whole point of the number is
        to be hard to please.
        """
        return self.deflated_sharpe >= 0.95

    @property
    def interpretation(self) -> str:
        if self.n_observations < MIN_OBSERVATIONS:
            return (
                f"Only {self.n_observations} observations — far too few to say "
                "anything about statistical significance."
            )
        if self.sharpe <= 0:
            return "Sharpe is not positive, so there is nothing to deflate."

        pct = self.deflated_sharpe * 100
        trials = self.n_trials

        if self.deflated_sharpe >= 0.95:
            return (
                f"Survives deflation: {pct:.1f}% probability the Sharpe of "
                f"{self.sharpe:.3f} reflects skill rather than the best of "
                f"{trials} attempts."
            )
        if self.deflated_sharpe >= 0.5:
            return (
                f"Does not survive deflation. {pct:.1f}% probability the result "
                f"is real; searching {trials} combinations would be expected to "
                f"produce a Sharpe of {self.expected_max_sharpe:.3f} by chance "
                "alone, with no edge at all."
            )
        return (
            f"Almost certainly selection bias. Only {pct:.1f}% probability the "
            f"Sharpe of {self.sharpe:.3f} is real: {trials} attempts would be "
            f"expected to throw up {self.expected_max_sharpe:.3f} by chance."
        )

    def as_dict(self) -> dict:
        return {
            "sharpe": round(self.sharpe, 6),
            "n_observations": self.n_observations,
            "n_trials": self.n_trials,
            "skew": round(self.skew, 4),
            "kurtosis": round(self.kurtosis, 4),
            "expected_max_sharpe": round(self.expected_max_sharpe, 6),
            "probabilistic_sharpe": round(self.probabilistic_sharpe, 4),
            "deflated_sharpe": round(self.deflated_sharpe, 4),
            "min_track_record": (
                round(self.min_track_record) if self.min_track_record else None
            ),
            "survives_deflation": self.survives_deflation,
            "interpretation": self.interpretation,
            "warnings": self.warnings,
        }


def analyse(
    returns,
    n_trials: int = 1,
    trial_sharpes: list[float] | None = None,
    confidence: float = 0.95,
) -> DeflationAnalysis:
    """Run the full multiple-testing analysis on a return series.

    Args:
        returns: Per-period returns of the selected configuration.
        n_trials: How many configurations were evaluated to pick it.
        trial_sharpes: Per-period Sharpe of every trial, used to estimate
            the spread the expected maximum depends on. When omitted, the
            spread is approximated as ``1/sqrt(n_observations)``, the
            asymptotic standard error of a Sharpe estimate under the null.
        confidence: Confidence level for the minimum track record length.
    """
    mean, stdev, skew, kurtosis = returns_moments(returns)
    n_obs = observation_count(returns)

    analysis = DeflationAnalysis(
        n_observations=n_obs, n_trials=max(1, int(n_trials)),
        skew=skew, kurtosis=kurtosis,
    )

    if n_obs < MIN_OBSERVATIONS:
        analysis.warnings.append(
            f"only {n_obs} observations; below the {MIN_OBSERVATIONS} needed "
            "for the moment estimates to mean anything"
        )
        return analysis

    if stdev <= 0:
        analysis.warnings.append("returns have zero variance")
        return analysis

    analysis.sharpe = mean / stdev

    # Spread of Sharpe estimates across the search.
    if trial_sharpes:
        finite = [s for s in trial_sharpes if math.isfinite(s)]
        if len(finite) >= 2:
            trial_mean = sum(finite) / len(finite)
            sharpe_variance = sum((s - trial_mean) ** 2 for s in finite) / (
                len(finite) - 1
            )
        else:
            sharpe_variance = 1.0 / n_obs
    else:
        # Asymptotic variance of a Sharpe estimate under the null.
        sharpe_variance = 1.0 / n_obs
        if analysis.n_trials > 1:
            analysis.warnings.append(
                "per-trial Sharpes were not supplied; the expected maximum "
                "uses the asymptotic estimator variance, which is usually "
                "conservative"
            )

    analysis.expected_max_sharpe = expected_max_sharpe(
        analysis.n_trials, sharpe_variance
    )
    analysis.probabilistic_sharpe = probabilistic_sharpe_ratio(
        analysis.sharpe, n_obs, skew, kurtosis, benchmark_sharpe=0.0
    )
    analysis.deflated_sharpe = probabilistic_sharpe_ratio(
        analysis.sharpe, n_obs, skew, kurtosis,
        benchmark_sharpe=analysis.expected_max_sharpe,
    )
    analysis.min_track_record = minimum_track_record_length(
        analysis.sharpe, skew, kurtosis,
        benchmark_sharpe=analysis.expected_max_sharpe,
        confidence=confidence,
    )

    if abs(skew) > 1.0:
        analysis.warnings.append(
            f"returns are strongly skewed ({skew:+.2f}); a naive Sharpe "
            "overstates a negatively skewed strategy"
        )
    if kurtosis > 6.0:
        analysis.warnings.append(
            f"returns are fat-tailed (kurtosis {kurtosis:.1f} against 3.0 for "
            "a normal distribution); tail risk is understated by Sharpe"
        )

    return analysis
