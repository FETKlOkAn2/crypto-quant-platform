"""
test_deflated_sharpe.py -- Multiple-testing correction.
=======================================================

The claim this module makes is quantitative, so the tests are too. The
one that matters most is ``TestRejectsPureNoise``: generate N strategies
with provably zero edge, keep the luckiest, and check that the deflated
Sharpe rejects it while a naive Sharpe waves it through. If that test
ever passes the noise, the feature is worse than not having it — it would
be lending false authority to selection bias.
"""

import math

import numpy as np
import pytest

from core.backtesting.deflated_sharpe import (
    MIN_OBSERVATIONS,
    analyse,
    deannualise,
    expected_max_sharpe,
    minimum_track_record_length,
    observation_count,
    probabilistic_sharpe_ratio,
    returns_moments,
    sharpe_from_returns,
)

# ═════════════════════════════════════════════════════════════════
# The property that matters
# ═════════════════════════════════════════════════════════════════

class TestRejectsPureNoise:
    """Best-of-N zero-edge strategies must not read as significant."""

    def _best_of_n(self, n_trials, n_obs=500, seed=0):
        rng = np.random.default_rng(seed)
        trials = [rng.normal(0.0, 0.01, n_obs) for _ in range(n_trials)]
        sharpes = [float(t.mean() / t.std()) for t in trials]
        best = int(np.argmax(sharpes))
        return trials[best], sharpes

    def test_naive_sharpe_is_fooled(self):
        """Establishes that the problem is real before testing the fix."""
        returns, _ = self._best_of_n(200)
        sharpe, n = sharpe_from_returns(returns)
        psr = probabilistic_sharpe_ratio(sharpe, n)
        assert psr > 0.9, (
            "the luckiest of 200 zero-edge strategies should look significant "
            "to a naive PSR — if it does not, the test setup is wrong"
        )

    def test_deflation_rejects_it(self):
        returns, sharpes = self._best_of_n(200)
        result = analyse(returns, n_trials=200, trial_sharpes=sharpes)
        assert not result.survives_deflation
        assert result.deflated_sharpe < 0.9, (
            f"deflated Sharpe {result.deflated_sharpe:.3f} accepted a result "
            "that is pure selection bias"
        )

    @pytest.mark.parametrize("n_trials", [50, 200, 1000])
    def test_rejects_across_search_sizes(self, n_trials):
        returns, sharpes = self._best_of_n(n_trials, seed=n_trials)
        result = analyse(returns, n_trials=n_trials, trial_sharpes=sharpes)
        assert not result.survives_deflation

    def test_more_trials_makes_the_bar_higher(self):
        rng = np.random.default_rng(1)
        returns = rng.normal(0.0008, 0.01, 2000)
        few = analyse(returns, n_trials=2)
        many = analyse(returns, n_trials=5000)
        assert many.expected_max_sharpe > few.expected_max_sharpe
        assert many.deflated_sharpe <= few.deflated_sharpe


class TestAcceptsRealEdge:
    """It has to be able to say yes, or it is just a rejection machine."""

    def test_a_strong_untested_strategy_survives(self):
        rng = np.random.default_rng(2)
        returns = rng.normal(0.0015, 0.008, 3000)      # genuine edge
        result = analyse(returns, n_trials=1)
        assert result.sharpe > 0
        assert result.survives_deflation

    def test_the_same_edge_found_by_a_huge_search_does_not(self):
        """Identical returns, different provenance, different conclusion."""
        rng = np.random.default_rng(2)
        returns = rng.normal(0.0015, 0.008, 3000)
        rng2 = np.random.default_rng(3)
        wide = list(rng2.normal(0, 0.05, 2000))

        alone = analyse(returns, n_trials=1)
        searched = analyse(returns, n_trials=2000, trial_sharpes=wide)

        assert alone.survives_deflation
        assert not searched.survives_deflation
        assert searched.deflated_sharpe < alone.deflated_sharpe


# ═════════════════════════════════════════════════════════════════
# Moments
# ═════════════════════════════════════════════════════════════════

class TestMoments:

    def test_recovers_mean_and_stdev(self):
        rng = np.random.default_rng(4)
        mean, stdev, _, _ = returns_moments(rng.normal(0.001, 0.01, 20_000))
        assert mean == pytest.approx(0.001, abs=2e-4)
        assert stdev == pytest.approx(0.01, rel=0.05)

    def test_normal_returns_have_kurtosis_near_three(self):
        """Non-excess kurtosis, which is what the formulas take."""
        rng = np.random.default_rng(5)
        _, _, skew, kurtosis = returns_moments(rng.normal(0, 1, 50_000))
        assert abs(skew) < 0.1
        assert kurtosis == pytest.approx(3.0, abs=0.2)

    def test_detects_negative_skew(self):
        rng = np.random.default_rng(6)
        # Many small wins, occasional large loss.
        returns = np.concatenate([rng.normal(0.01, 0.002, 950),
                                  rng.normal(-0.15, 0.02, 50)])
        _, _, skew, _ = returns_moments(returns)
        assert skew < -1.0

    def test_detects_fat_tails(self):
        rng = np.random.default_rng(7)
        _, _, _, kurtosis = returns_moments(rng.standard_t(3, 10_000))
        assert kurtosis > 5.0

    def test_handles_too_few_observations(self):
        """Neutral moments rather than a guess: kurtosis 3.0 is the normal
        distribution, so downstream formulas behave as if nothing is known."""
        assert returns_moments([0.01, 0.02]) == (0.0, 0.0, 0.0, 3.0)
        assert observation_count([0.01, 0.02]) == 2

    def test_ignores_non_finite_values(self):
        values = [0.01, float("nan"), 0.02, float("inf"), 0.015]
        assert observation_count(values) == 3
        _, stdev, _, _ = returns_moments(values)
        assert stdev > 0

    def test_a_constant_series_has_no_spread(self):
        """0.01 is not exactly representable, so the deviations are ~1e-18
        rather than 0. Comparing against zero let that through as a real
        standard deviation and produced a Sharpe around 1e15."""
        _, stdev, _, _ = returns_moments([0.01] * 100)
        assert stdev == 0.0

    def test_zero_variance_returns_zero_sharpe(self):
        sharpe, n = sharpe_from_returns([0.01] * 100)
        assert sharpe == 0.0
        assert n == 100


# ═════════════════════════════════════════════════════════════════
# PSR
# ═════════════════════════════════════════════════════════════════

class TestProbabilisticSharpe:

    def test_a_zero_sharpe_is_a_coin_flip(self):
        assert probabilistic_sharpe_ratio(0.0, 1000) == pytest.approx(0.5, abs=0.01)

    def test_rises_with_the_observed_sharpe(self):
        low = probabilistic_sharpe_ratio(0.02, 1000)
        high = probabilistic_sharpe_ratio(0.10, 1000)
        assert high > low

    def test_rises_with_the_track_record(self):
        short = probabilistic_sharpe_ratio(0.05, 50)
        long = probabilistic_sharpe_ratio(0.05, 5000)
        assert long > short

    def test_negative_skew_lowers_it(self):
        """A strategy that wins small and loses big is worth less than its
        Sharpe suggests."""
        symmetric = probabilistic_sharpe_ratio(0.08, 1000, skew=0.0)
        left_tailed = probabilistic_sharpe_ratio(0.08, 1000, skew=-2.0)
        assert left_tailed < symmetric

    def test_fat_tails_lower_it(self):
        normal = probabilistic_sharpe_ratio(0.08, 1000, kurtosis=3.0)
        fat = probabilistic_sharpe_ratio(0.08, 1000, kurtosis=20.0)
        assert fat < normal

    def test_a_higher_benchmark_lowers_it(self):
        against_zero = probabilistic_sharpe_ratio(0.05, 1000, benchmark_sharpe=0.0)
        against_bar = probabilistic_sharpe_ratio(0.05, 1000, benchmark_sharpe=0.04)
        assert against_bar < against_zero

    def test_too_few_observations_returns_zero_not_confidence(self):
        assert probabilistic_sharpe_ratio(5.0, MIN_OBSERVATIONS - 1) == 0.0

    def test_always_a_probability(self):
        for sharpe in (-5.0, -0.1, 0.0, 0.1, 5.0):
            value = probabilistic_sharpe_ratio(sharpe, 500, skew=-1.0, kurtosis=8.0)
            assert 0.0 <= value <= 1.0


# ═════════════════════════════════════════════════════════════════
# Expected maximum
# ═════════════════════════════════════════════════════════════════

class TestExpectedMaxSharpe:

    def test_a_single_trial_has_no_selection_bias(self):
        assert expected_max_sharpe(1, 0.01) == 0.0

    def test_grows_with_the_number_of_trials(self):
        values = [expected_max_sharpe(n, 0.01) for n in (2, 10, 100, 1000)]
        assert values == sorted(values)

    def test_grows_with_the_spread_across_trials(self):
        narrow = expected_max_sharpe(100, 0.001)
        wide = expected_max_sharpe(100, 0.1)
        assert wide > narrow

    def test_zero_spread_means_no_bias(self):
        assert expected_max_sharpe(100, 0.0) == 0.0

    def test_handles_non_finite_variance(self):
        assert expected_max_sharpe(100, float("inf")) == 0.0

    def test_grows_sublinearly(self):
        """Doubling the search does not double the bar — it is a log-scale
        effect, which is why very large searches are not hopeless."""
        assert expected_max_sharpe(2000, 0.01) < 2 * expected_max_sharpe(1000, 0.01)


# ═════════════════════════════════════════════════════════════════
# Minimum track record
# ═════════════════════════════════════════════════════════════════

class TestMinimumTrackRecord:

    def test_a_weaker_sharpe_needs_more_data(self):
        strong = minimum_track_record_length(0.20)
        weak = minimum_track_record_length(0.02)
        assert weak > strong

    def test_none_when_the_sharpe_does_not_clear_the_bar(self):
        """No amount of extra data rescues a result on the wrong side."""
        assert minimum_track_record_length(0.01, benchmark_sharpe=0.05) is None
        assert minimum_track_record_length(-0.1) is None

    def test_higher_confidence_needs_more_data(self):
        assert (minimum_track_record_length(0.1, confidence=0.99)
                > minimum_track_record_length(0.1, confidence=0.90))

    def test_fat_tails_need_more_data(self):
        assert (minimum_track_record_length(0.1, kurtosis=20.0)
                > minimum_track_record_length(0.1, kurtosis=3.0))


# ═════════════════════════════════════════════════════════════════
# Units — the classic implementation error
# ═════════════════════════════════════════════════════════════════

class TestUnits:
    """Mixing an annualised Sharpe with a count of periods is how these
    formulas usually get implemented wrong. It produced an expected
    maximum Sharpe of 2.9 *per hourly bar* here before it was caught."""

    def test_deannualise_divides_by_root_periods(self):
        assert deannualise(2.0, 252) == pytest.approx(2.0 / math.sqrt(252))

    def test_deannualise_round_trips(self):
        per_period = 0.05
        annual = per_period * math.sqrt(8760)
        assert deannualise(annual, 8760) == pytest.approx(per_period)

    def test_zero_periods_is_a_no_op(self):
        assert deannualise(1.5, 0) == 1.5

    def test_annualised_input_would_produce_an_impossible_bar(self):
        """Documents the failure mode, so the guard is not removed."""
        annual = [2.0, 2.5, 1.8, 3.0]
        per_period = [deannualise(s, 8760) for s in annual]

        def variance(xs):
            m = sum(xs) / len(xs)
            return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)

        wrong = expected_max_sharpe(4, variance(annual))
        right = expected_max_sharpe(4, variance(per_period))
        assert wrong > 0.4, "the mistaken version should be obviously too large"
        assert right < 0.02


# ═════════════════════════════════════════════════════════════════
# analyse()
# ═════════════════════════════════════════════════════════════════

class TestAnalyse:

    def test_too_little_data_is_reported_not_guessed(self):
        result = analyse([0.01] * 5, n_trials=10)
        assert result.deflated_sharpe == 0.0
        assert any("observations" in w for w in result.warnings)
        assert "far too few" in result.interpretation

    def test_zero_variance_is_reported(self):
        result = analyse([0.01] * 100)
        assert any("zero variance" in w for w in result.warnings)

    def test_warns_about_strong_skew(self):
        rng = np.random.default_rng(8)
        returns = np.concatenate([rng.normal(0.01, 0.002, 950),
                                  rng.normal(-0.15, 0.02, 50)])
        assert any("skewed" in w for w in analyse(returns).warnings)

    def test_warns_about_fat_tails(self):
        rng = np.random.default_rng(9)
        assert any("fat-tailed" in w
                   for w in analyse(rng.standard_t(3, 5000) * 0.01).warnings)

    def test_warns_when_trial_sharpes_are_missing(self):
        rng = np.random.default_rng(10)
        result = analyse(rng.normal(0.001, 0.01, 1000), n_trials=50)
        assert any("per-trial Sharpes were not supplied" in w
                   for w in result.warnings)

    def test_a_negative_sharpe_has_nothing_to_deflate(self):
        rng = np.random.default_rng(11)
        result = analyse(rng.normal(-0.001, 0.01, 1000), n_trials=20)
        assert not result.survives_deflation
        assert "nothing to deflate" in result.interpretation

    def test_interpretation_names_the_trial_count(self):
        rng = np.random.default_rng(12)
        result = analyse(rng.normal(0.0005, 0.01, 1000), n_trials=37)
        assert "37" in result.interpretation

    def test_is_json_serialisable(self):
        import json
        rng = np.random.default_rng(13)
        json.dumps(analyse(rng.normal(0.001, 0.01, 500), n_trials=10).as_dict())

    def test_reports_every_component(self):
        rng = np.random.default_rng(14)
        data = analyse(rng.normal(0.001, 0.01, 1000), n_trials=10).as_dict()
        assert {"sharpe", "expected_max_sharpe", "probabilistic_sharpe",
                "deflated_sharpe", "n_trials", "n_observations",
                "survives_deflation", "interpretation"} <= set(data)


# ═════════════════════════════════════════════════════════════════
# Integration with the walk-forward
# ═════════════════════════════════════════════════════════════════

class TestWalkForwardIntegration:

    @pytest.fixture
    def ohlcv(self):
        import pandas as pd
        n = 1500
        rng = np.random.default_rng(15)
        close = 30_000 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, n)))
        return pd.DataFrame({
            "open": close * 0.999, "high": close * 1.004,
            "low": close * 0.996, "close": close,
            "volume": rng.uniform(1, 10, n),
        }, index=pd.date_range("2024-01-01", periods=n, freq="1h"))

    def test_a_search_produces_a_deflation_analysis(self, ohlcv):
        from core.backtesting.walk_forward import run_walk_forward
        from core.strategies.single.rsi import RSI

        report = run_walk_forward(
            symbol="TEST-USD", granularity="ONE_HOUR", strategy_cls=RSI,
            param_ranges={"rsi_window": [10, 14, 20, 30]},
            train_bars=600, test_bars=200, data=ohlcv,
        )
        assert report.deflation is not None
        assert report.deflation.n_trials == 4

    def test_the_trial_count_is_the_grid_size(self, ohlcv):
        from core.backtesting.walk_forward import run_walk_forward
        from core.strategies.single.rsi import RSI

        report = run_walk_forward(
            symbol="TEST-USD", granularity="ONE_HOUR", strategy_cls=RSI,
            param_ranges={"rsi_window": [8, 10, 12, 14, 16, 20]},
            train_bars=600, test_bars=200, data=ohlcv,
        )
        assert report.deflation.n_trials == 6

    def test_expected_max_stays_in_per_period_units(self, ohlcv):
        """The units guard, end to end. An annualised leak here produced an
        expected maximum of 2.9 per hourly bar, which is not possible."""
        from core.backtesting.walk_forward import run_walk_forward
        from core.strategies.single.rsi import RSI

        report = run_walk_forward(
            symbol="TEST-USD", granularity="ONE_HOUR", strategy_cls=RSI,
            param_ranges={"rsi_window": [10, 14, 20, 30]},
            train_bars=600, test_bars=200, data=ohlcv,
        )
        assert report.deflation.expected_max_sharpe < 0.5, (
            f"expected max Sharpe of {report.deflation.expected_max_sharpe:.3f} "
            "per bar is implausible — annualised values have leaked in"
        )

    def test_no_search_means_no_multiple_testing_penalty(self, ohlcv):
        from core.backtesting.walk_forward import run_walk_forward
        from core.strategies.single.rsi import RSI

        report = run_walk_forward(
            symbol="TEST-USD", granularity="ONE_HOUR", strategy_cls=RSI,
            train_bars=600, test_bars=200, data=ohlcv,
        )
        assert report.deflation.n_trials == 1
        assert report.deflation.expected_max_sharpe == 0.0

    def test_deflation_reaches_the_serialised_report(self, ohlcv):
        from core.backtesting.walk_forward import run_walk_forward
        from core.strategies.single.rsi import RSI

        data = run_walk_forward(
            symbol="TEST-USD", granularity="ONE_HOUR", strategy_cls=RSI,
            param_ranges={"rsi_window": [10, 20]},
            train_bars=600, test_bars=200, data=ohlcv,
        ).as_dict()

        assert data["deflation"] is not None
        assert "survives_deflation" in data["verdict"]
        assert data["windows"][0]["deflation"] is not None
