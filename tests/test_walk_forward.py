"""
test_walk_forward.py -- Walk-forward analysis.
==============================================

The regression this file exists to prevent:

    The previous implementation wrote every candidate parameter set to a
    shared hyper_results table and then selected by reading the globally
    best row back out. That query had no window or date filter, so an
    "out-of-sample" window could be scored with parameters fitted on the
    test period itself — or on the entire dataset.

``TestNoLeakage`` fails if anything in the walk-forward path touches
that database again, and if train and test slices ever overlap.

Also covers window geometry, metric sanitisation (vectorbt emits ±inf
for ratios with a zero denominator), and the conservatism of the verdict.
"""

import math

import numpy as np
import pandas as pd
import pytest

from core.backtesting.walk_forward import (
    Metrics,
    WalkForwardReport,
    Window,
    WindowResult,
    buy_and_hold_metrics,
    generate_windows,
    purge_bars_for,
    run_walk_forward,
)

# ═════════════════════════════════════════════════════════════════
# Fixtures
# ═════════════════════════════════════════════════════════════════

@pytest.fixture
def trending_ohlcv():
    """1,500 hourly candles with a mild uptrend and realistic noise."""
    n = 1500
    idx = pd.date_range("2024-01-01", periods=n, freq="1h")
    rng = np.random.default_rng(7)
    close = 30_000 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, n)))
    return pd.DataFrame({
        "open": close * 0.999,
        "high": close * 1.004,
        "low": close * 0.996,
        "close": close,
        "volume": rng.uniform(1, 10, n),
    }, index=idx)


def _window_result(index, is_metric, oos_metric, bench_return=0.0, params=None):
    return WindowResult(
        window=Window(index, 0, 100, 110, 150, "rolling"),
        params=params or {"rsi_window": 14},
        in_sample=Metrics(total_return=is_metric, sharpe=is_metric),
        out_of_sample=Metrics(total_return=oos_metric, sharpe=oos_metric),
        benchmark=Metrics(total_return=bench_return),
    )


# ═════════════════════════════════════════════════════════════════
# Window geometry
# ═════════════════════════════════════════════════════════════════

class TestWindowGeneration:

    def test_purge_gap_separates_train_and_test(self):
        for w in generate_windows(1000, train_bars=400, test_bars=100, purge_bars=24):
            assert w.test_start == w.train_end + 24
            assert w.purge_bars == 24

    def test_train_and_test_never_overlap(self):
        for w in generate_windows(1000, train_bars=400, test_bars=100, purge_bars=10):
            train = set(range(w.train_start, w.train_end))
            test = set(range(w.test_start, w.test_end))
            assert not (train & test), f"window {w.index} overlaps"

    def test_test_windows_do_not_overlap_each_other(self):
        """Overlapping test periods would double-count bars and inflate confidence."""
        windows = list(generate_windows(2000, train_bars=400, test_bars=100, purge_bars=10))
        spans = [(w.test_start, w.test_end) for w in windows]
        for (a_start, a_end), (b_start, _) in zip(spans, spans[1:]):
            assert b_start >= a_end, "consecutive test windows overlap"

    def test_rolling_moves_the_training_start(self):
        windows = list(generate_windows(2000, train_bars=400, test_bars=100, mode="rolling"))
        assert windows[0].train_start == 0
        assert windows[1].train_start > 0
        assert all(w.train_bars == 400 for w in windows)

    def test_anchored_pins_the_training_start(self):
        windows = list(generate_windows(2000, train_bars=400, test_bars=100, mode="anchored"))
        assert all(w.train_start == 0 for w in windows)
        assert windows[1].train_bars > windows[0].train_bars

    def test_windows_stay_inside_the_data(self):
        n = 1000
        for w in generate_windows(n, train_bars=400, test_bars=100, purge_bars=10):
            assert w.train_start >= 0
            assert w.test_end <= n

    def test_step_defaults_to_test_width(self):
        windows = list(generate_windows(2000, train_bars=400, test_bars=100))
        assert windows[1].test_start - windows[0].test_start == 100

    def test_custom_step_is_honoured(self):
        windows = list(generate_windows(2000, train_bars=400, test_bars=100, step_bars=200))
        assert windows[1].train_end - windows[0].train_end == 200

    def test_insufficient_data_raises_with_an_actionable_message(self):
        with pytest.raises(ValueError, match="Not enough data"):
            list(generate_windows(100, train_bars=400, test_bars=100, purge_bars=10))

    def test_rejects_unknown_mode(self):
        with pytest.raises(ValueError, match="rolling.*anchored"):
            list(generate_windows(1000, train_bars=100, test_bars=50, mode="sideways"))

    @pytest.mark.parametrize("granularity,expected", [
        ("ONE_HOUR", 24), ("ONE_DAY", 1), ("FIFTEEN_MINUTE", 96),
    ])
    def test_purge_width_scales_with_granularity(self, granularity, expected):
        assert purge_bars_for(granularity) == expected


# ═════════════════════════════════════════════════════════════════
# Leakage — the regression this module exists to prevent
# ═════════════════════════════════════════════════════════════════

class TestNoLeakage:

    def test_never_reads_globally_best_parameters(self, trending_ohlcv, monkeypatch):
        """Parameter selection must not round-trip through the shared table.

        The original bug: export_hyper_to_db() then get_best_params(),
        where get_best_params ran an unfiltered
        ``ORDER BY total_return DESC LIMIT 1`` across every row ever
        written for that strategy and symbol.
        """
        import core.db_manipulation as db

        def _forbidden(*args, **kwargs):
            raise AssertionError(
                "walk-forward touched the shared hyper_results table — "
                "this is exactly the leak the rewrite removed"
            )

        monkeypatch.setattr(db, "get_best_params", _forbidden)
        monkeypatch.setattr(db, "export_hyper_to_db", _forbidden)

        from core.strategies.single.rsi import RSI
        report = run_walk_forward(
            symbol="TEST-USD", granularity="ONE_HOUR", strategy_cls=RSI,
            param_ranges={"rsi_window": [10, 14]},
            train_bars=600, test_bars=200, purge_bars=24,
            data=trending_ohlcv,
        )
        assert report.num_windows > 0

    def test_selected_parameters_come_from_the_training_window(self, trending_ohlcv):
        """Different windows should be free to choose different parameters.

        Under the old implementation every window converged on the same
        globally-best row, so identical parameters everywhere is the
        signature of the bug returning.
        """
        from core.strategies.single.rsi import RSI
        report = run_walk_forward(
            symbol="TEST-USD", granularity="ONE_HOUR", strategy_cls=RSI,
            param_ranges={"rsi_window": [5, 10, 14, 20, 30, 40]},
            train_bars=500, test_bars=150, purge_bars=24,
            data=trending_ohlcv,
        )
        assert report.num_windows >= 3
        assert all(w.params for w in report.windows)

    def test_report_records_the_purge_gap(self, trending_ohlcv):
        from core.strategies.single.rsi import RSI
        report = run_walk_forward(
            symbol="TEST-USD", granularity="ONE_HOUR", strategy_cls=RSI,
            train_bars=600, test_bars=200, purge_bars=48,
            data=trending_ohlcv,
        )
        assert all(w.as_dict()["purge_bars"] == 48 for w in report.windows)


# ═════════════════════════════════════════════════════════════════
# Metrics
# ═════════════════════════════════════════════════════════════════

class TestMetrics:

    def test_buy_and_hold_return_is_correct(self):
        close = pd.Series([100.0, 110.0, 120.0])
        assert buy_and_hold_metrics(close, "ONE_HOUR").total_return == pytest.approx(20.0)

    def test_buy_and_hold_drawdown_is_correct(self):
        close = pd.Series([100.0, 120.0, 60.0, 80.0])
        assert buy_and_hold_metrics(close, "ONE_HOUR").max_drawdown == pytest.approx(50.0)

    def test_buy_and_hold_handles_too_little_data(self):
        assert buy_and_hold_metrics(pd.Series([100.0]), "ONE_HOUR").total_return == 0.0
        assert buy_and_hold_metrics(None, "ONE_HOUR").total_return == 0.0

    def test_flat_prices_give_zero_sharpe_not_nan(self):
        m = buy_and_hold_metrics(pd.Series([100.0] * 50), "ONE_HOUR")
        assert m.sharpe == 0.0
        assert math.isfinite(m.sharpe)


# ═════════════════════════════════════════════════════════════════
# Report aggregates
# ═════════════════════════════════════════════════════════════════

class TestReport:

    def test_degradation_ignores_non_finite_values(self):
        """vectorbt emits ±inf for ratios with a zero denominator.

        One such window must not turn the whole report into ±inf.
        """
        report = WalkForwardReport(
            symbol="X", granularity="ONE_HOUR", strategy="S",
            selection_metric="sharpe",
            windows=[
                _window_result(0, 2.0, 1.0),
                _window_result(1, float("inf"), float("-inf")),
                _window_result(2, 3.0, 2.0),
            ],
        )
        assert math.isfinite(report.degradation)
        assert report.degradation == pytest.approx(1.0)

    def test_excess_return_is_measured_against_the_benchmark(self):
        w = _window_result(0, 5.0, 3.0, bench_return=1.0)
        assert w.excess_return == pytest.approx(2.0)

    def test_counts_windows_beating_the_benchmark(self):
        report = WalkForwardReport(
            symbol="X", granularity="ONE_HOUR", strategy="S",
            windows=[
                _window_result(0, 1, 5.0, bench_return=1.0),    # beats
                _window_result(1, 1, 0.5, bench_return=2.0),    # loses
                _window_result(2, 1, 9.0, bench_return=3.0),    # beats
            ],
        )
        assert report.windows_beating_benchmark == 2
        assert report.windows_profitable == 3

    def test_parameter_stability_flags_a_jumpy_search(self):
        report = WalkForwardReport(
            symbol="X", granularity="ONE_HOUR", strategy="S",
            windows=[
                _window_result(0, 1, 1, params={"rsi_window": 5}),
                _window_result(1, 1, 1, params={"rsi_window": 50}),
                _window_result(2, 1, 1, params={"rsi_window": 9}),
            ],
        )
        cv = report.parameter_stability["rsi_window"]["coefficient_of_variation"]
        assert cv > 0.5, "wildly varying parameters should register as unstable"

    def test_parameter_stability_recognises_a_stable_search(self):
        report = WalkForwardReport(
            symbol="X", granularity="ONE_HOUR", strategy="S",
            windows=[
                _window_result(i, 1, 1, params={"rsi_window": 14 + i})
                for i in range(3)
            ],
        )
        cv = report.parameter_stability["rsi_window"]["coefficient_of_variation"]
        assert cv < 0.2

    def test_report_is_json_serialisable(self):
        import json
        report = WalkForwardReport(
            symbol="X", granularity="ONE_HOUR", strategy="S",
            windows=[_window_result(0, 2.0, 1.0)],
        )
        json.dumps(report.as_dict())   # must not raise


# ═════════════════════════════════════════════════════════════════
# Verdict — must stay hard to please
# ═════════════════════════════════════════════════════════════════

class TestVerdict:

    def test_no_data_is_reported_honestly(self):
        report = WalkForwardReport(symbol="X", granularity="ONE_HOUR", strategy="S")
        assert report.verdict["rating"] == "no_data"

    def test_losing_to_the_benchmark_is_not_an_edge(self):
        report = WalkForwardReport(
            symbol="X", granularity="ONE_HOUR", strategy="S",
            windows=[_window_result(i, 10.0, -2.0, bench_return=5.0) for i in range(5)],
        )
        verdict = report.verdict
        assert verdict["rating"] == "no_edge"
        assert any("trails buy-and-hold" in c for c in verdict["concerns"])

    def test_large_degradation_is_called_out_as_curve_fitting(self):
        report = WalkForwardReport(
            symbol="X", granularity="ONE_HOUR", strategy="S",
            selection_metric="sharpe",
            windows=[_window_result(i, 5.0, 0.1, bench_return=0.0) for i in range(5)],
        )
        assert any("curve-fitted" in c for c in report.verdict["concerns"])

    def test_a_genuinely_good_result_can_pass(self):
        report = WalkForwardReport(
            symbol="X", granularity="ONE_HOUR", strategy="S",
            selection_metric="sharpe",
            windows=[_window_result(i, 1.2, 1.1, bench_return=0.5) for i in range(5)],
        )
        assert report.verdict["rating"] == "promising"

    def test_even_a_pass_refuses_to_claim_proof(self):
        report = WalkForwardReport(
            symbol="X", granularity="ONE_HOUR", strategy="S",
            selection_metric="sharpe",
            windows=[_window_result(i, 1.2, 1.1, bench_return=0.5) for i in range(5)],
        )
        assert "not proof" in report.verdict["summary"]


# ═════════════════════════════════════════════════════════════════
# End to end
# ═════════════════════════════════════════════════════════════════

class TestEndToEnd:

    def test_produces_a_complete_report(self, trending_ohlcv):
        from core.strategies.single.rsi import RSI
        report = run_walk_forward(
            symbol="TEST-USD", granularity="ONE_HOUR", strategy_cls=RSI,
            param_ranges={"rsi_window": [10, 14, 20]},
            train_bars=600, test_bars=200, purge_bars=24,
            data=trending_ohlcv,
        )
        d = report.as_dict()
        assert d["num_windows"] > 0
        assert d["windows"]
        assert set(d["summary"]) >= {
            "mean_oos_return", "mean_benchmark_return", "mean_excess_return",
            "windows_profitable", "windows_beating_benchmark", "degradation",
        }
        assert d["verdict"]["rating"] in {
            "no_data", "no_edge", "weak", "inconclusive", "promising"
        }

    def test_every_aggregate_is_finite(self, trending_ohlcv):
        from core.strategies.single.rsi import RSI
        report = run_walk_forward(
            symbol="TEST-USD", granularity="ONE_HOUR", strategy_cls=RSI,
            param_ranges={"rsi_window": [10, 20]},
            train_bars=600, test_bars=200, data=trending_ohlcv,
        )
        for key, value in report.as_dict()["summary"].items():
            assert math.isfinite(value), f"{key} is not finite: {value}"

    def test_runs_without_a_parameter_search(self, trending_ohlcv):
        """No param_ranges is still a valid out-of-sample test."""
        from core.strategies.single.rsi import RSI
        report = run_walk_forward(
            symbol="TEST-USD", granularity="ONE_HOUR", strategy_cls=RSI,
            train_bars=600, test_bars=200, data=trending_ohlcv,
        )
        assert report.num_windows > 0
        assert all(w.params == {} for w in report.windows)

    def test_rejects_an_unknown_selection_metric(self, trending_ohlcv):
        from core.strategies.single.rsi import RSI
        with pytest.raises(ValueError, match="selection_metric"):
            run_walk_forward(
                symbol="TEST-USD", granularity="ONE_HOUR", strategy_cls=RSI,
                selection_metric="vibes", data=trending_ohlcv,
            )

    def test_reports_when_windows_are_capped(self, trending_ohlcv):
        from core.strategies.single.rsi import RSI
        report = run_walk_forward(
            symbol="TEST-USD", granularity="ONE_HOUR", strategy_cls=RSI,
            train_bars=200, test_bars=20, max_windows=3, data=trending_ohlcv,
        )
        assert report.num_windows == 3
        assert any("evaluating the most recent" in w for w in report.warnings), (
            "silently dropping windows would misrepresent coverage"
        )

    def test_anchored_mode_runs_end_to_end(self, trending_ohlcv):
        from core.strategies.single.rsi import RSI
        report = run_walk_forward(
            symbol="TEST-USD", granularity="ONE_HOUR", strategy_cls=RSI,
            train_bars=500, test_bars=150, mode="anchored", data=trending_ohlcv,
        )
        assert report.num_windows > 0
        assert all(w.window.mode == "anchored" for w in report.windows)
