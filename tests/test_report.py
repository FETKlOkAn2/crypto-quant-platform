"""
test_report.py -- The shareable walk-forward report.
====================================================

The report exists so a result can leave the terminal. Two properties make
that work, and both are easy to break silently:

* **Self-contained.** No CDN, no external fonts, no scripts. It has to
  open from disk, offline, from an email attachment.
* **Honest.** In-sample and out-of-sample appear together everywhere. A
  report showing only the flattering number would recreate exactly the
  problem the analysis exists to expose.
"""

import re

import pytest

from core.backtesting.report import render_html, write_html
from core.backtesting.walk_forward import (
    Metrics,
    WalkForwardReport,
    Window,
    WindowResult,
)


def _window(index, is_return, oos_return, bench=0.0, params=None, sharpe=1.0):
    return WindowResult(
        window=Window(index, 0, 100, 110, 150, "rolling"),
        params=params if params is not None else {"rsi_window": 14},
        in_sample=Metrics(total_return=is_return, sharpe=sharpe + 1),
        out_of_sample=Metrics(total_return=oos_return, sharpe=sharpe,
                              total_trades=7),
        benchmark=Metrics(total_return=bench),
        train_start_date="2024-01-01 00:00:00",
        test_start_date="2024-03-01 00:00:00",
    )


@pytest.fixture
def report():
    return WalkForwardReport(
        symbol="BTC-USD", granularity="ONE_HOUR", strategy="RSI",
        selection_metric="sharpe",
        windows=[
            _window(0, 8.0, 3.0, bench=1.0, params={"rsi_window": 14}),
            _window(1, 6.0, -2.0, bench=4.0, params={"rsi_window": 20}),
            _window(2, 9.0, 5.0, bench=2.0, params={"rsi_window": 10}),
        ],
    )


@pytest.fixture
def html(report):
    return render_html(report)


# ═════════════════════════════════════════════════════════════════
# Self-contained
# ═════════════════════════════════════════════════════════════════

class TestSelfContained:

    def test_no_external_resources(self, html):
        """One file, no network. Breaks the moment someone adds a CDN link."""
        assert not re.search(r'(?:src|href)=["\']https?://', html), (
            "report references an external resource — it will render broken "
            "offline and inside most email clients"
        )

    def test_no_scripts(self, html):
        assert "<script" not in html.lower()

    def test_charts_are_inline_svg(self, html):
        assert html.count("<svg") >= 1

    def test_styles_are_inline(self, html):
        assert "<style>" in html
        assert 'rel="stylesheet"' not in html

    def test_is_a_complete_document(self, html):
        assert html.startswith("<!doctype html>")
        assert "</html>" in html
        assert '<meta charset="utf-8">' in html

    def test_supports_dark_mode(self, html):
        assert "prefers-color-scheme:dark" in html

    def test_writes_to_disk(self, report, tmp_path):
        path = tmp_path / "r.html"
        write_html(report, str(path))
        assert path.read_text(encoding="utf-8").startswith("<!doctype html>")


# ═════════════════════════════════════════════════════════════════
# Honest presentation
# ═════════════════════════════════════════════════════════════════

class TestHonestPresentation:

    def test_shows_in_sample_and_out_of_sample_together(self, html):
        assert "IS return" in html
        assert "OOS return" in html

    def test_shows_the_benchmark(self, html):
        """Beating zero is not the bar; beating buy-and-hold is."""
        assert "Benchmark" in html
        assert "buy-and-hold" in html or "buy &amp; hold" in html

    def test_shows_degradation(self, html):
        assert "degradation" in html.lower()

    def test_renders_the_verdict_and_its_concerns(self):
        report = WalkForwardReport(
            symbol="X", granularity="ONE_HOUR", strategy="S",
            selection_metric="sharpe",
            windows=[_window(i, 10.0, -3.0, bench=5.0) for i in range(4)],
        )
        html = render_html(report)
        assert "No edge out of sample" in html
        assert "trails buy-and-hold" in html

    def test_states_the_method(self, html):
        """A reader has to be able to check how it was measured."""
        for phrase in ["purge gap", "do not overlap", "never read back"]:
            assert phrase in html, f"method section omits {phrase!r}"

    def test_carries_a_past_performance_disclaimer(self, html):
        assert "Past performance" in html

    def test_includes_every_window(self, report, html):
        for w in report.windows:
            assert f">{w.window.index + 1}</td>" in html

    def test_shows_parameter_stability(self, html):
        assert "Coef. of variation" in html
        assert "rsi_window" in html

    def test_surfaces_warnings(self):
        report = WalkForwardReport(
            symbol="X", granularity="ONE_HOUR", strategy="S",
            windows=[_window(0, 1.0, 1.0)],
            warnings=["only the most recent 3 windows were evaluated"],
        )
        assert "only the most recent 3 windows" in render_html(report)


# ═════════════════════════════════════════════════════════════════
# Robustness
# ═════════════════════════════════════════════════════════════════

class TestRobustness:

    def test_handles_a_report_with_no_windows(self):
        report = WalkForwardReport(symbol="X", granularity="ONE_HOUR", strategy="S")
        html = render_html(report)
        assert "Not enough data" in html

    def test_handles_a_single_window(self):
        report = WalkForwardReport(
            symbol="X", granularity="ONE_HOUR", strategy="S",
            windows=[_window(0, 1.0, 1.0)],
        )
        assert "<!doctype html>" in render_html(report)

    def test_handles_non_finite_metrics(self):
        """vectorbt emits inf for ratios with a zero denominator."""
        report = WalkForwardReport(
            symbol="X", granularity="ONE_HOUR", strategy="S",
            windows=[
                _window(0, float("inf"), float("-inf")),
                _window(1, 2.0, 1.0),
            ],
        )
        html = render_html(report)
        assert "inf" not in html.lower().replace("infrastructure", "")
        assert "—" in html         # rendered as "no value"

    def test_handles_empty_parameters(self):
        report = WalkForwardReport(
            symbol="X", granularity="ONE_HOUR", strategy="S",
            windows=[_window(0, 1.0, 1.0, params={})],
        )
        assert "<!doctype html>" in render_html(report)

    def test_escapes_html_in_strategy_names(self):
        """Names reach the document as text, never as markup."""
        report = WalkForwardReport(
            symbol="<img src=x onerror=alert(1)>", granularity="ONE_HOUR",
            strategy="<script>bad()</script>",
            windows=[_window(0, 1.0, 1.0)],
        )
        html = render_html(report)
        # The payloads must survive only as inert text, never as markup.
        assert "<script>bad()</script>" not in html
        assert "&lt;script&gt;" in html
        assert "<img src=x" not in html
        assert "&lt;img src=x" in html

    def test_timestamp_can_be_pinned(self, report):
        """Deterministic output makes the report diffable."""
        assert "2020-01-01 00:00 UTC" in render_html(
            report, generated_at="2020-01-01 00:00 UTC"
        )


# ═════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════

class TestCli:

    def test_parses_integer_ranges(self):
        from scripts.walkforward import _parse_param
        assert _parse_param("rsi_window=10,14,20") == ("rsi_window", [10, 14, 20])

    def test_parses_float_ranges(self):
        from scripts.walkforward import _parse_param
        assert _parse_param("threshold=0.5,1.5") == ("threshold", [0.5, 1.5])

    def test_parses_string_ranges(self):
        from scripts.walkforward import _parse_param
        assert _parse_param("mode=fast,slow") == ("mode", ["fast", "slow"])

    def test_rejects_a_malformed_param(self):
        import argparse

        from scripts.walkforward import _parse_param
        with pytest.raises(argparse.ArgumentTypeError):
            _parse_param("nonsense")

    def test_unknown_strategy_exits_with_a_usable_message(self, capsys):
        from scripts.walkforward import main
        assert main(["--strategy", "NotAStrategy"]) == 2
        err = capsys.readouterr().err
        assert "Unknown strategy" in err
        assert "Available:" in err
