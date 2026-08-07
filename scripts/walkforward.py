"""
Run a walk-forward analysis from the command line and write an HTML report.

    python -m scripts.walkforward --strategy RSI --symbol BTC-USD \
        --param rsi_window=10,14,20,30 --open

The report is a single self-contained file. Hand it to someone who does not
use curl — which is the point of it existing.
"""

from __future__ import annotations

import argparse
import logging
import sys
import webbrowser
from pathlib import Path

logger = logging.getLogger("walkforward")


def _parse_param(raw: str) -> tuple[str, list]:
    """Parse ``name=1,2,3`` into ``("name", [1, 2, 3])``.

    Values are coerced to int, then float, then left as strings, so both
    ``rsi_window=10,14`` and ``mode=fast,slow`` work.
    """
    if "=" not in raw:
        raise argparse.ArgumentTypeError(
            f"--param expects name=v1,v2 (got {raw!r})"
        )
    name, _, values = raw.partition("=")

    parsed = []
    for value in values.split(","):
        value = value.strip()
        for cast in (int, float):
            try:
                parsed.append(cast(value))
                break
            except ValueError:
                continue
        else:
            parsed.append(value)
    return name.strip(), parsed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--symbol", default="BTC-USD")
    parser.add_argument("--granularity", default="ONE_HOUR")
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--param", action="append", default=[],
                        help="Search range, e.g. --param rsi_window=10,14,20")
    parser.add_argument("--mode", choices=("rolling", "anchored"), default="rolling")
    parser.add_argument("--metric", default="sharpe",
                        choices=("sharpe", "total_return", "calmar", "sortino"))
    parser.add_argument("--train-bars", type=int)
    parser.add_argument("--test-bars", type=int)
    parser.add_argument("--out", default=None, help="Output path for the HTML report")
    parser.add_argument("--open", action="store_true", help="Open it when done")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s  %(message)s",
    )

    from core.backtesting.report import write_html
    from core.backtesting.walk_forward import run_walk_forward
    from core.webapp.services.backtest_service import (
        STRATEGY_MAP,
        get_strategy_class,
    )

    strategy_cls = get_strategy_class(args.strategy)
    if strategy_cls is None:
        print(f"Unknown strategy: {args.strategy}", file=sys.stderr)
        print(f"Available: {', '.join(sorted(STRATEGY_MAP))}", file=sys.stderr)
        return 2

    param_ranges = dict(_parse_param(p) for p in args.param)

    print(f"Running walk-forward: {args.strategy} on {args.symbol} "
          f"({args.granularity}, {args.days} days)…")
    if param_ranges:
        print(f"  searching {param_ranges}")

    try:
        report = run_walk_forward(
            symbol=args.symbol,
            granularity=args.granularity,
            strategy_cls=strategy_cls,
            param_ranges=param_ranges,
            num_days=args.days,
            mode=args.mode,
            selection_metric=args.metric,
            train_bars=args.train_bars,
            test_bars=args.test_bars,
        )
    except ValueError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1

    summary = report.as_dict()["summary"]
    verdict = report.verdict

    print(f"\n  windows              {report.num_windows}")
    print(f"  mean OOS return      {summary['mean_oos_return']:+.2f}%")
    print(f"  buy & hold           {summary['mean_benchmark_return']:+.2f}%")
    print(f"  excess               {summary['mean_excess_return']:+.2f}%")
    print(f"  beat benchmark       {summary['windows_beating_benchmark']}"
          f"/{report.num_windows} windows")
    print(f"  IS→OOS degradation   {summary['degradation']:.3f}")
    d = report.deflation
    if d and d.n_trials > 1:
        print(f"\n  combinations tried   {d.n_trials}")
        print(f"  best-by-chance SR    {d.expected_max_sharpe:.4f}")
        print(f"  deflated Sharpe      {d.deflated_sharpe * 100:.1f}%"
              f"  {'(survives)' if d.survives_deflation else '(does not survive)'}")

    print(f"\n  VERDICT: {verdict['rating']}")
    print(f"  {verdict['summary']}")

    out = Path(args.out or
               f"walkforward-{args.strategy}-{args.symbol}.html")
    write_html(report, str(out))
    print(f"\n  Report: {out.resolve()}")

    if args.open:
        webbrowser.open(out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
