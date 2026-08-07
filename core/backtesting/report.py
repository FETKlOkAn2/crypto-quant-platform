"""
Render a walk-forward analysis as a self-contained HTML report.

Why
---
The analysis produces the one number that matters — whether a strategy
survived contact with data it was not fitted to — and the only way to see
it was a curl response. Findings that cannot be forwarded do not travel,
and a result nobody can show a colleague does not change anyone's mind.

Constraints
-----------
* **Self-contained.** No CDN, no external fonts, no JavaScript
  dependencies. One file that opens from disk, survives an email
  attachment, and works offline.
* **Charts as inline SVG.** Hand-built rather than pulled from a plotting
  library: the shapes needed here are a bar chart and a scatter, the data
  is already in memory, and this avoids adding kaleido to the path of
  something that should never fail.
* **Honest by construction.** In-sample and out-of-sample sit side by
  side in every view. A report that showed only the good number would
  recreate the problem the analysis exists to expose.
"""

from __future__ import annotations

import html
import math
from datetime import datetime, timezone

# Verdicts drive the accent colour; deliberately not a green-for-everything
# palette, because most honest results are not green.
_VERDICT_STYLE = {
    "promising":    ("#2F6B4F", "Worth further testing"),
    "inconclusive": ("#7E6113", "Not enough evidence"),
    "weak":         ("#8A5A1B", "Marginal at best"),
    "no_edge":      ("#A32B22", "No edge out of sample"),
    "no_data":      ("#5C6669", "Not enough data"),
}


def _esc(value) -> str:
    return html.escape(str(value))


def _fmt(value, digits=2, suffix="") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    return f"{value:,.{digits}f}{suffix}"


def _signed(value, digits=2, suffix="%") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    return f"{value:+,.{digits}f}{suffix}"


def _cls(value) -> str:
    """CSS class encoding sign, so numbers read at a glance."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "neutral"
    return "pos" if value > 0 else ("neg" if value < 0 else "neutral")


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _excess_chart(windows: list[dict], width=760, height=220) -> str:
    """Per-window excess return over buy-and-hold, as a bar chart.

    Bars below the axis are windows the strategy lost to simply holding
    the asset, which is the comparison that matters.
    """
    if not windows:
        return ""

    values = [w["excess_return"] for w in windows]
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return ""

    top = max(max(finite), 0.0)
    bottom = min(min(finite), 0.0)
    span = (top - bottom) or 1.0

    pad_l, pad_b, pad_t = 46, 26, 12
    plot_w = width - pad_l - 12
    plot_h = height - pad_t - pad_b
    zero_y = pad_t + (top / span) * plot_h

    slot = plot_w / len(values)
    bar_w = max(2.0, slot * 0.7)

    bars, labels = [], []
    for i, value in enumerate(values):
        if not math.isfinite(value):
            continue
        x = pad_l + i * slot + (slot - bar_w) / 2
        bar_h = abs(value) / span * plot_h
        y = zero_y - bar_h if value > 0 else zero_y
        colour = "var(--pos)" if value > 0 else "var(--neg)"
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" '
            f'height="{max(bar_h, 0.8):.1f}" fill="{colour}" rx="1">'
            f'<title>Window {i + 1}: {value:+.2f}pp vs buy &amp; hold</title></rect>'
        )
        if len(values) <= 24 or i % max(1, len(values) // 12) == 0:
            labels.append(
                f'<text class="tick" x="{x + bar_w / 2:.1f}" '
                f'y="{height - 8}" text-anchor="middle">{i + 1}</text>'
            )

    return f"""
<svg class="chart" viewBox="0 0 {width} {height}" role="img"
     aria-label="Excess return over buy and hold, per window">
  <line class="axis" x1="{pad_l}" y1="{zero_y:.1f}" x2="{width - 12}" y2="{zero_y:.1f}"/>
  <text class="tick" x="{pad_l - 8}" y="{pad_t + 4}" text-anchor="end">{top:+.0f}</text>
  <text class="tick" x="{pad_l - 8}" y="{zero_y + 4:.1f}" text-anchor="end">0</text>
  <text class="tick" x="{pad_l - 8}" y="{pad_t + plot_h:.1f}" text-anchor="end">{bottom:+.0f}</text>
  {''.join(bars)}
  {''.join(labels)}
</svg>"""


def _is_vs_oos_chart(windows: list[dict], metric: str,
                     width=760, height=240) -> str:
    """In-sample against out-of-sample, one point per window.

    The diagonal is "held up exactly". Points below it degraded; a cloud
    far below the line is the signature of a curve-fitted search.
    """
    points = [
        (w["in_sample"].get(metric), w["out_of_sample"].get(metric), i + 1)
        for i, w in enumerate(windows)
    ]
    points = [(a, b, i) for a, b, i in points
              if a is not None and b is not None
              and math.isfinite(a) and math.isfinite(b)]
    if len(points) < 2:
        return ""

    xs = [p[0] for p in points] + [p[1] for p in points]
    lo, hi = min(xs), max(xs)
    if lo == hi:
        lo, hi = lo - 1, hi + 1
    pad = (hi - lo) * 0.08
    lo, hi = lo - pad, hi + pad
    span = hi - lo

    pad_l, pad_b, pad_t, pad_r = 48, 34, 12, 14
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def sx(v): return pad_l + (v - lo) / span * plot_w
    def sy(v): return pad_t + plot_h - (v - lo) / span * plot_h

    dots = "".join(
        f'<circle cx="{sx(a):.1f}" cy="{sy(b):.1f}" r="4.5" '
        f'fill="{"var(--pos)" if b >= a else "var(--neg)"}" fill-opacity="0.75">'
        f'<title>Window {i}: in-sample {a:.2f}, out-of-sample {b:.2f}</title></circle>'
        for a, b, i in points
    )

    return f"""
<svg class="chart" viewBox="0 0 {width} {height}" role="img"
     aria-label="In-sample versus out-of-sample {metric} per window">
  <line class="diagonal" x1="{sx(lo):.1f}" y1="{sy(lo):.1f}"
        x2="{sx(hi):.1f}" y2="{sy(hi):.1f}"/>
  <line class="axis" x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}"/>
  <line class="axis" x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}"/>
  {dots}
  <text class="tick" x="{pad_l + plot_w / 2:.0f}" y="{height - 6}"
        text-anchor="middle">in-sample {_esc(metric)} →</text>
  <text class="tick" transform="rotate(-90 14 {pad_t + plot_h / 2:.0f})"
        x="14" y="{pad_t + plot_h / 2:.0f}" text-anchor="middle">out-of-sample →</text>
</svg>"""


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

_CSS = """
:root{
  --bg:#F5F7F6; --surface:#fff; --surface-2:#EDF0EF; --ink:#131819;
  --ink-2:#4A5457; --ink-3:#6E7A7C; --rule:#D6DBD9;
  --pos:#2F6B4F; --neg:#A32B22; --neutral:#6E7A7C;
}
@media (prefers-color-scheme:dark){
  :root{
    --bg:#0F1315; --surface:#171C1E; --surface-2:#1E2527; --ink:#E6EAE9;
    --ink-2:#A6B0B0; --ink-3:#7C8788; --rule:#2A3235;
    --pos:#5EA982; --neg:#E0685C; --neutral:#7C8788;
  }
}
*{box-sizing:border-box}
body{margin:0;padding:40px 20px 80px;background:var(--bg);color:var(--ink);
  font:16px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:860px;margin:0 auto}
h1{font-size:27px;line-height:1.2;margin:0 0 6px;letter-spacing:-.01em}
h2{font-size:19px;margin:40px 0 12px;letter-spacing:-.005em}
.sub{color:var(--ink-2);margin:0 0 26px;font-size:15px}
.mono{font-family:ui-monospace,"SF Mono",Menlo,Consolas,monospace}
.verdict{background:var(--surface);border:1px solid var(--rule);
  border-left:4px solid var(--accent);padding:20px 22px;border-radius:3px;margin-bottom:12px}
.verdict .rating{font-size:12px;letter-spacing:.12em;text-transform:uppercase;
  color:var(--accent);font-weight:650;margin-bottom:8px}
.verdict p{margin:0;max-width:68ch}
.concerns{margin:12px 0 0;padding-left:20px;color:var(--ink-2);font-size:15px}
.concerns li{margin-bottom:5px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
  gap:1px;background:var(--rule);border:1px solid var(--rule);margin:22px 0}
.cell{background:var(--surface);padding:14px 16px}
.cell .k{font-size:11px;letter-spacing:.09em;text-transform:uppercase;
  color:var(--ink-3);display:block;margin-bottom:5px}
.cell .v{font-size:21px;font-weight:600;font-variant-numeric:tabular-nums}
.pos{color:var(--pos)} .neg{color:var(--neg)} .neutral{color:var(--ink)}
.card{background:var(--surface);border:1px solid var(--rule);padding:18px;margin:14px 0;border-radius:3px}
.chart{width:100%;height:auto;display:block}
.chart .axis{stroke:var(--rule);stroke-width:1}
.chart .diagonal{stroke:var(--ink-3);stroke-width:1;stroke-dasharray:4 4;opacity:.6}
.chart .tick{fill:var(--ink-3);font-size:10px;font-family:ui-monospace,monospace}
.caption{color:var(--ink-3);font-size:13.5px;margin:8px 0 0;max-width:70ch}
.tw{overflow-x:auto;border:1px solid var(--rule);background:var(--surface);margin:14px 0}
table{border-collapse:collapse;width:100%;font-size:14px;min-width:640px}
th,td{padding:9px 12px;text-align:right;border-bottom:1px solid var(--rule);
  font-variant-numeric:tabular-nums;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{font-size:10.5px;letter-spacing:.08em;text-transform:uppercase;color:var(--ink-3);
  background:var(--surface-2);font-weight:600}
tbody tr:last-child td{border-bottom:none}
td.params{font-family:ui-monospace,monospace;font-size:12px;color:var(--ink-2);
  text-align:left;white-space:normal}
.method{color:var(--ink-2);font-size:14.5px;max-width:70ch}
.method li{margin-bottom:6px}
footer{margin-top:48px;padding-top:18px;border-top:1px solid var(--rule);
  color:var(--ink-3);font-size:13px}
"""


def render_html(report, generated_at: str | None = None) -> str:
    """Render a :class:`WalkForwardReport` as a standalone HTML document."""
    data = report.as_dict()
    summary = data["summary"]
    verdict = data["verdict"]
    windows = data["windows"]
    metric = data["selection_metric"]

    accent, headline = _VERDICT_STYLE.get(
        verdict["rating"], ("#5C6669", verdict["rating"])
    )
    stamp = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    concerns = "".join(
        f"<li>{_esc(c)}</li>" for c in verdict.get("concerns", [])
    )
    concerns_block = f'<ul class="concerns">{concerns}</ul>' if concerns else ""

    rows = "".join(
        f"""<tr>
          <td>{w['window'] + 1}</td>
          <td class="mono">{_esc((w['test_start'] or '')[:10])}</td>
          <td class="{_cls(w['in_sample']['total_return'])}">{_signed(w['in_sample']['total_return'])}</td>
          <td class="{_cls(w['out_of_sample']['total_return'])}">{_signed(w['out_of_sample']['total_return'])}</td>
          <td class="{_cls(w['benchmark']['total_return'])}">{_signed(w['benchmark']['total_return'])}</td>
          <td class="{_cls(w['excess_return'])}"><strong>{_signed(w['excess_return'])}</strong></td>
          <td>{_fmt(w['out_of_sample']['sharpe'])}</td>
          <td>{w['out_of_sample']['total_trades']}</td>
          <td class="params">{_esc(', '.join(f'{k}={v}' for k, v in w['params'].items()) or '—')}</td>
        </tr>"""
        for w in windows
    )

    stability = data.get("parameter_stability") or {}
    if stability:
        stability_rows = "".join(
            f"""<tr>
              <td class="mono">{_esc(name)}</td>
              <td>{_fmt(v['mean'])}</td>
              <td>{_fmt(v['stdev'])}</td>
              <td class="{'neg' if (v.get('coefficient_of_variation') or 0) > 0.5 else 'pos'}">
                {_fmt(v.get('coefficient_of_variation'), 3)}</td>
              <td class="params">{_esc(', '.join(map(str, v['values'])))}</td>
            </tr>"""
            for name, v in stability.items()
        )
        stability_block = f"""
<h2>Parameter stability</h2>
<p class="caption">How much the search moved between windows. A coefficient of
variation above 0.5 means the optimiser kept landing somewhere different each
time, which is what fitting noise looks like — however good the returns are.</p>
<div class="tw"><table>
  <thead><tr><th>Parameter</th><th>Mean</th><th>Stdev</th>
    <th>Coef. of variation</th><th>Selected per window</th></tr></thead>
  <tbody>{stability_rows}</tbody>
</table></div>"""
    else:
        stability_block = ""

    deflation = data.get("deflation")
    if deflation and deflation["n_observations"] >= 10:
        survives = deflation["survives_deflation"]
        mintrl = deflation["min_track_record"]
        mintrl_row = ""
        if mintrl and not survives:
            mintrl_row = f"""
  <div class="cell"><span class="k">Track record needed</span>
    <span class="v">{mintrl:,}</span></div>"""

        warn_items = "".join(
            f"<li>{_esc(w)}</li>" for w in deflation.get("warnings", [])
        )
        warn_block = f'<ul class="concerns">{warn_items}</ul>' if warn_items else ""

        deflation_block = f"""
<h2>Multiple testing</h2>
<p class="caption">Searching a parameter grid and reporting the best result
biases that result upward whether or not the strategy has any edge. With enough
attempts, something looks good. These numbers say how good, by chance alone.</p>
<div class="grid">
  <div class="cell"><span class="k">Combinations tried</span>
    <span class="v">{deflation['n_trials']}</span></div>
  <div class="cell"><span class="k">Sharpe (per bar)</span>
    <span class="v {_cls(deflation['sharpe'])}">{_fmt(deflation['sharpe'], 4)}</span></div>
  <div class="cell"><span class="k">Best-by-chance</span>
    <span class="v">{_fmt(deflation['expected_max_sharpe'], 4)}</span></div>
  <div class="cell"><span class="k">Deflated Sharpe</span>
    <span class="v {'pos' if survives else 'neg'}">{_fmt(deflation['deflated_sharpe'] * 100, 1, '%')}</span></div>{mintrl_row}
</div>
<div class="card">
  <p>{_esc(deflation['interpretation'])}</p>
  {warn_block}
</div>
<p class="caption"><strong>Deflated Sharpe</strong> is the probability the result
reflects skill rather than selection, measured against what the best of
{deflation['n_trials']} zero-edge attempts would be expected to produce. The
conventional bar is 95%. It also accounts for the shape of the returns —
skew {deflation['skew']:+.2f} and kurtosis {deflation['kurtosis']:.1f} against
3.0 for a normal distribution — because a plain Sharpe overstates a strategy
that wins small, loses big, and has fat tails.</p>"""
    else:
        deflation_block = ""

    warnings = data.get("warnings") or []
    warnings_block = ""
    if warnings:
        items = "".join(f"<li>{_esc(w)}</li>" for w in warnings)
        warnings_block = f'<h2>Warnings</h2><ul class="concerns">{items}</ul>'

    excess_chart = _excess_chart(windows)
    scatter = _is_vs_oos_chart(windows, metric)

    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Walk-forward — {_esc(data['strategy'])} on {_esc(data['symbol'])}</title>
<style>{_CSS}
:root{{--accent:{accent}}}</style>
</head><body><div class="wrap">

<h1>{_esc(data['strategy'])} on {_esc(data['symbol'])}</h1>
<p class="sub">Walk-forward analysis · {_esc(data['granularity'])} ·
{data['num_windows']} windows · parameters selected on {_esc(metric)}</p>

<div class="verdict">
  <div class="rating">{_esc(headline)}</div>
  <p>{_esc(verdict['summary'])}</p>
  {concerns_block}
</div>

<div class="grid">
  <div class="cell"><span class="k">Mean OOS return</span>
    <span class="v {_cls(summary['mean_oos_return'])}">{_signed(summary['mean_oos_return'])}</span></div>
  <div class="cell"><span class="k">Buy &amp; hold</span>
    <span class="v {_cls(summary['mean_benchmark_return'])}">{_signed(summary['mean_benchmark_return'])}</span></div>
  <div class="cell"><span class="k">Excess</span>
    <span class="v {_cls(summary['mean_excess_return'])}">{_signed(summary['mean_excess_return'])}</span></div>
  <div class="cell"><span class="k">Beat benchmark</span>
    <span class="v">{summary['windows_beating_benchmark']}/{data['num_windows']}</span></div>
  <div class="cell"><span class="k">IS→OOS degradation</span>
    <span class="v {_cls(-summary['degradation'])}">{_fmt(summary['degradation'], 3)}</span></div>
</div>

<h2>Excess return per window</h2>
<div class="card">{excess_chart}</div>
<p class="caption">Out-of-sample return minus buy-and-hold over the same period.
Bars below the line are windows where simply holding the asset would have done
better. Beating zero is not the bar; beating the benchmark is.</p>

{'<h2>In-sample vs out-of-sample</h2><div class="card">' + scatter + '</div>'
 '<p class="caption">Each point is one window. The dashed diagonal is a strategy '
 'that held up exactly. Points below it degraded once the parameters met data '
 'they were not fitted to — a cloud sitting well below the line is the '
 'signature of a curve-fitted search.</p>' if scatter else ''}

<h2>Per-window results</h2>
<div class="tw"><table>
  <thead><tr>
    <th>#</th><th>Test from</th><th>IS return</th><th>OOS return</th>
    <th>Benchmark</th><th>Excess</th><th>OOS Sharpe</th><th>Trades</th>
    <th>Parameters</th>
  </tr></thead>
  <tbody>{rows}</tbody>
</table></div>

{deflation_block}
{stability_block}
{warnings_block}

<h2>Method</h2>
<ul class="method">
  <li>Parameters are selected from each training window's own results, held in
      memory. They are never read back from a shared table — doing so is how an
      earlier version scored "out-of-sample" windows with parameters fitted on
      the test period.</li>
  <li>A purge gap separates training from testing, so an indicator lookback or
      an open position cannot straddle the boundary.</li>
  <li>Out-of-sample windows do not overlap, so no bar is counted twice.</li>
  <li>Selection defaults to Sharpe. Selecting on total return reliably picks
      the most over-fitted corner of the parameter grid.</li>
  <li>Each window is scored against buy-and-hold over the same period.</li>
  <li>The deflated Sharpe corrects for how many parameter combinations were
      searched, and for the skew and fat tails of the actual returns
      (Bailey &amp; L&oacute;pez de Prado, 2014).</li>
</ul>

<footer>
  Generated {_esc(stamp)} · Crypto Quant Platform<br>
  Past performance does not predict future results. This is a measurement of
  historical behaviour, not a recommendation.
</footer>

</div></body></html>"""


def write_html(report, path: str, generated_at: str | None = None) -> str:
    """Write the report to *path* and return the path."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(render_html(report, generated_at=generated_at))
    return path
