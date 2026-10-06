"""One definition of how many periods there are in a year.

Sharpe, Sortino and Calmar are all a per-period figure multiplied by
``sqrt(periods_per_year)``. That number used to be decided independently in
three places:

1. ``walk_forward._annualisation_factor`` — the buy-and-hold benchmark
2. vectorbt's global ``settings.returns.year_freq`` — the strategy metrics
3. ``walk_forward._trial_sharpes`` — de-annualising before deflation

All three happened to say 365 days, so they agreed, and nothing in the code
said they had to. That is the dangerous kind of correct: the coupling was a
coincidence, and vectorbt's copy lives in another library's global settings
where nobody editing this repo would think to look.

It matters because the three are not symmetric if they drift apart:

- Change only (1) and the benchmark moves while the strategy does not, so
  outperformance appears or vanishes from units alone — against the exact
  benchmark the project's headline finding rests on.
- Change only (3) and the de-annualised trial Sharpes shrink, which shrinks
  E[max SR], which *lowers* the deflation bar. Overfit strategies start
  passing. A careless fix disables the one guard the platform exists for.

So they are defined here once, vectorbt is told explicitly rather than left
on its default, and ``tests/test_annualisation.py`` asserts the three agree
for every granularity.

365 is correct for crypto, which trades continuously. A venue with a
trading calendar — equities, futures — has roughly 252 sessions a year, and
moving this constant is not enough on its own: see ``docs/ROADMAP.md``.
"""

from __future__ import annotations

import math

from core.config.constants import GRANULARITY_TO_FREQ, GRANULARITY_TO_SECONDS

#: Seconds in a trading year. 365 days: crypto has no session calendar.
TRADING_PERIODS_PER_YEAR: int = 365 * 24 * 3600

#: What vectorbt must be told, so its annualisation matches ours.
VECTORBT_YEAR_FREQ: str = "365 days"


def periods_per_year(granularity: str) -> float:
    """How many bars of *granularity* fit in a trading year."""
    seconds = GRANULARITY_TO_SECONDS.get(granularity, 3600)
    return TRADING_PERIODS_PER_YEAR / seconds


def annualisation_factor(granularity: str) -> float:
    """The ``sqrt(periods_per_year)`` multiplier for a per-period ratio."""
    return math.sqrt(periods_per_year(granularity))


def apply_to_vectorbt() -> None:
    """Pin vectorbt's annualisation to ours instead of trusting its default.

    Called at import time by every module that imports vectorbt. Without it
    the strategy metrics are annualised by whatever vectorbt ships as its
    default, which is a different library's decision and can change under a
    version bump without a single line of this repo changing.
    """
    import vectorbt as vbt

    vbt.settings.returns["year_freq"] = VECTORBT_YEAR_FREQ


def vectorbt_factor(granularity: str) -> float:
    """What vectorbt will actually use, read back from its live settings.

    Exists so a test can compare vectorbt's view against ours rather than
    assuming :func:`apply_to_vectorbt` worked.
    """
    import pandas as pd
    import vectorbt as vbt

    year = pd.Timedelta(vbt.settings.returns["year_freq"])
    freq = pd.Timedelta(GRANULARITY_TO_FREQ[granularity])
    return math.sqrt(year / freq)
