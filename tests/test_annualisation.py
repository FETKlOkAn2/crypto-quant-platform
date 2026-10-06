"""The three annualisation paths must agree, and a symbol must survive storage.

Both of these are regressions for bugs that were silent: nothing failed, no
exception was raised, and the numbers looked plausible. They are the kind
that only surface when someone extends the platform — a new venue, a new
asset class — which is exactly when nobody is looking for them.
"""

import math

import pytest

from core.config import annualisation
from core.config.constants import GRANULARITY_TO_SECONDS
from core.db_manipulation.historical_data_repository import (
    symbol_from_table,
    table_name_for,
)

GRANULARITIES = sorted(GRANULARITY_TO_SECONDS)


# ══════════════════════════════════════════════════════════════
# ANNUALISATION — one constant, three consumers
# ══════════════════════════════════════════════════════════════

class TestAnnualisationAgreement:
    """Sharpe is a per-period figure times sqrt(periods per year).

    Three places decide that number: the buy-and-hold benchmark, vectorbt's
    strategy metrics, and the de-annualisation feeding deflated Sharpe. They
    used to agree by coincidence. If they drift apart the failures are
    asymmetric and both are bad: a benchmark-only change invents or destroys
    outperformance out of units, and a de-annualisation-only change *lowers*
    the deflation bar so overfit strategies start passing.
    """

    @pytest.mark.parametrize("granularity", GRANULARITIES)
    def test_vectorbt_matches_ours(self, granularity):
        annualisation.apply_to_vectorbt()
        assert annualisation.vectorbt_factor(granularity) == pytest.approx(
            annualisation.annualisation_factor(granularity), rel=1e-12
        ), (
            f"vectorbt annualises {granularity} differently from this repo. "
            "Strategy Sharpe comes from vectorbt, benchmark Sharpe does not, "
            "so they would be measured on different scales and compared anyway."
        )

    @pytest.mark.parametrize("granularity", GRANULARITIES)
    def test_walk_forward_matches_ours(self, granularity):
        from core.backtesting.walk_forward import _annualisation_factor

        assert _annualisation_factor(granularity) == pytest.approx(
            annualisation.annualisation_factor(granularity), rel=1e-12
        )

    @pytest.mark.parametrize("granularity", GRANULARITIES)
    def test_factor_is_the_root_of_the_period_count(self, granularity):
        """The deflation path uses periods_per_year; the metrics path uses its
        square root. If these ever stop being the same quantity, a trial
        Sharpe would be de-annualised on a different clock than it was
        annualised on."""
        assert annualisation.annualisation_factor(granularity) == pytest.approx(
            math.sqrt(annualisation.periods_per_year(granularity)), rel=1e-12
        )

    def test_daily_crypto_is_365_not_252(self):
        """Crypto has no session calendar, so 365 is right here.

        Pinned deliberately: a venue with trading hours needs ~252, and
        changing this constant alone is not enough to make the platform
        correct for one. See docs/ROADMAP.md.
        """
        assert annualisation.periods_per_year("ONE_DAY") == 365
        assert annualisation.annualisation_factor("ONE_DAY") == pytest.approx(
            19.1049731745, rel=1e-9
        )

    def test_unknown_granularity_does_not_explode(self):
        assert annualisation.periods_per_year("NOT_A_GRANULARITY") > 0


# ══════════════════════════════════════════════════════════════
# SYMBOL STORAGE — write and read must be inverses
# ══════════════════════════════════════════════════════════════

class TestSymbolRoundTrip:
    """A symbol written to the database must be findable by its own name.

    The read used to take the first two underscore-separated parts of the
    table name, which assumed every symbol looks like BASE-QUOTE. Anything
    else was written successfully and then became unreachable: the lookup
    name never matched the storage name, so the caller reported "no
    historical data, seed it first" while the rows sat in the table.
    """

    @pytest.mark.parametrize("symbol", [
        "BTC-USD",        # Coinbase — the only shape that used to work
        "ETH-USD",
        "CC",             # single token: cocoa, and the original report
        "XXBTZUSD",       # Kraken symbols carry no dash at all
        "AAVEUSD",
        "CC-USD",
        "BTC-USD-PERP",   # more than two parts
    ])
    @pytest.mark.parametrize("granularity", ["ONE_DAY", "ONE_MINUTE", "SIX_HOUR"])
    def test_symbol_survives_the_round_trip(self, symbol, granularity):
        table = table_name_for(symbol, granularity)
        assert symbol_from_table(table, granularity) == symbol

    def test_single_token_symbol_was_the_failing_case(self):
        """The specific regression, spelled out.

        'CC' + ONE_DAY stored as CC_one_day and read back as 'CC-one'.
        """
        table = table_name_for("CC", "ONE_DAY")
        assert table == "CC_one_day"
        assert symbol_from_table(table, "ONE_DAY") == "CC"
        assert "-".join(table.split("_")[:2]) == "CC-one"  # what it used to do

    def test_a_table_from_another_granularity_is_rejected(self):
        """Returning None lets the caller skip it. The old code would have
        happily produced a symbol from a table it should not have read."""
        assert symbol_from_table("BTC_USD_one_day", "ONE_MINUTE") is None

    @pytest.mark.parametrize("granularity", GRANULARITIES)
    def test_every_granularity_round_trips(self, granularity):
        for symbol in ("BTC-USD", "CC", "XXBTZUSD"):
            table = table_name_for(symbol, granularity)
            assert symbol_from_table(table, granularity) == symbol
