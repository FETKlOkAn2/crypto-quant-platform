"""
test_reconciliation.py -- Does the exchange agree with what we think we hold?
============================================================================

Every risk control in this platform reasons about an in-memory belief:
exposure limits, correlation blocks, and stop-loss enforcement all read
``Risk_Handler.active_trades``. Nothing verified that belief against the
venue.

The case that motivates the feature, and the one this file guards hardest:
**we track a position the exchange does not have.** A stop-loss is then
being enforced against something that no longer exists, so the risk engine
believes it is protecting capital that is not there. That must be critical
and must halt trading.
"""

from unittest.mock import MagicMock

import pytest

from core.trading.reconciliation import (
    CRITICAL,
    OK,
    WARN,
    Drift,
    Reconciler,
)
from core.trading.risk import Risk_Handler


@pytest.fixture
def risk():
    return Risk_Handler(initial_balance=10_000.0)


@pytest.fixture
def client():
    c = MagicMock()
    c.get_account_balance.return_value = 10_000.0
    c.get_extended_balance.return_value = 0.0
    return c


@pytest.fixture
def reconciler(client, risk):
    return Reconciler(client=client, risk=risk)


def _track(risk, symbol="XXBTZUSD", size=0.5, entry=30_000.0, trade_id="t1"):
    risk.register_trade(
        trade_id=trade_id, symbol=symbol, entry_price=entry,
        position_size=size, stop_loss_price=risk.stop_loss_for(entry),
    )


# ═════════════════════════════════════════════════════════════════
# The dangerous direction
# ═════════════════════════════════════════════════════════════════

class TestPhantomPosition:
    """We think we hold it; the exchange says we do not."""

    def test_is_critical(self, reconciler, risk, client):
        _track(risk, size=0.5)
        client.get_extended_balance.return_value = 0.0

        report = reconciler.reconcile()

        assert report.status == CRITICAL
        assert not report.in_sync
        drift = report.drifts[0]
        assert drift.severity == CRITICAL
        assert "exchange reports" in drift.detail

    def test_halts_trading(self, reconciler, risk, client):
        _track(risk, size=0.5)
        client.get_extended_balance.return_value = 0.0

        assert not risk.is_halted
        report = reconciler.reconcile()

        assert report.halted is True
        assert risk.is_halted, "a phantom position must stop new trades"
        assert "reconciliation" in risk.halt_reason

    def test_halted_risk_handler_refuses_new_positions(self, reconciler, risk, client):
        """The halt has to actually block trading, not just set a flag."""
        _track(risk, size=0.5)
        client.get_extended_balance.return_value = 0.0
        reconciler.reconcile()

        allowed, reason = risk.can_open_new_position("XETHZUSD")
        assert allowed is False
        assert "halt" in reason.lower()
        assert risk.calculate_position_size("XETHZUSD", 3000, 2940) == 0

    def test_halting_can_be_disabled(self, client, risk):
        """Some operators want alerting without an automatic stop."""
        _track(risk, size=0.5)
        client.get_extended_balance.return_value = 0.0

        report = Reconciler(client, risk, halt_on_critical=False).reconcile()

        assert report.status == CRITICAL
        assert report.halted is False
        assert not risk.is_halted


# ═════════════════════════════════════════════════════════════════
# Classification
# ═════════════════════════════════════════════════════════════════

class TestClassification:

    def test_exact_match_is_ok(self, reconciler, risk, client):
        _track(risk, size=0.5)
        client.get_extended_balance.return_value = 0.5

        report = reconciler.reconcile()
        assert report.status == OK
        assert report.in_sync

    def test_small_difference_is_within_tolerance(self, reconciler, risk, client):
        """Lot rounding and fees taken in the base asset are normal."""
        _track(risk, size=0.5)
        client.get_extended_balance.return_value = 0.4975   # 0.5% under

        assert reconciler.reconcile().status == OK

    def test_partial_fill_is_a_warning(self, reconciler, risk, client):
        _track(risk, size=0.5)
        client.get_extended_balance.return_value = 0.475    # 5% under

        report = reconciler.reconcile()
        assert report.status == WARN
        assert not report.halted
        assert "partial fill" in report.drifts[0].detail

    def test_large_difference_is_critical(self, reconciler, risk, client):
        _track(risk, size=0.5)
        client.get_extended_balance.return_value = 0.25     # 50% under

        report = reconciler.reconcile()
        assert report.status == CRITICAL
        assert report.halted

    def test_untracked_holding_warns_but_does_not_halt(self, reconciler, client):
        """A manual trade is worth surfacing, not worth stopping for.

        Nothing is being mis-protected: there is no phantom stop-loss.
        """
        client.get_extended_balance.return_value = 1.25

        report = reconciler.reconcile(extra_symbols=["XXBTZUSD"])

        assert report.status == WARN
        assert report.halted is False
        assert "not tracking" in report.drifts[0].detail

    def test_nothing_on_either_side_is_ok(self, reconciler, client):
        client.get_extended_balance.return_value = 0.0
        report = reconciler.reconcile(extra_symbols=["XXBTZUSD"])
        assert report.status == OK

    def test_dust_is_not_reported_as_a_position(self, reconciler, client):
        """Float residue must not look like an untracked holding."""
        client.get_extended_balance.return_value = 1e-12
        report = reconciler.reconcile(extra_symbols=["XXBTZUSD"])
        assert report.status == OK

    def test_thresholds_are_configurable(self, client, risk):
        _track(risk, size=0.5)
        client.get_extended_balance.return_value = 0.475    # 5% under

        strict = Reconciler(client, risk, tolerance=0.001,
                            critical_threshold=0.02, halt_on_critical=False)
        assert strict.reconcile().status == CRITICAL

        loose = Reconciler(client, risk, tolerance=0.10)
        assert loose.reconcile().status == OK


# ═════════════════════════════════════════════════════════════════
# Failure handling
# ═════════════════════════════════════════════════════════════════

class TestFailureHandling:

    def test_a_failed_balance_lookup_is_critical(self, reconciler, risk, client):
        """Unable to verify is not the same as verified fine."""
        _track(risk, size=0.5)
        client.get_extended_balance.side_effect = ConnectionError("exchange down")

        report = reconciler.reconcile()

        assert report.status == CRITICAL
        assert "Could not read the exchange balance" in report.drifts[0].detail

    def test_reconcile_never_raises(self, reconciler, risk, client):
        """A throw here would take down the loop it exists to protect."""
        _track(risk, size=0.5)
        client.get_extended_balance.side_effect = RuntimeError("boom")
        client.get_account_balance.side_effect = RuntimeError("boom")

        report = reconciler.reconcile()      # must not raise
        assert report.status == CRITICAL

    def test_cash_balance_failure_is_not_fatal(self, reconciler, risk, client):
        _track(risk, size=0.5)
        client.get_extended_balance.return_value = 0.5
        client.get_account_balance.side_effect = RuntimeError("no cash endpoint")

        report = reconciler.reconcile()
        assert report.status == OK
        assert report.cash_balance is None

    def test_it_never_places_an_order(self, reconciler, risk, client):
        """Read-only by design: auto-correcting a mismatch is a trading
        decision, and this process has just been shown to be out of sync."""
        _track(risk, size=0.5)
        client.get_extended_balance.return_value = 0.0

        reconciler.reconcile()

        client.add_order.assert_not_called()
        client.edit_order.assert_not_called()


# ═════════════════════════════════════════════════════════════════
# Aggregation and reporting
# ═════════════════════════════════════════════════════════════════

class TestReport:

    def test_sums_multiple_trades_on_one_symbol(self, reconciler, risk, client):
        _track(risk, size=0.3, trade_id="t1")
        _track(risk, size=0.2, trade_id="t2")
        client.get_extended_balance.return_value = 0.5

        report = reconciler.reconcile()
        assert report.status == OK
        assert report.drifts[0].intended == pytest.approx(0.5)

    def test_worst_severity_wins(self, reconciler, risk, client):
        _track(risk, symbol="XXBTZUSD", size=0.5, trade_id="btc")
        _track(risk, symbol="XETHZUSD", size=2.0, trade_id="eth")
        client.get_extended_balance.side_effect = lambda s: (
            0.5 if s == "XXBTZUSD" else 0.0        # ETH is a phantom
        )

        report = reconciler.reconcile()
        assert report.status == CRITICAL
        assert len(report.by_severity(OK)) == 1
        assert len(report.by_severity(CRITICAL)) == 1

    def test_difference_pct_is_none_when_nothing_intended(self):
        drift = Drift("X", intended=0.0, actual=5.0, severity=WARN, detail="")
        assert drift.difference_pct is None
        assert drift.as_dict()["difference_pct"] is None

    def test_report_is_json_serialisable(self, reconciler, risk, client):
        import json
        _track(risk, size=0.5)
        client.get_extended_balance.return_value = 0.4
        json.dumps(reconciler.reconcile().as_dict())

    def test_summary_names_the_problem(self, reconciler, risk, client):
        _track(risk, size=0.5)
        client.get_extended_balance.return_value = 0.0
        assert "critical" in reconciler.reconcile().summary.lower()

    def test_counts_are_reported(self, reconciler, risk, client):
        _track(risk, size=0.5)
        client.get_extended_balance.return_value = 0.5
        counts = reconciler.reconcile().as_dict()["counts"]
        assert counts == {"ok": 1, "warn": 0, "critical": 0}

    def test_no_positions_is_ok_not_an_error(self, reconciler):
        report = reconciler.reconcile()
        assert report.status == OK
        assert "No positions" in report.summary


# ═════════════════════════════════════════════════════════════════
# Against the paper client — the real interface, not a mock
# ═════════════════════════════════════════════════════════════════

class TestAgainstPaperClient:
    """The paper client implements the same interface as a live exchange,
    so reconciliation is exercised end to end in paper mode."""

    @pytest.fixture
    def paper(self):
        from core.paper_trading.client import PaperClient
        return PaperClient(initial_balance=10_000.0)

    def test_empty_account_reconciles_clean(self, paper, risk):
        report = Reconciler(paper, risk).reconcile(extra_symbols=["XXBTZUSD"])
        assert report.status == OK
        assert report.cash_balance == pytest.approx(10_000.0)

    def test_untracked_paper_position_is_detected(self, paper, risk):
        paper.update_price("XXBTZUSD", 30_000.0)
        paper.add_order(type_of_order="buy", symbol="XXBTZUSD",
                        volume=0.1, price=30_000.0)

        report = Reconciler(paper, risk).reconcile(extra_symbols=["XXBTZUSD"])

        held = paper.get_extended_balance("XXBTZUSD")
        if held > 0:
            assert report.status == WARN
            assert "not tracking" in report.drifts[0].detail
        else:
            pytest.skip("order did not fill in the paper engine")

    def test_phantom_against_paper_client_halts(self, paper, risk):
        _track(risk, size=0.5)      # nothing was ever bought
        report = Reconciler(paper, risk).reconcile()
        assert report.status == CRITICAL
        assert risk.is_halted
