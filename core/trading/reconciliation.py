"""
Position reconciliation — does the exchange agree with what we think we hold?

Why this exists
---------------
Every other safety mechanism in this platform reasons about
``Risk_Handler.active_trades``: exposure limits, correlation blocks,
stop-loss enforcement. All of it is built on an in-memory belief about
what is held, and nothing was checking that belief against reality.

The belief goes wrong routinely:

* **Partial fills.** An order for 0.5 BTC fills 0.31. We record 0.5.
* **Rejected orders.** The order errored after we registered the trade.
* **Fees charged in base currency.** Some venues take the fee out of the
  asset, so the position is slightly smaller than the fill.
* **Manual intervention.** Someone closed a position from the exchange UI.
* **Restarts.** ``active_trades`` is in-memory; a restart loses it while
  the exchange still holds the position.
* **Liquidation.** The position is gone and we are still tracking a stop
  for it.

The dangerous direction is *we think we hold something the exchange does
not*, because that means a stop-loss is being enforced against a position
that no longer exists — the risk engine believes it is protecting capital
that is not there. That is treated as critical and halts trading by
default.

Design
------
Read-only. This module never places or cancels an order. Reconciliation
that auto-corrects is a much larger commitment: deciding to sell into a
market to "fix" a mismatch is a trading decision, and doing it from a
process that has just been shown to be out of sync with reality is how a
small bookkeeping bug becomes a large realised loss. It reports and halts;
a human decides.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

OK, WARN, CRITICAL = "ok", "warn", "critical"

# Fractional difference between intended and actual that is treated as noise.
# Exchanges round order sizes to a lot step and some deduct fees from the
# base asset, so an exact match is not expected.
DEFAULT_TOLERANCE = 0.01        # 1%
DEFAULT_CRITICAL_THRESHOLD = 0.10   # 10%

_SEVERITY_RANK = {OK: 0, WARN: 1, CRITICAL: 2}


@dataclass
class Drift:
    """Difference between the intended and actual holding of one symbol."""

    symbol: str
    intended: float
    actual: float
    severity: str
    detail: str

    @property
    def difference(self) -> float:
        """Actual minus intended, in base units. Negative means we hold less."""
        return self.actual - self.intended

    @property
    def difference_pct(self) -> float | None:
        """Difference as a fraction of the intended size.

        None when nothing was intended — a percentage against zero is
        meaningless, and reporting ``inf`` would poison any aggregation.
        """
        if self.intended == 0:
            return None
        return self.difference / abs(self.intended)

    def as_dict(self) -> dict:
        pct = self.difference_pct
        return {
            "symbol": self.symbol,
            "intended": round(self.intended, 10),
            "actual": round(self.actual, 10),
            "difference": round(self.difference, 10),
            "difference_pct": round(pct * 100, 4) if pct is not None else None,
            "severity": self.severity,
            "detail": self.detail,
        }


@dataclass
class ReconciliationReport:
    """The outcome of one reconciliation pass."""

    checked_at: float = field(default_factory=time.time)
    drifts: list[Drift] = field(default_factory=list)
    cash_balance: float | None = None
    halted: bool = False
    halt_reason: str | None = None
    error: str | None = None

    @property
    def status(self) -> str:
        if self.error:
            return CRITICAL
        if not self.drifts:
            return OK
        return max((d.severity for d in self.drifts), key=_SEVERITY_RANK.get)

    @property
    def in_sync(self) -> bool:
        return self.status == OK and not self.error

    def by_severity(self, severity: str) -> list[Drift]:
        return [d for d in self.drifts if d.severity == severity]

    @property
    def summary(self) -> str:
        if self.error:
            return f"Reconciliation could not complete: {self.error}"
        if not self.drifts:
            return "No positions to reconcile."
        if self.in_sync:
            return f"All {len(self.drifts)} position(s) match the exchange."

        critical = self.by_severity(CRITICAL)
        warn = self.by_severity(WARN)
        parts = []
        if critical:
            parts.append(
                f"{len(critical)} critical mismatch(es): "
                + "; ".join(d.detail for d in critical)
            )
        if warn:
            parts.append(f"{len(warn)} position(s) drifting within tolerance limits")
        return ". ".join(parts) + "."

    def as_dict(self) -> dict:
        return {
            "checked_at": self.checked_at,
            "status": self.status,
            "in_sync": self.in_sync,
            "summary": self.summary,
            "halted": self.halted,
            "halt_reason": self.halt_reason,
            "error": self.error,
            "cash_balance": self.cash_balance,
            "positions": [d.as_dict() for d in self.drifts],
            "counts": {
                "ok": len(self.by_severity(OK)),
                "warn": len(self.by_severity(WARN)),
                "critical": len(self.by_severity(CRITICAL)),
            },
        }


class Reconciler:
    """Compares intended positions against exchange balances."""

    def __init__(self, client, risk,
                 tolerance: float = DEFAULT_TOLERANCE,
                 critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD,
                 halt_on_critical: bool = True,
                 dust_threshold: float = 1e-8):
        """
        Args:
            client: Exchange client exposing ``get_extended_balance(symbol)``
                and ``get_account_balance()``. The paper client satisfies
                this too, so reconciliation is exercised in paper mode.
            risk: The ``Risk_Handler`` holding the intended positions.
            tolerance: Fractional difference treated as noise.
            critical_threshold: Fractional difference treated as critical.
            halt_on_critical: Halt trading when a critical mismatch is found.
            dust_threshold: Absolute holding below which a balance counts as
                zero, so float residue is not reported as an untracked
                position.
        """
        self.client = client
        self.risk = risk
        self.tolerance = float(tolerance)
        self.critical_threshold = float(critical_threshold)
        self.halt_on_critical = halt_on_critical
        self.dust_threshold = float(dust_threshold)

    # ── intended state ───────────────────────────────────────────

    def intended_positions(self) -> dict[str, float]:
        """Sum registered position sizes per symbol, in base units."""
        positions: dict[str, float] = {}
        for trade in self.risk.active_trades.values():
            symbol = trade.get("symbol")
            if not symbol:
                continue
            positions[symbol] = positions.get(symbol, 0.0) + float(
                trade.get("position_size") or 0.0
            )
        return positions

    # ── classification ───────────────────────────────────────────

    def _classify(self, symbol: str, intended: float, actual: float) -> Drift:
        """Decide how bad one mismatch is."""
        intended_is_zero = abs(intended) <= self.dust_threshold
        actual_is_zero = abs(actual) <= self.dust_threshold

        if intended_is_zero and actual_is_zero:
            return Drift(symbol, intended, actual, OK, "No position on either side.")

        if intended_is_zero and not actual_is_zero:
            # Not necessarily an error — a manual trade, or a holding that
            # predates this process. Worth surfacing, not worth halting for:
            # no stop-loss is being enforced against a phantom.
            return Drift(
                symbol, intended, actual, WARN,
                f"Exchange holds {actual:.8f} {symbol} that this platform is "
                "not tracking. Likely a manual trade or a position from before "
                "the process started.",
            )

        if actual_is_zero and not intended_is_zero:
            # The dangerous direction.
            return Drift(
                symbol, intended, actual, CRITICAL,
                f"Tracking {intended:.8f} {symbol} but the exchange reports "
                "none. The position was closed, liquidated or never filled, "
                "and its stop-loss is being enforced against nothing.",
            )

        difference = abs(actual - intended) / abs(intended)
        if difference <= self.tolerance:
            return Drift(symbol, intended, actual, OK,
                         "Within tolerance (lot rounding or fees taken in kind).")
        if difference <= self.critical_threshold:
            return Drift(
                symbol, intended, actual, WARN,
                f"Holding differs from intent by {difference * 100:.2f}%, "
                "beyond the tolerance for rounding and fees. Likely a partial fill.",
            )
        return Drift(
            symbol, intended, actual, CRITICAL,
            f"Holding differs from intent by {difference * 100:.2f}%. Position "
            "sizing and stop-loss levels are being applied to the wrong quantity.",
        )

    # ── the pass ─────────────────────────────────────────────────

    def reconcile(self, extra_symbols: list[str] | None = None) -> ReconciliationReport:
        """Compare intended against actual and return a report.

        Args:
            extra_symbols: Additional symbols to check even when nothing is
                tracked for them, so untracked holdings can be discovered.

        Never raises: a reconciliation that throws would take down the
        trading loop it is supposed to protect. Failures are reported on
        the report itself, and a failed pass is treated as critical —
        being unable to verify the position is not the same as verifying
        it is fine.
        """
        report = ReconciliationReport()

        try:
            intended = self.intended_positions()
        except Exception as exc:
            logger.error("Could not read intended positions: %s", exc, exc_info=True)
            report.error = f"could not read intended positions: {exc}"
            return self._maybe_halt(report)

        symbols = sorted(set(intended) | set(extra_symbols or []))

        for symbol in symbols:
            try:
                actual = float(self.client.get_extended_balance(symbol) or 0.0)
            except Exception as exc:
                logger.error("Balance lookup failed for %s: %s", symbol, exc)
                report.drifts.append(Drift(
                    symbol, intended.get(symbol, 0.0), 0.0, CRITICAL,
                    f"Could not read the exchange balance: {exc}. Treating as "
                    "critical — an unverifiable position is not a verified one.",
                ))
                continue

            report.drifts.append(
                self._classify(symbol, intended.get(symbol, 0.0), actual)
            )

        try:
            report.cash_balance = float(self.client.get_account_balance())
        except Exception as exc:
            logger.warning("Could not read cash balance: %s", exc)

        return self._maybe_halt(report)

    def _maybe_halt(self, report: ReconciliationReport) -> ReconciliationReport:
        """Halt trading if the report is critical and halting is enabled."""
        if report.status != CRITICAL or not self.halt_on_critical:
            if report.status == CRITICAL:
                logger.error("RECONCILIATION CRITICAL — %s", report.summary)
            return report

        reason = f"reconciliation mismatch: {report.summary}"
        try:
            self.risk.halt(reason)
            report.halted = True
            report.halt_reason = reason
            logger.error(
                "TRADING HALTED by reconciliation. %s", report.summary
            )
        except Exception as exc:      # pragma: no cover - defensive
            logger.error("Failed to halt after critical reconciliation: %s", exc)
        return report
