"""
core/mcp/server.py -- MCP server exposing the trading platform.

Design notes
============

Why a separate process, not a Flask blueprint?
    MCP clients talk to servers over stdio (or a streamable HTTP transport).
    The protocol is request/response on typed tool calls, not REST. The
    natural home is its own process that *imports* the same service
    functions the webapp calls, with no HTTP indirection between the
    agent and the engine.

What does this server expose?
    A research-and-execution surface, not a live-trading control plane:
      * list_strategies          — discover the @register_strategy plug-ins
      * run_backtest             — vectorbt single backtest
      * run_walk_forward         — out-of-sample validation with a verdict
      * run_combined_backtest    — multi-strategy ensemble
      * start_paper_trading      — paper mode only (live is forbidden)
      * stop_paper_trading
      * get_trading_status
      * get_reconciliation       — do tracked positions match the exchange?
      * get_risk_state           — drawdown, halts, vol/corr estimates

Hard rule: paper only.
    `start_paper_trading` is hard-wired to mode="paper". There is no
    `start_live_trading` tool. An agent should never be able to move
    real money via this server. If you ever want live-from-agent, that
    has to be a different, explicitly-named tool with an extra confirm
    gate — don't bolt it onto this one.

Error contract.
    Every tool catches exceptions and returns a dict with `status` and
    `error` fields rather than raising. MCP clients surface raised
    exceptions as opaque protocol errors; structured dicts let the
    agent reason about failure modes.
"""

from __future__ import annotations

import logging
import os
from typing import Any
from unittest.mock import MagicMock

from mcp.server.fastmcp import FastMCP

from core.backtesting.walk_forward import SELECTION_METRICS
from core.webapp.services import trading_service
from core.webapp.services.backtest_service import (
    STRATEGY_MAP,
    get_strategy_class,
)
from core.webapp.services.backtest_service import (
    run_backtest as _run_backtest,
)
from core.webapp.services.backtest_service import (
    run_combined_backtest as _run_combined,
)
from core.webapp.services.backtest_service import (
    run_walk_forward as _run_walk_forward,
)

logger = logging.getLogger(__name__)

mcp = FastMCP("crypto-quant-platform")


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _ok(data: Any) -> dict:
    return {"status": "success", "data": data}


def _err(message: str, **extra: Any) -> dict:
    payload = {"status": "error", "error": message}
    payload.update(extra)
    return payload


def _coerce_stats(stats: Any) -> dict:
    """vectorbt returns a pandas Series with Timestamp / Timedelta entries.
    Convert to JSON-safe primitives so the MCP client can render it.
    """
    if stats is None:
        return {}
    try:
        import pandas as pd

        if hasattr(stats, "items"):
            out: dict = {}
            for key, value in stats.items():
                if pd.isna(value):
                    out[str(key)] = None
                elif isinstance(value, pd.Timestamp):
                    out[str(key)] = value.isoformat()
                elif isinstance(value, pd.Timedelta):
                    out[str(key)] = str(value)
                else:
                    try:
                        out[str(key)] = float(value)
                    except (TypeError, ValueError):
                        out[str(key)] = str(value)
            return out
    except Exception:
        pass
    return {"raw": str(stats)}


def _fake_flask_app():
    """Build the minimal app object trading_service.start_live_trading needs.

    It looks up ``app.extensions['socketio']``. The MCP server has no
    browser to push events to, so a MagicMock is exactly the right shape
    — every ``socketio.emit(...)`` call becomes a no-op.
    """
    app = MagicMock()
    app.extensions = {"socketio": MagicMock()}
    return app


# ---------------------------------------------------------------------
# Tools — discovery & metadata
# ---------------------------------------------------------------------

@mcp.tool()
def list_strategies() -> dict:
    """Return the names of every strategy registered via @register_strategy.

    Use this first when an agent needs to know what's available before
    calling run_backtest / run_walk_forward.
    """
    try:
        return _ok({"strategies": sorted(STRATEGY_MAP.keys())})
    except Exception as e:  # pragma: no cover — defensive
        logger.exception("list_strategies failed")
        return _err(str(e))


# ---------------------------------------------------------------------
# Tools — backtesting
# ---------------------------------------------------------------------

@mcp.tool()
def run_backtest(
    strategy: str,
    symbol: str,
    granularity: str = "ONE_HOUR",
    num_days: int = 30,
    sizing: bool = True,
) -> dict:
    """Run a single vectorbt backtest with transaction cost modeling.

    Args:
        strategy:    Strategy class name from list_strategies (e.g. "RSI").
        symbol:      Trading pair (e.g. "BTC-USD").
        granularity: Candle timeframe ("ONE_MINUTE" through "ONE_DAY").
        num_days:    Historical window in days.
        sizing:      Whether to apply Risk_Handler position sizing.

    Returns:
        {status, data: {stats: {Total Return [%], Sharpe Ratio, ...}}}
        or {status: "error", error: ...}.
    """
    try:
        cls = get_strategy_class(strategy)
        if cls is None:
            return _err(
                f"unknown strategy '{strategy}'",
                available=sorted(STRATEGY_MAP.keys()),
            )

        stats, _graph = _run_backtest(
            symbol=symbol,
            granularity=granularity,
            strategy_obj=cls,
            num_days=int(num_days),
            sizing=bool(sizing),
            best_params={},
            graph_callback=lambda _fig: "",  # skip PNG encoding in MCP
        )
        if stats is None:
            return _err("backtest produced no results")
        return _ok({"stats": _coerce_stats(stats)})
    except Exception as e:
        logger.exception("run_backtest failed")
        return _err(str(e))


@mcp.tool()
def run_walk_forward(
    strategy: str,
    symbol: str,
    granularity: str = "ONE_HOUR",
    num_days: int = 365,
    param_ranges: dict | None = None,
    mode: str = "rolling",
    selection_metric: str = "sharpe",
) -> dict:
    """Test whether a strategy holds up on data it was not fitted to.

    Parameters are selected on each training window only, with a purge
    gap before the test window, then scored once on unseen data. Use
    this rather than run_backtest when the question is "does this
    actually work?" instead of "what would this have returned?".

    Args:
        strategy:         Strategy class name from list_strategies.
        symbol:           Trading pair (e.g. "BTC-USD").
        granularity:      Candle timeframe.
        num_days:         Total history to analyse.
        param_ranges:     {param: [values]} to search per training window,
                          e.g. {"rsi_window": [10, 14, 20]}. Omit to test
                          the strategy's default parameters.
        mode:             "rolling" (fixed training width) or "anchored"
                          (training start pinned, window grows).
        selection_metric: "sharpe" (default), "total_return", "calmar"
                          or "sortino". Selecting on total_return tends
                          to pick the most over-fitted parameters.

    Returns:
        {status, data: {...}} where data includes per-window in-sample and
        out-of-sample metrics, a buy-and-hold benchmark per window,
        in-sample/out-of-sample degradation, parameter stability across
        windows, a deflated-Sharpe analysis correcting for how many
        parameter combinations were searched, and a plain-language verdict.

        The `deflation` block is the one to read when param_ranges was
        supplied: `deflated_sharpe` is the probability the result reflects
        skill rather than being the best of N attempts, and
        `expected_max_sharpe` is what N zero-edge attempts would produce by
        chance. Below 0.95 the result does not survive the correction.
    """
    try:
        cls = get_strategy_class(strategy)
        if cls is None:
            return _err(
                f"unknown strategy '{strategy}'",
                available=sorted(STRATEGY_MAP.keys()),
            )
        if mode not in ("rolling", "anchored"):
            return _err("mode must be 'rolling' or 'anchored'")
        if selection_metric not in SELECTION_METRICS:
            return _err(
                f"selection_metric must be one of {list(SELECTION_METRICS)}"
            )

        report = _run_walk_forward(
            symbol=symbol,
            granularity=granularity,
            strategy_cls=cls,
            num_days=int(num_days),
            param_ranges=param_ranges or {},
            mode=mode,
            selection_metric=selection_metric,
        )
        return _ok(report.as_dict())
    except ValueError as e:
        # Not enough history, or a bad argument — actionable by the caller.
        return _err(str(e))
    except Exception as e:
        logger.exception("run_walk_forward failed")
        return _err(str(e))


@mcp.tool()
def run_combined_backtest(
    strategies: list[str],
    symbol: str,
    granularity: str = "ONE_HOUR",
    num_days: int = 30,
    mode: str = "unanimity",
    sizing: bool = True,
) -> dict:
    """Backtest a Combined_Strategy ensemble of two or more strategies.

    Args:
        strategies:  List of strategy class names (length ≥ 2).
        symbol:      Trading pair.
        granularity: Candle timeframe.
        num_days:    Historical window in days.
        mode:        Voting mode — "unanimity", "majority", or "weighted".
        sizing:      Whether to apply Risk_Handler position sizing.

    Returns:
        {status, data: {stats}} or error.
    """
    try:
        if not isinstance(strategies, list) or len(strategies) < 2:
            return _err("strategies must be a list of at least 2 names")
        if mode not in ("unanimity", "majority", "weighted"):
            return _err("mode must be one of: unanimity, majority, weighted")

        unknown = [s for s in strategies if get_strategy_class(s) is None]
        if unknown:
            return _err(
                f"unknown strategies: {unknown}",
                available=sorted(STRATEGY_MAP.keys()),
            )

        stats, _graph = _run_combined(
            symbol=symbol,
            granularity=granularity,
            strategy_names=strategies,
            num_days=int(num_days),
            sizing=bool(sizing),
            mode=mode,
            weights=None,
            graph_callback=lambda _fig: "",
        )
        return _ok({"stats": _coerce_stats(stats)})
    except Exception as e:
        logger.exception("run_combined_backtest failed")
        return _err(str(e))


# ---------------------------------------------------------------------
# Tools — paper trading (PAPER ONLY — see module docstring)
# ---------------------------------------------------------------------

@mcp.tool()
def start_paper_trading(strategy: str | None = None) -> dict:
    """Start the LiveTrader in PAPER mode (simulated execution, no real orders).

    Forcibly sets mode="paper" — this server intentionally has no live
    trading tool. To move real money, deploy the production webapp and
    log in with real credentials.

    Args:
        strategy: Optional strategy class name. Defaults to RSI_ADX.

    Returns:
        {status, data: {mode, strategy}} or error.
    """
    try:
        if trading_service.is_trader_active():
            return _err("trading is already running")
        # Belt & suspenders: also pin the env var, in case anything
        # downstream checks TRADING_MODE.
        os.environ["TRADING_MODE"] = "paper"
        trading_service.start_live_trading(
            _fake_flask_app(),
            mode="paper",
            strategy_name=strategy,
        )
        return _ok({"mode": "paper", "strategy": strategy})
    except Exception as e:
        logger.exception("start_paper_trading failed")
        return _err(str(e))


@mcp.tool()
def stop_paper_trading() -> dict:
    """Stop the running paper trading loop.

    Returns:
        {status, data: {stopped: bool}} or error.
    """
    try:
        if not trading_service.is_trader_active():
            return _err("trading is not running")
        # stop_live_trading uses flask.current_app for socketio emit, which
        # we don't have. Stop the trader directly to bypass that path.
        inst = trading_service.get_live_trader_instance()
        if inst is None:
            return _err("no LiveTrader instance to stop")
        inst.stop()
        # Reset the module-level mode so future status calls show inactive.
        trading_service._current_trading_mode = None
        return _ok({"stopped": True})
    except Exception as e:
        logger.exception("stop_paper_trading failed")
        return _err(str(e))


@mcp.tool()
def get_trading_status() -> dict:
    """Return whether the trading loop is active and what it's running.

    Returns:
        {status, data: {trading_status, mode, strategy}}.
    """
    try:
        active = trading_service.is_trader_active()
        inst = trading_service.get_live_trader_instance()
        return _ok({
            "trading_status": "active" if active else "inactive",
            "mode": trading_service.get_current_trading_mode(),
            "strategy": getattr(inst, "strategy_name", None) if inst else None,
        })
    except Exception as e:
        logger.exception("get_trading_status failed")
        return _err(str(e))


@mcp.tool()
def get_risk_state() -> dict:
    """Snapshot the Risk_Handler — drawdown, halts, vol/correlation state.

    Only meaningful while trading is active (the Risk_Handler is owned by
    the LiveTrader instance). Returns null fields when nothing is running.

    Returns:
        {status, data: {balance, drawdown, halted, halt_reason,
                        circuit_breaker, active_trades, volatilities}}
    """
    try:
        inst = trading_service.get_live_trader_instance()
        if inst is None or not hasattr(inst, "risk"):
            return _ok({
                "active": False,
                "message": "no LiveTrader running",
            })

        risk = inst.risk
        # Per-symbol realized vol estimates (only for symbols with history)
        vols: dict[str, float] = {}
        for sym in list(risk.price_history.keys()):
            v = risk.get_volatility(sym)
            if v > 0:
                vols[sym] = v

        return _ok({
            "active": True,
            "balance": getattr(risk, "total_balance", None),
            "high_watermark": getattr(risk, "balance_high_watermark", None),
            "drawdown": getattr(risk, "current_drawdown", None),
            "max_drawdown": getattr(risk, "max_drawdown", None),
            "halted": risk.is_halted,
            "halt_reason": risk.halt_reason,
            "circuit_breaker_active": risk.is_circuit_breaker_active,
            "active_trade_count": len(risk.active_trades),
            "active_symbols": [t.get("symbol") for t in risk.active_trades.values()],
            "realized_volatility": vols,
        })
    except Exception as e:
        logger.exception("get_risk_state failed")
        return _err(str(e))


# ---------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------

def build_server() -> FastMCP:
    """Return the configured FastMCP instance. Useful in tests."""
    return mcp


def main() -> None:
    """Run the MCP server over stdio (the standard MCP transport)."""
    logging.basicConfig(
        level=os.environ.get("MCP_LOG_LEVEL", "INFO"),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger.info(
        "Starting crypto-quant-platform MCP server with %d tools",
        len(getattr(mcp, "_tool_manager", MagicMock()).list_tools()) if hasattr(mcp, "_tool_manager") else 0,
    )
    mcp.run()  # stdio transport by default


if __name__ == "__main__":
    main()


@mcp.tool()
def get_reconciliation() -> dict:
    """Check whether the exchange agrees with the positions we think we hold.

    Every risk control — exposure limits, correlation blocks, stop-loss
    enforcement — reasons about an in-memory belief about what is held.
    This verifies that belief against the venue.

    The dangerous case is tracking a position the exchange does not have:
    a stop-loss is then being enforced against something that no longer
    exists. That is reported as critical and halts trading.

    Requires trading to be running. Read-only — it never places or cancels
    an order.

    Returns:
        {status, data: {status, in_sync, summary, positions: [...],
        counts, halted}} or an error.
    """
    try:
        inst = trading_service.get_live_trader_instance()
        if inst is None:
            return _err(
                "trading is not running, so there are no tracked positions "
                "to reconcile — start paper trading first"
            )

        reconciler = getattr(inst, "reconciler", None)
        if reconciler is None:
            return _err("reconciliation is not available on this trader")

        symbols = list(getattr(inst.df_manager, "dict_df", {}).keys())
        report = reconciler.reconcile(extra_symbols=symbols)
        inst.last_reconciliation = report
        return _ok(report.as_dict())
    except Exception as e:
        logger.exception("get_reconciliation failed")
        return _err(str(e))
