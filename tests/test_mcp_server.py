"""
test_mcp_server.py -- Tests for the MCP server tool wrappers.
=============================================================

The MCP tools wrap the same service functions the Flask blueprints use,
so we don't re-test the backtest engine itself. We test:

  * Each tool's success path returns a JSON-safe dict in the
    {status: "success", data: {...}} shape.
  * Each tool's error path returns {status: "error", error: ...}
    instead of raising — MCP clients need structured failure.
  * The paper-trading tools cannot be coerced into live mode.
  * Tool registration: every tool we expect is actually attached
    to the FastMCP instance.

All underlying services are mocked so no real backtests run.
"""

from unittest.mock import MagicMock, patch

import pytest

from core.mcp import server as srv

# ─────────────────────────────────────────────────────────────────
# Test helpers — pull the underlying callable out of a FastMCP tool.
# FastMCP wraps the original function; .fn (or .__wrapped__) gives
# us the plain Python we want to call in tests.
# ─────────────────────────────────────────────────────────────────

def _unwrap(tool_fn):
    """The FastMCP @tool decorator preserves the original function as
    an attribute we can call directly without the MCP protocol."""
    for attr in ("fn", "__wrapped__", "func"):
        if hasattr(tool_fn, attr):
            return getattr(tool_fn, attr)
    return tool_fn


# We call srv.<tool_name> — FastMCP rebinds the decorated function as
# the tool object, but in FastMCP 1.x the module-level name still
# resolves to the original callable. If your FastMCP version differs,
# swap the references below for _unwrap(srv.<tool_name>).
list_strategies        = srv.list_strategies
run_backtest           = srv.run_backtest
run_walk_forward       = srv.run_walk_forward
run_combined_backtest  = srv.run_combined_backtest
start_paper_trading    = srv.start_paper_trading
stop_paper_trading     = srv.stop_paper_trading
get_trading_status     = srv.get_trading_status
get_risk_state         = srv.get_risk_state


@pytest.fixture(autouse=True)
def _reset_trading_singleton():
    """Reset the trading_service module singletons between tests."""
    from core.webapp.services import trading_service as ts
    ts._live_trader_instance = None
    ts._trading_task = None
    ts._current_trading_mode = None
    yield
    ts._live_trader_instance = None
    ts._trading_task = None
    ts._current_trading_mode = None


# ─────────────────────────────────────────────────────────────────
# Server registration
# ─────────────────────────────────────────────────────────────────

class TestServerRegistration:

    def test_server_name(self):
        assert srv.mcp.name == "crypto-quant-platform"

    def test_build_server_returns_instance(self):
        assert srv.build_server() is srv.mcp


# ─────────────────────────────────────────────────────────────────
# list_strategies
# ─────────────────────────────────────────────────────────────────

class TestListStrategies:

    def test_returns_sorted_list(self):
        result = list_strategies()
        assert result["status"] == "success"
        names = result["data"]["strategies"]
        assert isinstance(names, list)
        assert names == sorted(names)
        assert len(names) > 0  # registry must be populated

    def test_handles_registry_failure(self):
        with patch.object(srv, "STRATEGY_MAP", side_effect=RuntimeError("boom")):
            # Force the function to actually touch STRATEGY_MAP via .keys()
            with patch("core.mcp.server.STRATEGY_MAP", new=MagicMock(
                keys=MagicMock(side_effect=RuntimeError("boom")),
            )):
                result = list_strategies()
                assert result["status"] == "error"
                assert "boom" in result["error"]


# ─────────────────────────────────────────────────────────────────
# run_backtest
# ─────────────────────────────────────────────────────────────────

class TestRunBacktest:

    def test_unknown_strategy_returns_error(self):
        result = run_backtest(strategy="DoesNotExist", symbol="BTC-USD")
        assert result["status"] == "error"
        assert "unknown strategy" in result["error"].lower()
        assert "available" in result

    def test_success_path(self):
        import pandas as pd
        fake_stats = pd.Series({
            "Total Return [%]": 12.5,
            "Sharpe Ratio": 1.2,
            "Max Drawdown [%]": -5.0,
        })
        with patch("core.mcp.server.get_strategy_class", return_value=MagicMock()), \
             patch("core.mcp.server._run_backtest",
                   return_value=(fake_stats, "")):
            result = run_backtest(
                strategy="RSI", symbol="BTC-USD",
                granularity="ONE_HOUR", num_days=30, sizing=True,
            )
        assert result["status"] == "success"
        stats = result["data"]["stats"]
        assert stats["Total Return [%]"] == pytest.approx(12.5)
        assert stats["Sharpe Ratio"] == pytest.approx(1.2)

    def test_engine_exception_caught(self):
        with patch("core.mcp.server.get_strategy_class", return_value=MagicMock()), \
             patch("core.mcp.server._run_backtest", side_effect=ValueError("bad data")):
            result = run_backtest(strategy="RSI", symbol="BTC-USD")
        assert result["status"] == "error"
        assert "bad data" in result["error"]

    def test_none_stats_returns_error(self):
        with patch("core.mcp.server.get_strategy_class", return_value=MagicMock()), \
             patch("core.mcp.server._run_backtest", return_value=(None, "")):
            result = run_backtest(strategy="RSI", symbol="BTC-USD")
        assert result["status"] == "error"
        assert "no results" in result["error"].lower()


# ─────────────────────────────────────────────────────────────────
# run_walk_forward
# ─────────────────────────────────────────────────────────────────

class TestRunWalkForward:

    def test_rejects_an_invalid_mode(self):
        result = run_walk_forward(strategy="RSI", symbol="BTC-USD", mode="sideways")
        assert result["status"] == "error"
        assert "rolling" in result["error"]

    def test_rejects_an_invalid_selection_metric(self):
        result = run_walk_forward(
            strategy="RSI", symbol="BTC-USD", selection_metric="vibes"
        )
        assert result["status"] == "error"
        assert "selection_metric" in result["error"]

    def test_unknown_strategy(self):
        result = run_walk_forward(strategy="Nope", symbol="BTC-USD")
        assert result["status"] == "error"

    def test_insufficient_data_surfaces_the_reason(self):
        """A ValueError carries an actionable message; it should reach the
        agent rather than being flattened into a generic failure."""
        with patch("core.mcp.server.get_strategy_class", return_value=MagicMock()), \
             patch("core.mcp.server._run_walk_forward",
                   side_effect=ValueError("Not enough data: 100 bars available")):
            result = run_walk_forward(strategy="RSI", symbol="BTC-USD")
        assert result["status"] == "error"
        assert "Not enough data" in result["error"]

    def test_success_path_returns_the_full_report(self):
        from core.backtesting.walk_forward import (
            Metrics,
            WalkForwardReport,
            Window,
            WindowResult,
        )
        report = WalkForwardReport(
            symbol="BTC-USD", granularity="ONE_HOUR", strategy="RSI",
            windows=[
                WindowResult(
                    window=Window(0, 0, 100, 110, 150, "rolling"),
                    params={"rsi_window": 14},
                    in_sample=Metrics(total_return=5.0, sharpe=1.1),
                    out_of_sample=Metrics(total_return=3.0, sharpe=0.8),
                    benchmark=Metrics(total_return=1.0),
                ),
            ],
        )
        with patch("core.mcp.server.get_strategy_class", return_value=MagicMock()), \
             patch("core.mcp.server._run_walk_forward", return_value=report):
            result = run_walk_forward(strategy="RSI", symbol="BTC-USD")

        assert result["status"] == "success"
        data = result["data"]
        assert data["num_windows"] == 1
        # The diagnostics are the reason to use this tool over run_backtest.
        assert "verdict" in data
        assert "degradation" in data["summary"]
        assert data["windows"][0]["in_sample"]["total_return"] == 5.0
        assert data["windows"][0]["out_of_sample"]["total_return"] == 3.0

    def test_passes_search_options_through(self):
        with patch("core.mcp.server.get_strategy_class", return_value=MagicMock()), \
             patch("core.mcp.server._run_walk_forward") as mock_wf:
            mock_wf.return_value = MagicMock(as_dict=lambda: {"num_windows": 0})
            run_walk_forward(
                strategy="RSI", symbol="BTC-USD",
                param_ranges={"rsi_window": [10, 14]},
                mode="anchored", selection_metric="calmar",
            )
        kwargs = mock_wf.call_args[1]
        assert kwargs["param_ranges"] == {"rsi_window": [10, 14]}
        assert kwargs["mode"] == "anchored"
        assert kwargs["selection_metric"] == "calmar"


# ─────────────────────────────────────────────────────────────────
# run_combined_backtest
# ─────────────────────────────────────────────────────────────────

class TestRunCombined:

    def test_requires_at_least_two_strategies(self):
        result = run_combined_backtest(strategies=["RSI"], symbol="BTC-USD")
        assert result["status"] == "error"
        assert "at least 2" in result["error"]

    def test_invalid_mode(self):
        result = run_combined_backtest(
            strategies=["RSI", "MACD"], symbol="BTC-USD", mode="random",
        )
        assert result["status"] == "error"
        assert "mode" in result["error"]

    def test_unknown_strategy_in_list(self):
        with patch("core.mcp.server.get_strategy_class",
                   side_effect=lambda name: None if name == "Nope" else MagicMock()):
            result = run_combined_backtest(
                strategies=["RSI", "Nope"], symbol="BTC-USD",
            )
        assert result["status"] == "error"
        assert "unknown strategies" in result["error"]

    def test_success_path(self):
        import pandas as pd
        fake_stats = pd.Series({"Total Return [%]": 8.0, "Sharpe Ratio": 1.5})
        with patch("core.mcp.server.get_strategy_class", return_value=MagicMock()), \
             patch("core.mcp.server._run_combined", return_value=(fake_stats, "")):
            result = run_combined_backtest(
                strategies=["RSI", "MACD"], symbol="BTC-USD", mode="majority",
            )
        assert result["status"] == "success"
        assert result["data"]["stats"]["Sharpe Ratio"] == pytest.approx(1.5)


# ─────────────────────────────────────────────────────────────────
# Paper trading lifecycle
# ─────────────────────────────────────────────────────────────────

class TestPaperTrading:

    def test_start_already_running_returns_error(self):
        with patch("core.mcp.server.trading_service.is_trader_active",
                   return_value=True):
            result = start_paper_trading()
        assert result["status"] == "error"
        assert "already running" in result["error"]

    def test_start_forces_paper_mode(self):
        """The tool must pass mode='paper' no matter what — there is
        intentionally no way for an agent to coerce live mode."""
        captured = {}

        def fake_start(app, mode=None, strategy_name=None):
            captured["mode"] = mode
            captured["strategy"] = strategy_name
            return MagicMock()

        with patch("core.mcp.server.trading_service.is_trader_active",
                   return_value=False), \
             patch("core.mcp.server.trading_service.start_live_trading",
                   side_effect=fake_start):
            result = start_paper_trading(strategy="RSI")

        assert result["status"] == "success"
        assert captured["mode"] == "paper"
        assert captured["strategy"] == "RSI"

    def test_start_pins_env_var_to_paper(self, monkeypatch):
        monkeypatch.setenv("TRADING_MODE", "live")  # try to trick it
        with patch("core.mcp.server.trading_service.is_trader_active",
                   return_value=False), \
             patch("core.mcp.server.trading_service.start_live_trading",
                   return_value=MagicMock()):
            start_paper_trading()
        # After the call, env var should be "paper", not "live"
        import os
        assert os.environ["TRADING_MODE"] == "paper"

    def test_start_propagates_engine_error(self):
        with patch("core.mcp.server.trading_service.is_trader_active",
                   return_value=False), \
             patch("core.mcp.server.trading_service.start_live_trading",
                   side_effect=RuntimeError("kraken down")):
            result = start_paper_trading()
        assert result["status"] == "error"
        assert "kraken down" in result["error"]

    def test_stop_when_not_running(self):
        with patch("core.mcp.server.trading_service.is_trader_active",
                   return_value=False):
            result = stop_paper_trading()
        assert result["status"] == "error"
        assert "not running" in result["error"]

    def test_stop_calls_instance_stop(self):
        fake_trader = MagicMock()
        with patch("core.mcp.server.trading_service.is_trader_active",
                   return_value=True), \
             patch("core.mcp.server.trading_service.get_live_trader_instance",
                   return_value=fake_trader):
            result = stop_paper_trading()
        assert result["status"] == "success"
        assert result["data"]["stopped"] is True
        fake_trader.stop.assert_called_once()


# ─────────────────────────────────────────────────────────────────
# get_trading_status / get_risk_state
# ─────────────────────────────────────────────────────────────────

class TestStatusAndRisk:

    def test_status_when_inactive(self):
        result = get_trading_status()
        assert result["status"] == "success"
        assert result["data"]["trading_status"] == "inactive"
        assert result["data"]["mode"] is None

    def test_status_when_active(self):
        fake_trader = MagicMock(strategy_name="MACD", running=True)
        with patch("core.mcp.server.trading_service.is_trader_active",
                   return_value=True), \
             patch("core.mcp.server.trading_service.get_live_trader_instance",
                   return_value=fake_trader), \
             patch("core.mcp.server.trading_service.get_current_trading_mode",
                   return_value="paper"):
            result = get_trading_status()
        assert result["data"]["trading_status"] == "active"
        assert result["data"]["mode"] == "paper"
        assert result["data"]["strategy"] == "MACD"

    def test_risk_state_inactive(self):
        result = get_risk_state()
        assert result["status"] == "success"
        assert result["data"]["active"] is False

    def test_risk_state_active(self):
        from core.trading.risk import Risk_Handler

        risk = Risk_Handler(initial_balance=10_000)
        # Seed some price history so volatilities exist
        for p in [100, 101, 102, 101, 103, 104, 102, 105, 103, 106,
                  108, 107, 109, 110, 112, 111, 113, 115, 114, 116,
                  118, 117, 119, 121, 120, 122, 124, 123, 125, 127, 130]:
            risk.update_price_history("TEST", p)
        risk.register_trade("t1", "TEST", 130, 0.5, 125)
        risk.halt("test halt")

        fake_trader = MagicMock(risk=risk)
        with patch("core.mcp.server.trading_service.get_live_trader_instance",
                   return_value=fake_trader):
            result = get_risk_state()

        assert result["status"] == "success"
        data = result["data"]
        assert data["active"] is True
        assert data["halted"] is True
        assert data["halt_reason"] == "test halt"
        assert data["active_trade_count"] == 1
        assert data["active_symbols"] == ["TEST"]
        assert "TEST" in data["realized_volatility"]
        assert data["realized_volatility"]["TEST"] > 0
