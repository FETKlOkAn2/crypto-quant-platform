# MCP Server — `crypto-quant-platform`

Exposes the platform's research-and-execution surface as MCP tools so any MCP client (Claude Desktop, Cursor, custom agents) can drive it.

## What you can ask an agent to do

> *"List the strategies, run a 30-day RSI backtest on BTC-USD, then a walk-forward, then tell me which looked better."*

> *"Start paper trading with MACD. Watch it for 30 seconds. Tell me the drawdown and what positions are open."*

The agent picks the tools; you stay in plain English.

## Run it locally

```bash
python -m core.mcp.server
```

Transport is stdio (the MCP default). The process stays alive and reads JSON-RPC messages on stdin / writes to stdout.

## Wire it into Claude Desktop

Edit `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) — add an entry under `mcpServers`:

```json
{
  "mcpServers": {
    "crypto-quant": {
      "command": "/absolute/path/to/backend/venv/bin/python",
      "args": ["-m", "core.mcp.server"],
      "cwd": "/absolute/path/to/backend"
    }
  }
}
```

Restart Claude Desktop. The tools appear under the 🔌 hammer icon.

## Tool catalog

| Tool                     | Purpose                                                                 |
|--------------------------|-------------------------------------------------------------------------|
| `list_strategies`        | Names of every `@register_strategy`-decorated class                     |
| `run_backtest`           | Single vectorbt backtest                                                |
| `run_walk_forward`       | Out-of-sample validation: purge gap, per-window IS/OOS, overfit verdict |
| `run_combined_backtest`  | Multi-strategy ensemble (unanimity / majority / weighted)               |
| `start_paper_trading`    | Start the paper trading loop — **paper only, no live mode**             |
| `stop_paper_trading`     | Stop the loop                                                           |
| `get_trading_status`     | Active / mode / strategy                                                |
| `get_reconciliation`     | Do tracked positions match the exchange? Halts on a critical mismatch |
| `get_risk_state`         | Drawdown, halts, per-symbol realized vol, open positions                |

## Safety model

This server intentionally has **no live trading tool**. `start_paper_trading` hard-codes `mode="paper"`. Real-money execution is reachable only through the production Flask webapp with real credentials — not through MCP, ever.

## Error contract

Every tool returns a dict, never raises:

```python
{"status": "success", "data": {...}}
{"status": "error",   "error": "human-readable message", ...}
```

This lets the agent reason about failure (e.g. "unknown strategy → list_strategies first") rather than seeing opaque protocol errors.
