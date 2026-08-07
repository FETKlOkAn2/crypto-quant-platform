# Architecture

## System overview

```
┌───────────────────────────────────────────────────────────────────┐
│  Entry points                                                     │
│  Flask REST + Socket.IO          MCP server (stdio)               │
│  core/webapp/                    core/mcp/                        │
│  /api/health  /api/auth/*        list_strategies                  │
│  /api/backtest/*  /api/trading/* run_backtest, run_walk_forward   │
│  /api/keys/*  /api/risk/*        start/stop_paper_trading         │
├───────────────────────────────────────────────────────────────────┤
│  Services — the only layer both entry points depend on            │
│  core/webapp/services/                                            │
│  backtest_service   ·   trading_service                           │
├──────────────────┬────────────────────┬───────────────────────────┤
│  Research        │  Execution         │  Strategies               │
│  core/backtesting│  core/trading      │  core/strategies          │
│                  │                    │                           │
│  backtest.py     │  livetrader.py     │  strategy.py (base)       │
│  walk_forward.py │  trade.py          │  single/   (14)           │
│  hyper.py        │  risk.py           │  double/   (4)            │
│  Bayesian_Opt.py │  scanner.py        │  @register_strategy       │
├──────────────────┴────────────────────┴───────────────────────────┤
│  Exchange layer — core/wrappers/base.py states the contract       │
│  kraken (live)   coinbase (live)   PaperClient — same interface,  │
│  coinbase (data)                   simulated fills and slippage   │
├───────────────────────────────────────────────────────────────────┤
│  Data                                                             │
│  core/db_manipulation/    SQLite (default) · PostgreSQL           │
│  OHLCV per granularity · trades · hyper results · users           │
└───────────────────────────────────────────────────────────────────┘
```

## Directory layout

```
core/
├── backtesting/          Research engine
│   ├── backtest.py       Single backtests
│   ├── walk_forward.py   Out-of-sample validation
│   ├── hyper.py          vectorbt parameter grid search
│   └── Bayesian_Optimization.py
├── strategies/           Plug-in strategies
│   ├── strategy.py       Base class + registry
│   ├── single/           One indicator each
│   └── double/           Multi-indicator combinations
├── trading/              Execution
│   ├── livetrader.py     Orchestration loop
│   ├── trade.py          Order placement, stop-loss enforcement
│   └── risk.py           Sizing, drawdown, volatility, correlation
├── paper_trading/        Simulation
│   ├── client.py         Drop-in replacement for an exchange client
│   ├── execution.py      Fill modelling
│   └── order_book.py
├── wrappers/             Real exchange clients
├── webapp/               HTTP layer
│   ├── api/              Blueprints
│   ├── auth/             Pluggable auth providers
│   └── services/         Shared by HTTP and MCP
├── mcp/                  MCP server
├── db_manipulation/      Storage
└── config/               Constants and DB configuration

scripts/
├── seed_data.py          Market data loader
├── fixtures/             Committed OHLCV (gzipped CSV)
└── demo.sh               End-to-end walkthrough, doubles as CI smoke test
```

## Design decisions

### 1. Services are the seam

`core/webapp/services/` is the only layer both the HTTP API and the MCP server
depend on. Adding an entry point — a CLI, a gRPC surface, a scheduler — means
writing an adapter over the same functions, not duplicating orchestration.

### 2. Walk-forward never touches the database

Parameter selection happens in memory, scoped to one training window.

This is a deliberate constraint rather than an implementation detail. The
previous implementation wrote candidate parameters to a shared
`<Strategy>_<SYMBOL>_hyper` table and selected by reading the globally best row
back out, with no window or date filter — so an "out-of-sample" window could be
scored using parameters fitted on the test period. Any future change that
reintroduces a database round-trip inside the selection path reintroduces the
leak, and `tests/test_walk_forward.py::TestNoLeakage` fails if it does.

### 3. The exchange client is resolved from the mode, at construction

`LiveTrader(mode="paper")` builds a `PaperClient`; `mode="live"` builds a real
one. Nothing swaps the client afterwards.

This used to be a post-hoc swap, which failed: `Risk_Handler` calls the client
for an account balance during construction, so the live API was already
contacted before the paper client replaced it. Paper trading could not start
without real exchange credentials.

### 4. Risk is enforced, not just computed

`Trade` asks `Risk_Handler` for a position size and refuses to trade when the
answer is zero — including when the risk-based size falls below the exchange
minimum, because rounding up to the minimum would breach the risk limit.
`monitor_trade()` checks stop-loss and take-profit on every tick.

Position sizes are in **units of the base asset**, not notional dollars. That
is the unit exchanges expect for order volume, the unit `set_order_limits`
constrains, and the unit `close_trade` multiplies by a price delta.

### 5. Auth is a provider interface

Routes depend only on `require_auth`. The provider is chosen by
`AUTH_PROVIDER` and resolved per request, not at import time — which is what
makes it configurable in tests and swappable at deploy time. `local` is the
default so that evaluating the platform requires no cloud account.

### 6. The exchange contract is explicit

`core/wrappers/base.py` states what a venue must provide, including the
units — volume is base-asset units, never dollars — because the trading path
does not convert between them. `LiveTrader` checks conformance at
construction, so an incomplete venue fails with a list of missing methods
rather than an `AttributeError` mid-cycle.

Before this, the "unified exchange abstraction layer" was two classes that
happened to share method names. Adding a third would have tripled the
implicit coupling rather than exercising an abstraction.

### 7. Strategies self-register

`@register_strategy` adds a class to `STRATEGY_REGISTRY` at import;
`discover_strategies()` walks `core/strategies/` at startup. Adding a strategy
touches exactly one file.

### 8. Fixtures are text

Committed market data is gzipped CSV rather than SQLite binaries: reviewable,
diffable, ~430 KB for 20,000 candles, and it makes CI hermetic.

## Request flow

A backtest, end to end:

```
POST /api/backtest
  → require_auth                     resolve provider, verify bearer token
  → backtest_bp.handle_backtest      validate body, resolve strategy class
  → backtest_service.run_backtest    orchestrate
  → Backtest.run_basic_backtest      fetch OHLCV
  → StrategyClass.custom_indicator   compute signals
  → Strategy.generate_backtest       vectorbt portfolio
  → stats + base64 PNG               response
```

## Testing

| Area | File | Focus |
|------|------|-------|
| Walk-forward | `test_walk_forward.py` | Leakage regression, window geometry, verdict conservatism |
| Risk | `test_risk.py` | Sizing units, drawdown, volatility, correlation |
| Execution | `test_trade.py` | Sizing wiring, stop-loss enforcement, client resolution |
| Auth | `test_auth.py` | Provider selection safety, enumeration resistance, rate limits |
| API | `test_webapp.py` | Every blueprint |
| Paper trading | `test_paper_trading.py` | Fills, fees, account state |
| Strategies | `test_strategy.py`, `test_single_strategies.py`, `test_new_strategies.py` | Signal correctness |
| MCP | `test_mcp_server.py` | Tool contracts, paper-only guarantee |
| Exchange clients | `test_exchange_clients.py` | Contract conformance across every venue |
| Reconciliation | `test_reconciliation.py` | Phantom positions halt trading |
| Deflated Sharpe | `test_deflated_sharpe.py` | Rejects best-of-N noise; unit correctness |
| Parameter provenance | `test_parameter_provenance.py` | Stored parameters cannot leak forward |
| Job pool | `test_jobs.py` | CPU work does not freeze the hub |
| Report | `test_report.py` | Self-contained, shows IS and OOS together |

Tests run against the real import graph. Stubbing a missing module into
`sys.modules` is what previously allowed a non-booting application to ship with
a green suite; if a module is missing now, the suite fails.
