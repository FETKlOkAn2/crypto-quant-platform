# Demo walkthrough

```bash
make setup     # deps, generated secrets, market data
make demo      # the walkthrough below
```

Or without Docker, on a port of your choosing:

```bash
PORT=5077 ./scripts/demo.sh --local
```

The script asserts at every step and exits non-zero on failure, so it also runs
as the CI smoke test. If it passes on your machine, the platform works on your
machine — which is the whole point of it.

---

## What each step proves

### 1. Start

Docker (`docker compose up demo`) or a local process. The demo container seeds
itself from the committed fixtures before serving, so it needs no network.

### 2. Health

```bash
curl -s localhost:5000/api/health | jq .data.checks
```

```json
{
  "auth":         { "status": "warn", "detail": "Authentication is disabled." },
  "encryption":   { "status": "warn", "detail": "ENCRYPTION_KEY is not set — ..." },
  "market_data":  { "status": "ok",   "granularities": ["ONE_DAY", "ONE_HOUR"] },
  "strategies":   { "status": "ok",   "count": 18 },
  "trading_mode": { "status": "ok",   "mode": "paper" }
}
```

The two warnings are correct for a demo: no auth, no encryption key, paper
mode. Every check that is not `ok` carries a `remedy` field saying what to do
about it. The endpoint returns 503 if anything is in `error`, so an
orchestrator can use it directly.

### 3. Strategy registry

```bash
curl -s localhost:5000/api/backtest/strategies | jq -r '.data.strategies | join(", ")'
```

18 strategies, found by walking `core/strategies/` for `@register_strategy`
classes. Adding one is a single file with no registration step.

### 4. Backtest

```bash
curl -s -X POST localhost:5000/api/backtest \
  -H 'Content-Type: application/json' \
  -d '{"strategy":"RSI","symbol":"BTC-USD","granularity":"ONE_HOUR",
       "num_days":90,"sizing":false}' | jq '.data.stats'
```

Real numbers from real candles. Fees and slippage come from the risk
configuration rather than a hardcoded constant.

**This number does not mean the strategy works.** That is what step 5 is for.

### 5. Walk-forward

```bash
curl -s -X POST localhost:5000/api/backtest/walk-forward \
  -H 'Content-Type: application/json' \
  -d '{"strategy":"RSI","symbol":"BTC-USD","granularity":"ONE_HOUR",
       "num_days":365,"param_ranges":{"rsi_window":[10,14,20]}}' \
  | jq '.data.summary, .data.verdict'
```

```
windows:            4
mean OOS return:    1.73%
buy & hold:        -4.42%
excess:             6.14%
beat benchmark in:  2/4 windows
IS→OOS degradation: -1.36

Verdict: inconclusive
No disqualifying signal, but the evidence is not strong enough to call
this an edge.
```

What happens underneath:

- Parameters are chosen from **each training window's own results**, in memory,
  never read back from a shared table
- A **purge gap** separates training from testing, so an indicator window or an
  open position cannot straddle the boundary
- Out-of-sample windows **do not overlap**, so no bar is counted twice
- Selection defaults to **Sharpe**, because selecting on total return reliably
  picks the most over-fitted corner of the grid
- Each window is scored against **buy-and-hold over the same period**

The verdict is deliberately hard to please. It will not say "promising" unless
the strategy beat the benchmark in most windows with limited degradation and
stable parameters, and it never says "proven".

### 6. Paper trading

```bash
curl -s -X POST localhost:5000/api/trading/start \
  -H 'Content-Type: application/json' \
  -d '{"mode":"paper","strategy":"RSI"}'
curl -s localhost:5000/api/trading/status | jq .data
curl -s -X POST localhost:5000/api/trading/stop
```

Simulated fills with modelled fees, slippage and spread. The trader resolves
its client from the mode at construction, so paper mode never constructs a live
exchange client and needs no credentials.

---

## The same thing, via an agent

```bash
make mcp
```

Then, in Claude Desktop or Cursor:

> *"List the strategies, run a 90-day RSI backtest on BTC-USD, then a
> walk-forward with rsi_window from 10 to 30, and tell me whether it's
> overfitted."*

The agent picks the tools and interprets the verdict. Wiring instructions are
in [core/mcp/README.md](../core/mcp/README.md).

---

## Troubleshooting

**"Address already in use"** — something is on port 5000 (on macOS, often
AirPlay Receiver). Use `PORT=5077 ./scripts/demo.sh --local`.

**"No historical data found"** — run `python -m scripts.seed_data --offline`.

**Walk-forward returns 400 "Not enough data"** — the request needs more history
than is seeded. Lower `num_days`, or seed more with
`python -m scripts.seed_data --days 730`.

**First run is slow** — vectorbt and numba JIT warm-up, cached afterwards.
