# Known limitations and what's next

Written to be shown to a prospect. Anything here is something they would find
in an afternoon of reading the code, and finding it themselves is worse.

---

## Known limitations

### Annualisation assumes a market that never closes

`core/config/annualisation.py` defines one trading year as 365 days, which is
correct for crypto and wrong for anything with a session calendar. Equities and
futures trade roughly 252 days a year, so every Sharpe, Sortino and Calmar
would be overstated by about 20% on such an asset.

Changing the constant is necessary but not sufficient, and the order matters.
Three consumers read it — the buy-and-hold benchmark, vectorbt's strategy
metrics, and the de-annualisation that feeds the deflated Sharpe — and they
fail asymmetrically if they move apart:

- benchmark only → outperformance appears or vanishes from units alone
- de-annualisation only → E[max SR] shrinks, the deflation bar **drops**, and
  overfit strategies start passing

`tests/test_annualisation.py` asserts the three agree for every granularity, so
a partial change fails the build rather than quietly changing results. Anything
beyond crypto also needs contract expiry, roll handling and integer position
sizing, none of which exist — see the notes on the exchange contract below.


### Python 3.10 only

`vectorbt==0.26.2` requires `numba==0.56.4`, which requires `numpy<1.24` and
does not support Python 3.11+. The three move together.

plotly is pinned below 6.x by the same dependency: plotly 6 removed
`heatmapgl`, which vectorbt still references.

Python 3.10 reaches end of security support in October 2026, so this needs
resolving. It is not a version bump: it needs a compatibility pass against a
newer numba, and possibly a move to `vectorbt-pro` or a different backtest
engine. Do not attempt it without a full walk-forward comparison against
current results — silently changed numerics are worse than an old runtime.

### Coinbase execution is unverified against the live venue

`core/wrappers/coinbase_execution.py` implements the full client contract and
its request/response mapping is unit-tested, but **no order has been placed
through it with real credentials**. Run it in paper mode, then at the venue
minimum, before trusting it with size.

Kraken is the verified live path. The Robinhood wrapper remains untested —
`core/utils/api_key_tester.py` says so explicitly — and does not implement
the client contract, so `LiveTrader` will refuse it at construction.

### Rate limiting is per process

`core/webapp/api/auth.py` uses an in-process sliding window. Correct for the
single-process deployment this ships as; a multi-worker deployment behind a
load balancer needs a shared store or a WAF rule.

### Stored parameters are shared across runs

`export_hyper_to_db` now records the data window parameters were fitted on,
and `get_best_params(fitted_before=...)` refuses anything fitted on data
reaching into the period being evaluated. `run_basic_backtest` passes that
cutoff automatically.

Two things to know. An **unscoped** call still returns the best row ever
written — that is what live trading wants, and it is why the parameter is
opt-in rather than mandatory. And a single backtest with pre-fitted
parameters answers "what would this have returned", not "does this work";
use the walk-forward for the second question.

### Dependencies need active maintenance

Pins do not age well. `pip-audit` blocks CI and Dependabot proposes weekly
updates, but someone still has to review and merge them. An unmaintained fork
of this repository will accumulate CVEs within months.

### Coverage is uneven

`core/backtesting/` and `core/db_manipulation/` are covered mainly through
integration paths. `Bayesian_Optimization.py` is largely untested.

### Reconciliation does not auto-correct

`core/trading/reconciliation.py` detects and halts on a mismatch between
tracked positions and exchange balances, but never places an order to fix one.
That is deliberate — deciding to trade into a market to "correct" a
discrepancy, from a process that has just been shown to be out of sync with
reality, is how a bookkeeping bug becomes a realised loss. A human decides.

### Reconciliation state does not survive a restart

`Risk_Handler.active_trades` is in memory. After a restart the platform tracks
nothing, so a real exchange position reads as *untracked* (a warning) rather
than being adopted. Persisting open positions would let the trader resume
enforcing stops across restarts.

### Deflation assumes independent trials

`expected_max_sharpe` treats the parameter grid as N independent draws.
Neighbouring parameters produce correlated results — rsi_window 14 and 15 are
nearly the same strategy — so the effective number of independent trials is
lower than the grid size, and the correction is therefore conservative. It
will reject some results that are real. Erring that way is deliberate; an
effective-N estimate from the correlation of trial returns would sharpen it.

### Import time

A cold import of the backtest stack takes tens of seconds, dominated by
vectorbt and numba JIT warm-up. It is cached after the first run, but the first
run of `make demo` on a fresh machine is slow.

---

## Next, in order of value

### 1. Verify Coinbase execution against the live venue

The client is written and tested against the documented API. What it needs is
one round trip with real credentials at the venue minimum: place, amend,
cancel, and confirm the balance and reconciliation reads agree with the
Coinbase UI.

### 2. Escape the Python 3.10 ceiling

See above. Schedule it before mid-2026.

---

## Deliberately not doing

- **Async rewrite** — the loop is I/O-light and runs on multi-second candles.
- **Microservices** — one process, one operator.
- **Postgres by default** — SQLite is correct at this scale.
- **A UI** — the MCP server is a better interface for the research surface, and
  ICP A wants an API.
- **More strategies** — 18 already exceeds what anyone uses. The scarce thing
  is validation, not indicators.
