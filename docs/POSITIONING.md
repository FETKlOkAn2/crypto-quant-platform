# Positioning

Internal working document. Replaces `PITCH.md`, `BUSINESS_CASE.md`,
`SALES_BRIEF.md` and `PRODUCT_OVERVIEW.md`, which overlapped heavily and
contained claims the code did not support.

Every number here is one you can reproduce from the repository. If a claim
stops being true, delete it rather than softening it — a single provably wrong
statement ends a technical evaluation, and the previous version of these
documents contained several.

---

## What we actually have

| Claim | Evidence |
|-------|----------|
| Backtesting with realistic costs | `core/backtesting/`, fees and slippage from risk config |
| Leakage-free walk-forward | `core/backtesting/walk_forward.py`, regression-tested in `tests/test_walk_forward.py::TestNoLeakage` |
| Overfitting diagnostics | IS/OOS degradation, parameter stability, per-window benchmark |
| Multiple-testing correction | `core/backtesting/deflated_sharpe.py`, Bailey & López de Prado |
| Paper trading | `core/paper_trading/`, ~2,600 lines, 70 tests |
| Live execution | Kraken (verified). Coinbase implemented, not yet exercised live |
| Documented venue contract | `core/wrappers/base.py`, conformance-tested across every client |
| 18 strategies | `curl localhost:5000/api/backtest/strategies` |
| MCP server | `core/mcp/`, 9 tools, paper-only |
| Self-hostable in one command | `make setup && make demo`, no cloud account |
| Position reconciliation | `core/trading/reconciliation.py`, halts on a critical mismatch |
| Shareable HTML report | `make report`, one self-contained file |
| 730 tests | `make test` |

## What we do not have

State these before a prospect finds them.

- **No alpha.** The bundled strategies are reference implementations. The
  walk-forward exists to tell you they mostly do not beat buy-and-hold.
- **One *verified* live venue.** Kraken. The Coinbase execution client is
  written and unit-tested but has never placed a real order — say this before
  a prospect asks. Robinhood is partially implemented and does not satisfy
  the client contract.
- **No UI.** REST + WebSocket + MCP.
- **No multi-tenancy, SSO, audit log or SOC 2.**
- **Python 3.10 only**, pinned by vectorbt's numba requirement.
- **Single-process rate limiting.** A multi-worker deployment needs a shared
  store.
- **Reconciliation detects, it does not auto-correct.** Deliberate; see
  [ROADMAP.md](ROADMAP.md).

---

## Who this is for

### A. Fintech engineering teams adding crypto (best fit)

15–80 people, adding buy/sell/DCA to an existing product. They need exchange
connectivity, order lifecycle, reconciliation and a way to test without risking
money. They have no market-structure expertise and no wish to acquire it.

They are buying someone who has already made the mistakes. The code matters
less than the expertise attached to it.

**Reachable via:** job postings mentioning crypto, Kraken, Coinbase or CCXT —
the highest-intent signal available, because they have already budgeted for the
problem.

### B. Solo systematic traders

One person, own capital, part-time. Their pain is not "I need infrastructure",
it is **"my backtest looked great and I lost money"**. That is exactly what the
walk-forward answers.

Price sensitivity is severe: $30–200/month, not $12,000. Valuable as
distribution and credibility, not as revenue.

### C. Data and signal vendors

Sell analytics, get asked "how do I actually trade this?". Largest contracts,
longest cycles, and they will audit the code.

### Who this is not for

- **Crypto prop desks and funds.** Execution *is* their edge; they build it
  in-house on purpose and will not route API keys through third-party code.
  This was the original target and it was the wrong one.
- **Retail traders wanting profit.** We explicitly disclaim alpha.

---

## Competitive reality

| | Where they win | Where we win |
|---|---|---|
| **Freqtrade** | Huge community, many exchanges, battle-tested, has hyperopt | Overfitting diagnostics as a first-class output; MCP |
| **NautilusTrader** | Rust core, nanosecond backtests, genuinely institutional | Far simpler to stand up; MCP |
| **Jesse** | Excellent DX and docs | Comparable scope; they execute DX better |
| **QuantConnect LEAN** | Multi-asset, huge data library | No vendor lock-in, self-hosted |
| **Hummingbot** | Market making, 30+ venues, funded | Different niche |
| **CCXT** | 100+ exchanges | We are a subset — it is a library, not a platform |

**Do not claim these tools lack walk-forward validation.** Freqtrade ships
hyperopt with walk-forward tooling. An earlier version of the sales material
said otherwise, and a knowledgeable buyer would have recognised it immediately.

**Do not use a build-vs-buy cost table.** "12–18 months and $185K–$345K to
build this yourself" only holds if the alternative is starting from zero. It
is not: NautilusTrader, Freqtrade and LEAN are free and more capable. The
honest argument is time-to-integration for a team that does not want to learn
this domain, not replacement cost.

### The one genuine differentiator

**Honest measurement, made shareable.** Two things together, neither of which
the alternatives put front and centre:

1. **A deflated Sharpe.** Freqtrade and LEAN will happily let you search a
   thousand parameter combinations and report the best one. None of them tell
   you what the best of a thousand zero-edge attempts would have looked like.
   That number is the difference between "this backtest is good" and "this
   backtest is good *for the right reason*".
2. **An agent-native surface.** No competitor ships a first-class MCP server.
   An analyst asks in plain English and gets a structured verdict rather than
   a number to misinterpret — plus a report they can forward to someone who
   was not in the conversation.

This is narrow and temporary — it is a matter of months before others ship it.
It is worth leading with now.

---

## Honest framing of the walk-forward

The temptation is to sell it as "our validation proves strategies work". It
does the opposite, and that is the pitch:

> Most backtests are wrong because parameters were fitted on the data used to
> evaluate them. This tells you when that has happened — in-sample versus
> out-of-sample degradation, whether the chosen parameters are stable across
> windows, and whether any of it beat holding the asset. It will usually tell
> you your strategy does not work. That is the product.

The verdict deliberately refuses to say "promising" without evidence, and never
says "proven" at all.

---

## Business model

Ranked in [the audit memo](https://claude.ai/code/artifact/ad1fe03f-c8f5-465a-ab50-54880f108cdb).
Summary of the recommendation:

1. **Productized service** — fixed-scope integrations for ICP A, this codebase
   as the accelerator. $2,500 audit → $18,000 integration → $3,000/mo retainer.
2. **Open source** — publish the platform to generate inbound and credibility;
   monetize the expertise attached to it.
3. Everything else, including the one-time source licence, ranked below these.

**Both are now in effect.** The platform is Apache-2.0 and the commercial
terms are in [COMMERCIAL.md](COMMERCIAL.md).

The one-time licence model produced zero revenue in roughly 20 months. That is
a model problem, not a pricing or outreach problem: it asked an unknown buyer
to wire a five-figure sum, sight unseen, no refund, for code they could not
evaluate until after payment. The licence was also the thing preventing the
mechanism that actually generates leads — nobody hires an engineer they have
never heard of to build their trading infrastructure; they hire one whose work
they have already read.

---

## Objection handling

**"Why not Freqtrade?"**
Often you should. Freqtrade is a mature bot with a large community. Use this if
you want out-of-sample validation as a first-class output, an agent-drivable
research surface, or a small codebase your team can own outright.

**"Can you prove it makes money?"**
No, and anyone who claims they can is selling you something. What this proves
is the opposite: whether a strategy's backtest survives contact with data it
was not fitted to.

**"How do I know the code is any good?"**
Clone it and run `make setup && make demo`. Every step asserts. Then read
`core/backtesting/walk_forward.py` and `core/trading/risk.py`, and check
`tests/test_walk_forward.py::TestNoLeakage`.
