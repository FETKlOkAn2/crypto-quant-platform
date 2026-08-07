# Commercial terms

> **Not legal advice.** The engagement terms below are a working template.
> Have a lawyer review them before you sign anything, and adapt the
> jurisdiction, liability cap and payment terms to your situation.

---

## The software is free

Apache-2.0. Use it commercially, modify it, deploy it, fork it, build a
product on it. No fee, no per-seat licence, no "contact us for pricing".

Apache-2.0 rather than a source-available or non-compete licence, on purpose:

* **Adoption is the scarce resource, not the code.** This project had a
  non-exclusive commercial licence at $12,000–$35,000 for roughly twenty
  months and sold zero copies. The constraint was never that people could
  get the code too cheaply.
* **The licence was blocking the actual business.** Nobody hires an
  engineer they have never heard of to build their trading infrastructure.
  They hire one whose work they have already read. A licence that stops
  people reading it removes the only mechanism that generates leads.
* **A restrictive licence protects against a threat that does not exist
  yet.** AWS is not going to resell this. The realistic risk is obscurity.

If someone forks it and never pays, that costs nothing that was ever
being collected. If they run it and it works, that is a reference.

## What is actually sold

Time and expertise, not bytes. The value is knowing which parts of this
are load-bearing, what breaks in production, and how to fit it to a
specific venue and workflow.

| | Price | Scope | Duration |
|---|---|---|---|
| **Audit** | $2,500 | Written review of your existing trading code: execution correctness, risk handling, whether your backtests are measuring anything real. Deliberately a foot in the door. | 1 week |
| **Integration** | $18,000 | One exchange wired end to end: order lifecycle, paper mode, risk limits, reconciliation, deployment, handover. | 4 weeks |
| **Platform** | $45,000 | Multi-exchange, validation harness, monitoring, CI, runbook. | 10 weeks |
| **Retainer** | $3,000/mo | Ongoing maintenance, exchange API churn, on-call. | Rolling, 30 days' notice |

Fixed price, not hourly. The client should not be paying for the risk that
an estimate was wrong.

### Why the audit exists

It is the cheapest way for someone to find out whether working together is
worth it, and the cheapest way to find out whether their problem is one
worth solving. Most audits should end with a specific, unwelcome finding —
that is what makes the next conversation possible.

---

## Engagement terms (template)

### 1. Scope

The statement of work attached to each engagement defines deliverables,
acceptance criteria and timeline. Anything not written there is out of
scope. Changes are agreed in writing and priced separately.

### 2. Payment

- **Audit:** payable on delivery of the written report.
- **Integration and Platform:** 40% on signature, 60% on acceptance.
- **Retainer:** monthly in advance.

Net 14. Work pauses on invoices more than 30 days overdue.

Deliberately not the old terms ("payment in full before delivery, all
sales final, no refunds"). Asking a stranger to pay everything up front
with no recourse is a demand for trust that has not been earned yet, and
it is a large part of why the previous model converted at zero.

### 3. Acceptance

The client has 10 business days from delivery to test against the agreed
acceptance criteria. Defects against those criteria are fixed at no
charge. Silence past 10 business days is acceptance.

### 4. Intellectual property

- Code written specifically for the client, against their requirements,
  is **theirs** on final payment.
- Pre-existing components — this platform and any general-purpose tooling
  — remain the contractor's, licensed to the client under Apache-2.0,
  which they already have.
- Improvements to the open-source platform made during an engagement are
  contributed back to it, unless the statement of work says otherwise.
  Clients should be told this before signing, not after.

### 5. Confidentiality

Each party protects the other's confidential information and uses it only
for the engagement. Survives termination by three years. Trading
strategies, parameters and performance figures the client discloses are
confidential by default and are never used as a reference or example
without written permission.

### 6. Credentials and access

The contractor does not require, and will not accept, exchange API keys
with withdrawal permission. Where live access is needed, the client
provisions trade-and-query-only keys, restricted by IP where the venue
supports it, and revokes them at the end of the engagement.

### 7. Trading risk and liability

**The contractor does not manage money, give investment advice, or
guarantee that any strategy is profitable.** The client is solely
responsible for what they trade and how much.

Software is delivered without warranty of merchantability or fitness for a
particular purpose. Total aggregate liability is capped at the fees paid
for the engagement in question. Neither party is liable for indirect or
consequential damages, including **trading losses, missed trades, lost
profits, or losses from exchange outages or defects in this software**.

The engagement covers building and reviewing infrastructure. It does not
cover the outcome of trades executed with it.

### 8. Termination

Either party may terminate with 14 days' written notice. The client pays
for work completed to that point; the contractor delivers everything
produced so far. Retainers terminate on 30 days' notice.

### 9. Governing law

To be agreed, and stated in the statement of work. Default: the
contractor's jurisdiction of residence.

---

## What is not offered

- **Managed trading or discretionary account management.** Regulated
  activity in most jurisdictions. Not this business.
- **Guaranteed returns.** If anyone offers you these, leave.
- **Signal or strategy sales.** The walk-forward exists to show why that
  is usually worthless.
- **Custody.** The client's keys, the client's venue, the client's funds.
