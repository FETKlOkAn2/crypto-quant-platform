# Security

This process holds credentials that can move money. What follows is what it
does about that, and where the limits are.

---

## Reporting a vulnerability

Open a [private security advisory](https://github.com/FETKlOkAn2/crypto-quant-platform/security/advisories/new)
rather than a public issue. I aim to acknowledge within 72 hours.

This is a single-maintainer project with no paid support. I will fix what I
can and say so plainly when I cannot — including telling you if something is
out of scope rather than leaving a report unanswered.

---

## Exchange API keys

Stored encrypted at rest with Fernet (AES-128-CBC + HMAC), keyed by
PBKDF2-HMAC-SHA256 at 480,000 iterations from `ENCRYPTION_KEY` plus a
**per-record** random salt.

**There is no default key.** If `ENCRYPTION_KEY` is unset or shorter than 32
characters, every encrypt and decrypt call raises `EncryptionNotConfigured`.

This is deliberate. A previous version fell back to a constant defined in the
source:

```python
ENCRYPTION_KEY = os.environ.get('ENCRYPTION_KEY', 'THIS_IS_A_DEVELOPMENT_KEY_REPLACE_IN_PRODUCTION')
```

Anyone holding a copy of the repository could decrypt any deployment that had
not set the variable, and nothing warned that it had not been set. Failing
closed turns a silent compromise into a startup error. The salt is now
per-record rather than global, so identical secrets no longer produce identical
ciphertext.

Generate a key with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

**Back it up.** Losing `ENCRYPTION_KEY` makes every stored credential
unreadable. Rotating it requires re-entering the keys.

### Scoping exchange keys

Create API keys with the narrowest permissions that work:

- Enable **trading** and **balance query**
- Disable **withdrawal** — this platform never needs it, and no bug in it
  should be able to move funds off the venue
- Restrict by IP where the exchange supports it

---

## Authentication

Selected by `AUTH_PROVIDER`:

| Provider | Notes |
|----------|-------|
| `local` (default) | Users in SQLite, scrypt password hashing (n=2¹⁵), HS256 tokens signed with `SECRET_KEY` |
| `cognito` | AWS Cognito user pool, RS256 verified against the pool's JWKS |
| `none` | No authentication |

`none` refuses to start unless `TRADING_MODE` is **explicitly** `paper` or
`backtest`. It is not enough for the mode to default to paper — both switches
have to be thrown deliberately, so a deployment cannot arrive at
"unauthenticated live trading" by omission. If the combination is unsafe the
platform falls back to `local` rather than failing open or refusing to serve.

### User enumeration

Login, signup and password reset return the same response whether or not an
account exists, and the local provider hashes a dummy password when the user is
absent so response time does not leak either. An earlier version returned 404
"User does not exist" from login and 409 from signup, which made both an
enumeration oracle.

### Rate limiting

Credential endpoints allow 10 attempts per IP per 5-minute window. This is
in-process — correct for a single-process deployment, insufficient behind a
load balancer. `X-Forwarded-For` is trusted only when `TRUST_PROXY_HEADERS=1`,
because a client can otherwise spoof it to reset its own bucket.

---

## Trading safety

- `TRADING_MODE` defaults to `paper`; live requires setting it explicitly
- The MCP server is paper-only — there is no tool that can place a real order
- `LiveTrader` resolves its exchange client from the mode at construction, so a
  paper run never constructs a live client
- A trade whose risk-based size falls below the exchange minimum is skipped
  rather than rounded up, which would breach the risk limit
- Stop-loss and take-profit are checked on every tick
- A drawdown circuit breaker blocks new positions past `max_drawdown`

---

## Deployment

- The container runs as a non-root user
- Serve behind a reverse proxy that terminates TLS. The image no longer bakes
  in a self-signed certificate; the previous one carried a hardcoded CN
  pointing at the author's old EC2 host
- `ALLOWED_ORIGINS` should list your frontend origins only — never `*`
- `.env` is written mode 0600 by `make env`
- Never expose the API publicly with `AUTH_PROVIDER=none`

---

## Dependencies

Every dependency is pinned, which makes builds reproducible — and makes a pin
rot silently into a known-vulnerable version. Scanning the original pins found
**30 known vulnerabilities across 12 packages**, including PyJWT (which
verifies auth tokens) and cryptography (which encrypts stored exchange keys).

That is now the other half of the trade:

- `pip-audit` runs in CI as a **blocking** job — a known CVE fails the build
- Dependabot opens grouped PRs weekly, with security-relevant packages first
- `make audit` runs the same check locally

Current status: **no known vulnerabilities.**

Pins rot on their own. A scan six weeks after the last clearance found 18 new
CVEs across three packages — fourteen of them in PyJWT, the library that
verifies auth tokens. Nothing in the repo had changed. That is the whole
argument for the blocking audit job: without it the rot is invisible until
someone goes looking.

### The lockfile

`requirements.txt` declares 29 direct dependencies. Installing it pulls in 114
packages — so pinning only the direct ones left **85 floating**, and the audit
was scanning a set that was not what actually shipped. That is not theoretical:
a stale environment here was running urllib3 2.2.3 with 6 CVEs while the audit
reported clean, because urllib3 is never named in `requirements.txt`.

`requirements.lock` pins all 114 with SHA-256 hashes:

- The **Docker builder** installs with `--require-hashes`, so a tampered or
  substituted artefact fails the build rather than shipping
- **CI audits the lock**, so all 114 packages are scanned, not 29
- **CI checks the lock covers every pin** in `requirements.txt`. Dependabot
  edits `requirements.txt` and cannot update the lock, so without this gate a
  merged bump would leave the image building the old version while the audit
  passed against the new one.

  This deliberately asks whether the lock *satisfies* `requirements.txt`, not
  whether it equals a fresh resolve. The first version of this check re-ran
  `uv pip compile` and diffed the result, which meant any upstream release of
  any transitive dependency turned CI red with nothing for a developer to fix.
  An `alembic` patch release did exactly that within a day.

**Declare extras explicitly.** `mcp` depends on `pyjwt[crypto]`, and a lock
that pins bare `pyjwt` does not satisfy it: pip treats `pyjwt[crypto]` as a
separate requirement, resolves it fresh from PyPI, and then fails the build
under `--require-hashes` because that fresh resolution carries no hash. The
fix is to name the extra in `requirements.txt` (`PyJWT[crypto]==...`) so the
lock covers it. Any transitive dependency requested with an extra needs the
same treatment.

Edit `requirements.txt` for any dependency change, then run:

```bash
make lock
```

The lock is generated inside the `linux/amd64` deployment image, not on your
laptop — resolution is platform-specific, and a lock built on macOS selects
wheels that make `--require-hashes` fail in the image that actually runs.

The numeric stack (numpy, numba, llvmlite, vectorbt) is deliberately excluded
from automatic updates. Those four move as a unit and are pinned by vectorbt's
numba requirement; bumping any one breaks the backtest engine. plotly is held
below 6.x by the same constraint — plotly 6 removed `heatmapgl`, which vectorbt
still references, so upgrading breaks every strategy import. See
[ROADMAP.md](ROADMAP.md).

## Known gaps

Stated plainly rather than discovered later:

- **No audit log** of who started or stopped trading. For a single-operator
  deployment the process log covers it; for anything with more than one
  person it does not.
- **No secret-manager integration.** Secrets come from the environment. Fine
  behind a platform that injects them, insufficient if you need rotation and
  access records.
- **No multi-tenancy.** Every authenticated user shares one trading engine
  and one set of exchange credentials. This is not a SaaS.
- **Rate limiting does not survive multiple workers.** In-process sliding
  window; a multi-worker deployment needs a shared store.
- **No SOC 2, no penetration test.**

None of these block a self-hosted single-operator deployment, which is what
this is built for. All of them matter for a regulated multi-tenant one, and
if that is your situation you should treat this as a starting point rather
than a finished product.
