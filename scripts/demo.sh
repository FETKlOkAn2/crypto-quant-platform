#!/usr/bin/env bash
#
# scripts/demo.sh — End-to-end walkthrough of the platform.
#
# Health → strategies → backtest → walk-forward → paper trading.
# Every step asserts, so this doubles as the CI smoke test: if the
# platform is broken, this script exits non-zero rather than printing
# a traceback and carrying on.
#
# Safe anywhere:
#   * TRADING_MODE=paper    — no real orders, ever
#   * AUTH_PROVIDER=none    — no credentials required
#
# Usage:
#     ./scripts/demo.sh                 # build and run in Docker
#     ./scripts/demo.sh --no-build      # reuse the existing image
#     ./scripts/demo.sh --local         # run the API directly, no Docker
#     SYMBOL=ETH-USD ./scripts/demo.sh
#
set -euo pipefail

# In docker mode the container always listens on 5000 internally; HOST_PORT
# is what it is published as. macOS binds 5000 to AirPlay Receiver, so both
# are overridable.
PORT="${PORT:-${HOST_PORT:-5000}}"
export HOST_PORT="${HOST_PORT:-$PORT}"
HOST="${HOST:-http://localhost:$PORT}"
SYMBOL="${SYMBOL:-BTC-USD}"
GRANULARITY="${GRANULARITY:-ONE_HOUR}"
NUM_DAYS="${NUM_DAYS:-90}"
STRATEGY="${STRATEGY:-RSI}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-120}"

MODE="docker"
BUILD=1
for arg in "$@"; do
    case "$arg" in
        --local)    MODE="local" ;;
        --no-build) BUILD=0 ;;
        --help|-h)  sed -n '3,20p' "$0"; exit 0 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

# ── Presentation ──────────────────────────────────────────────────────
if [[ -t 1 ]]; then
    BOLD=$'\033[1m'; DIM=$'\033[2m'; GREEN=$'\033[32m'
    RED=$'\033[31m'; BLUE=$'\033[34m'; RESET=$'\033[0m'
else
    BOLD=""; DIM=""; GREEN=""; RED=""; BLUE=""; RESET=""
fi
step() { echo; echo "${BOLD}${BLUE}▶ $*${RESET}"; }
say()  { echo "${DIM}  $*${RESET}"; }
ok()   { echo "${GREEN}  ✓ $*${RESET}"; }
die()  { echo "${RED}  ✗ $*${RESET}" >&2; cleanup; exit 1; }

command -v curl >/dev/null || { echo "curl not found" >&2; exit 1; }
HAVE_JQ=0; command -v jq >/dev/null && HAVE_JQ=1
pretty() { if (( HAVE_JQ )); then jq -r "$@"; else cat; fi; }

# Extract a field. Falls back to grep when jq is unavailable so the
# script still asserts rather than silently passing.
field() {
    local json="$1" path="$2"
    if (( HAVE_JQ )); then
        printf '%s' "$json" | jq -r "$path // empty"
    else
        printf '%s' "$json" | grep -oE "\"${path##*.}\"[[:space:]]*:[[:space:]]*[^,}]+" \
            | head -1 | sed -E 's/.*:[[:space:]]*"?([^",}]*)"?.*/\1/'
    fi
}

SERVER_PID=""
cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=""
    fi
}
trap cleanup EXIT

cat <<BANNER
${BOLD}
============================================================
  Crypto Quant Platform — end-to-end demo
============================================================${RESET}
  Host:        $HOST
  Symbol:      $SYMBOL
  Granularity: $GRANULARITY
  Strategy:    $STRATEGY
  Mode:        $MODE
============================================================
BANNER

# ── 1. Start ──────────────────────────────────────────────────────────
if [[ "$MODE" == "docker" ]]; then
    step "1/6 Starting the demo container"
    command -v docker >/dev/null || die "docker not found (try --local)"
    if (( BUILD )); then
        docker compose up -d --build demo
    else
        docker compose up -d --no-build demo
    fi
    ok "container started"
else
    step "1/6 Starting the API locally"
    export TRADING_MODE="${TRADING_MODE:-paper}"
    export AUTH_PROVIDER="${AUTH_PROVIDER:-none}"
    export SECRET_KEY="${SECRET_KEY:-demo-secret-not-for-production}"
    export DATABASE_PATH="${DATABASE_PATH:-database}"
    export PORT
    if curl -sfk "$HOST/api/health" >/dev/null 2>&1; then
        die "something is already listening on port $PORT. Stop it, or run with a\n     different port: PORT=5077 ./scripts/demo.sh --local\n     (on macOS, port 5000 is AirPlay Receiver: System Settings >\n      General > AirDrop & Handoff > AirPlay Receiver)"
    fi
    python -m core.webapp.app >/tmp/demo-server.log 2>&1 &
    SERVER_PID=$!
    ok "server started (pid $SERVER_PID)"
fi

# ── 2. Wait for health ────────────────────────────────────────────────
step "2/6 Waiting for the API to report healthy"
deadline=$((SECONDS + WAIT_TIMEOUT))
healthy=0
while (( SECONDS < deadline )); do
    if curl -sfk "$HOST/api/health" >/dev/null 2>&1; then healthy=1; break; fi
    if [[ -n "$SERVER_PID" ]] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "--- server log ---"; cat /tmp/demo-server.log
        die "server exited during startup"
    fi
    sleep 2
done
(( healthy )) || {
    [[ "$MODE" == "docker" ]] && docker compose logs --tail=50 demo
    [[ -n "$SERVER_PID" ]] && cat /tmp/demo-server.log
    die "API did not become healthy within ${WAIT_TIMEOUT}s"
}

health=$(curl -sk "$HOST/api/health")
echo "$health" | pretty '.data.checks | to_entries[] | "  \(.key): \(.value.status)"'
[[ "$(field "$health" '.data.healthy')" == "true" ]] \
    || die "health check reports unhealthy — see the output above"
ok "API healthy"

# ── 3. Strategy registry ──────────────────────────────────────────────
step "3/6 Listing registered strategies"
say "Every @register_strategy class is discovered automatically."
strategies=$(curl -sk "$HOST/api/backtest/strategies")
count=$(field "$strategies" '.data.strategies | length')
echo "$strategies" | pretty '.data.strategies | join(", ")'
[[ -n "$count" && "$count" -gt 0 ]] 2>/dev/null || die "no strategies registered"
ok "$count strategies available"

# ── 4. Backtest ───────────────────────────────────────────────────────
step "4/6 Backtest — ${STRATEGY} on ${SYMBOL}, ${NUM_DAYS} days"
backtest=$(curl -sk -X POST "$HOST/api/backtest" \
    -H "Content-Type: application/json" \
    -d "{\"strategy\":\"$STRATEGY\",\"symbol\":\"$SYMBOL\",
         \"granularity\":\"$GRANULARITY\",\"num_days\":$NUM_DAYS,\"sizing\":false}")
[[ "$(field "$backtest" '.status')" == "success" ]] \
    || { echo "$backtest" | head -c 600; die "backtest failed"; }
echo "$backtest" | pretty '.data.stats | {
    "Total Return [%]", "Win Rate [%]", "Max Drawdown [%]", "Total Trades"
}'
ok "backtest completed"

# ── 5. Walk-forward ───────────────────────────────────────────────────
step "5/6 Walk-forward — does it hold up out of sample?"
say "Parameters are chosen on each training window only, with a purge gap"
say "before the test window, then scored once on data never used to fit."
wf=$(curl -sk -X POST "$HOST/api/backtest/walk-forward" \
    -H "Content-Type: application/json" \
    -d "{\"strategy\":\"$STRATEGY\",\"symbol\":\"$SYMBOL\",
         \"granularity\":\"$GRANULARITY\",\"num_days\":365,
         \"param_ranges\":{\"rsi_window\":[10,14,20]}}")
[[ "$(field "$wf" '.status')" == "success" ]] \
    || { echo "$wf" | head -c 600; die "walk-forward failed"; }
if (( HAVE_JQ )); then
    echo "$wf" | jq -r '.data | "  windows:            \(.num_windows)
  mean OOS return:    \(.summary.mean_oos_return)%
  buy & hold:         \(.summary.mean_benchmark_return)%
  excess:             \(.summary.mean_excess_return)%
  beat benchmark in:  \(.summary.windows_beating_benchmark)/\(.num_windows) windows
  IS→OOS degradation: \(.summary.degradation)"'
    echo
    echo "${BOLD}  Verdict: $(echo "$wf" | jq -r '.data.verdict.rating')${RESET}"
    echo "$wf" | jq -r '"  " + .data.verdict.summary'
else
    echo "$wf" | head -c 800
fi
ok "walk-forward completed"

# ── 6. Paper trading ──────────────────────────────────────────────────
step "6/6 Paper trading — simulated fills, no real orders"
start=$(curl -sk -X POST "$HOST/api/trading/start" \
    -H "Content-Type: application/json" \
    -d "{\"mode\":\"paper\",\"strategy\":\"$STRATEGY\"}")
echo "$start" | pretty '.'
mode=$(field "$start" '.data.mode')
[[ "$mode" == "paper" ]] || die "expected paper mode, got '$mode'"

say "running for 10s..."
sleep 10
curl -sk "$HOST/api/trading/status" | pretty '.data'
curl -sk -X POST "$HOST/api/trading/stop" >/dev/null || true
ok "paper trading stopped"

# ── Done ──────────────────────────────────────────────────────────────
cat <<SUMMARY

${BOLD}${GREEN}============================================================
  Demo complete — every step asserted and passed.
============================================================${RESET}

What just ran: the same backtest engine, walk-forward analysis, strategy
registry and paper-trading engine the live service uses. No mocks.

Next:
  make mcp        drive all of this from Claude Desktop in plain English
  make test       the test suite
  docs/DEMO.md    annotated walkthrough
SUMMARY
