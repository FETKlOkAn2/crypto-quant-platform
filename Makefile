# ==========================================================
# Crypto Quant Platform
# ==========================================================
#   make setup   — install deps, generate secrets, seed data
#   make demo    — run the end-to-end walkthrough
#   make serve   — start the API locally
#   make test    — run the test suite
# ==========================================================

PYTHON ?= python3
HOST_PORT ?= 5000
VENV   ?= venv
BIN     = $(VENV)/bin

.DEFAULT_GOAL := help
.PHONY: help setup venv deps env seed serve demo report mcp test test-fast lint audit lock fmt clean docker-demo check

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

# ── Setup ────────────────────────────────────────────────

setup: venv deps env seed ## One-command setup: deps, secrets, market data
	@echo ""
	@echo "  Setup complete. Next:"
	@echo "    make serve    # start the API on :5000"
	@echo "    make demo     # run the guided walkthrough"
	@echo ""

venv:
	@test -d $(VENV) || $(PYTHON) -m venv $(VENV)

deps: venv ## Install runtime + dev dependencies
	@$(BIN)/pip install --quiet --upgrade pip
	@$(BIN)/pip install --quiet -r requirements.txt -r requirements-dev.txt
	@echo "  dependencies installed"

env: ## Create .env with freshly generated secrets (never overwrites)
	@$(PYTHON) scripts/init_env.py

seed: ## Download market data (falls back to committed fixtures offline)
	@$(BIN)/python -m scripts.seed_data || $(BIN)/python -m scripts.seed_data --offline

seed-offline: ## Seed from committed fixtures only — no network
	@$(BIN)/python -m scripts.seed_data --offline

# ── Run ──────────────────────────────────────────────────

serve: ## Start the API on :5000
	@$(BIN)/python -m core.webapp.app

demo: ## Run the end-to-end walkthrough against a local server
	@./scripts/demo.sh

docker-demo: ## Same walkthrough, fully containerised (HOST_PORT=5077 to move it)
	@HOST_PORT=$(HOST_PORT) docker compose up --build -d demo
	@HOST_PORT=$(HOST_PORT) ./scripts/demo.sh --no-build

report: ## Walk-forward HTML report (STRATEGY=RSI SYMBOL=BTC-USD)
	@$(BIN)/python -m scripts.walkforward --strategy $(or $(STRATEGY),RSI) \
		--symbol $(or $(SYMBOL),BTC-USD) --param rsi_window=10,14,20,30 --open

mcp: ## Run the MCP server on stdio (for Claude Desktop / Cursor)
	@$(BIN)/python -m core.mcp.server

# ── Quality ──────────────────────────────────────────────

test: ## Run the full test suite with coverage
	@$(BIN)/pytest tests/ --cov=core --cov-report=term-missing

test-fast: ## Run the test suite without coverage
	@$(BIN)/pytest tests/ -q

audit: ## Check dependencies for known vulnerabilities
	@$(BIN)/pip install --quiet pip-audit
	@$(BIN)/pip-audit -r requirements.lock --no-deps --progress-spinner off

lock: ## Regenerate requirements.lock after editing requirements.txt
	@# Generated inside the deployment image, not on your laptop. Resolution
	@# is platform-specific: a lock built on macOS picks different wheels
	@# than the linux/amd64 image that actually runs, and --require-hashes
	@# then fails the build.
	@docker run --rm --platform linux/amd64 -v "$(PWD)":/w -w /w \
		python:3.10-slim-bookworm bash -c '\
			pip install -q uv && \
			uv pip compile --generate-hashes --no-header --python-version 3.10 \
				-o requirements.lock requirements.txt --quiet'
	@echo "requirements.lock regenerated — commit it with the requirements.txt change."

lint: ## Check for errors and unused imports
	@$(BIN)/ruff check core/ tests/ scripts/

fmt: ## Auto-fix lint issues and sort imports
	@$(BIN)/ruff check --fix core/ tests/ scripts/

check: lint audit test ## Everything CI runs

clean: ## Remove caches and build artefacts
	@find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
	@rm -rf .pytest_cache .coverage htmlcov .ruff_cache
	@echo "  cleaned"
