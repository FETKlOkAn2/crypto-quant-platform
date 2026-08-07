"""
Health and readiness endpoint.

``GET /api/health`` answers the question every new operator asks first:
*is this thing actually configured, and if not, what exactly is missing?*

Each check reports ``ok`` / ``warn`` / ``error`` plus a human-readable
remedy, so a failing deployment tells you how to fix it instead of
making you read source. Unauthenticated on purpose — it must work
before credentials do — and it never echoes secret values, only
whether they are present.
"""

import logging
import os
from pathlib import Path

from flask import Blueprint, jsonify

logger = logging.getLogger(__name__)

health_bp = Blueprint('health', __name__)

_OK, _WARN, _ERROR = "ok", "warn", "error"


def _check_auth() -> dict:
    try:
        from core.webapp.auth import get_provider
        info = get_provider().health()
    except Exception as exc:
        return {"status": _ERROR, "detail": str(exc),
                "remedy": "Set AUTH_PROVIDER to 'local' (default), 'cognito', or 'none'."}

    if info["provider"] == "none":
        return {"status": _WARN, "provider": "none",
                "detail": "Authentication is disabled.",
                "remedy": "Fine for a local demo. Set AUTH_PROVIDER=local before exposing this."}
    if not info.get("configured"):
        return {"status": _ERROR, "provider": info["provider"],
                "detail": info.get("detail", "not configured"),
                "remedy": 'Generate a key: python -c "import secrets; print(secrets.token_urlsafe(48))"'}
    return {"status": _OK, "provider": info["provider"],
            "users": info.get("users")}


def _check_encryption() -> dict:
    from core.utils.encryption_utils import is_configured

    if is_configured():
        return {"status": _OK, "detail": "ENCRYPTION_KEY is set"}
    return {
        "status": _WARN,
        "detail": "ENCRYPTION_KEY is not set — exchange API keys cannot be stored.",
        "remedy": 'python -c "import secrets; print(secrets.token_urlsafe(48))" then set ENCRYPTION_KEY',
    }


def _check_market_data() -> dict:
    """Report which granularities have candles available locally."""
    db_dir = Path(os.environ.get("DATABASE_PATH", "database"))
    if not db_dir.exists():
        return {"status": _ERROR, "detail": f"No database directory at {db_dir}",
                "remedy": "Run: python -m scripts.seed_data"}

    available = sorted(p.stem for p in db_dir.glob("*.db") if p.stem.isupper())
    if not available:
        return {"status": _ERROR, "detail": "No market data found",
                "remedy": "Run: python -m scripts.seed_data"}
    return {"status": _OK, "granularities": available}


def _check_strategies() -> dict:
    try:
        from core.webapp.services.backtest_service import STRATEGY_MAP
    except Exception as exc:
        return {"status": _ERROR, "detail": f"Strategy registry failed to load: {exc}",
                "remedy": "This is a bug — please report it with the traceback from the server log."}

    if not STRATEGY_MAP:
        return {"status": _ERROR, "detail": "No strategies registered",
                "remedy": "Check that core/strategies/ is intact."}
    return {"status": _OK, "count": len(STRATEGY_MAP),
            "strategies": sorted(STRATEGY_MAP)}


def _check_workers() -> dict:
    """Report the CPU worker pool.

    Backtests run on real OS threads rather than the gevent hub; if this
    section is missing or the pool is saturated, requests will feel slow.
    """
    from core.webapp.jobs import pool_status

    status = pool_status()
    if status["running"] >= status["workers"]:
        return {"status": _WARN, "detail": "All CPU workers are busy.",
                "remedy": "Requests will queue. Raise the pool size or scale out.",
                **status}
    return {"status": _OK, **status}


def _check_trading_mode() -> dict:
    mode = os.environ.get("TRADING_MODE", "paper").strip().lower()
    if mode == "live":
        return {"status": _WARN, "mode": mode,
                "detail": "LIVE MODE — real orders will be placed."}
    return {"status": _OK, "mode": mode}


_CHECKS = {
    "auth": _check_auth,
    "encryption": _check_encryption,
    "market_data": _check_market_data,
    "strategies": _check_strategies,
    "workers": _check_workers,
    "trading_mode": _check_trading_mode,
}


@health_bp.route('/health', methods=['GET'])
def health():
    """Report component-level readiness.

    Returns 200 when nothing is in an error state (warnings are fine —
    a demo deployment legitimately runs without encryption configured),
    503 otherwise, so container orchestrators can use it directly.
    """
    checks = {}
    for name, fn in _CHECKS.items():
        try:
            checks[name] = fn()
        except Exception as exc:
            logger.error("Health check %r raised: %s", name, exc, exc_info=True)
            checks[name] = {"status": _ERROR, "detail": str(exc)}

    statuses = {c["status"] for c in checks.values()}
    if _ERROR in statuses:
        overall = _ERROR
    elif _WARN in statuses:
        overall = _WARN
    else:
        overall = _OK

    payload = {
        "status": "success",
        "data": {
            "healthy": overall != _ERROR,
            "overall": overall,
            "checks": checks,
        },
    }
    return jsonify(payload), (503 if overall == _ERROR else 200)
