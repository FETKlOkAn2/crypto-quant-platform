"""
Flask application configuration.

All secrets and deployment-specific values MUST come from environment
variables.  The class attributes below provide safe defaults for local
development only.
"""

import os


class Config:

    SECRET_KEY = os.environ.get('SECRET_KEY', 'change-me-in-production')

    # ── Auth ────────────────────────────────────────────────────
    # 'local' (default, no cloud account), 'cognito', or 'none'.
    AUTH_PROVIDER = os.environ.get('AUTH_PROVIDER', '').strip().lower()

    # Only honour X-Forwarded-For when a trusted proxy really is in front
    # of the app — otherwise a client can spoof it to evade rate limits.
    TRUST_PROXY_HEADERS = os.environ.get(
        'TRUST_PROXY_HEADERS', ''
    ).strip().lower() in ('1', 'true', 'yes')

    # ── Trading ─────────────────────────────────────────────────
    TRADING_MODE = os.environ.get('TRADING_MODE', 'paper').strip().lower()

    # ── CORS ────────────────────────────────────────────────────
    ALLOWED_ORIGINS = [
        origin.strip()
        for origin in os.environ.get(
            'ALLOWED_ORIGINS',
            'http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173',
        ).split(',')
        if origin.strip()
    ]

    # ── Cognito ─────────────────────────────────────────────────
    COGNITO_REGION = os.environ.get('COGNITO_REGION', 'eu-north-1')
    COGNITO_USER_POOL_ID = os.environ.get('COGNITO_USER_POOL_ID', '')
    COGNITO_APP_CLIENT_ID = os.environ.get('COGNITO_APP_CLIENT_ID', '')
    COGNITO_APP_CLIENT_SECRET = os.environ.get('COGNITO_APP_CLIENT_SECRET', '')

    # ── Backtest ────────────────────────────────────────────────
    BACKTEST_DEFAULT_DAYS = int(os.environ.get('BACKTEST_DEFAULT_DAYS', '30'))

    # ── Risk defaults (used when user has no saved settings) ────
    RISK_DEFAULTS = {
        "risk_percent": 0.02,
        "max_drawdown": 0.15,
        "max_open_trades": 3,
        "transaction_fee": 0.001,
        "slippage": 0.0005,
        "kelly_fraction": 0.25,
    }

    # Risk parameter validation bounds
    RISK_BOUNDS = {
        "risk_percent":    {"min": 0.001, "max": 1.0,   "type": float},
        "max_drawdown":    {"min": 0.01,  "max": 1.0,   "type": float},
        "max_open_trades": {"min": 1,     "max": 50,    "type": int},
        "transaction_fee": {"min": 0.0,   "max": 0.05,  "type": float},
        "slippage":        {"min": 0.0,   "max": 0.05,  "type": float},
        "kelly_fraction":  {"min": 0.0,   "max": 1.0,   "type": float},
    }

    # Pre-built risk presets (returned by GET /risk/presets)
    RISK_PRESETS = {
        "conservative": {
            "risk_percent": 0.01,
            "max_drawdown": 0.10,
            "max_open_trades": 2,
            "transaction_fee": 0.001,
            "slippage": 0.0005,
            "kelly_fraction": 0.15,
            "description": "Low risk, suitable for beginners",
        },
        "moderate": {
            "risk_percent": 0.02,
            "max_drawdown": 0.15,
            "max_open_trades": 3,
            "transaction_fee": 0.001,
            "slippage": 0.0005,
            "kelly_fraction": 0.25,
            "description": "Balanced risk and reward",
        },
        "aggressive": {
            "risk_percent": 0.05,
            "max_drawdown": 0.25,
            "max_open_trades": 5,
            "transaction_fee": 0.001,
            "slippage": 0.0005,
            "kelly_fraction": 0.40,
            "description": "Higher risk, higher potential reward",
        },
    }
