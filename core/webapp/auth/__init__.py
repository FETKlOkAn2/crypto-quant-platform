"""
Authentication for the platform API.

Selected with the ``AUTH_PROVIDER`` environment variable:

===========  ==========================================================
``local``    Default. SQLite user store, HS256 JWTs signed with
             ``SECRET_KEY``. No cloud account required.
``cognito``  AWS Cognito user pool.
``none``     No authentication — every request is the same single user.
             Refuses to start unless ``TRADING_MODE`` is ``paper`` or
             ``backtest``, so it can never front a live-money deployment.
===========  ==========================================================

Routes depend only on :func:`require_auth`, so swapping providers never
touches a blueprint.
"""

from __future__ import annotations

import logging
import os
from functools import wraps

from flask import jsonify, request

from core.webapp.auth.base import (
    AuthenticatedUser,
    AuthError,
    AuthProvider,
    TokenPair,
)

logger = logging.getLogger(__name__)

__all__ = [
    "AuthenticatedUser",
    "AuthError",
    "AuthProvider",
    "TokenPair",
    "NoAuthProvider",
    "get_provider",
    "reset_provider",
    "require_auth",
]

_DEFAULT_PROVIDER = "local"
_NO_AUTH_SAFE_MODES = {"paper", "backtest"}


class NoAuthProvider(AuthProvider):
    """Disables authentication. Single-user self-hosting and demos only.

    Gated on ``TRADING_MODE``: refusing to construct outside paper or
    backtest mode means an unauthenticated API can never place real orders,
    regardless of how the container was configured.
    """

    name = "none"
    supports_signup = False
    supports_password_reset = False

    DEMO_USER = AuthenticatedUser(
        email="demo@local", username="demo", user_id="demo-user"
    )

    def __init__(self):
        # Deliberately requires TRADING_MODE to be set *explicitly*, rather
        # than falling back to the "paper" default. Disabling authentication
        # should never be something a deployment arrives at by omission —
        # both switches have to be thrown on purpose.
        mode = os.environ.get("TRADING_MODE", "").strip().lower()
        if mode not in _NO_AUTH_SAFE_MODES:
            raise RuntimeError(
                "Refusing to disable authentication: TRADING_MODE is "
                f"{mode or 'unset'!r}, and unauthenticated access is only "
                "allowed when it is explicitly 'paper' or 'backtest'. "
                "Set AUTH_PROVIDER=local (the default) to run with auth."
            )
        logger.warning(
            "AUTH IS DISABLED (AUTH_PROVIDER=none, TRADING_MODE=%s). "
            "Every request runs as the demo user. Do not expose this to a network.",
            mode,
        )

    def login(self, username: str, password: str) -> TokenPair:
        return TokenPair(id_token="no-auth", access_token="no-auth",
                         expires_in=_ONE_YEAR)

    def verify(self, token: str) -> AuthenticatedUser:
        return self.DEMO_USER

    def health(self) -> dict:
        return {"provider": self.name, "configured": True,
                "detail": "authentication disabled"}


_ONE_YEAR = 365 * 24 * 3600

_PROVIDERS: dict[str, type[AuthProvider]] = {}
_instance: AuthProvider | None = None


def _registry() -> dict[str, type[AuthProvider]]:
    """Build the provider registry lazily so optional imports stay optional."""
    if _PROVIDERS:
        return _PROVIDERS
    from core.webapp.auth.cognito import CognitoAuthProvider
    from core.webapp.auth.local import LocalAuthProvider

    _PROVIDERS.update({
        LocalAuthProvider.name: LocalAuthProvider,
        CognitoAuthProvider.name: CognitoAuthProvider,
        NoAuthProvider.name: NoAuthProvider,
    })
    return _PROVIDERS


def _configured_name() -> str:
    """Resolve the provider name from the environment.

    ``DEMO_AUTH_BYPASS=1`` is honoured as an alias for ``none`` so that the
    demo script and its tests keep working after the provider refactor.
    """
    name = os.environ.get("AUTH_PROVIDER", "").strip().lower()
    if name:
        return name
    if os.environ.get("DEMO_AUTH_BYPASS", "").strip() == "1":
        return NoAuthProvider.name
    return _DEFAULT_PROVIDER


def get_provider() -> AuthProvider:
    """Return the process-wide auth provider, constructing it on first use."""
    global _instance
    if _instance is not None:
        return _instance

    name = _configured_name()
    registry = _registry()
    if name not in registry:
        raise RuntimeError(
            f"Unknown AUTH_PROVIDER {name!r}. Valid values: "
            f"{', '.join(sorted(registry))}"
        )

    try:
        _instance = registry[name]()
    except RuntimeError as exc:
        # Only NoAuthProvider refuses construction, and only when it would
        # be unsafe. Fail *secure* rather than failing open or failing hard:
        # fall back to real authentication so the deployment keeps working
        # with credentials required, instead of returning 500 to everyone.
        if name != NoAuthProvider.name:
            raise
        logger.error("%s — falling back to the %s provider.", exc, _DEFAULT_PROVIDER)
        name = _DEFAULT_PROVIDER
        _instance = registry[name]()

    logger.info("Auth provider: %s", name)
    return _instance


def reset_provider() -> None:
    """Drop the cached provider. Used by tests that change the environment."""
    global _instance
    _instance = None


def require_auth(f):
    """Reject requests without a valid bearer token.

    On success sets ``request.user`` to the provider's
    :class:`AuthenticatedUser` rendered as a dict.
    """

    @wraps(f)
    def decorated(*args, **kwargs):
        try:
            provider = get_provider()
        except RuntimeError as exc:
            logger.error("Auth provider unavailable: %s", exc)
            return jsonify({"status": "error",
                            "message": "Server configuration error"}), 500

        if isinstance(provider, NoAuthProvider):
            request.user = provider.DEMO_USER.as_dict()
            return f(*args, **kwargs)

        header = request.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            return jsonify({"status": "error",
                            "message": "Authentication required"}), 401

        try:
            request.user = provider.verify(header[7:]).as_dict()
        except AuthError as exc:
            return jsonify({"status": "error", "message": exc.message}), exc.status
        except Exception as exc:
            logger.error("Unexpected auth error: %s", exc, exc_info=True)
            return jsonify({"status": "error",
                            "message": "Authentication failed"}), 401

        return f(*args, **kwargs)

    return decorated
