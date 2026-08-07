"""
Shared helpers for the webapp layer.

Centralises common patterns (DB access, auth extraction) so that
individual blueprints don't duplicate them.
"""

import logging

from flask import jsonify, request

logger = logging.getLogger(__name__)


def get_db():
    """Return the ``core.db_manipulation`` module, or *None* if unavailable.

    Uses a lazy import so the webapp can start even if the DB layer
    has unresolvable dependencies (e.g. in CI or lightweight test runs).
    """
    try:
        import core.db_manipulation as db
        return db
    except ImportError:
        logger.warning("core.db_manipulation is not importable")
        return None


def require_user_email():
    """Extract the authenticated user's email from ``request.user``.

    Returns:
        tuple: ``(email, None)`` on success, or ``(None, (response, status))``
        on failure — callers can ``return`` the second element directly.
    """
    if not hasattr(request, 'user') or not request.user:
        return None, (
            jsonify({"status": "error", "message": "Authentication failed"}),
            401,
        )
    email = request.user.get('email')
    if not email:
        return None, (
            jsonify({"status": "error", "message": "Authentication failed"}),
            401,
        )
    return email, None
