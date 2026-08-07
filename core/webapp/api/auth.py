"""
Authentication API blueprint.

Thin HTTP layer over the configured auth provider (see
``core/webapp/auth``). All credential handling lives in the provider;
this module only validates request shape, applies rate limiting, and
maps :class:`AuthError` onto HTTP responses.
"""

import logging
import threading
import time
from collections import defaultdict, deque

from flask import Blueprint, jsonify, request

from core.webapp.auth import AuthError, get_provider

logger = logging.getLogger(__name__)

auth_bp = Blueprint('auth', __name__)


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------
# Credential endpoints are the one place where an unauthenticated caller can
# make the server do expensive work (a scrypt hash, or a call to Cognito), so
# they need a brake. This is an in-process sliding window: correct for the
# single-process deployment this platform ships as. A multi-worker deployment
# behind a load balancer needs a shared store (Redis) or a WAF rule instead —
# see docs/DEPLOYMENT.md.

_RATE_LIMIT_WINDOW = 300     # seconds
_RATE_LIMIT_MAX = 10         # attempts per window, per IP, per endpoint

_attempts: dict[tuple[str, str], deque] = defaultdict(deque)
_attempts_lock = threading.Lock()


def _client_ip() -> str:
    """Best-effort client identity for rate limiting.

    ``X-Forwarded-For`` is only trusted when the app is explicitly told it
    sits behind a proxy, because a client can otherwise spoof the header to
    reset its own bucket.
    """
    from core.webapp.config import Config

    if Config.TRUST_PROXY_HEADERS:
        forwarded = request.headers.get('X-Forwarded-For', '')
        if forwarded:
            return forwarded.split(',')[0].strip()
    return request.remote_addr or 'unknown'


def _rate_limited(bucket: str) -> bool:
    """Record an attempt and return True if the caller is over the limit."""
    key = (bucket, _client_ip())
    now = time.monotonic()
    with _attempts_lock:
        hits = _attempts[key]
        while hits and now - hits[0] > _RATE_LIMIT_WINDOW:
            hits.popleft()
        if len(hits) >= _RATE_LIMIT_MAX:
            return True
        hits.append(now)
        return False


def reset_rate_limits() -> None:
    """Clear all rate-limit state. Used by tests."""
    with _attempts_lock:
        _attempts.clear()


def _too_many():
    return jsonify({
        "status": "error",
        "message": "Too many attempts. Try again later.",
    }), 429


def _error(exc: AuthError):
    return jsonify({"status": "error", "message": exc.message}), exc.status


def _require_fields(body, *names):
    """Return an error response if any of *names* is missing from *body*."""
    missing = [n for n in names if not body.get(n)]
    if missing:
        return jsonify({
            "status": "error",
            "message": f"Missing required fields: {', '.join(missing)}",
        }), 400
    return None


def _json_body():
    """Return ``(body, None)`` or ``(None, error_response)``."""
    body = request.get_json(silent=True)
    if not body:
        return None, (jsonify({
            "status": "error",
            "message": "Request body is required",
        }), 400)
    return body, None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@auth_bp.route('/auth/config', methods=['GET'])
def auth_config():
    """Advertise which auth flows this deployment supports.

    Lets a client render the right screens without hardcoding assumptions
    about the backend, and gives operators a way to confirm which provider
    is live without reading logs.
    """
    try:
        provider = get_provider()
    except RuntimeError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500

    return jsonify({
        "status": "success",
        "data": {
            "provider": provider.name,
            "supports_signup": provider.supports_signup,
            "supports_password_reset": provider.supports_password_reset,
            "requires_email_confirmation": provider.requires_email_confirmation,
        },
    }), 200


@auth_bp.route('/auth/login', methods=['POST'])
@auth_bp.route('/proxy/login', methods=['POST'])   # legacy path
def login():
    """Exchange username/password for tokens."""
    if _rate_limited('login'):
        return _too_many()

    body, err = _json_body()
    if err:
        return err
    if (err := _require_fields(body, 'username', 'password')):
        return err

    try:
        tokens = get_provider().login(body['username'], body['password'])
    except AuthError as exc:
        return _error(exc)

    return jsonify({
        "status": "success",
        "message": "Login successful",
        "data": {"tokens": tokens.as_dict()},
    }), 200


@auth_bp.route('/auth/signup', methods=['POST'])
@auth_bp.route('/proxy/signup', methods=['POST'])   # legacy path
def signup():
    """Register a new user."""
    if _rate_limited('signup'):
        return _too_many()

    body, err = _json_body()
    if err:
        return err
    if (err := _require_fields(body, 'username', 'password', 'email', 'name')):
        return err

    try:
        result = get_provider().signup(
            username=body['username'],
            password=body['password'],
            email=body['email'],
            name=body['name'],
            birthdate=body.get('birthdate'),
            gender=body.get('gender'),
            locale=body.get('locale'),
        )
    except AuthError as exc:
        return _error(exc)

    provider = get_provider()
    message = (
        "Registration successful. Verification code sent to email."
        if provider.requires_email_confirmation
        else "Registration successful. You can log in now."
    )
    return jsonify({"status": "success", "message": message, "data": result}), 201


@auth_bp.route('/auth/confirm-signup', methods=['POST'])
@auth_bp.route('/proxy/confirm-signup', methods=['POST'])   # legacy path
def confirm_signup():
    """Confirm a registration with an emailed verification code."""
    if _rate_limited('confirm'):
        return _too_many()

    body, err = _json_body()
    if err:
        return err
    if (err := _require_fields(body, 'username', 'code')):
        return err

    try:
        get_provider().confirm_signup(body['username'], body['code'])
    except AuthError as exc:
        return _error(exc)

    return jsonify({"status": "success",
                    "message": "User confirmed successfully"}), 200


@auth_bp.route('/auth/forgot-password', methods=['POST'])
@auth_bp.route('/proxy/forgot-password', methods=['POST'])   # legacy path
def forgot_password():
    """Start a password reset.

    Always reports success when the provider supports resets, so the
    endpoint cannot be used to discover which addresses are registered.
    """
    if _rate_limited('forgot'):
        return _too_many()

    body, err = _json_body()
    if err:
        return err
    if (err := _require_fields(body, 'username')):
        return err

    try:
        get_provider().forgot_password(body['username'])
    except AuthError as exc:
        if exc.code == "not_supported":
            return _error(exc)
        logger.error("Password reset failed: %s", exc.message)

    return jsonify({
        "status": "success",
        "message": "If that account exists, a reset code has been sent.",
    }), 200


@auth_bp.route('/auth/confirm-forgot-password', methods=['POST'])
@auth_bp.route('/proxy/confirm-forgot-password', methods=['POST'])   # legacy path
def confirm_forgot_password():
    """Complete a password reset with a verification code."""
    if _rate_limited('confirm-forgot'):
        return _too_many()

    body, err = _json_body()
    if err:
        return err
    if (err := _require_fields(body, 'username', 'code', 'password')):
        return err

    try:
        get_provider().confirm_forgot_password(
            body['username'], body['code'], body['password']
        )
    except AuthError as exc:
        return _error(exc)

    return jsonify({"status": "success",
                    "message": "Password reset successfully"}), 200
