"""
Local authentication provider — the default.

Users are stored in a SQLite table next to the platform's other
databases; tokens are HS256 JWTs signed with ``SECRET_KEY``. No cloud
account, no external service, no network call on the login path.

Password storage uses ``hashlib.scrypt`` from the standard library
(RFC 7914, memory-hard). No extra dependency is introduced.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
import sqlite3
import time
import uuid
from pathlib import Path

import jwt

from core.webapp.auth.base import (
    AuthenticatedUser,
    AuthError,
    AuthProvider,
    TokenPair,
)

logger = logging.getLogger(__name__)

# scrypt parameters — ~64 MB per hash, roughly 100 ms on commodity hardware.
_SCRYPT_N = 2 ** 15
_SCRYPT_R = 8
_SCRYPT_P = 1
_DKLEN = 64

_TOKEN_TTL_SECONDS = int(os.environ.get("AUTH_TOKEN_TTL", str(12 * 3600)))
_ISSUER = "crypto-quant-platform"
_MIN_PASSWORD_LENGTH = 10


def _database_dir() -> Path:
    return Path(os.environ.get("DATABASE_PATH", "database"))


def _hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_DKLEN,
        maxmem=128 * _SCRYPT_N * _SCRYPT_R * 2,
    )


class LocalAuthProvider(AuthProvider):
    """Self-contained username/password auth backed by SQLite."""

    name = "local"
    supports_signup = True
    supports_password_reset = False       # no mail transport to send a code to
    requires_email_confirmation = False

    def __init__(self, secret_key: str | None = None, db_path: str | None = None):
        self._secret = secret_key or os.environ.get("SECRET_KEY", "")
        self._db_path = Path(db_path) if db_path else _database_dir() / "auth.db"
        self._ensure_schema()

    # ── storage ──────────────────────────────────────────────────

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id       TEXT PRIMARY KEY,
                    username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    email         TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    name          TEXT,
                    password_hash BLOB NOT NULL,
                    salt          BLOB NOT NULL,
                    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
                )
                """
            )

    def _secret_or_raise(self) -> str:
        if not self._secret or self._secret == "change-me-in-production":
            raise AuthError(
                "SECRET_KEY is not configured. Local auth cannot sign tokens. "
                "Generate one with: "
                'python -c "import secrets; print(secrets.token_urlsafe(48))"',
                status=500,
                code="server_misconfigured",
            )
        return self._secret

    # ── AuthProvider ─────────────────────────────────────────────

    def signup(self, username: str, password: str, email: str, name: str,
               **extra) -> dict:
        if len(password) < _MIN_PASSWORD_LENGTH:
            raise AuthError(
                f"Password must be at least {_MIN_PASSWORD_LENGTH} characters",
                status=400,
                code="weak_password",
            )

        salt = secrets.token_bytes(16)
        user_id = str(uuid.uuid4())
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO users (user_id, username, email, name, password_hash, salt) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (user_id, username, email, name,
                     _hash_password(password, salt), salt),
                )
        except sqlite3.IntegrityError:
            # Same response shape regardless of which column collided, so the
            # endpoint cannot be used to test whether an address is registered.
            raise AuthError(
                "Could not create account with those details",
                status=409,
                code="signup_conflict",
            )

        logger.info("Local user created: %s", user_id)
        return {"userSub": user_id}

    def login(self, username: str, password: str) -> TokenPair:
        secret = self._secret_or_raise()

        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ? OR email = ?",
                (username, username),
            ).fetchone()

        # Always run a hash, even when the user does not exist, so that
        # response time does not reveal whether the account is registered.
        stored_hash = row["password_hash"] if row else b"\x00" * _DKLEN
        salt = row["salt"] if row else b"\x00" * 16
        candidate = _hash_password(password, salt)

        if row is None or not hmac.compare_digest(candidate, stored_hash):
            raise AuthError("Incorrect username or password", status=401)

        now = int(time.time())
        claims = {
            "sub": row["user_id"],
            "email": row["email"],
            "username": row["username"],
            "iss": _ISSUER,
            "iat": now,
            "exp": now + _TOKEN_TTL_SECONDS,
        }
        token = jwt.encode(claims, secret, algorithm="HS256")
        return TokenPair(
            id_token=token, access_token=token, expires_in=_TOKEN_TTL_SECONDS
        )

    def verify(self, token: str) -> AuthenticatedUser:
        secret = self._secret_or_raise()
        try:
            claims = jwt.decode(
                token, secret, algorithms=["HS256"], issuer=_ISSUER
            )
        except jwt.ExpiredSignatureError:
            raise AuthError("Token has expired", status=401, code="token_expired")
        except jwt.InvalidTokenError:
            raise AuthError("Invalid token", status=401, code="token_invalid")

        return AuthenticatedUser(
            email=claims.get("email", ""),
            username=claims.get("username", ""),
            user_id=claims.get("sub", ""),
        )

    def health(self) -> dict:
        configured = bool(self._secret and self._secret != "change-me-in-production")
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) AS n FROM users").fetchone()["n"]
        return {
            "provider": self.name,
            "configured": configured,
            "users": count,
            "detail": None if configured else "SECRET_KEY is not set",
        }
