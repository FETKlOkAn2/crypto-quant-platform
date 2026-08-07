"""
Auth provider interface.

The platform ships two providers and is designed to accept more:

* ``local``   — self-contained. Users live in a local SQLite table,
                tokens are HS256 JWTs signed with ``SECRET_KEY``.
                This is the default: a fresh clone authenticates with
                no external service and no cloud account.
* ``cognito`` — AWS Cognito user pool. For teams that already run one.
* ``none``    — no authentication. Single-user self-hosting and demos.

Adding a provider (Auth0, Okta, Keycloak, your own IdP) means
implementing :class:`AuthProvider` and registering it in
``core/webapp/auth/__init__.py``. Nothing else in the codebase needs
to change, because every route depends only on ``require_auth``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class AuthenticatedUser:
    """The identity attached to ``request.user`` after successful auth."""

    email: str
    username: str
    user_id: str

    def as_dict(self) -> dict:
        return {"email": self.email, "username": self.username, "user_id": self.user_id}


@dataclass(frozen=True)
class TokenPair:
    """Tokens returned to a client after a successful login."""

    id_token: str
    access_token: str
    expires_in: int
    refresh_token: str | None = None

    def as_dict(self) -> dict:
        data = {
            "idToken": self.id_token,
            "accessToken": self.access_token,
            "expiresIn": self.expires_in,
        }
        if self.refresh_token:
            data["refreshToken"] = self.refresh_token
        return data


class AuthError(Exception):
    """Authentication failure carrying the HTTP status the API should return.

    Messages are deliberately non-specific about *which* credential was
    wrong: distinguishing "no such user" from "wrong password" turns the
    login endpoint into a user-enumeration oracle.
    """

    def __init__(self, message: str, status: int = 401, code: str = "auth_failed"):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code


class AuthProvider(ABC):
    """Contract every authentication backend must satisfy."""

    #: Short identifier used by the ``AUTH_PROVIDER`` env var.
    name: str = "base"

    #: Capabilities the API advertises so a UI can hide unsupported flows.
    supports_signup: bool = True
    supports_password_reset: bool = True
    requires_email_confirmation: bool = False

    @abstractmethod
    def login(self, username: str, password: str) -> TokenPair:
        """Exchange credentials for tokens. Raises :class:`AuthError`."""

    @abstractmethod
    def verify(self, token: str) -> AuthenticatedUser:
        """Validate a bearer token. Raises :class:`AuthError`."""

    def signup(self, username: str, password: str, email: str, name: str,
               **extra) -> dict:
        raise AuthError(
            f"{self.name} provider does not support signup",
            status=501,
            code="not_supported",
        )

    def confirm_signup(self, username: str, code: str) -> None:
        raise AuthError(
            f"{self.name} provider does not require email confirmation",
            status=501,
            code="not_supported",
        )

    def forgot_password(self, username: str) -> None:
        raise AuthError(
            f"{self.name} provider does not support password reset",
            status=501,
            code="not_supported",
        )

    def confirm_forgot_password(self, username: str, code: str,
                                new_password: str) -> None:
        raise AuthError(
            f"{self.name} provider does not support password reset",
            status=501,
            code="not_supported",
        )

    def health(self) -> dict:
        """Report whether this provider is usable — surfaced by /api/health."""
        return {"provider": self.name, "configured": True}
