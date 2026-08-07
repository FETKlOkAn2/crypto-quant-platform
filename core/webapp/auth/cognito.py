"""
AWS Cognito authentication provider.

For teams that already operate a Cognito user pool. ``boto3`` is imported
lazily so that deployments using the local provider never need the AWS SDK
installed or configured.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import os

import jwt
import requests

from core.webapp.auth.base import (
    AuthenticatedUser,
    AuthError,
    AuthProvider,
    TokenPair,
)

logger = logging.getLogger(__name__)

_JWKS_TIMEOUT = 10


class CognitoAuthProvider(AuthProvider):
    """Delegates authentication to an AWS Cognito user pool."""

    name = "cognito"
    supports_signup = True
    supports_password_reset = True
    requires_email_confirmation = True

    def __init__(self):
        self.region = os.environ.get("COGNITO_REGION") or os.environ.get(
            "AWS_REGION", "eu-north-1"
        )
        self.user_pool_id = os.environ.get("COGNITO_USER_POOL_ID", "")
        # Accept either name: the login proxy and the verifier historically
        # read different variables for the same value.
        self.client_id = (
            os.environ.get("COGNITO_APP_CLIENT_ID")
            or os.environ.get("COGNITO_CLIENT_ID", "")
        )
        self.client_secret = os.environ.get("COGNITO_APP_CLIENT_SECRET", "")
        self._jwks: list | None = None

    # ── helpers ──────────────────────────────────────────────────

    def _require_config(self) -> None:
        missing = [
            n for n, v in (
                ("COGNITO_USER_POOL_ID", self.user_pool_id),
                ("COGNITO_APP_CLIENT_ID", self.client_id),
                ("COGNITO_APP_CLIENT_SECRET", self.client_secret),
            ) if not v
        ]
        if missing:
            raise AuthError(
                "Cognito provider selected but not configured. Missing: "
                + ", ".join(missing)
                + ". Set AUTH_PROVIDER=local to run without AWS.",
                status=500,
                code="server_misconfigured",
            )

    def _client(self):
        try:
            import boto3
        except ImportError:
            raise AuthError(
                "AUTH_PROVIDER=cognito requires boto3. Install it with "
                "`pip install boto3`, or set AUTH_PROVIDER=local.",
                status=500,
                code="server_misconfigured",
            )
        return boto3.client("cognito-idp", region_name=self.region)

    def _secret_hash(self, username: str) -> str:
        digest = hmac.new(
            self.client_secret.encode("utf-8"),
            msg=(username + self.client_id).encode("utf-8"),
            digestmod=hashlib.sha256,
        ).digest()
        return base64.b64encode(digest).decode()

    def _public_keys(self) -> list:
        if self._jwks is not None:
            return self._jwks
        url = (
            f"https://cognito-idp.{self.region}.amazonaws.com/"
            f"{self.user_pool_id}/.well-known/jwks.json"
        )
        response = requests.get(url, timeout=_JWKS_TIMEOUT)
        response.raise_for_status()
        self._jwks = response.json()["keys"]
        logger.info("Fetched Cognito JWKS keys")
        return self._jwks

    # ── AuthProvider ─────────────────────────────────────────────

    def login(self, username: str, password: str) -> TokenPair:
        self._require_config()
        client = self._client()
        try:
            response = client.initiate_auth(
                ClientId=self.client_id,
                AuthFlow="USER_PASSWORD_AUTH",
                AuthParameters={
                    "USERNAME": username,
                    "PASSWORD": password,
                    "SECRET_HASH": self._secret_hash(username),
                },
            )
        except client.exceptions.UserNotConfirmedException:
            raise AuthError("User is not confirmed", status=403,
                            code="user_unconfirmed")
        except (client.exceptions.NotAuthorizedException,
                client.exceptions.UserNotFoundException):
            # Collapsed into one response: distinguishing them would let an
            # attacker enumerate which addresses have accounts.
            raise AuthError("Incorrect username or password", status=401)
        except Exception as exc:
            logger.error("Cognito login error: %s", exc, exc_info=True)
            raise AuthError("Authentication failed", status=500)

        result = response["AuthenticationResult"]
        return TokenPair(
            id_token=result["IdToken"],
            access_token=result["AccessToken"],
            refresh_token=result.get("RefreshToken"),
            expires_in=result["ExpiresIn"],
        )

    def verify(self, token: str) -> AuthenticatedUser:
        self._require_config()
        try:
            kid = jwt.get_unverified_header(token).get("kid")
            if not kid:
                raise AuthError("Token header missing 'kid'", status=401)

            key = next((k for k in self._public_keys() if k["kid"] == kid), None)
            if not key:
                raise AuthError("Unrecognised signing key", status=401)

            claims = jwt.decode(
                token,
                jwt.algorithms.RSAAlgorithm.from_jwk(key),
                algorithms=["RS256"],
                audience=self.client_id,
                issuer=(
                    f"https://cognito-idp.{self.region}.amazonaws.com/"
                    f"{self.user_pool_id}"
                ),
            )
        except jwt.ExpiredSignatureError:
            raise AuthError("Token has expired", status=401, code="token_expired")
        except jwt.InvalidTokenError:
            raise AuthError("Invalid token", status=401, code="token_invalid")

        return AuthenticatedUser(
            email=claims.get("email", ""),
            username=claims.get("cognito:username", ""),
            user_id=claims.get("sub", ""),
        )

    def signup(self, username: str, password: str, email: str, name: str,
               **extra) -> dict:
        self._require_config()
        client = self._client()

        attributes = [{"Name": "email", "Value": email},
                      {"Name": "name", "Value": name}]
        for attr in ("birthdate", "gender", "locale"):
            if extra.get(attr):
                attributes.append({"Name": attr, "Value": extra[attr]})

        try:
            response = client.sign_up(
                ClientId=self.client_id,
                Username=username,
                Password=password,
                UserAttributes=attributes,
                SecretHash=self._secret_hash(username),
            )
        except client.exceptions.UsernameExistsException:
            raise AuthError("Could not create account with those details",
                            status=409, code="signup_conflict")
        except client.exceptions.InvalidPasswordException as exc:
            raise AuthError(str(exc), status=400, code="weak_password")
        except client.exceptions.InvalidParameterException as exc:
            raise AuthError(f"Invalid parameter: {exc}", status=400)
        except Exception as exc:
            logger.error("Cognito signup error: %s", exc, exc_info=True)
            raise AuthError("Registration failed", status=500)

        return {"userSub": response.get("UserSub")}

    def confirm_signup(self, username: str, code: str) -> None:
        self._require_config()
        client = self._client()
        try:
            client.confirm_sign_up(
                ClientId=self.client_id,
                SecretHash=self._secret_hash(username),
                Username=username,
                ConfirmationCode=code,
            )
        except client.exceptions.CodeMismatchException:
            raise AuthError("Invalid verification code", status=400)
        except client.exceptions.ExpiredCodeException:
            raise AuthError("Verification code has expired", status=400)
        except Exception as exc:
            logger.error("Cognito confirm error: %s", exc, exc_info=True)
            raise AuthError("Confirmation failed", status=500)

    def forgot_password(self, username: str) -> None:
        self._require_config()
        client = self._client()
        try:
            client.forgot_password(
                ClientId=self.client_id,
                SecretHash=self._secret_hash(username),
                Username=username,
            )
        except client.exceptions.UserNotFoundException:
            # Deliberately silent: a 404 here confirms account existence.
            logger.info("Password reset requested for unknown user")
        except client.exceptions.InvalidParameterException as exc:
            raise AuthError(str(exc), status=400)
        except Exception as exc:
            logger.error("Cognito forgot-password error: %s", exc, exc_info=True)
            raise AuthError("Password reset failed", status=500)

    def confirm_forgot_password(self, username: str, code: str,
                                new_password: str) -> None:
        self._require_config()
        client = self._client()
        try:
            client.confirm_forgot_password(
                ClientId=self.client_id,
                SecretHash=self._secret_hash(username),
                Username=username,
                ConfirmationCode=code,
                Password=new_password,
            )
        except client.exceptions.CodeMismatchException:
            raise AuthError("Invalid verification code", status=400)
        except client.exceptions.ExpiredCodeException:
            raise AuthError("Verification code has expired", status=400)
        except client.exceptions.InvalidPasswordException as exc:
            raise AuthError(str(exc), status=400, code="weak_password")
        except Exception as exc:
            logger.error("Cognito reset error: %s", exc, exc_info=True)
            raise AuthError("Password reset failed", status=500)

    def health(self) -> dict:
        try:
            self._require_config()
            return {"provider": self.name, "configured": True}
        except AuthError as exc:
            return {"provider": self.name, "configured": False,
                    "detail": exc.message}
