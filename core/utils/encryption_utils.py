"""
Envelope encryption for exchange API credentials.

Design notes
------------
* **Fail closed.** There is no default key. If ``ENCRYPTION_KEY`` is not
  configured, every encrypt/decrypt call raises. A silent fallback to a
  constant baked into the source would mean that anyone holding a copy of
  this repository could decrypt every deployment's stored credentials.

* **Per-record salt.** A fresh 16-byte salt is generated for every
  ``encrypt_api_key`` call and stored alongside the ciphertext. A single
  global salt would make identical secrets produce identical ciphertext,
  leaking equality across records and enabling precomputation.

Stored format (base64 of):
    b"v2" || salt(16) || fernet_token

Legacy ``v1`` records (global-salt, no version prefix) are still readable
when ``ENCRYPTION_SALT`` is set, so existing deployments can migrate. New
writes are always ``v2``.
"""

import base64
import logging
import os

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

logger = logging.getLogger(__name__)

_VERSION = b"v2"
_SALT_BYTES = 16
_KDF_ITERATIONS = 480_000  # OWASP 2023 guidance for PBKDF2-HMAC-SHA256


class EncryptionNotConfigured(RuntimeError):
    """Raised when ENCRYPTION_KEY is missing or too weak to use."""


def _master_key() -> str:
    """Return the configured master key, or raise.

    Read at call time rather than import time so that tests and the
    ``.env`` loader can set it after this module is first imported.
    """
    key = os.environ.get("ENCRYPTION_KEY", "").strip()
    if not key:
        raise EncryptionNotConfigured(
            "ENCRYPTION_KEY is not set. Generate one with:\n"
            "    python -c \"import secrets; print(secrets.token_urlsafe(48))\"\n"
            "and add it to your .env file. Exchange credentials cannot be "
            "stored or read without it."
        )
    if len(key) < 32:
        raise EncryptionNotConfigured(
            f"ENCRYPTION_KEY is too short ({len(key)} chars); use at least 32. "
            "Generate one with: "
            "python -c \"import secrets; print(secrets.token_urlsafe(48))\""
        )
    return key


def _derive(password: str, salt: bytes) -> bytes:
    """Derive a Fernet key from *password* and *salt* via PBKDF2-HMAC-SHA256."""
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=_KDF_ITERATIONS,
    )
    return base64.urlsafe_b64encode(kdf.derive(password.encode()))


def _password(user_secret: str | None) -> str:
    """Combine the master key with an optional per-user secret."""
    master = _master_key()
    return f"{master}_{user_secret}" if user_secret else master


def encrypt_api_key(api_key: str, user_secret: str | None = None) -> str | None:
    """Encrypt *api_key*, returning a base64 string, or None if input is empty.

    Args:
        api_key: The plaintext credential.
        user_secret: Optional per-user secret mixed into key derivation so
            that one user's records cannot be decrypted with another's
            derived key.

    Raises:
        EncryptionNotConfigured: If ENCRYPTION_KEY is unset or too short.
    """
    if not api_key:
        logger.warning("Refusing to encrypt an empty API key")
        return None

    salt = os.urandom(_SALT_BYTES)
    token = Fernet(_derive(_password(user_secret), salt)).encrypt(api_key.encode())
    return base64.b64encode(_VERSION + salt + token).decode("utf-8")


def decrypt_api_key(encrypted_api_key: str, user_secret: str | None = None) -> str | None:
    """Decrypt a value produced by :func:`encrypt_api_key`.

    Transparently handles both ``v2`` (per-record salt) and legacy ``v1``
    (global ``ENCRYPTION_SALT``) records.

    Raises:
        EncryptionNotConfigured: If ENCRYPTION_KEY is unset or too short.
        InvalidToken: If the payload is corrupt or the key is wrong.
    """
    if not encrypted_api_key:
        logger.warning("Refusing to decrypt an empty value")
        return None

    raw = base64.b64decode(encrypted_api_key)
    password = _password(user_secret)

    if raw.startswith(_VERSION):
        salt = raw[len(_VERSION):len(_VERSION) + _SALT_BYTES]
        token = raw[len(_VERSION) + _SALT_BYTES:]
        return Fernet(_derive(password, salt)).decrypt(token).decode("utf-8")

    # Legacy v1: global salt, 100k iterations, no version prefix.
    legacy_salt = os.environ.get("ENCRYPTION_SALT", "").encode()
    if not legacy_salt:
        raise InvalidToken(
            "Record is in the legacy v1 format but ENCRYPTION_SALT is not set. "
            "Set it to the original salt to migrate, then re-save the key."
        )
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(), length=32, salt=legacy_salt, iterations=100_000
    )
    legacy_key = base64.urlsafe_b64encode(kdf.derive(password.encode()))
    plaintext = Fernet(legacy_key).decrypt(raw).decode("utf-8")
    logger.info("Decrypted a legacy v1 record; re-save it to upgrade to v2.")
    return plaintext


def is_configured() -> bool:
    """Return True if encryption is usable — for health checks and startup gates."""
    try:
        _master_key()
        return True
    except EncryptionNotConfigured:
        return False
