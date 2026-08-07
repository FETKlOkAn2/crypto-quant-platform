"""
API key management blueprint.

Provides endpoints for storing, retrieving, verifying, and deleting
encrypted exchange API keys on a per-user basis.

Keys are encrypted at rest using ``core.utils.encryption_utils`` with
a per-user secret derived from the Cognito ``user_id``.  Raw secrets
are **never** returned to the client.
"""

import logging
from datetime import datetime

from flask import Blueprint, jsonify, request

from core.webapp.auth import require_auth
from core.webapp.utils import get_db, require_user_email

logger = logging.getLogger(__name__)

keys_bp = Blueprint('keys', __name__)

SUPPORTED_EXCHANGES = ("kraken", "coinbase", "robinhood")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mask_key(key_str):
    """Return a masked version of an API key for safe display."""
    if not key_str or len(key_str) < 8:
        return "****"
    return key_str[:4] + "****" + key_str[-4:]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@keys_bp.route('/keys', methods=['GET'])
@require_auth
def list_api_keys():
    """List stored exchange API keys (metadata only, never raw secrets)."""
    try:
        email, err = require_user_email()
        if err:
            return err

        db = get_db()
        if not db or not hasattr(db, 'get_api_keys'):
            return jsonify({
                "status": "success",
                "data": {
                    "keys": [],
                    "supported_exchanges": list(SUPPORTED_EXCHANGES),
                },
            }), 200

        try:
            stored = db.get_api_keys(email)
        except Exception as e:
            logger.error("DB error in get_api_keys: %s", e, exc_info=True)
            return jsonify({"status": "error", "message": "Database error"}), 500

        keys_metadata = []
        if stored:
            for entry in stored:
                keys_metadata.append({
                    "exchange": entry.get("exchange"),
                    "key_hint": entry.get("key_hint", "****"),
                    "created_at": entry.get("created_at"),
                })

        return jsonify({
            "status": "success",
            "data": {
                "keys": keys_metadata,
                "supported_exchanges": list(SUPPORTED_EXCHANGES),
            },
        }), 200

    except Exception as e:
        logger.error("Unexpected error in list_api_keys: %s", e, exc_info=True)
        return jsonify({"status": "error", "message": "Internal server error"}), 500


@keys_bp.route('/keys', methods=['POST'])
@require_auth
def store_api_key():
    """Store an exchange API key pair (encrypted at rest).

    Expects JSON body::

        {
            "exchange": "kraken",
            "api_key": "...",
            "api_secret": "..."
        }
    """
    try:
        email, err = require_user_email()
        if err:
            return err

        body = request.get_json(silent=True)
        if not body:
            return jsonify({"status": "error", "message": "Request body is required"}), 400

        exchange = (body.get("exchange") or "").strip().lower()
        api_key = (body.get("api_key") or "").strip()
        api_secret = (body.get("api_secret") or "").strip()

        if not exchange:
            return jsonify({"status": "error", "message": "Field 'exchange' is required"}), 400
        if exchange not in SUPPORTED_EXCHANGES:
            return jsonify({
                "status": "error",
                "message": (
                    f"Unsupported exchange: {exchange}. "
                    f"Supported: {', '.join(SUPPORTED_EXCHANGES)}"
                ),
            }), 400
        if not api_key:
            return jsonify({"status": "error", "message": "Field 'api_key' is required"}), 400
        if not api_secret:
            return jsonify({"status": "error", "message": "Field 'api_secret' is required"}), 400

        # Encrypt using per-user secret
        from core.utils.encryption_utils import encrypt_api_key

        user_id = request.user.get("user_id", email)
        encrypted_key = encrypt_api_key(api_key, user_secret=user_id)
        encrypted_secret = encrypt_api_key(api_secret, user_secret=user_id)

        if not encrypted_key or not encrypted_secret:
            return jsonify({"status": "error", "message": "Encryption failed"}), 500

        # Persist
        db = get_db()
        if not db or not hasattr(db, 'save_api_keys'):
            return jsonify({"status": "error", "message": "Database not available"}), 503

        try:
            db.save_api_keys(
                email=email,
                exchange=exchange,
                encrypted_key=encrypted_key,
                encrypted_secret=encrypted_secret,
                key_hint=_mask_key(api_key),
                created_at=datetime.now().isoformat(),
            )
        except Exception as e:
            logger.error("DB error in save_api_keys: %s", e, exc_info=True)
            return jsonify({"status": "error", "message": "Failed to store API keys"}), 500

        return jsonify({
            "status": "success",
            "message": f"API keys for {exchange} stored successfully",
            "data": {
                "exchange": exchange,
                "key_hint": _mask_key(api_key),
            },
        }), 201

    except Exception as e:
        logger.error("Unexpected error in store_api_key: %s", e, exc_info=True)
        return jsonify({"status": "error", "message": "Internal server error"}), 500


@keys_bp.route('/keys/<exchange>', methods=['DELETE'])
@require_auth
def delete_api_key(exchange):
    """Delete stored API keys for a specific exchange."""
    try:
        email, err = require_user_email()
        if err:
            return err

        exchange = exchange.strip().lower()
        if exchange not in SUPPORTED_EXCHANGES:
            return jsonify({
                "status": "error",
                "message": f"Unsupported exchange: {exchange}",
            }), 400

        db = get_db()
        if not db or not hasattr(db, 'delete_api_keys'):
            return jsonify({"status": "error", "message": "Database not available"}), 503

        try:
            deleted = db.delete_api_keys(email=email, exchange=exchange)
        except Exception as e:
            logger.error("DB error in delete_api_keys: %s", e, exc_info=True)
            return jsonify({"status": "error", "message": "Failed to delete API keys"}), 500

        if not deleted:
            return jsonify({
                "status": "error",
                "message": f"No API keys found for {exchange}",
            }), 404

        return jsonify({
            "status": "success",
            "message": f"API keys for {exchange} deleted",
        }), 200

    except Exception as e:
        logger.error("Unexpected error in delete_api_key: %s", e, exc_info=True)
        return jsonify({"status": "error", "message": "Internal server error"}), 500


@keys_bp.route('/keys/verify', methods=['POST'])
@require_auth
def verify_api_key():
    """Verify that API keys are stored for a given exchange.

    Does NOT return the actual keys -- only confirms they exist and
    can be decrypted successfully.
    """
    try:
        email, err = require_user_email()
        if err:
            return err

        body = request.get_json(silent=True)
        if not body:
            return jsonify({"status": "error", "message": "Request body is required"}), 400

        exchange = (body.get("exchange") or "").strip().lower()
        if not exchange:
            return jsonify({"status": "error", "message": "Field 'exchange' is required"}), 400
        if exchange not in SUPPORTED_EXCHANGES:
            return jsonify({
                "status": "error",
                "message": f"Unsupported exchange: {exchange}",
            }), 400

        db = get_db()
        if not db or not hasattr(db, 'get_api_key_encrypted'):
            return jsonify({
                "status": "success",
                "data": {"exchange": exchange, "stored": False, "valid": False},
            }), 200

        try:
            record = db.get_api_key_encrypted(email=email, exchange=exchange)
        except Exception as e:
            logger.error("DB error in get_api_key_encrypted: %s", e, exc_info=True)
            return jsonify({"status": "error", "message": "Database error"}), 500

        if not record:
            return jsonify({
                "status": "success",
                "data": {"exchange": exchange, "stored": False, "valid": False},
            }), 200

        # Try to decrypt to verify integrity
        from core.utils.encryption_utils import decrypt_api_key

        user_id = request.user.get("user_id", email)
        try:
            decrypt_api_key(record.get("encrypted_key", ""), user_secret=user_id)
            decrypt_api_key(record.get("encrypted_secret", ""), user_secret=user_id)
            valid = True
        except Exception:
            valid = False

        return jsonify({
            "status": "success",
            "data": {
                "exchange": exchange,
                "stored": True,
                "valid": valid,
                "key_hint": record.get("key_hint", "****"),
            },
        }), 200

    except Exception as e:
        logger.error("Unexpected error in verify_api_key: %s", e, exc_info=True)
        return jsonify({"status": "error", "message": "Internal server error"}), 500
