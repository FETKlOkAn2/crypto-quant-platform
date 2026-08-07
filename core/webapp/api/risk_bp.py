"""
Risk settings API blueprint.

Provides endpoints for reading, updating, and validating user risk
configuration.  All parameters defined in ``Config.RISK_BOUNDS`` are
supported dynamically -- adding a new parameter to the config automatically
makes it available through these endpoints without code changes.
"""

import logging
from datetime import datetime

from flask import Blueprint, jsonify, request

from core.webapp.auth import require_auth
from core.webapp.config import Config
from core.webapp.utils import get_db, require_user_email

logger = logging.getLogger(__name__)

risk_bp = Blueprint('risk', __name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_risk_fields(body):
    """Validate and coerce risk fields against ``Config.RISK_BOUNDS``.

    Returns:
        tuple of (validated_values dict, errors list, warnings list)
    """
    bounds = Config.RISK_BOUNDS
    validated = {}
    errors = []
    warnings = []

    for field, spec in bounds.items():
        if field not in body:
            continue

        try:
            value = spec["type"](body[field])
        except (ValueError, TypeError):
            errors.append(
                f"{field}: expected {spec['type'].__name__}, "
                f"got {type(body[field]).__name__}"
            )
            continue

        if not (spec["min"] <= value <= spec["max"]):
            errors.append(f"{field}: must be between {spec['min']} and {spec['max']}")
            continue

        validated[field] = value

        # Advisory warnings
        if field == "risk_percent" and value > 0.10:
            warnings.append("risk_percent above 10% is very aggressive")
        if field == "max_drawdown" and value > 0.50:
            warnings.append("max_drawdown above 50% is very high")
        if field == "max_open_trades" and value > 10:
            warnings.append("More than 10 concurrent trades may be difficult to manage")

    return validated, errors, warnings


def _classify_risk(settings):
    """Compute a risk score and human-readable class from settings."""
    defaults = Config.RISK_DEFAULTS
    rp = settings.get("risk_percent", defaults["risk_percent"])
    md = settings.get("max_drawdown", defaults["max_drawdown"])
    mt = settings.get("max_open_trades", defaults["max_open_trades"])

    score = (rp / 0.02) + (md / 0.15) + (mt / 3)

    if score <= 2:
        label = "Conservative"
    elif score <= 3:
        label = "Moderate"
    elif score <= 4:
        label = "Balanced"
    elif score <= 5:
        label = "Growth"
    else:
        label = "Aggressive"

    return label, round(score, 2)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@risk_bp.route('/risk', methods=['GET'])
@require_auth
def get_risk_settings():
    """Get the authenticated user's risk settings."""
    try:
        email, err = require_user_email()
        if err:
            return err

        db = get_db()
        settings = None
        if db and hasattr(db, 'get_risk_settings'):
            try:
                settings = db.get_risk_settings(email)
            except Exception as e:
                logger.error("DB error in get_risk_settings: %s", e, exc_info=True)
                return jsonify({"status": "error", "message": "Database error"}), 500

        if settings is None:
            settings = dict(Config.RISK_DEFAULTS)
            return jsonify({
                "status": "success",
                "data": {"risk_settings": settings, "is_default": True},
            }), 200

        return jsonify({
            "status": "success",
            "data": {"risk_settings": settings, "is_default": False},
        }), 200

    except Exception as e:
        logger.error("Unexpected error in get_risk_settings: %s", e, exc_info=True)
        return jsonify({"status": "error", "message": "Internal server error"}), 500


@risk_bp.route('/risk', methods=['PATCH'])
@require_auth
def update_risk_settings():
    """Update the authenticated user's risk settings.

    Accepts any subset of fields defined in ``Config.RISK_BOUNDS``.
    At least one field must be provided.
    """
    try:
        email, err = require_user_email()
        if err:
            return err

        body = request.get_json(silent=True)
        if not body:
            return jsonify({"status": "error", "message": "Request body is required"}), 400

        validated, errors, _ = _validate_risk_fields(body)

        if errors:
            return jsonify({
                "status": "error",
                "message": "Validation failed",
                "errors": errors,
            }), 400

        if not validated:
            return jsonify({
                "status": "error",
                "message": (
                    "No valid risk fields provided. "
                    f"Accepted: {', '.join(Config.RISK_BOUNDS.keys())}"
                ),
            }), 400

        db = get_db()
        if not db or not hasattr(db, 'update_risk_settings'):
            return jsonify({"status": "error", "message": "Database not available"}), 503

        try:
            success = db.update_risk_settings(email=email, **validated)
        except Exception as e:
            logger.error("DB error in update_risk_settings: %s", e, exc_info=True)
            return jsonify({"status": "error", "message": "Database error"}), 500

        if not success:
            return jsonify({"status": "error", "message": "Failed to update risk settings"}), 500

        return jsonify({
            "status": "success",
            "message": "Risk settings updated",
            "data": {"updated_fields": list(validated.keys())},
        }), 200

    except Exception as e:
        logger.error("Unexpected error in update_risk_settings: %s", e, exc_info=True)
        return jsonify({"status": "error", "message": "Internal server error"}), 500


@risk_bp.route('/risk/validate', methods=['POST'])
@require_auth
def validate_risk_settings():
    """Validate risk settings without saving.  Returns risk classification."""
    try:
        body = request.get_json(silent=True)
        if not body:
            return jsonify({"status": "error", "message": "Request body is required"}), 400

        validated, errors, warnings = _validate_risk_fields(body)
        risk_class, risk_score = _classify_risk(validated)

        return jsonify({
            "status": "success",
            "data": {
                "valid": len(errors) == 0,
                "errors": errors,
                "warnings": warnings,
                "risk_class": risk_class,
                "risk_score": risk_score,
            },
        }), 200

    except Exception as e:
        logger.error("Error in validate_risk_settings: %s", e, exc_info=True)
        return jsonify({"status": "error", "message": "Internal server error"}), 500


@risk_bp.route('/risk/presets', methods=['GET'])
@require_auth
def get_risk_presets():
    """Return pre-defined risk profile presets from config."""
    return jsonify({
        "status": "success",
        "data": {"presets": Config.RISK_PRESETS},
    }), 200


@risk_bp.route('/risk/schema', methods=['GET'])
def get_risk_schema():
    """Return the accepted risk fields, their types, and bounds.

    Unauthenticated -- metadata only.  Useful for frontend form generation.
    """
    schema = {}
    for field, spec in Config.RISK_BOUNDS.items():
        schema[field] = {
            "type": spec["type"].__name__,
            "min": spec["min"],
            "max": spec["max"],
            "default": Config.RISK_DEFAULTS.get(field),
        }

    return jsonify({"status": "success", "data": {"schema": schema}}), 200


@risk_bp.route('/risk/health', methods=['GET'])
def risk_health_check():
    """Health check for the risk API."""
    db = get_db()
    db_ok = db is not None and hasattr(db, 'get_risk_settings')

    return jsonify({
        "status": "success",
        "data": {
            "api": "ok",
            "database": "available" if db_ok else "unavailable",
            "timestamp": datetime.now().isoformat(),
        },
    }), 200
