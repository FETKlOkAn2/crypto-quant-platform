"""
Trading API blueprint.

Provides endpoints for starting / stopping live trading and querying
the current trading status.
"""

import logging
import threading

from flask import Blueprint, current_app, jsonify, request

from core.webapp.auth import require_auth
from core.webapp.services.trading_service import (
    get_current_trading_mode,
    get_live_trader_instance,
    is_trader_active,
    start_live_trading,
    stop_live_trading,
)

logger = logging.getLogger(__name__)

trading_bp = Blueprint('trading', __name__)
_trader_lock = threading.Lock()


@trading_bp.route('/trading/start', methods=['POST'])
@require_auth
def start_trading():
    """Start trading.

    Accepts an optional JSON body with:
      - ``"mode"``: ``"paper"`` or ``"live"`` (default via env).
      - ``"strategy"``: strategy class name (e.g. ``"RSI"``).
        When omitted the LiveTrader uses its default (``RSI_ADX``).
    """
    with _trader_lock:
        try:
            if is_trader_active():
                return jsonify({
                    "status": "error",
                    "message": "Trading is already running",
                }), 409

            body = request.get_json(silent=True) or {}
            mode = body.get("mode")
            strategy_name = body.get("strategy")

            start_live_trading(
                current_app._get_current_object(),
                mode=mode,
                strategy_name=strategy_name,
            )

            resolved = get_current_trading_mode() or "unknown"
            return jsonify({
                "status": "success",
                "message": f"{resolved.upper()} trading started",
                "data": {"mode": resolved, "strategy": strategy_name},
            }), 200

        except Exception as e:
            logger.error("Error starting trading: %s", e, exc_info=True)
            return jsonify({
                "status": "error",
                "message": "Failed to start trading",
            }), 500


@trading_bp.route('/trading/stop', methods=['POST'])
@require_auth
def stop_trading():
    """Stop live trading."""
    with _trader_lock:
        try:
            if not is_trader_active():
                return jsonify({
                    "status": "error",
                    "message": "Live trading is not running",
                }), 400

            stop_live_trading()

            return jsonify({
                "status": "success",
                "message": "Live trading stopped",
            }), 200

        except Exception as e:
            logger.error("Error stopping trading: %s", e, exc_info=True)
            return jsonify({
                "status": "error",
                "message": "Failed to stop live trading",
            }), 500


@trading_bp.route('/trading/status', methods=['GET'])
@require_auth
def get_trading_status():
    """Get current trading status including trading mode and strategy."""
    try:
        active = is_trader_active()
        mode = get_current_trading_mode()
        inst = get_live_trader_instance()
        strategy = getattr(inst, 'strategy_name', None) if inst else None

        return jsonify({
            "status": "success",
            "data": {
                "trading_status": "active" if active else "inactive",
                "mode": mode,
                "strategy": strategy,
            },
        }), 200

    except Exception as e:
        logger.error("Error getting trading status: %s", e, exc_info=True)
        return jsonify({
            "status": "error",
            "message": "Failed to retrieve trading status",
        }), 500


@trading_bp.route('/trading/reconciliation', methods=['GET'])
@require_auth
def get_reconciliation():
    """Compare tracked positions against what the exchange actually holds.

    Runs a fresh pass by default. Pass ``?cached=1`` to return the last
    result the trading loop produced, which costs no exchange API calls.

    Returns 409 when the platform and the exchange disagree materially,
    so a monitoring system can alert on the status code alone.
    """
    from core.webapp.jobs import run_offloaded

    inst = get_live_trader_instance()
    if inst is None:
        return jsonify({
            "status": "error",
            "message": "Trading is not running, so there are no tracked "
                       "positions to reconcile. Start trading first.",
        }), 409

    reconciler = getattr(inst, 'reconciler', None)
    if reconciler is None:
        return jsonify({"status": "error",
                        "message": "Reconciliation is not available"}), 503

    if request.args.get('cached') in ('1', 'true', 'yes'):
        report = getattr(inst, 'last_reconciliation', None)
        if report is None:
            return jsonify({
                "status": "error",
                "message": "No reconciliation has run yet. Omit ?cached to run one now.",
            }), 404
    else:
        try:
            symbols = list(getattr(inst.df_manager, 'dict_df', {}).keys())
            # Balance lookups are network calls; keep them off the hub.
            report = run_offloaded(reconciler.reconcile, extra_symbols=symbols)
            inst.last_reconciliation = report
        except Exception as e:
            logger.error("Reconciliation failed: %s", e, exc_info=True)
            return jsonify({"status": "error",
                            "message": "Reconciliation failed"}), 500

    return jsonify({"status": "success", "data": report.as_dict()}), (
        409 if report.status == "critical" else 200
    )
