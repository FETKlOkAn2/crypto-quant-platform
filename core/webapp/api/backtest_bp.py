"""
Backtest API blueprint.

Provides endpoints for running backtests, retrieving backtest history,
and health checks.
"""

import base64
import logging
from datetime import datetime

import pandas as pd
import plotly.io as pio
from flask import Blueprint, current_app, jsonify, request

from core.backtesting.walk_forward import SELECTION_METRICS
from core.webapp.auth import require_auth
from core.webapp.config import Config
from core.webapp.jobs import run_offloaded, submit
from core.webapp.services.backtest_service import (
    get_strategy_class,
    run_backtest,
    run_combined_backtest,
    run_optimization,
    run_walk_forward,
)
from core.webapp.utils import get_db, require_user_email

logger = logging.getLogger(__name__)

backtest_bp = Blueprint('backtest', __name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_png(fig):
    """Convert a Plotly figure to a base64-encoded PNG string."""
    img_bytes = pio.to_image(fig, format="png")
    return base64.b64encode(img_bytes).decode('utf-8')


def _convert_results_to_json(results):
    """Convert pandas Timestamp / Timedelta / NaT values to JSON-safe types."""
    converted = {}
    for key, value in results.items():
        if pd.isna(value):
            converted[key] = None
        elif isinstance(value, pd.Timestamp):
            converted[key] = value.isoformat()
        elif isinstance(value, pd.Timedelta):
            converted[key] = str(value)
        else:
            converted[key] = value
    return converted


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@backtest_bp.route('/backtest', methods=['POST'])
@require_auth
def handle_backtest():
    """Run a backtest for the authenticated user."""
    try:
        email, err = require_user_email()
        if err:
            return err

        body = request.get_json(silent=True)
        if not body:
            return jsonify({"status": "error", "message": "Request body is required"}), 400

        logger.debug("POST /backtest for user=%s", email)

        # --- Validate required fields ---
        strategy_name = body.get("strategy")
        if not strategy_name:
            return jsonify({"status": "error", "message": "Field 'strategy' is required"}), 400

        strategy_cls = get_strategy_class(strategy_name)
        if not strategy_cls:
            return jsonify({
                "status": "error",
                "message": f"Unknown strategy: {strategy_name}",
            }), 400

        required = ['symbol', 'granularity']
        missing = [f for f in required if not body.get(f)]
        if missing:
            return jsonify({
                "status": "error",
                "message": f"Missing required fields: {', '.join(missing)}",
            }), 400

        # --- Run the backtest ---
        num_days = int(body.get("num_days", Config.BACKTEST_DEFAULT_DAYS))
        sizing = body.get("sizing", True)
        best_params = body.get("best_params", {})

        try:
            # Offloaded to a real OS thread: a backtest is CPU-bound and
            # would otherwise block every other request under gevent.
            stats, graph_base64 = run_offloaded(
                run_backtest,
                symbol=body["symbol"],
                granularity=body["granularity"],
                strategy_obj=strategy_cls,
                num_days=num_days,
                sizing=sizing,
                best_params=best_params,
                graph_callback=_to_png,
            )
        except Exception as e:
            logger.error("Backtest execution failed: %s", e, exc_info=True)
            return jsonify({"status": "error", "message": "Backtest execution failed"}), 500

        if stats is None:
            return jsonify({"status": "error", "message": "Backtest produced no results"}), 500

        json_stats = _convert_results_to_json(stats)

        # --- Persist (best-effort) ---
        db = get_db()
        if db and hasattr(db, 'save_backtest'):
            try:
                db.save_backtest(
                    email=email,
                    symbol=body["symbol"],
                    strategy=strategy_name,
                    result=stats,
                    date=datetime.now().isoformat(),
                )
            except Exception as e:
                logger.error("Failed to persist backtest: %s", e, exc_info=True)

        return jsonify({
            "status": "success",
            "data": {
                "stats": json_stats,
                "graph": graph_base64 or "",
            },
        }), 200

    except Exception as e:
        logger.error("Unexpected error in handle_backtest: %s", e, exc_info=True)
        return jsonify({"status": "error", "message": "Internal server error"}), 500


@backtest_bp.route('/backtests', methods=['GET'])
@require_auth
def handle_get_history():
    """Return the authenticated user's backtest history."""
    try:
        email, err = require_user_email()
        if err:
            return err

        logger.debug("GET /backtests for user=%s", email)

        db = get_db()
        if not db or not hasattr(db, 'get_backtest_history'):
            return jsonify({"status": "error", "message": "Database not available"}), 503

        try:
            history = db.get_backtest_history(email)
        except Exception as e:
            logger.error("DB error in get_backtest_history: %s", e, exc_info=True)
            return jsonify({"status": "error", "message": "Database error"}), 500

        return jsonify({
            "status": "success",
            "data": {"history": history or []},
        }), 200

    except Exception as e:
        logger.error("Unexpected error in handle_get_history: %s", e, exc_info=True)
        return jsonify({"status": "error", "message": "Internal server error"}), 500


@backtest_bp.route('/backtest/strategies', methods=['GET'])
def list_strategies():
    """Return the list of available strategy names.

    Unauthenticated -- metadata only.  Useful for frontend dropdowns.
    """
    from core.webapp.services.backtest_service import STRATEGY_MAP
    names = sorted(STRATEGY_MAP.keys())
    return jsonify({"status": "success", "data": {"strategies": names}}), 200


@backtest_bp.route('/backtest/health', methods=['GET'])
def backtest_health_check():
    """Health check for the backtest API."""
    db = get_db()
    db_ok = db is not None and hasattr(db, 'save_backtest')

    return jsonify({
        "status": "success",
        "data": {
            "api": "ok",
            "database": "available" if db_ok else "unavailable",
            "timestamp": datetime.now().isoformat(),
        },
    }), 200


@backtest_bp.route('/backtest/optimize', methods=['POST'])
@require_auth
def handle_optimize():
    """Run Bayesian parameter optimization for a strategy.

    Launches the optimization in a background thread and streams
    progress via SocketIO ``optimization_progress`` events.
    """
    try:
        email, err = require_user_email()
        if err:
            return err

        body = request.get_json(silent=True)
        if not body:
            return jsonify({"status": "error", "message": "Request body is required"}), 400

        # --- Validate required fields ---
        strategy_name = body.get("strategy")
        if not strategy_name:
            return jsonify({"status": "error", "message": "Field 'strategy' is required"}), 400

        strategy_cls = get_strategy_class(strategy_name)
        if not strategy_cls:
            return jsonify({
                "status": "error",
                "message": f"Unknown strategy: {strategy_name}",
            }), 400

        required = ['symbol', 'granularity']
        missing = [f for f in required if not body.get(f)]
        if missing:
            return jsonify({
                "status": "error",
                "message": f"Missing required fields: {', '.join(missing)}",
            }), 400

        num_days = int(body.get("num_days", Config.BACKTEST_DEFAULT_DAYS))
        n_trials = int(body.get("n_trials", 50))
        n_trials = max(1, min(n_trials, 500))

        risk_params = body.get("risk_params")

        # --- Run optimization (synchronous — can be long) ---
        try:
            # Optuna trials are the heaviest thing this API runs.
            best_params, best_value, trials_completed = run_offloaded(
                run_optimization,
                symbol=body["symbol"],
                granularity=body["granularity"],
                strategy_cls=strategy_cls,
                num_days=num_days,
                n_trials=n_trials,
                risk_params=risk_params,
            )
        except RuntimeError as e:
            return jsonify({"status": "error", "message": str(e)}), 500
        except Exception as e:
            logger.error("Optimization failed: %s", e, exc_info=True)
            return jsonify({"status": "error", "message": "Optimization failed"}), 500

        return jsonify({
            "status": "success",
            "data": {
                "best_params": best_params,
                "best_value": best_value,
                "trials_completed": trials_completed,
                "strategy": strategy_name,
                "symbol": body["symbol"],
                "granularity": body["granularity"],
            },
        }), 200

    except Exception as e:
        logger.error("Unexpected error in handle_optimize: %s", e, exc_info=True)
        return jsonify({"status": "error", "message": "Internal server error"}), 500


@backtest_bp.route('/backtest/stream', methods=['POST'])
@require_auth
def handle_backtest_stream():
    """Run a backtest with SocketIO progress streaming.

    Identical to ``POST /backtest`` but emits ``backtest_progress``
    events via SocketIO while the backtest runs in a background thread.
    Returns immediately with a ``job_id`` the client can correlate
    against the streamed events.
    """
    try:
        email, err = require_user_email()
        if err:
            return err

        body = request.get_json(silent=True)
        if not body:
            return jsonify({"status": "error", "message": "Request body is required"}), 400

        strategy_name = body.get("strategy")
        if not strategy_name:
            return jsonify({"status": "error", "message": "Field 'strategy' is required"}), 400

        strategy_cls = get_strategy_class(strategy_name)
        if not strategy_cls:
            return jsonify({
                "status": "error",
                "message": f"Unknown strategy: {strategy_name}",
            }), 400

        required = ['symbol', 'granularity']
        missing = [f for f in required if not body.get(f)]
        if missing:
            return jsonify({
                "status": "error",
                "message": f"Missing required fields: {', '.join(missing)}",
            }), 400

        num_days = int(body.get("num_days", Config.BACKTEST_DEFAULT_DAYS))
        sizing = body.get("sizing", True)
        best_params = body.get("best_params", {})

        import uuid
        job_id = str(uuid.uuid4())

        socketio = current_app.extensions.get('socketio')

        def _run_in_background():
            try:
                if socketio:
                    socketio.emit('backtest_progress', {
                        "job_id": job_id,
                        "progress": 10,
                        "eta": "Starting backtest...",
                    })

                stats, graph_base64 = run_backtest(
                    symbol=body["symbol"],
                    granularity=body["granularity"],
                    strategy_obj=strategy_cls,
                    num_days=num_days,
                    sizing=sizing,
                    best_params=best_params,
                    graph_callback=_to_png,
                )

                if socketio:
                    socketio.emit('backtest_progress', {
                        "job_id": job_id,
                        "progress": 90,
                        "eta": "Finalizing results...",
                    })

                json_stats = _convert_results_to_json(stats) if stats else None

                # Persist (best-effort)
                db = get_db()
                if db and hasattr(db, 'save_backtest') and stats:
                    try:
                        db.save_backtest(
                            email=email,
                            symbol=body["symbol"],
                            strategy=strategy_name,
                            result=stats,
                            date=datetime.now().isoformat(),
                        )
                    except Exception as e:
                        logger.error("Failed to persist streamed backtest: %s", e, exc_info=True)

                if socketio:
                    socketio.emit('backtest_progress', {
                        "job_id": job_id,
                        "progress": 100,
                        "eta": "Complete",
                    })
                    socketio.emit('backtest_result', {
                        "job_id": job_id,
                        "status": "success",
                        "data": {
                            "stats": json_stats,
                            "graph": graph_base64 or "",
                        },
                    })

            except Exception as e:
                logger.error("Streamed backtest failed: %s", e, exc_info=True)
                if socketio:
                    socketio.emit('backtest_progress', {
                        "job_id": job_id,
                        "progress": 100,
                        "eta": "Failed",
                    })
                    socketio.emit('backtest_result', {
                        "job_id": job_id,
                        "status": "error",
                        "message": "Backtest execution failed",
                    })

        # A plain threading.Thread would be a greenlet under monkey.patch_all()
        # and would freeze the hub for the whole backtest. submit() dispatches
        # to a real OS thread.
        submit("backtest_stream", _run_in_background)

        return jsonify({
            "status": "success",
            "message": "Backtest started",
            "data": {"job_id": job_id},
        }), 202

    except Exception as e:
        logger.error("Unexpected error in handle_backtest_stream: %s", e, exc_info=True)
        return jsonify({"status": "error", "message": "Internal server error"}), 500


@backtest_bp.route('/backtest/walk-forward', methods=['POST'])
@require_auth
def handle_walk_forward():
    """Run leakage-free walk-forward analysis.

    Parameters are selected on each training window only, with a purge
    gap before the test window, and scored once on data the search never
    saw. The response carries per-window in-sample and out-of-sample
    metrics, a buy-and-hold benchmark, in-sample/out-of-sample
    degradation, parameter stability, and a verdict.

    Body::

        {
          "strategy": "RSI",
          "symbol": "BTC-USD",
          "granularity": "ONE_HOUR",
          "num_days": 365,
          "param_ranges": {"rsi_window": [10, 14, 20]},
          "mode": "rolling" | "anchored",
          "selection_metric": "sharpe" | "total_return" | "calmar" | "sortino",
          "with_sizing": false
        }
    """
    try:
        email, err = require_user_email()
        if err:
            return err

        body = request.get_json(silent=True)
        if not body:
            return jsonify({"status": "error", "message": "Request body is required"}), 400

        strategy_name = body.get("strategy")
        if not strategy_name:
            return jsonify({"status": "error", "message": "Field 'strategy' is required"}), 400

        strategy_cls = get_strategy_class(strategy_name)
        if not strategy_cls:
            return jsonify({
                "status": "error",
                "message": f"Unknown strategy: {strategy_name}",
            }), 400

        missing = [f for f in ('symbol', 'granularity') if not body.get(f)]
        if missing:
            return jsonify({
                "status": "error",
                "message": f"Missing required fields: {', '.join(missing)}",
            }), 400

        mode = body.get("mode", "rolling")
        if mode not in ("rolling", "anchored"):
            return jsonify({
                "status": "error",
                "message": "Field 'mode' must be 'rolling' or 'anchored'",
            }), 400

        selection_metric = body.get("selection_metric", "sharpe")
        if selection_metric not in SELECTION_METRICS:
            return jsonify({
                "status": "error",
                "message": f"Field 'selection_metric' must be one of {list(SELECTION_METRICS)}",
            }), 400

        try:
            report = run_offloaded(
                run_walk_forward,
                symbol=body["symbol"],
                granularity=body["granularity"],
                strategy_cls=strategy_cls,
                num_days=int(body.get("num_days", 365)),
                param_ranges=body.get("param_ranges") or {},
                mode=mode,
                selection_metric=selection_metric,
                with_sizing=bool(body.get("with_sizing", False)),
                train_bars=body.get("train_bars"),
                test_bars=body.get("test_bars"),
                purge_bars=body.get("purge_bars"),
            )
        except ValueError as e:
            # Not enough data, or an invalid parameter — the caller can fix this.
            return jsonify({"status": "error", "message": str(e)}), 400
        except Exception as e:
            logger.error("Walk-forward failed: %s", e, exc_info=True)
            return jsonify({
                "status": "error",
                "message": "Walk-forward analysis failed",
            }), 500

        return jsonify({"status": "success", "data": report.as_dict()}), 200

    except Exception as e:
        logger.error("Unexpected error in handle_walk_forward: %s", e, exc_info=True)
        return jsonify({"status": "error", "message": "Internal server error"}), 500


# ---------------------------------------------------------------------------
# Combined (ensemble) backtest
# ---------------------------------------------------------------------------

VALID_COMBINATION_MODES = ("unanimity", "majority", "weighted")


@backtest_bp.route('/backtest/combined', methods=['POST'])
@require_auth
def handle_combined_backtest():
    """Run a combined (ensemble) backtest with multiple sub-strategies.

    Requires:
      - ``strategies``: list of ≥ 2 strategy class names.
      - ``symbol``: trading symbol.
      - ``granularity``: candle granularity.

    Optional:
      - ``mode``: ``"unanimity"`` (default), ``"majority"``, or
        ``"weighted"``.
      - ``weights``: list of floats (required when mode is
        ``"weighted"``; must match length of ``strategies``).
      - ``num_days``: lookback period (default from config).
      - ``sizing``: whether to use position sizing (default True).
    """
    try:
        email, err = require_user_email()
        if err:
            return err

        body = request.get_json(silent=True)
        if not body:
            return jsonify({"status": "error", "message": "Request body is required"}), 400

        # --- Validate strategies list ---
        strategy_names = body.get("strategies")
        if not strategy_names or not isinstance(strategy_names, list):
            return jsonify({
                "status": "error",
                "message": "Field 'strategies' must be a list of strategy names",
            }), 400

        if len(strategy_names) < 2:
            return jsonify({
                "status": "error",
                "message": "At least 2 strategies are required for a combined backtest",
            }), 400

        # Validate each sub-strategy exists
        for name in strategy_names:
            if not get_strategy_class(name):
                return jsonify({
                    "status": "error",
                    "message": f"Unknown strategy: {name}",
                }), 400

        # --- Validate other required fields ---
        required = ['symbol', 'granularity']
        missing = [f for f in required if not body.get(f)]
        if missing:
            return jsonify({
                "status": "error",
                "message": f"Missing required fields: {', '.join(missing)}",
            }), 400

        mode = body.get("mode", "unanimity")
        if mode not in VALID_COMBINATION_MODES:
            return jsonify({
                "status": "error",
                "message": (
                    f"Invalid mode '{mode}'. "
                    f"Must be one of: {', '.join(VALID_COMBINATION_MODES)}"
                ),
            }), 400

        weights = body.get("weights")
        if mode == "weighted" and weights is None:
            return jsonify({
                "status": "error",
                "message": "Field 'weights' is required when mode is 'weighted'",
            }), 400

        if weights is not None:
            if not isinstance(weights, list) or len(weights) != len(strategy_names):
                return jsonify({
                    "status": "error",
                    "message": (
                        f"'weights' must be a list of {len(strategy_names)} numbers "
                        f"matching the number of strategies"
                    ),
                }), 400
            try:
                weights = [float(w) for w in weights]
            except (ValueError, TypeError):
                return jsonify({
                    "status": "error",
                    "message": "'weights' must contain numeric values",
                }), 400

        num_days = int(body.get("num_days", Config.BACKTEST_DEFAULT_DAYS))
        sizing = body.get("sizing", True)

        # --- Run combined backtest ---
        try:
            stats, graph_base64 = run_offloaded(
                run_combined_backtest,
                symbol=body["symbol"],
                granularity=body["granularity"],
                strategy_names=strategy_names,
                num_days=num_days,
                sizing=sizing,
                mode=mode,
                weights=weights,
                graph_callback=_to_png,
            )
        except ValueError as e:
            return jsonify({"status": "error", "message": str(e)}), 400
        except RuntimeError as e:
            return jsonify({"status": "error", "message": str(e)}), 500
        except Exception as e:
            logger.error("Combined backtest failed: %s", e, exc_info=True)
            return jsonify({"status": "error", "message": "Combined backtest execution failed"}), 500

        json_stats = _convert_results_to_json(stats)

        return jsonify({
            "status": "success",
            "data": {
                "stats": json_stats,
                "graph": graph_base64 or "",
                "strategies": strategy_names,
                "mode": mode,
                "symbol": body["symbol"],
                "granularity": body["granularity"],
            },
        }), 200

    except Exception as e:
        logger.error("Unexpected error in handle_combined_backtest: %s", e, exc_info=True)
        return jsonify({"status": "error", "message": "Internal server error"}), 500


@backtest_bp.route('/backtest/walk-forward/report', methods=['POST'])
@require_auth
def handle_walk_forward_report():
    """Run a walk-forward and return it as a standalone HTML report.

    Same body as ``POST /backtest/walk-forward``. Returns ``text/html``
    rather than JSON: a single self-contained file that opens from disk,
    survives an email attachment and needs no network.

    Add ``"download": true`` to get a Content-Disposition attachment.
    """
    try:
        email, err = require_user_email()
        if err:
            return err

        body = request.get_json(silent=True)
        if not body:
            return jsonify({"status": "error", "message": "Request body is required"}), 400

        strategy_name = body.get("strategy")
        strategy_cls = get_strategy_class(strategy_name) if strategy_name else None
        if not strategy_cls:
            return jsonify({
                "status": "error",
                "message": f"Unknown strategy: {strategy_name}",
            }), 400

        missing = [f for f in ('symbol', 'granularity') if not body.get(f)]
        if missing:
            return jsonify({
                "status": "error",
                "message": f"Missing required fields: {', '.join(missing)}",
            }), 400

        try:
            report = run_offloaded(
                run_walk_forward,
                symbol=body["symbol"],
                granularity=body["granularity"],
                strategy_cls=strategy_cls,
                num_days=int(body.get("num_days", 365)),
                param_ranges=body.get("param_ranges") or {},
                mode=body.get("mode", "rolling"),
                selection_metric=body.get("selection_metric", "sharpe"),
                with_sizing=bool(body.get("with_sizing", False)),
            )
        except ValueError as e:
            return jsonify({"status": "error", "message": str(e)}), 400
        except Exception as e:
            logger.error("Walk-forward report failed: %s", e, exc_info=True)
            return jsonify({"status": "error",
                            "message": "Walk-forward analysis failed"}), 500

        from core.backtesting.report import render_html

        html_doc = render_html(report)
        response = current_app.response_class(html_doc, mimetype='text/html')
        if body.get("download"):
            name = f"walkforward-{report.strategy}-{report.symbol}.html"
            response.headers['Content-Disposition'] = f'attachment; filename="{name}"'
        return response

    except Exception as e:
        logger.error("Unexpected error in walk-forward report: %s", e, exc_info=True)
        return jsonify({"status": "error", "message": "Internal server error"}), 500
