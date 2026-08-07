"""
Trading service layer.

Manages the lifecycle of the LiveTrader singleton: start, stop, and status.
Supports LIVE and PAPER trading modes via ``TRADING_MODE`` env var.
"""

import asyncio
import datetime
import logging
import os
import threading

logger = logging.getLogger(__name__)

# Module-level singleton
_live_trader_instance = None
_trading_task = None
_current_trading_mode = None


def get_live_trader_instance():
    """Return the current LiveTrader instance (or None)."""
    return _live_trader_instance


def get_current_trading_mode():
    """Return the current trading mode string (or None if not started)."""
    return _current_trading_mode


def is_trader_active():
    """Return *True* if a LiveTrader is running.

    Checks both ``is_running`` (property) and ``running`` (attribute)
    to be resilient against LiveTrader implementation changes.
    """
    inst = _live_trader_instance
    if inst is None:
        return False
    return getattr(inst, 'is_running', False) or getattr(inst, 'running', False)


def start_live_trading(app, mode=None, strategy_name=None):
    """Create and start a LiveTrader in a background thread.

    Args:
        app: The Flask application instance (needed for SocketIO access).
        mode: Trading mode string (``"live"``, ``"paper"``).
              Defaults to ``TRADING_MODE`` env var, then ``"paper"``.
        strategy_name: Optional strategy class name to trade with
              (e.g. ``"RSI"``, ``"MACD"``).  When *None* the LiveTrader
              falls back to its default (``RSI_ADX``).

    Returns:
        threading.Thread: The background thread running the trader.

    Raises:
        ValueError: If SocketIO extension is not registered.
    """
    global _live_trader_instance, _trading_task, _current_trading_mode

    # Reset stale instance
    if _live_trader_instance and not is_trader_active():
        _live_trader_instance = None

    resolved_mode = (mode or os.environ.get("TRADING_MODE", "paper")).strip().lower()

    try:
        # Deferred import to avoid circular imports at module load time
        from core.trading.livetrader import LiveTrader

        socketio = app.extensions.get('socketio')
        if not socketio:
            raise ValueError("SocketIO extension not found on app")

        if _live_trader_instance is None:
            # The mode is passed in rather than patched afterwards: the
            # trader builds the right client up front, so a paper run
            # never touches a live exchange. Swapping the client after
            # construction was too late — Risk_Handler had already called
            # the live API for a balance, which made paper trading
            # impossible without real exchange credentials.
            _live_trader_instance = LiveTrader(
                socketio, strategy_name=strategy_name, mode=resolved_mode,
            )

        _current_trading_mode = resolved_mode
        _trading_task = _run_livetrader(_live_trader_instance, socketio)

        mode_label = "PAPER" if resolved_mode == "paper" else "LIVE"
        socketio.emit('trading_status', {
            "status": "active",
            "mode": resolved_mode,
        })
        socketio.emit('log_update', {
            "message": f"{mode_label} trading started",
            "type": "success",
            "timestamp": datetime.datetime.now().isoformat(),
        })

        return _trading_task

    except Exception:
        _live_trader_instance = None
        _trading_task = None
        _current_trading_mode = None
        raise


def stop_live_trading():
    """Stop the running LiveTrader instance.

    Returns:
        bool: True if stopped successfully, False if nothing was running.
    """
    global _live_trader_instance, _current_trading_mode

    if not _live_trader_instance:
        return False

    try:
        _live_trader_instance.stop()

        from flask import current_app
        socketio = current_app.extensions.get('socketio')
        if socketio:
            socketio.emit('trading_status', {"status": "inactive"})
            socketio.emit('log_update', {
                "message": "Trading stopped",
                "type": "info",
                "timestamp": datetime.datetime.now().isoformat(),
            })
        _current_trading_mode = None
        return True

    except Exception:
        logger.error("Error stopping live trader", exc_info=True)
        raise


def _run_livetrader(trader_instance, socketio):
    """Run the trader's async main() in a daemon thread."""

    def _async_loop():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(trader_instance.main())
        except Exception as exc:
            logger.error("LiveTrader error: %s", exc, exc_info=True)
            socketio.emit('log_update', {
                "message": f"LiveTrader error: {exc}",
                "type": "error",
                "timestamp": datetime.datetime.now().isoformat(),
            })
            socketio.emit('trading_status', {"status": "inactive"})
        finally:
            loop.close()

    thread = threading.Thread(target=_async_loop, daemon=True)
    thread.start()
    return thread
