"""
WebSocket event handlers.

Registered once at app startup via ``register_socket_handlers(socketio)``.
"""

import base64
import datetime
import logging

import jwt
import plotly.io as pio
from flask import current_app, request, session
from flask_socketio import emit

from core.webapp.services.trading_service import get_live_trader_instance

logger = logging.getLogger(__name__)


def _fig_to_base64(fig):
    """Convert a Plotly figure to a base64 PNG string."""
    img_bytes = pio.to_image(fig, format="png")
    return base64.b64encode(img_bytes).decode('utf-8')


def _get_trader_strategy_class():
    """Return the strategy class currently used by the live trader.

    Prefers the running trader's own strategy so the socket stream matches
    what is actually executing; falls back to the platform default.
    Deferred import to avoid circular imports at module load time.
    """
    from core.webapp.services.trading_service import get_live_trader_instance

    trader = get_live_trader_instance()
    cls = getattr(trader, "_strategy_cls", None)
    if cls is not None:
        return cls

    try:
        from core.strategies.double.rsi_adx import RSI_ADX
        return RSI_ADX
    except ImportError:
        logger.warning("Default strategy RSI_ADX not importable")
        return None


def register_socket_handlers(socketio):
    """Register all WebSocket event handlers on *socketio*."""

    @socketio.on("connect")
    def handle_connect(auth=None):
        """Authenticate the WebSocket connection via JWT."""
        token = request.args.get('token')
        if not token and auth:
            token = auth.get('token')

        if not token:
            logger.warning("WS connection rejected — no token: sid=%s", request.sid)
            emit("connection_error", {"message": "Authentication required"}, to=request.sid)
            return

        try:
            decoded = jwt.decode(
                token,
                current_app.config['SECRET_KEY'],
                algorithms=["HS256"],
            )
            session['user'] = decoded['email']
            logger.info("WS authenticated: sid=%s sub=%s", request.sid, decoded.get('sub', 'n/a'))

            emit("log_update", {
                "message": f"Connected as {decoded['email']}",
                "type": "info",
                "timestamp": datetime.datetime.now().isoformat(),
            })

            # Send current trading status
            trader = get_live_trader_instance()
            status = "active" if trader and getattr(trader, 'running', False) else "inactive"
            emit("trading_status", {"status": status})

        except jwt.ExpiredSignatureError:
            logger.warning("WS token expired: sid=%s", request.sid)
            emit("connection_error", {"message": "Token expired"}, to=request.sid)
        except jwt.InvalidTokenError:
            logger.warning("WS invalid token: sid=%s", request.sid)
            emit("connection_error", {"message": "Invalid token"}, to=request.sid)
        except Exception as e:
            logger.error("WS connect error: %s", e, exc_info=True)
            emit("connection_error", {"message": "Connection error"}, to=request.sid)

    @socketio.on('disconnect')
    def handle_disconnect():
        logger.info("WS disconnected: sid=%s", request.sid)

    @socketio.on('get_trading_status')
    def handle_get_trading_status():
        """Return current trading status."""
        trader = get_live_trader_instance()
        status = "active" if trader and getattr(trader, 'running', False) else "inactive"
        emit("trading_status", {"status": status})

    @socketio.on('heartbeat')
    def handle_heartbeat():
        emit('heartbeat_ack', {
            "timestamp": datetime.datetime.now().isoformat(),
        })

    @socketio.on('request_graph')
    def handle_request_graph(data):
        """Generate and emit a strategy graph for a symbol."""
        trader = get_live_trader_instance()
        if not trader:
            emit('log_update', {
                "message": "Trading service not active",
                "type": "error",
                "timestamp": datetime.datetime.now().isoformat(),
            })
            return

        symbol = data.get('symbol')
        resampling_factor = data.get('resamplingFactor', '15m')

        if not symbol:
            emit('log_update', {
                "message": "No symbol specified for graph request",
                "type": "error",
                "timestamp": datetime.datetime.now().isoformat(),
            })
            return

        try:
            logger.info("Graph requested: %s (resampling=%s)", symbol, resampling_factor)

            trader.df_manager.data_for_live_trade(
                symbol=symbol, update=True, resampling=resampling_factor,
            )
            current_dict = {symbol: trader.df_manager.dict_df[symbol]}

            strategy_cls = _get_trader_strategy_class()
            if strategy_cls is None:
                emit('log_update', {
                    "message": "Strategy class not available",
                    "type": "error",
                    "timestamp": datetime.datetime.now().isoformat(),
                })
                return

            strat = strategy_cls(current_dict, trader.risk, with_sizing=True, hyper=False)

            params = trader.risk.strategy_params.get(symbol, (14, 14, 20, 80))
            strat.custom_indicator(strat.close, *params)

            fig = strat.graph()

            if fig is not None:
                graph_b64 = _fig_to_base64(fig)
                emit('graph_update', {'symbol': symbol, 'graph': graph_b64})
                logger.info("Graph sent for %s", symbol)

        except Exception as e:
            logger.error("Graph error for %s: %s", symbol, e, exc_info=True)
            emit('log_update', {
                "message": f"Error generating graph for {symbol}",
                "type": "error",
                "timestamp": datetime.datetime.now().isoformat(),
            })

    @socketio.on('change_resampling')
    def handle_change_resampling(data):
        """Store user's preferred resampling factor in session."""
        factor = data.get('factor')
        if not factor:
            return

        try:
            session['resampling_factor'] = factor
            emit('log_update', {
                "message": f"Resampling factor changed to {factor}",
                "type": "info",
                "timestamp": datetime.datetime.now().isoformat(),
            })
        except Exception as e:
            logger.error("Resampling change error: %s", e, exc_info=True)
            emit('log_update', {
                "message": "Error changing resampling factor",
                "type": "error",
                "timestamp": datetime.datetime.now().isoformat(),
            })

    @socketio.on('get_trade_status')
    def handle_get_trade_status(data=None):
        """Return the latest trade status for a symbol (or all symbols).

        The ``trade_status`` event matches the documented payload:
        ``{symbol, action, price, time, next_update}``.

        If the live trader is inactive, emits a ``trade_status`` event
        with ``action: "INACTIVE"`` so the frontend can update its UI.
        """
        trader = get_live_trader_instance()
        if not trader:
            emit('trade_status', {
                "symbol": None,
                "action": "INACTIVE",
                "price": 0,
                "time": datetime.datetime.now().isoformat(),
                "next_update": None,
            })
            return

        symbol = data.get('symbol') if data else None

        try:
            symbols = [symbol] if symbol else list(
                trader.df_manager.dict_df.keys()
            ) if hasattr(trader, 'df_manager') and hasattr(trader.df_manager, 'dict_df') else []

            for sym in symbols:
                df = trader.df_manager.dict_df.get(sym) if hasattr(trader, 'df_manager') else None
                price = float(df['close'].iloc[-1]) if df is not None and not df.empty else 0
                next_update_time = trader.df_manager.next_update_time.get(sym)
                next_update = next_update_time.strftime("%H:%M:%S") if next_update_time else None

                emit('trade_status', {
                    "symbol": sym,
                    "action": "MONITORING",
                    "price": price,
                    "time": datetime.datetime.now().isoformat(),
                    "next_update": next_update,
                })

        except Exception as e:
            logger.error("trade_status error: %s", e, exc_info=True)
            emit('log_update', {
                "message": "Error fetching trade status",
                "type": "error",
                "timestamp": datetime.datetime.now().isoformat(),
            })
