"""
Flask application factory and SocketIO bootstrap.
"""
from gevent import monkey

monkey.patch_all()

import logging
import os
import ssl

import click
import dotenv

# Load .env BEFORE any os.environ.get() calls so that config picks up values.
dotenv.load_dotenv(override=True)

from flask import Flask, jsonify
from flask_cors import CORS
from flask_socketio import SocketIO

from core.webapp.api.auth import auth_bp
from core.webapp.api.backtest_bp import backtest_bp
from core.webapp.api.health_bp import health_bp
from core.webapp.api.jobs_bp import jobs_bp
from core.webapp.api.keys_bp import keys_bp
from core.webapp.api.risk_bp import risk_bp
from core.webapp.api.trading_bp import trading_bp
from core.webapp.config import Config
from core.webapp.websockets.handlers import register_socket_handlers

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)


# ── App factory ─────────────────────────────────────────────────
def create_app(config_class=Config):
    """Create and configure the Flask application."""
    app = Flask(__name__)
    app.config.from_object(config_class)

    env_secret = os.environ.get("SECRET_KEY")
    app.secret_key = env_secret or os.urandom(24)
    if not env_secret:
        logger.warning(
            "SECRET_KEY not set — using a random key. "
            "Sessions will not persist across restarts."
        )

    CORS(
        app,
        resources={
            r"/*": {
                "origins": config_class.ALLOWED_ORIGINS,
                "supports_credentials": True,
                "allow_headers": ["Content-Type", "Authorization", "X-Requested-With"],
                "methods": ["GET", "HEAD", "POST", "OPTIONS", "PUT", "PATCH", "DELETE"],
            }
        },
    )

    # ── Blueprints ──────────────────────────────────────────
    app.register_blueprint(health_bp, url_prefix='/api')
    app.register_blueprint(auth_bp, url_prefix='/api')
    app.register_blueprint(jobs_bp, url_prefix='/api')
    app.register_blueprint(backtest_bp, url_prefix='/api')
    app.register_blueprint(keys_bp, url_prefix='/api')
    app.register_blueprint(trading_bp, url_prefix='/api')
    app.register_blueprint(risk_bp, url_prefix='/api')

    # ── Error handlers ──────────────────────────────────────
    @app.errorhandler(400)
    def bad_request(e):
        return jsonify({"status": "error", "message": str(e.description)}), 400

    @app.errorhandler(401)
    def unauthorized(e):
        return jsonify({"status": "error", "message": "Unauthorized"}), 401

    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"status": "error", "message": "Not found"}), 404

    @app.errorhandler(405)
    def method_not_allowed(e):
        return jsonify({"status": "error", "message": "Method not allowed"}), 405

    @app.errorhandler(422)
    def unprocessable(e):
        return jsonify({"status": "error", "message": "Unprocessable entity"}), 422

    @app.errorhandler(429)
    def too_many_requests(e):
        return jsonify({"status": "error", "message": "Too many requests"}), 429

    @app.errorhandler(Exception)
    def handle_exception(e):
        app.logger.error("Unhandled exception: %s", e, exc_info=True)
        return jsonify({"status": "error", "message": "Internal server error"}), 500

    return app


# ── Module-level singletons (imported by WSGI / CLI) ────────────
app = create_app()

socketio = SocketIO(
    app,
    cors_allowed_origins=Config.ALLOWED_ORIGINS,
    async_mode='gevent',
    logger=False,
    engineio_logger=False,
    ping_timeout=60,
    ping_interval=30,
    transports=['websocket'],
)

app.extensions['socketio'] = socketio
register_socket_handlers(socketio)


# ── CLI entry point ─────────────────────────────────────────────
@click.command()
@click.option('--certfile', default=None, help='Path to SSL certificate file')
@click.option('--keyfile', default=None, help='Path to SSL key file')
def main(certfile, keyfile):
    """Run the Flask-SocketIO server with optional SSL."""
    port = int(os.environ.get('PORT', '5000'))
    trading_mode = os.environ.get("TRADING_MODE", "paper").upper()

    logger.info("=" * 50)
    if trading_mode == "PAPER":
        logger.info("PAPER TRADING MODE — no real orders")
    elif trading_mode == "BACKTEST":
        logger.info("BACKTEST MODE — historical replay only")
    else:
        logger.info("LIVE TRADING MODE — real orders WILL be placed")
    logger.info("Starting server on 0.0.0.0:%d", port)
    logger.info("=" * 50)

    kwargs = dict(host='0.0.0.0', port=port)
    if certfile and keyfile:
        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_ctx.load_cert_chain(certfile, keyfile)
        kwargs['ssl_context'] = ssl_ctx

    socketio.run(app, **kwargs)


if __name__ == '__main__':
    main()
