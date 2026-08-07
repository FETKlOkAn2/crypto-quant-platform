"""
test_webapp.py -- Tests for webapp API endpoints and WebSocket handlers.
=======================================================================

Covers:
  - Backtest blueprint (including /optimize and /stream endpoints)
  - Trading blueprint (including paper mode support)
  - WebSocket handlers (including trade_status event)
  - Trading service (paper mode wiring)

All tests use a Flask test client with mocked auth and services
so that no real exchange connections or databases are needed.
"""

import json
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

# ──────────────────────────────────────────────────────────────
# Flask app + client fixtures
# ──────────────────────────────────────────────────────────────

@pytest.fixture
def app():
    """Create a minimal Flask app with all blueprints registered."""
    from flask import Flask

    from core.webapp.api.backtest_bp import backtest_bp
    from core.webapp.api.keys_bp import keys_bp
    from core.webapp.api.risk_bp import risk_bp
    from core.webapp.api.trading_bp import trading_bp
    from core.webapp.config import Config

    app = Flask(__name__)
    app.config.from_object(Config)
    app.config['TESTING'] = True
    app.config['SECRET_KEY'] = 'test-secret'

    app.register_blueprint(backtest_bp, url_prefix='/api')
    app.register_blueprint(keys_bp, url_prefix='/api')
    app.register_blueprint(trading_bp, url_prefix='/api')
    app.register_blueprint(risk_bp, url_prefix='/api')

    # Fake socketio extension
    app.extensions['socketio'] = MagicMock()

    return app


@pytest.fixture
def client(app):
    """Flask test client."""
    return app.test_client()


@pytest.fixture
def auth_headers():
    """Headers that bypass the @require_auth decorator."""
    return {"Authorization": "Bearer test-token", "Content-Type": "application/json"}


@pytest.fixture(autouse=True)
def _disable_auth(monkeypatch, tmp_path):
    """Run these tests with authentication switched off.

    ``require_auth`` resolves its provider per request rather than at
    import time, so selecting a provider through the environment is
    sufficient — no need to monkeypatch the decorator (which could not
    work anyway, since routes are decorated when the blueprint module
    is first imported).

    Auth itself is covered in tests/test_auth.py.
    """
    from core.webapp.auth import reset_provider

    monkeypatch.setenv('AUTH_PROVIDER', 'none')
    monkeypatch.setenv('TRADING_MODE', 'paper')
    monkeypatch.setenv('DATABASE_PATH', str(tmp_path))
    reset_provider()
    yield
    reset_provider()


@pytest.fixture(autouse=True)
def _reset_trading_service():
    """Reset the trading service singleton between tests."""
    import core.webapp.services.trading_service as ts
    ts._live_trader_instance = None
    ts._trading_task = None
    ts._current_trading_mode = None
    yield
    ts._live_trader_instance = None
    ts._trading_task = None
    ts._current_trading_mode = None


# ══════════════════════════════════════════════════════════════
# BACKTEST BLUEPRINT TESTS
# ══════════════════════════════════════════════════════════════

class TestBacktestEndpoints:

    def test_strategies_list(self, client):
        """GET /api/backtest/strategies returns strategy names."""
        resp = client.get('/api/backtest/strategies')
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['status'] == 'success'
        assert 'RSI' in data['data']['strategies']
        assert 'MACD' in data['data']['strategies']

    def test_health_check(self, client):
        """GET /api/backtest/health returns ok."""
        resp = client.get('/api/backtest/health')
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['status'] == 'success'
        assert data['data']['api'] == 'ok'

    def test_backtest_missing_body(self, client, auth_headers):
        """POST /api/backtest without body returns 400."""
        resp = client.post('/api/backtest', headers=auth_headers)
        assert resp.status_code == 400

    def test_backtest_missing_strategy(self, client, auth_headers):
        """POST /api/backtest without strategy field returns 400."""
        resp = client.post('/api/backtest', headers=auth_headers,
                           data=json.dumps({"symbol": "BTC-USD"}))
        assert resp.status_code == 400
        assert 'strategy' in resp.get_json()['message'].lower()

    def test_backtest_unknown_strategy(self, client, auth_headers):
        """POST /api/backtest with unknown strategy returns 400."""
        resp = client.post('/api/backtest', headers=auth_headers,
                           data=json.dumps({"strategy": "NONEXISTENT", "symbol": "BTC", "granularity": "ONE_HOUR"}))
        assert resp.status_code == 400
        assert 'Unknown strategy' in resp.get_json()['message']

    def test_backtest_missing_required_fields(self, client, auth_headers):
        """POST /api/backtest without symbol/granularity returns 400."""
        resp = client.post('/api/backtest', headers=auth_headers,
                           data=json.dumps({"strategy": "RSI"}))
        assert resp.status_code == 400
        assert 'Missing required fields' in resp.get_json()['message']

    @patch('core.webapp.api.backtest_bp.run_backtest')
    def test_backtest_success(self, mock_run, client, auth_headers):
        """POST /api/backtest with valid params returns stats."""
        mock_run.return_value = (
            {"Total Return [%]": 5.2, "Sharpe Ratio": 1.1},
            "base64graphdata",
        )
        resp = client.post('/api/backtest', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "RSI",
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                           }))
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['status'] == 'success'
        assert data['data']['stats']['Total Return [%]'] == 5.2
        assert data['data']['graph'] == 'base64graphdata'


# ══════════════════════════════════════════════════════════════
# OPTIMIZE ENDPOINT (Item 2)
# ══════════════════════════════════════════════════════════════

class TestOptimizeEndpoint:

    def test_optimize_missing_body(self, client, auth_headers):
        """POST /api/backtest/optimize without body returns 400."""
        resp = client.post('/api/backtest/optimize', headers=auth_headers)
        assert resp.status_code == 400

    def test_optimize_missing_strategy(self, client, auth_headers):
        """POST /api/backtest/optimize without strategy returns 400."""
        resp = client.post('/api/backtest/optimize', headers=auth_headers,
                           data=json.dumps({"symbol": "BTC-USD", "granularity": "ONE_HOUR"}))
        assert resp.status_code == 400

    def test_optimize_unknown_strategy(self, client, auth_headers):
        """POST /api/backtest/optimize with unknown strategy returns 400."""
        resp = client.post('/api/backtest/optimize', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "NONEXISTENT",
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                           }))
        assert resp.status_code == 400

    def test_optimize_missing_fields(self, client, auth_headers):
        """POST /api/backtest/optimize without symbol/granularity returns 400."""
        resp = client.post('/api/backtest/optimize', headers=auth_headers,
                           data=json.dumps({"strategy": "RSI"}))
        assert resp.status_code == 400

    @patch('core.webapp.api.backtest_bp.run_optimization')
    def test_optimize_success(self, mock_opt, client, auth_headers):
        """POST /api/backtest/optimize returns best params on success."""
        mock_opt.return_value = (
            {"rsi_window": 14, "buy_threshold": 25},
            0.85,
            50,
        )
        resp = client.post('/api/backtest/optimize', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "RSI_ADX",
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                               "n_trials": 50,
                           }))
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['status'] == 'success'
        assert data['data']['best_params'] == {"rsi_window": 14, "buy_threshold": 25}
        assert data['data']['best_value'] == 0.85
        assert data['data']['trials_completed'] == 50

    @patch('core.webapp.api.backtest_bp.run_optimization')
    def test_optimize_runtime_error(self, mock_opt, client, auth_headers):
        """POST /api/backtest/optimize returns 500 on RuntimeError."""
        mock_opt.side_effect = RuntimeError("No valid trials")
        resp = client.post('/api/backtest/optimize', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "RSI",
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                           }))
        assert resp.status_code == 500
        assert 'No valid trials' in resp.get_json()['message']

    @patch('core.webapp.api.backtest_bp.run_optimization')
    def test_optimize_clamps_n_trials(self, mock_opt, client, auth_headers):
        """n_trials is clamped between 1 and 500."""
        mock_opt.return_value = ({"p": 1}, 0.5, 1)
        resp = client.post('/api/backtest/optimize', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "RSI",
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                               "n_trials": 9999,
                           }))
        assert resp.status_code == 200
        # Check that run_optimization was called with clamped value
        _, kwargs = mock_opt.call_args
        assert kwargs.get('n_trials', mock_opt.call_args[0][4] if len(mock_opt.call_args[0]) > 4 else None) <= 500

    @patch('core.webapp.api.backtest_bp.run_optimization')
    def test_optimize_with_risk_params(self, mock_opt, client, auth_headers):
        """POST /api/backtest/optimize forwards risk_params."""
        mock_opt.return_value = ({"p": 1}, 0.5, 10)
        risk = {"risk_percent": 0.03, "max_drawdown": 0.20}
        resp = client.post('/api/backtest/optimize', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "RSI",
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                               "risk_params": risk,
                           }))
        assert resp.status_code == 200
        call_kwargs = mock_opt.call_args
        # risk_params should be passed through
        assert call_kwargs[1].get('risk_params') == risk or call_kwargs[0][-1] == risk


# ══════════════════════════════════════════════════════════════
# BACKTEST STREAM ENDPOINT (Item 6)
# ══════════════════════════════════════════════════════════════

class TestBacktestStreamEndpoint:

    def test_stream_missing_body(self, client, auth_headers):
        """POST /api/backtest/stream without body returns 400."""
        resp = client.post('/api/backtest/stream', headers=auth_headers)
        assert resp.status_code == 400

    def test_stream_missing_strategy(self, client, auth_headers):
        """POST /api/backtest/stream without strategy returns 400."""
        resp = client.post('/api/backtest/stream', headers=auth_headers,
                           data=json.dumps({"symbol": "BTC-USD", "granularity": "ONE_HOUR"}))
        assert resp.status_code == 400

    def test_stream_unknown_strategy(self, client, auth_headers):
        """POST /api/backtest/stream with unknown strategy returns 400."""
        resp = client.post('/api/backtest/stream', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "NONEXISTENT",
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                           }))
        assert resp.status_code == 400

    @patch('core.webapp.api.backtest_bp.run_backtest')
    def test_stream_returns_202_with_job_id(self, mock_run, client, auth_headers):
        """POST /api/backtest/stream returns 202 and a job_id immediately."""
        mock_run.return_value = ({"Total Return [%]": 1.0}, "graph")
        resp = client.post('/api/backtest/stream', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "RSI",
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                           }))
        assert resp.status_code == 202
        data = resp.get_json()
        assert data['status'] == 'success'
        assert 'job_id' in data['data']
        assert len(data['data']['job_id']) > 0

    @patch('core.webapp.api.backtest_bp.run_backtest')
    def test_stream_emits_progress_events(self, mock_run, app, client, auth_headers):
        """Verify that the background thread emits backtest_progress via socketio."""
        mock_run.return_value = ({"Total Return [%]": 1.0}, "graph")
        mock_socketio = app.extensions['socketio']

        resp = client.post('/api/backtest/stream', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "RSI",
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                           }))
        assert resp.status_code == 202

        # Wait briefly for the background thread to finish
        import time
        time.sleep(0.5)

        # Check that socketio.emit was called with progress events
        emit_calls = [
            call for call in mock_socketio.emit.call_args_list
            if call[0][0] in ('backtest_progress', 'backtest_result')
        ]
        assert len(emit_calls) >= 2  # at least one progress + one result


# ══════════════════════════════════════════════════════════════
# TRADING BLUEPRINT + PAPER MODE (Item 8)
# ══════════════════════════════════════════════════════════════

class TestTradingEndpoints:

    def test_status_inactive(self, client, auth_headers):
        """GET /api/trading/status returns inactive when nothing is running."""
        resp = client.get('/api/trading/status', headers=auth_headers)
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['data']['trading_status'] == 'inactive'
        assert data['data']['mode'] is None

    def test_stop_when_not_running(self, client, auth_headers):
        """POST /api/trading/stop when not running returns 400."""
        resp = client.post('/api/trading/stop', headers=auth_headers)
        assert resp.status_code == 400

    @patch('core.trading.livetrader.LiveTrader', autospec=False)
    def test_start_paper_mode_passes_mode_to_the_trader(
            self, mock_lt_cls, app, client, auth_headers):
        """The mode is a constructor argument, not a post-hoc client swap.

        Swapping the client after construction was too late: Risk_Handler
        had already called the live exchange for a balance, so paper
        trading could not start without real credentials.
        """
        mock_trader = MagicMock()
        mock_trader.running = True
        mock_lt_cls.return_value = mock_trader

        resp = client.post('/api/trading/start', headers=auth_headers,
                           data=json.dumps({"mode": "paper"}))

        assert resp.status_code == 200
        assert resp.get_json()['data']['mode'] == 'paper'
        assert mock_lt_cls.call_args[1]['mode'] == 'paper'

    @patch('core.trading.livetrader.LiveTrader', autospec=False)
    def test_start_live_mode(self, mock_lt_cls, app, client, auth_headers):
        mock_trader = MagicMock()
        mock_trader.running = True
        mock_lt_cls.return_value = mock_trader

        resp = client.post('/api/trading/start', headers=auth_headers,
                           data=json.dumps({"mode": "live"}))

        assert resp.status_code == 200
        assert resp.get_json()['data']['mode'] == 'live'
        assert mock_lt_cls.call_args[1]['mode'] == 'live'

    @patch('core.trading.livetrader.LiveTrader', autospec=False)
    def test_start_default_mode_is_paper(self, mock_lt_cls, app, client, auth_headers):
        """Omitting the mode must never default to live."""
        mock_trader = MagicMock()
        mock_trader.running = True
        mock_lt_cls.return_value = mock_trader

        resp = client.post('/api/trading/start', headers=auth_headers,
                           data=json.dumps({}))

        assert resp.status_code == 200
        assert resp.get_json()['data']['mode'] == 'paper'

    @patch('core.trading.livetrader.LiveTrader', autospec=False)
    def test_start_already_running(self, mock_lt_cls, app, client, auth_headers):
        mock_trader = MagicMock()
        mock_trader.running = True
        mock_lt_cls.return_value = mock_trader

        resp1 = client.post('/api/trading/start', headers=auth_headers,
                            data=json.dumps({"mode": "paper"}))
        assert resp1.status_code == 200

        resp2 = client.post('/api/trading/start', headers=auth_headers,
                            data=json.dumps({"mode": "paper"}))
        assert resp2.status_code == 409

    @patch('core.trading.risk.Risk_Handler', autospec=False)
    @patch('core.paper_trading.mode.TradingMode', autospec=False)
    @patch('core.trading.livetrader.LiveTrader', autospec=False)
    def test_status_shows_mode_after_start(self, mock_lt_cls, mock_tm, mock_risk_cls, app, client, auth_headers):
        """GET /api/trading/status returns mode and strategy after start."""
        mock_trader = MagicMock()
        mock_trader.running = True
        mock_trader.strategy_name = "RSI_ADX"
        mock_lt_cls.return_value = mock_trader
        mock_tm.PAPER.create_client.return_value = MagicMock()

        client.post('/api/trading/start', headers=auth_headers,
                    data=json.dumps({"mode": "paper"}))

        resp = client.get('/api/trading/status', headers=auth_headers)
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['data']['trading_status'] == 'active'
        assert data['data']['mode'] == 'paper'
        assert data['data']['strategy'] == 'RSI_ADX'


# ══════════════════════════════════════════════════════════════
# TRADING SERVICE UNIT TESTS
# ══════════════════════════════════════════════════════════════

class TestTradingService:

    def test_is_trader_active_none(self):
        """is_trader_active returns False when no instance exists."""
        from core.webapp.services.trading_service import is_trader_active
        assert is_trader_active() is False

    def test_get_current_mode_none(self):
        """get_current_trading_mode returns None initially."""
        from core.webapp.services.trading_service import get_current_trading_mode
        assert get_current_trading_mode() is None

    def test_stop_when_none(self):
        """stop_live_trading returns False when nothing is running."""
        from core.webapp.services.trading_service import stop_live_trading
        assert stop_live_trading() is False


# ══════════════════════════════════════════════════════════════
# WEBSOCKET HANDLER TESTS (Item 5)
# ══════════════════════════════════════════════════════════════

class TestWebSocketHandlers:

    def test_register_handlers_adds_events(self):
        """register_socket_handlers registers at least the expected events."""
        mock_sio = MagicMock()
        from core.webapp.websockets.handlers import register_socket_handlers
        register_socket_handlers(mock_sio)

        registered = [call[0][0] for call in mock_sio.on.call_args_list]
        assert 'connect' in registered
        assert 'disconnect' in registered
        assert 'get_trading_status' in registered
        assert 'heartbeat' in registered
        assert 'request_graph' in registered
        assert 'change_resampling' in registered
        assert 'get_trade_status' in registered

    def test_get_trade_status_inactive(self):
        """get_trade_status emits INACTIVE when no trader is running."""
        mock_sio = MagicMock()
        from core.webapp.websockets.handlers import register_socket_handlers

        register_socket_handlers(mock_sio)

        # Find the get_trade_status handler
        handlers = {}
        for call in mock_sio.on.call_args_list:
            event_name = call[0][0]
            handler_fn = call[0][1] if len(call[0]) > 1 else call[1].get('handler')
            # The handler is registered via decorator, so it's returned by on()
            # Actually flask-socketio uses @socketio.on() as decorator,
            # so the function is passed as argument to on's returned decorator.
            handlers[event_name] = call

        # We need to extract the actual handler from the mock.
        # With MagicMock, on() returns a MagicMock; the decorator pattern
        # means the function was passed to the returned MagicMock.
        # Let's test this differently by calling the handler directly.

        # Access the registered handler via the decorated approach
        # For each @socketio.on('event') call, mock_sio.on('event') is called
        # which returns a decorator. That decorator is applied to the function.
        # So we can get the function from the decorator call.

        # Actually, let's just test the handler function directly.
        pass  # Covered by the integration test below

    @patch('core.webapp.websockets.handlers.get_live_trader_instance')
    @patch('core.webapp.websockets.handlers.emit')
    def test_trade_status_handler_inactive(self, mock_emit, mock_get_trader):
        """Directly test the trade status logic when trader is None."""
        mock_get_trader.return_value = None

        # Import and test the handler logic

        from core.webapp.websockets import handlers

        # Simulate calling with no trader
        mock_get_trader.return_value = None

        # The handler is defined inside register_socket_handlers,
        # so we test the observable behavior: when no trader is active
        # and get_trade_status is invoked, it emits trade_status INACTIVE.
        # We verify this through the integration test pattern.

        # Create a real socketio mock that captures handlers
        captured_handlers = {}

        class CapturingSocketIO:
            def on(self, event):
                def decorator(fn):
                    captured_handlers[event] = fn
                    return fn
                return decorator

        sio = CapturingSocketIO()
        handlers.register_socket_handlers(sio)

        assert 'get_trade_status' in captured_handlers

        # Call the handler with no data
        with patch.object(handlers, 'get_live_trader_instance', return_value=None), \
             patch.object(handlers, 'emit') as mock_emit_local:
            captured_handlers['get_trade_status']()

            mock_emit_local.assert_called_once()
            call_args = mock_emit_local.call_args
            assert call_args[0][0] == 'trade_status'
            payload = call_args[0][1]
            assert payload['action'] == 'INACTIVE'
            assert payload['symbol'] is None

    @patch('core.webapp.websockets.handlers.get_live_trader_instance')
    def test_trade_status_handler_active(self, mock_get_trader):
        """When trader is active, trade_status emits for each symbol."""
        import pandas as pd

        from core.webapp.websockets import handlers

        # Build a mock trader with df_manager
        mock_trader = MagicMock()
        mock_df = pd.DataFrame({
            'close': [100.0, 101.0, 102.5],
        })
        mock_trader.df_manager.dict_df = {'XXBTZUSD': mock_df}
        mock_trader.df_manager.next_update_time = {
            'XXBTZUSD': datetime(2024, 1, 1, 12, 30, 0),
        }

        mock_get_trader.return_value = mock_trader

        captured_handlers = {}

        class CapturingSocketIO:
            def on(self, event):
                def decorator(fn):
                    captured_handlers[event] = fn
                    return fn
                return decorator

        sio = CapturingSocketIO()
        handlers.register_socket_handlers(sio)

        with patch.object(handlers, 'get_live_trader_instance', return_value=mock_trader), \
             patch.object(handlers, 'emit') as mock_emit_local:
            captured_handlers['get_trade_status']({'symbol': 'XXBTZUSD'})

            mock_emit_local.assert_called_once()
            call_args = mock_emit_local.call_args
            assert call_args[0][0] == 'trade_status'
            payload = call_args[0][1]
            assert payload['symbol'] == 'XXBTZUSD'
            assert payload['price'] == 102.5
            assert payload['next_update'] == '12:30:00'
            assert payload['action'] == 'MONITORING'

    def test_heartbeat_handler(self):
        """heartbeat handler emits heartbeat_ack."""
        from core.webapp.websockets import handlers

        captured_handlers = {}

        class CapturingSocketIO:
            def on(self, event):
                def decorator(fn):
                    captured_handlers[event] = fn
                    return fn
                return decorator

        sio = CapturingSocketIO()
        handlers.register_socket_handlers(sio)

        with patch.object(handlers, 'emit') as mock_emit:
            captured_handlers['heartbeat']()
            mock_emit.assert_called_once()
            assert mock_emit.call_args[0][0] == 'heartbeat_ack'


# ══════════════════════════════════════════════════════════════
# BACKTEST SERVICE UNIT TESTS
# ══════════════════════════════════════════════════════════════

class TestBacktestService:

    def test_get_strategy_class_valid(self):
        """get_strategy_class returns class for known strategy."""
        from core.webapp.services.backtest_service import get_strategy_class
        cls = get_strategy_class("RSI")
        assert cls is not None
        assert cls.__name__ == "RSI"

    def test_get_strategy_class_invalid(self):
        """get_strategy_class returns None for unknown strategy."""
        from core.webapp.services.backtest_service import get_strategy_class
        assert get_strategy_class("NONEXISTENT") is None

    def test_strategy_map_has_all_categories(self):
        """STRATEGY_MAP contains single, GPU, and NP strategies."""
        from core.webapp.services.backtest_service import STRATEGY_MAP
        assert "RSI" in STRATEGY_MAP           # single
        assert "RSI_ADX" in STRATEGY_MAP

    @patch('core.backtesting.Bayesian_Optimization.BacktestWithBayesian')
    def test_run_optimization_success(self, mock_bwb_cls):
        """run_optimization returns best_params, score, count."""
        from core.webapp.services.backtest_service import run_optimization

        mock_study = MagicMock()
        mock_study.best_params = {"rsi_window": 14}
        mock_study.best_value = 0.75
        mock_study.trials = [MagicMock()] * 10

        mock_instance = MagicMock()
        mock_instance.optimize_symbol.return_value = mock_study
        mock_bwb_cls.return_value = mock_instance

        params, value, count = run_optimization(
            symbol="BTC-USD",
            granularity="ONE_HOUR",
            strategy_cls=MagicMock,
            num_days=30,
            n_trials=10,
        )
        assert params == {"rsi_window": 14}
        assert value == 0.75
        assert count == 10

    @patch('core.backtesting.Bayesian_Optimization.BacktestWithBayesian')
    def test_run_optimization_no_trials(self, mock_bwb_cls):
        """run_optimization raises RuntimeError when no valid trials."""
        from core.webapp.services.backtest_service import run_optimization

        mock_instance = MagicMock()
        mock_instance.optimize_symbol.return_value = None
        mock_bwb_cls.return_value = mock_instance

        with pytest.raises(RuntimeError, match="no valid trials"):
            run_optimization("BTC", "ONE_HOUR", MagicMock, 30, 10)


# ══════════════════════════════════════════════════════════════
# WEBAPP UTILS
# ══════════════════════════════════════════════════════════════

class TestWebappUtils:

    def test_get_db_returns_module_or_none(self):
        """get_db returns the db module or None without crashing."""
        from core.webapp.utils import get_db
        result = get_db()
        # Should either return the module or None
        assert result is None or hasattr(result, '__name__')


# ══════════════════════════════════════════════════════════════
# WALK-FORWARD ENDPOINT TESTS (Item 3)
# ══════════════════════════════════════════════════════════════

class TestWalkForwardEndpoint:
    """The endpoint now returns a WalkForwardReport rather than a list of
    per-window dicts, so it can carry the out-of-sample diagnostics that
    make the analysis worth running."""

    def _report(self):
        from core.backtesting.walk_forward import (
            Metrics,
            WalkForwardReport,
            Window,
            WindowResult,
        )
        return WalkForwardReport(
            symbol="BTC-USD", granularity="ONE_HOUR", strategy="RSI",
            windows=[
                WindowResult(
                    window=Window(0, 0, 100, 110, 150, "rolling"),
                    params={"rsi_window": 14},
                    in_sample=Metrics(total_return=5.2, sharpe=1.4),
                    out_of_sample=Metrics(total_return=3.1, sharpe=1.1),
                    benchmark=Metrics(total_return=1.0),
                ),
            ],
        )

    @patch('core.webapp.api.backtest_bp.run_walk_forward')
    def test_walk_forward_success(self, mock_wf, client, auth_headers):
        mock_wf.return_value = self._report()
        resp = client.post('/api/backtest/walk-forward', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "RSI",
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                               "num_days": 365,
                           }))
        assert resp.status_code == 200
        data = resp.get_json()['data']
        assert data['num_windows'] == 1
        assert data['strategy'] == 'RSI'
        assert 'verdict' in data
        assert 'degradation' in data['summary']

    @patch('core.webapp.api.backtest_bp.run_walk_forward')
    def test_reports_in_and_out_of_sample_separately(self, mock_wf, client, auth_headers):
        """Both numbers must reach the caller — the gap between them is the
        whole point of the analysis."""
        mock_wf.return_value = self._report()
        resp = client.post('/api/backtest/walk-forward', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "RSI", "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                           }))
        window = resp.get_json()['data']['windows'][0]
        assert window['in_sample']['total_return'] == 5.2
        assert window['out_of_sample']['total_return'] == 3.1
        assert window['benchmark']['total_return'] == 1.0
        assert window['excess_return'] == 2.1

    @patch('core.webapp.api.backtest_bp.run_walk_forward')
    def test_insufficient_data_is_a_client_error(self, mock_wf, client, auth_headers):
        """Too little history is the caller's problem to fix, so 400 with the
        specific reason rather than a generic 500."""
        mock_wf.side_effect = ValueError("Not enough data: 100 bars available")
        resp = client.post('/api/backtest/walk-forward', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "RSI", "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                           }))
        assert resp.status_code == 400
        assert 'not enough data' in resp.get_json()['message'].lower()

    @patch('core.webapp.api.backtest_bp.run_walk_forward')
    def test_unexpected_failure_is_a_server_error(self, mock_wf, client, auth_headers):
        mock_wf.side_effect = RuntimeError("boom")
        resp = client.post('/api/backtest/walk-forward', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "RSI", "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                           }))
        assert resp.status_code == 500

    @patch('core.webapp.api.backtest_bp.run_walk_forward')
    def test_passes_param_ranges_through(self, mock_wf, client, auth_headers):
        mock_wf.return_value = self._report()
        ranges = {"rsi_window": [10, 14, 20]}
        resp = client.post('/api/backtest/walk-forward', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "RSI", "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR", "param_ranges": ranges,
                           }))
        assert resp.status_code == 200
        assert mock_wf.call_args[1]['param_ranges'] == ranges

    @patch('core.webapp.api.backtest_bp.run_walk_forward')
    def test_passes_mode_and_metric_through(self, mock_wf, client, auth_headers):
        mock_wf.return_value = self._report()
        resp = client.post('/api/backtest/walk-forward', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "RSI", "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                               "mode": "anchored", "selection_metric": "calmar",
                           }))
        assert resp.status_code == 200
        assert mock_wf.call_args[1]['mode'] == 'anchored'
        assert mock_wf.call_args[1]['selection_metric'] == 'calmar'

    def test_rejects_an_invalid_mode(self, client, auth_headers):
        resp = client.post('/api/backtest/walk-forward', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "RSI", "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR", "mode": "sideways",
                           }))
        assert resp.status_code == 400

    def test_rejects_an_invalid_selection_metric(self, client, auth_headers):
        resp = client.post('/api/backtest/walk-forward', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "RSI", "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR", "selection_metric": "vibes",
                           }))
        assert resp.status_code == 400

    def test_rejects_an_unknown_strategy(self, client, auth_headers):
        resp = client.post('/api/backtest/walk-forward', headers=auth_headers,
                           data=json.dumps({
                               "strategy": "NotAStrategy", "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                           }))
        assert resp.status_code == 400

    def test_requires_symbol_and_granularity(self, client, auth_headers):
        resp = client.post('/api/backtest/walk-forward', headers=auth_headers,
                           data=json.dumps({"strategy": "RSI"}))
        assert resp.status_code == 400


# ══════════════════════════════════════════════════════════════
# API KEY MANAGEMENT TESTS (Item 4)
# ══════════════════════════════════════════════════════════════

class TestKeysEndpoints:

    def test_list_keys_empty(self, client, auth_headers):
        """GET /api/keys returns empty list when no DB or no keys."""
        resp = client.get('/api/keys', headers=auth_headers)
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['status'] == 'success'
        assert data['data']['keys'] == []
        assert 'kraken' in data['data']['supported_exchanges']
        assert 'coinbase' in data['data']['supported_exchanges']
        assert 'robinhood' in data['data']['supported_exchanges']

    def test_store_key_missing_body(self, client, auth_headers):
        """POST /api/keys without body returns 400."""
        resp = client.post('/api/keys', headers=auth_headers)
        assert resp.status_code == 400

    def test_store_key_missing_exchange(self, client, auth_headers):
        """POST /api/keys without exchange returns 400."""
        resp = client.post('/api/keys', headers=auth_headers,
                           data=json.dumps({"api_key": "abc", "api_secret": "def"}))
        assert resp.status_code == 400
        assert 'exchange' in resp.get_json()['message'].lower()

    def test_store_key_unsupported_exchange(self, client, auth_headers):
        """POST /api/keys with unsupported exchange returns 400."""
        resp = client.post('/api/keys', headers=auth_headers,
                           data=json.dumps({
                               "exchange": "binance",
                               "api_key": "abc",
                               "api_secret": "def",
                           }))
        assert resp.status_code == 400
        assert 'Unsupported' in resp.get_json()['message']

    def test_store_key_missing_api_key(self, client, auth_headers):
        """POST /api/keys without api_key returns 400."""
        resp = client.post('/api/keys', headers=auth_headers,
                           data=json.dumps({
                               "exchange": "kraken",
                               "api_secret": "def",
                           }))
        assert resp.status_code == 400
        assert 'api_key' in resp.get_json()['message'].lower()

    def test_store_key_missing_api_secret(self, client, auth_headers):
        """POST /api/keys without api_secret returns 400."""
        resp = client.post('/api/keys', headers=auth_headers,
                           data=json.dumps({
                               "exchange": "kraken",
                               "api_key": "abc",
                           }))
        assert resp.status_code == 400
        assert 'api_secret' in resp.get_json()['message'].lower()

    @patch('core.webapp.api.keys_bp.get_db')
    @patch('core.webapp.api.keys_bp.encrypt_api_key', create=True)
    def test_store_key_success(self, mock_encrypt, mock_get_db, client, auth_headers):
        """POST /api/keys stores encrypted keys and returns 201."""
        # Mock encryption
        with patch('core.utils.encryption_utils.encrypt_api_key') as mock_enc:
            mock_enc.return_value = "encrypted_value"

            mock_db = MagicMock()
            mock_db.save_api_keys = MagicMock()
            mock_get_db.return_value = mock_db

            resp = client.post('/api/keys', headers=auth_headers,
                               data=json.dumps({
                                   "exchange": "kraken",
                                   "api_key": "my-api-key-12345678",
                                   "api_secret": "my-secret-key-12345678",
                               }))
            assert resp.status_code == 201
            data = resp.get_json()
            assert data['status'] == 'success'
            assert data['data']['exchange'] == 'kraken'
            assert '****' in data['data']['key_hint']
            # Verify DB was called
            mock_db.save_api_keys.assert_called_once()

    def test_store_key_no_db(self, client, auth_headers):
        """POST /api/keys returns 503 when database is not available."""
        with patch('core.webapp.api.keys_bp.get_db', return_value=None):
            with patch('core.utils.encryption_utils.encrypt_api_key', return_value="enc"):
                resp = client.post('/api/keys', headers=auth_headers,
                                   data=json.dumps({
                                       "exchange": "kraken",
                                       "api_key": "abcdefgh12345678",
                                       "api_secret": "secretsecret1234",
                                   }))
                assert resp.status_code == 503

    def test_delete_key_unsupported_exchange(self, client, auth_headers):
        """DELETE /api/keys/<exchange> with unsupported exchange returns 400."""
        resp = client.delete('/api/keys/binance', headers=auth_headers)
        assert resp.status_code == 400

    def test_delete_key_no_db(self, client, auth_headers):
        """DELETE /api/keys/<exchange> returns 503 when no database."""
        with patch('core.webapp.api.keys_bp.get_db', return_value=None):
            resp = client.delete('/api/keys/kraken', headers=auth_headers)
            assert resp.status_code == 503

    @patch('core.webapp.api.keys_bp.get_db')
    def test_delete_key_not_found(self, mock_get_db, client, auth_headers):
        """DELETE /api/keys/<exchange> returns 404 when no keys stored."""
        mock_db = MagicMock()
        mock_db.delete_api_keys.return_value = False
        mock_get_db.return_value = mock_db

        resp = client.delete('/api/keys/kraken', headers=auth_headers)
        assert resp.status_code == 404

    @patch('core.webapp.api.keys_bp.get_db')
    def test_delete_key_success(self, mock_get_db, client, auth_headers):
        """DELETE /api/keys/<exchange> returns 200 on success."""
        mock_db = MagicMock()
        mock_db.delete_api_keys.return_value = True
        mock_get_db.return_value = mock_db

        resp = client.delete('/api/keys/kraken', headers=auth_headers)
        assert resp.status_code == 200
        assert resp.get_json()['status'] == 'success'

    def test_verify_key_missing_body(self, client, auth_headers):
        """POST /api/keys/verify without body returns 400."""
        resp = client.post('/api/keys/verify', headers=auth_headers)
        assert resp.status_code == 400

    def test_verify_key_missing_exchange(self, client, auth_headers):
        """POST /api/keys/verify without exchange returns 400."""
        resp = client.post('/api/keys/verify', headers=auth_headers,
                           data=json.dumps({}))
        assert resp.status_code == 400

    def test_verify_key_unsupported_exchange(self, client, auth_headers):
        """POST /api/keys/verify with unsupported exchange returns 400."""
        resp = client.post('/api/keys/verify', headers=auth_headers,
                           data=json.dumps({"exchange": "binance"}))
        assert resp.status_code == 400

    def test_verify_key_not_stored(self, client, auth_headers):
        """POST /api/keys/verify returns stored=False when no DB."""
        resp = client.post('/api/keys/verify', headers=auth_headers,
                           data=json.dumps({"exchange": "kraken"}))
        assert resp.status_code == 200
        data = resp.get_json()['data']
        assert data['stored'] is False
        assert data['valid'] is False

    @patch('core.webapp.api.keys_bp.get_db')
    def test_verify_key_stored_and_valid(self, mock_get_db, client, auth_headers):
        """POST /api/keys/verify returns stored=True, valid=True when keys decrypt."""
        mock_db = MagicMock()
        mock_db.get_api_key_encrypted.return_value = {
            "encrypted_key": "enc_key",
            "encrypted_secret": "enc_secret",
            "key_hint": "my-a****5678",
        }
        mock_get_db.return_value = mock_db

        with patch('core.utils.encryption_utils.decrypt_api_key', return_value="decrypted"):
            resp = client.post('/api/keys/verify', headers=auth_headers,
                               data=json.dumps({"exchange": "kraken"}))
            assert resp.status_code == 200
            data = resp.get_json()['data']
            assert data['stored'] is True
            assert data['valid'] is True
            assert data['key_hint'] == "my-a****5678"


# ══════════════════════════════════════════════════════════════
# KEY HELPERS
# ══════════════════════════════════════════════════════════════

class TestKeyHelpers:

    def test_mask_key_normal(self):
        """_mask_key shows first 4 and last 4 chars."""
        from core.webapp.api.keys_bp import _mask_key
        assert _mask_key("abcdefghijklmnop") == "abcd****mnop"

    def test_mask_key_short(self):
        """_mask_key returns **** for short keys."""
        from core.webapp.api.keys_bp import _mask_key
        assert _mask_key("abc") == "****"

    def test_mask_key_empty(self):
        """_mask_key returns **** for empty/None."""
        from core.webapp.api.keys_bp import _mask_key
        assert _mask_key("") == "****"
        assert _mask_key(None) == "****"


# ══════════════════════════════════════════════════════════════
# STRATEGY DISCOVERY TESTS (Item 7)
# ══════════════════════════════════════════════════════════════

class TestStrategyDiscovery:

    def test_strategy_map_built_from_registry(self):
        """STRATEGY_MAP is populated from STRATEGY_REGISTRY, not hardcoded."""
        from core.strategies.strategy import STRATEGY_REGISTRY
        from core.webapp.services.backtest_service import STRATEGY_MAP

        # All registry entries should be in the map
        for classes in STRATEGY_REGISTRY.values():
            for cls in classes:
                assert cls.__name__ in STRATEGY_MAP, (
                    f"{cls.__name__} is in STRATEGY_REGISTRY but not STRATEGY_MAP"
                )
                assert STRATEGY_MAP[cls.__name__] is cls

    def test_strategy_map_has_original_strategies(self):
        """All originally-mapped strategies are still present."""
        from core.webapp.services.backtest_service import STRATEGY_MAP
        expected = [
            "RSI", "MACD", "ADX", "ATR", "BollingerBands",
            "Vwap", "StochasticOscillator", "StochasticRSI", "EFratio",
            "WilliamsR", "Kama", "Ichimoku", "MeanReversion", "ATR_Breakout",
            "RSI_ADX", "BollingerBands_RSI",
            "BollingerBands_VWAP", "MACD_ATR",
        ]
        for name in expected:
            assert name in STRATEGY_MAP, f"{name} missing from STRATEGY_MAP"

    def test_discovery_finds_additional_strategies(self):
        """Auto-discovery finds strategies not explicitly imported before."""
        from core.webapp.services.backtest_service import STRATEGY_MAP
        # RSI_ADX from double/ was not in the old hardcoded map but is
        # decorated with @register_strategy, so discovery should find it
        assert "RSI_ADX" in STRATEGY_MAP

    def test_get_strategy_class_uses_registry(self):
        """get_strategy_class returns classes from the auto-discovered map."""
        from core.webapp.services.backtest_service import get_strategy_class
        cls = get_strategy_class("RSI")
        assert cls is not None
        assert cls.__name__ == "RSI"

    def test_get_strategy_class_returns_none_for_unknown(self):
        """get_strategy_class returns None for unregistered names."""
        from core.webapp.services.backtest_service import get_strategy_class
        assert get_strategy_class("TOTALLY_UNKNOWN") is None

    def test_strategies_endpoint_returns_discovered_list(self, client):
        """GET /api/backtest/strategies includes auto-discovered strategies."""
        resp = client.get('/api/backtest/strategies')
        assert resp.status_code == 200
        names = resp.get_json()['data']['strategies']
        assert 'RSI' in names
        assert 'MACD' in names
        # RSI_ADX should now be discoverable
        assert 'RSI_ADX' in names

    def test_discover_strategies_is_idempotent(self):
        """Calling discover_strategies twice doesn't duplicate entries."""
        from core.strategies.strategy import STRATEGY_REGISTRY
        from core.webapp.services.backtest_service import discover_strategies

        # Count before
        count_before = sum(len(v) for v in STRATEGY_REGISTRY.values())
        discover_strategies()
        count_after = sum(len(v) for v in STRATEGY_REGISTRY.values())
        assert count_before == count_after

    def test_walk_forward_service_function(self):
        """run_walk_forward is importable from backtest_service."""
        from core.webapp.services.backtest_service import run_walk_forward
        assert callable(run_walk_forward)


# ══════════════════════════════════════════════════════════════
# DYNAMIC STRATEGY LOADING IN LIVETRADER (Item 9)
# ══════════════════════════════════════════════════════════════

class TestLiveTraderDynamicStrategy:
    """Tests for LiveTrader dynamic strategy loading via the webapp registry."""

    @patch('core.trading.livetrader.LiveTrader._initialize_data_and_params')
    @patch('core.trading.livetrader.LiveTrader._init_core_components')
    def test_livetrader_loads_strategies_from_registry(self, mock_init, mock_data):
        """LiveTrader.strat_classes is populated from STRATEGY_MAP."""
        from core.trading.livetrader import LiveTrader

        trader = LiveTrader(MagicMock())
        assert isinstance(trader.strat_classes, dict)
        assert len(trader.strat_classes) > 0
        assert 'RSI' in trader.strat_classes
        assert 'MACD' in trader.strat_classes

    @patch('core.trading.livetrader.LiveTrader._initialize_data_and_params')
    @patch('core.trading.livetrader.LiveTrader._init_core_components')
    def test_livetrader_default_strategy(self, mock_init, mock_data):
        """LiveTrader defaults to RSI_ADX when no strategy_name provided."""
        from core.trading.livetrader import LiveTrader

        trader = LiveTrader(MagicMock())
        assert trader.strategy_name == "RSI_ADX"
        assert trader._strategy_cls is not None
        assert trader._strategy_cls.__name__ == "RSI_ADX"

    @patch('core.trading.livetrader.LiveTrader._initialize_data_and_params')
    @patch('core.trading.livetrader.LiveTrader._init_core_components')
    def test_livetrader_custom_strategy(self, mock_init, mock_data):
        """LiveTrader accepts a custom strategy_name from the registry."""
        from core.trading.livetrader import LiveTrader

        trader = LiveTrader(MagicMock(), strategy_name="RSI")
        assert trader.strategy_name == "RSI"
        assert trader._strategy_cls.__name__ == "RSI"

    @patch('core.trading.livetrader.LiveTrader._initialize_data_and_params')
    @patch('core.trading.livetrader.LiveTrader._init_core_components')
    def test_livetrader_unknown_strategy_raises(self, mock_init, mock_data):
        """LiveTrader raises ValueError for unknown strategy_name."""
        from core.trading.livetrader import LiveTrader

        with pytest.raises(ValueError, match="Unknown strategy"):
            LiveTrader(MagicMock(), strategy_name="NONEXISTENT")

    @patch('core.trading.livetrader.LiveTrader._initialize_data_and_params')
    @patch('core.trading.livetrader.LiveTrader._init_core_components')
    def test_livetrader_strat_classes_matches_strategy_map(self, mock_init, mock_data):
        """LiveTrader.strat_classes matches the webapp STRATEGY_MAP."""
        from core.trading.livetrader import LiveTrader
        from core.webapp.services.backtest_service import STRATEGY_MAP

        trader = LiveTrader(MagicMock())
        assert set(trader.strat_classes.keys()) == set(STRATEGY_MAP.keys())

    @patch('core.trading.livetrader.LiveTrader._initialize_data_and_params')
    @patch('core.trading.livetrader.LiveTrader._init_core_components')
    def test_livetrader_no_hardcoded_imports(self, mock_init, mock_data):
        """LiveTrader does not hardcode a strategy for dynamic strategy usage."""
        import inspect

        from core.trading.livetrader import LiveTrader

        # Check that process_symbol and load_strategy_params_for_strategy
        # use self._strategy_cls instead of hardcoded RSI_ADX
        process_src = inspect.getsource(LiveTrader.process_symbol)
        load_src = inspect.getsource(LiveTrader.load_strategy_params_for_strategy)

        assert "RSI_ADX(" not in process_src, \
            "process_symbol still uses hardcoded RSI_ADX"
        assert "RSI_ADX(" not in load_src, \
            "load_strategy_params_for_strategy still uses hardcoded RSI_ADX"

        # Both should use self._strategy_cls
        assert "self._strategy_cls(" in process_src
        assert "self._strategy_cls(" in load_src


class TestTradingStartWithStrategy:
    """Tests for passing strategy_name through the trading start flow."""

    @patch('core.trading.livetrader.LiveTrader._initialize_data_and_params')
    @patch('core.trading.livetrader.LiveTrader._init_core_components')
    @patch('core.webapp.services.trading_service._run_livetrader')
    def test_start_trading_with_strategy(self, mock_run, mock_init, mock_data,
                                          client, auth_headers):
        """POST /api/trading/start with strategy passes it to LiveTrader."""
        mock_run.return_value = MagicMock()

        resp = client.post('/api/trading/start', headers=auth_headers,
                           data=json.dumps({"mode": "paper", "strategy": "RSI"}))
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['status'] == 'success'
        assert data['data']['strategy'] == 'RSI'

    @patch('core.trading.livetrader.LiveTrader._initialize_data_and_params')
    @patch('core.trading.livetrader.LiveTrader._init_core_components')
    @patch('core.webapp.services.trading_service._run_livetrader')
    def test_start_trading_default_strategy(self, mock_run, mock_init, mock_data,
                                             client, auth_headers):
        """POST /api/trading/start without strategy uses default."""
        mock_run.return_value = MagicMock()

        resp = client.post('/api/trading/start', headers=auth_headers,
                           data=json.dumps({"mode": "paper"}))
        assert resp.status_code == 200

    @patch('core.trading.livetrader.LiveTrader._initialize_data_and_params')
    @patch('core.trading.livetrader.LiveTrader._init_core_components')
    @patch('core.webapp.services.trading_service._run_livetrader')
    def test_trading_status_includes_strategy(self, mock_run, mock_init, mock_data,
                                               client, auth_headers):
        """GET /api/trading/status includes the current strategy name."""
        mock_run.return_value = MagicMock()

        # Start trading with a strategy
        client.post('/api/trading/start', headers=auth_headers,
                    data=json.dumps({"mode": "paper", "strategy": "MACD"}))

        resp = client.get('/api/trading/status', headers=auth_headers)
        assert resp.status_code == 200
        data = resp.get_json()['data']
        assert data['strategy'] == 'MACD'


# ══════════════════════════════════════════════════════════════
# COMBINED (ENSEMBLE) STRATEGY TESTS (Item 10)
# ══════════════════════════════════════════════════════════════

class TestCombinedBacktestEndpoint:
    """Tests for the POST /api/backtest/combined endpoint."""

    def test_combined_missing_body(self, client, auth_headers):
        """POST /api/backtest/combined without body returns 400."""
        resp = client.post('/api/backtest/combined', headers=auth_headers)
        assert resp.status_code == 400

    def test_combined_missing_strategies(self, client, auth_headers):
        """POST /api/backtest/combined without strategies returns 400."""
        resp = client.post('/api/backtest/combined', headers=auth_headers,
                           data=json.dumps({
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                           }))
        assert resp.status_code == 400
        assert 'strategies' in resp.get_json()['message'].lower()

    def test_combined_too_few_strategies(self, client, auth_headers):
        """POST /api/backtest/combined with < 2 strategies returns 400."""
        resp = client.post('/api/backtest/combined', headers=auth_headers,
                           data=json.dumps({
                               "strategies": ["RSI"],
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                           }))
        assert resp.status_code == 400
        assert 'at least 2' in resp.get_json()['message'].lower()

    def test_combined_unknown_sub_strategy(self, client, auth_headers):
        """POST /api/backtest/combined with unknown sub-strategy returns 400."""
        resp = client.post('/api/backtest/combined', headers=auth_headers,
                           data=json.dumps({
                               "strategies": ["RSI", "NONEXISTENT"],
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                           }))
        assert resp.status_code == 400
        assert 'Unknown strategy' in resp.get_json()['message']

    def test_combined_missing_required_fields(self, client, auth_headers):
        """POST /api/backtest/combined without symbol/granularity returns 400."""
        resp = client.post('/api/backtest/combined', headers=auth_headers,
                           data=json.dumps({
                               "strategies": ["RSI", "MACD"],
                           }))
        assert resp.status_code == 400
        assert 'Missing required' in resp.get_json()['message']

    def test_combined_invalid_mode(self, client, auth_headers):
        """POST /api/backtest/combined with invalid mode returns 400."""
        resp = client.post('/api/backtest/combined', headers=auth_headers,
                           data=json.dumps({
                               "strategies": ["RSI", "MACD"],
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                               "mode": "invalid_mode",
                           }))
        assert resp.status_code == 400
        assert 'Invalid mode' in resp.get_json()['message']

    def test_combined_weighted_without_weights(self, client, auth_headers):
        """POST /api/backtest/combined with weighted mode but no weights returns 400."""
        resp = client.post('/api/backtest/combined', headers=auth_headers,
                           data=json.dumps({
                               "strategies": ["RSI", "MACD"],
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                               "mode": "weighted",
                           }))
        assert resp.status_code == 400
        assert 'weights' in resp.get_json()['message'].lower()

    def test_combined_weights_wrong_length(self, client, auth_headers):
        """POST /api/backtest/combined with wrong weights length returns 400."""
        resp = client.post('/api/backtest/combined', headers=auth_headers,
                           data=json.dumps({
                               "strategies": ["RSI", "MACD"],
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                               "mode": "weighted",
                               "weights": [0.5],  # only 1, need 2
                           }))
        assert resp.status_code == 400

    @patch('core.webapp.api.backtest_bp.run_combined_backtest')
    def test_combined_success_unanimity(self, mock_run, client, auth_headers):
        """POST /api/backtest/combined with unanimity mode returns stats."""
        mock_run.return_value = (
            {"Total Return [%]": 3.5, "Sharpe Ratio": 0.9},
            "base64graph",
        )
        resp = client.post('/api/backtest/combined', headers=auth_headers,
                           data=json.dumps({
                               "strategies": ["RSI", "MACD"],
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                           }))
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['status'] == 'success'
        assert data['data']['strategies'] == ['RSI', 'MACD']
        assert data['data']['mode'] == 'unanimity'
        assert data['data']['stats']['Total Return [%]'] == 3.5

    @patch('core.webapp.api.backtest_bp.run_combined_backtest')
    def test_combined_success_majority(self, mock_run, client, auth_headers):
        """POST /api/backtest/combined with majority mode works."""
        mock_run.return_value = (
            {"Total Return [%]": 4.0},
            "",
        )
        resp = client.post('/api/backtest/combined', headers=auth_headers,
                           data=json.dumps({
                               "strategies": ["RSI", "MACD", "ADX"],
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                               "mode": "majority",
                           }))
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['data']['mode'] == 'majority'

    @patch('core.webapp.api.backtest_bp.run_combined_backtest')
    def test_combined_success_weighted(self, mock_run, client, auth_headers):
        """POST /api/backtest/combined with weighted mode and weights works."""
        mock_run.return_value = (
            {"Total Return [%]": 2.8},
            "",
        )
        resp = client.post('/api/backtest/combined', headers=auth_headers,
                           data=json.dumps({
                               "strategies": ["RSI", "MACD"],
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                               "mode": "weighted",
                               "weights": [0.7, 0.3],
                           }))
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['data']['mode'] == 'weighted'

    @patch('core.webapp.api.backtest_bp.run_combined_backtest')
    def test_combined_runtime_error(self, mock_run, client, auth_headers):
        """POST /api/backtest/combined returns 500 on RuntimeError."""
        mock_run.side_effect = RuntimeError("Combined backtest produced no results")
        resp = client.post('/api/backtest/combined', headers=auth_headers,
                           data=json.dumps({
                               "strategies": ["RSI", "MACD"],
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                           }))
        assert resp.status_code == 500

    @patch('core.webapp.api.backtest_bp.run_combined_backtest')
    def test_combined_value_error(self, mock_run, client, auth_headers):
        """POST /api/backtest/combined returns 400 on ValueError."""
        mock_run.side_effect = ValueError("Unknown sub-strategy: BAD")
        resp = client.post('/api/backtest/combined', headers=auth_headers,
                           data=json.dumps({
                               "strategies": ["RSI", "MACD"],
                               "symbol": "BTC-USD",
                               "granularity": "ONE_HOUR",
                           }))
        assert resp.status_code == 400


class TestCombinedStrategyService:
    """Tests for the combined strategy service functions."""

    def test_get_combined_strategy_class(self):
        """get_combined_strategy_class returns the Combined_Strategy class."""
        from core.webapp.services.backtest_service import get_combined_strategy_class
        cls = get_combined_strategy_class()
        assert cls.__name__ == "Combined_Strategy"

    def test_run_combined_backtest_importable(self):
        """run_combined_backtest is importable from backtest_service."""
        from core.webapp.services.backtest_service import run_combined_backtest
        assert callable(run_combined_backtest)

    def test_run_combined_backtest_validates_unknown_strategy(self):
        """run_combined_backtest raises ValueError for unknown sub-strategy."""
        from core.webapp.services.backtest_service import run_combined_backtest
        with pytest.raises(ValueError, match="Unknown sub-strategy"):
            run_combined_backtest(
                symbol="BTC-USD",
                granularity="ONE_HOUR",
                strategy_names=["RSI", "TOTALLY_UNKNOWN"],
                num_days=30,
                sizing=True,
            )

    def test_run_combined_backtest_validates_weights_length(self):
        """run_combined_backtest raises ValueError when weights length mismatches."""
        from core.webapp.services.backtest_service import run_combined_backtest
        with pytest.raises(ValueError, match="weights length"):
            run_combined_backtest(
                symbol="BTC-USD",
                granularity="ONE_HOUR",
                strategy_names=["RSI", "MACD"],
                num_days=30,
                sizing=True,
                mode="weighted",
                weights=[0.5],  # wrong length
            )
