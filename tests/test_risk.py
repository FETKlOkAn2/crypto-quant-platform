"""
test_risk.py -- Tests for core/trading/risk.py (Risk_Handler)
=====================================================================

WHY IS THIS THE MOST IMPORTANT?
  Risk_Handler controls how much money the bot risks on each trade.
  A bug here = real money lost.  That's why it's PRIORITY #1.

WHAT WE TEST:
  - Initialization (with client, with explicit balance, with default balance)
  - Runtime halt mechanism (halt / resume / is_halted)
  - Position size calculation (calculate_position_size)
  - Balance tracking and drawdown (update_balance)
  - Trade registration and closing (register_trade, close_trade)
  - Exchange order limits (set_order_limits)
  - Total exposure (get_total_exposure)

FIXTURES USED (from conftest.py):
  - mock_client: fake Kraken client returning balance=10000
  - risk_handler: Risk_Handler() with default balance of 10_000

RUN:
  pytest tests/test_risk.py -v
=====================================================================
"""

from unittest.mock import MagicMock

import pytest

from core.trading.risk import Risk_Handler

# ══════════════════════════════════════════════════════════════
# FIXTURES
# ══════════════════════════════════════════════════════════════

@pytest.fixture
def mock_client():
    client = MagicMock()
    client.get_account_balance.return_value = 10_000.0
    return client


@pytest.fixture
def risk_handler():
    """Default Risk_Handler — uses initial_balance=10_000 (no client)."""
    return Risk_Handler()


# ══════════════════════════════════════════════════════════════
# INITIALIZATION
# ══════════════════════════════════════════════════════════════

class TestRiskHandlerInit:

    def test_init_no_args_uses_default_balance(self):
        """Risk_Handler() with no args should use default balance of 10_000."""
        handler = Risk_Handler()
        assert handler.total_balance == 10_000.0
        assert handler.client is None

    def test_init_explicit_balance(self):
        """Passing initial_balance should set total_balance correctly."""
        handler = Risk_Handler(initial_balance=25_000)
        assert handler.total_balance == 25_000.0

    def test_init_with_client_uses_api_balance(self, mock_client):
        """With a client, balance should be loaded from API."""
        handler = Risk_Handler(client=mock_client)
        assert handler.total_balance == 10_000.0
        mock_client.get_account_balance.assert_called_once()

    def test_init_client_zero_balance_raises(self):
        """If client returns zero balance, raise ValueError."""
        client = MagicMock()
        client.get_account_balance.return_value = 0
        with pytest.raises(ValueError, match="non-positive balance"):
            Risk_Handler(client=client)

    def test_init_client_negative_balance_raises(self):
        """If client returns negative balance, raise ValueError."""
        client = MagicMock()
        client.get_account_balance.return_value = -100
        with pytest.raises(ValueError, match="non-positive balance"):
            Risk_Handler(client=client)

    def test_init_client_api_error_propagates(self):
        """If get_account_balance throws, the exception should propagate."""
        client = MagicMock()
        client.get_account_balance.side_effect = Exception("API down")
        with pytest.raises(Exception, match="API down"):
            Risk_Handler(client=client)

    def test_init_invalid_explicit_balance_raises(self):
        """Passing a non-positive initial_balance should raise ValueError."""
        with pytest.raises(ValueError, match="positive number"):
            Risk_Handler(initial_balance=0)
        with pytest.raises(ValueError, match="positive number"):
            Risk_Handler(initial_balance=-500)

    def test_init_stores_parameters(self):
        """Verify risk parameters are stored correctly."""
        handler = Risk_Handler(
            risk_percent=0.05,
            max_drawdown=0.20,
            max_open_trades=5,
        )
        assert handler.risk_percent == 0.05
        assert handler.max_drawdown == 0.20
        assert handler.max_open_trades == 5

    def test_init_empty_dicts(self):
        """order_limits, strategy_params, active_trades should all start empty."""
        handler = Risk_Handler()
        assert handler.order_limits == {}
        assert handler.strategy_params == {}
        assert handler.active_trades == {}


# ══════════════════════════════════════════════════════════════
# RUNTIME HALT
# ══════════════════════════════════════════════════════════════

class TestRuntimeHalt:

    def test_not_halted_by_default(self, risk_handler):
        """Fresh handler should not be halted."""
        assert risk_handler.is_halted is False
        assert risk_handler.halt_reason is None

    def test_halt_blocks_trading(self, risk_handler):
        """After halt(), is_halted should be True."""
        risk_handler.halt("Test halt")
        assert risk_handler.is_halted is True

    def test_halt_stores_reason(self, risk_handler):
        """halt_reason should match the reason passed to halt()."""
        risk_handler.halt("Flash crash")
        assert risk_handler.halt_reason == "Flash crash"

    def test_halt_blocks_position_sizing(self, risk_handler):
        """calculate_position_size should return 0 when manually halted."""
        risk_handler.halt("Manual halt")
        size = risk_handler.calculate_position_size("XXBTZUSD", 50000, 47500)
        assert size == 0

    def test_resume_lifts_halt(self, risk_handler):
        """After resume(), is_halted should return False (no drawdown)."""
        risk_handler.halt("Test")
        risk_handler.resume()
        assert risk_handler.is_halted is False
        assert risk_handler.halt_reason is None

    def test_resume_allows_trading(self, risk_handler):
        """After resume(), position sizing should work again."""
        risk_handler.halt("Test")
        risk_handler.resume()
        size = risk_handler.calculate_position_size("XXBTZUSD", 50000, 47500)
        assert size > 0

    def test_circuit_breaker_also_halts(self, risk_handler):
        """Exceeding max_drawdown activates circuit breaker — is_halted True."""
        risk_handler.update_balance(12000)   # new watermark
        risk_handler.update_balance(10000)   # 16.7% drawdown > 15% max
        assert risk_handler.is_circuit_breaker_active is True
        assert risk_handler.is_halted is True

    def test_resume_does_not_override_circuit_breaker(self, risk_handler):
        """resume() should NOT clear a circuit breaker halt."""
        risk_handler.update_balance(12000)
        risk_handler.update_balance(10000)  # trigger circuit breaker
        risk_handler.resume()               # try to resume
        assert risk_handler.is_halted is True  # still halted by circuit breaker

    def test_default_halt_reason(self, risk_handler):
        """Calling halt() with no argument uses 'Manual halt' as default."""
        risk_handler.halt()
        assert risk_handler.halt_reason == "Manual halt"


# ══════════════════════════════════════════════════════════════
# CALCULATE_POSITION_SIZE
# ══════════════════════════════════════════════════════════════

class TestPositionSize:
    """
    Formula:
      risk_amount = total_balance * risk_percent
      risk_per_unit = |entry - stop_loss| / entry
      position_size = risk_amount / risk_per_unit

    Example: balance=10000, risk=2%, entry=50000, stop=47500
      risk_amount = 200
      risk_per_unit = 2500/50000 = 0.05
      position = 200/0.05 = 4000
    """

    def test_basic_calculation(self, risk_handler):
        """Position size is returned in units of the base asset.

        balance 10,000 × risk 2%          = $200 at risk
        entry 50,000, stop 47,500         = $2,500 lost per unit if stopped
        200 / 2500                        = 0.08 BTC
        """
        size = risk_handler.calculate_position_size(
            symbol="XXBTZUSD",
            entry_price=50000,
            stop_loss_price=47500,
        )
        round_trip_cost = 2 * (risk_handler.transaction_fee + risk_handler.slippage)
        expected = 0.08 * (1 - round_trip_cost)
        assert size == pytest.approx(expected, rel=1e-6)

    def test_size_is_in_base_units_not_dollars(self, risk_handler):
        """Guards the unit bug: sizing used to return notional dollars while
        close_trade() and the exchange order limits both treat the value as
        base units, inflating P/L by roughly the entry price."""
        size = risk_handler.calculate_position_size("XXBTZUSD", 50000, 47500)
        notional = size * 50000
        assert notional < risk_handler.total_balance, (
            f"position notional {notional:.0f} exceeds the whole account — "
            "the returned size is not in base units"
        )

    def test_loss_at_stop_equals_the_configured_risk(self, risk_handler):
        """The defining property of risk-based sizing: if the stop is hit,
        the loss should be approximately risk_percent of the account."""
        entry, stop = 50000, 47500
        size = risk_handler.calculate_position_size("XXBTZUSD", entry, stop)
        loss_at_stop = size * (entry - stop)
        target = risk_handler.total_balance * risk_handler.risk_percent
        assert loss_at_stop == pytest.approx(target, rel=0.01)

    def test_wider_stop_gives_a_smaller_position(self, risk_handler):
        tight = risk_handler.calculate_position_size("XXBTZUSD", 50000, 49000)
        wide = risk_handler.calculate_position_size("XXBTZUSD", 50000, 45000)
        assert wide < tight


    def test_zero_entry_price(self, risk_handler):
        assert risk_handler.calculate_position_size("XXBTZUSD", 0, 47500) == 0

    def test_zero_stop_loss(self, risk_handler):
        assert risk_handler.calculate_position_size("XXBTZUSD", 50000, 0) == 0

    def test_negative_entry_price(self, risk_handler):
        assert risk_handler.calculate_position_size("XXBTZUSD", -50000, 47500) == 0

    def test_stop_equals_entry(self, risk_handler):
        """risk_per_unit=0 → return 0."""
        assert risk_handler.calculate_position_size("XXBTZUSD", 50000, 50000) == 0

    def test_with_order_limits_clamp_min(self, risk_handler):
        risk_handler.set_order_limits("XXBTZUSD", min_size=5000, max_size=100000, step_size=100)
        size = risk_handler.calculate_position_size("XXBTZUSD", 50000, 47500)
        assert size >= 5000

    def test_with_order_limits_clamp_max(self, risk_handler):
        risk_handler.set_order_limits("XXBTZUSD", min_size=0.001, max_size=1000, step_size=0.001)
        size = risk_handler.calculate_position_size("XXBTZUSD", 50000, 47500)
        assert size <= 1000

    def test_step_size_rounding(self, risk_handler):
        risk_handler.set_order_limits("XXBTZUSD", min_size=0, max_size=100000, step_size=100)
        size = risk_handler.calculate_position_size("XXBTZUSD", 50000, 47500)
        assert size % 100 == 0

    def test_max_trades_reached(self, risk_handler):
        """If active trade count >= max_open_trades, return 0."""
        for i in range(3):
            risk_handler.register_trade(f"trade-{i}", "XXBTZUSD", 50000, 1, 49000)
        size = risk_handler.calculate_position_size("XXBTZUSD", 50000, 47500)
        assert size == 0

    def test_drawdown_reduces_size(self, risk_handler):
        """When drawdown > 50% of max_drawdown, position shrinks."""
        risk_handler.update_balance(9000)  # 10% drawdown > 7.5% threshold

        size_after_drawdown = risk_handler.calculate_position_size("XXBTZUSD", 50000, 47500)

        fresh = Risk_Handler(initial_balance=9000, risk_percent=0.02)
        size_normal = fresh.calculate_position_size("XXBTZUSD", 50000, 47500)

        assert size_after_drawdown < size_normal


# ══════════════════════════════════════════════════════════════
# UPDATE_BALANCE
# ══════════════════════════════════════════════════════════════

class TestUpdateBalance:

    def test_explicit_value(self, risk_handler):
        risk_handler.update_balance(12000)
        assert risk_handler.total_balance == 12000

    def test_from_client(self, mock_client):
        """Without argument, calls client.get_account_balance()."""
        handler = Risk_Handler(client=mock_client)
        mock_client.get_account_balance.return_value = 15000.0
        handler.update_balance()
        assert handler.total_balance == 15000.0

    def test_tracks_high_watermark(self, risk_handler):
        risk_handler.update_balance(12000)
        assert risk_handler.balance_high_watermark == 12000

    def test_watermark_stays_on_decrease(self, risk_handler):
        risk_handler.update_balance(12000)
        risk_handler.update_balance(9000)
        assert risk_handler.balance_high_watermark == 12000

    def test_calculates_drawdown(self, risk_handler):
        risk_handler.update_balance(12000)
        risk_handler.update_balance(10200)  # 15% drawdown
        expected_dd = 1 - (10200 / 12000)
        assert abs(risk_handler.current_drawdown - expected_dd) < 0.001

    def test_returns_true_on_max_drawdown(self, risk_handler):
        risk_handler.update_balance(12000)
        result = risk_handler.update_balance(10000)  # 16.7% > 15%
        assert result is True

    def test_returns_false_within_limits(self, risk_handler):
        result = risk_handler.update_balance(9900)  # 1% drawdown
        assert result is False

    def test_client_error_does_not_crash(self, mock_client):
        handler = Risk_Handler(client=mock_client)
        original = handler.total_balance
        mock_client.get_account_balance.side_effect = Exception("Network error")
        handler.update_balance()
        assert handler.total_balance == original


# ══════════════════════════════════════════════════════════════
# REGISTER_TRADE & CLOSE_TRADE
# ══════════════════════════════════════════════════════════════

class TestTradeLifecycle:

    def test_register_stores_data(self, risk_handler):
        risk_handler.register_trade("t1", "XXBTZUSD", 50000, 0.1, 49000)
        assert "t1" in risk_handler.active_trades
        trade = risk_handler.active_trades["t1"]
        assert trade["symbol"] == "XXBTZUSD"
        assert trade["entry_price"] == 50000
        assert trade["position_size"] == 0.1

    def test_register_records_risk_amount(self, risk_handler):
        risk_handler.register_trade("t1", "XXBTZUSD", 50000, 0.1, 49000)
        expected_risk = risk_handler.total_balance * risk_handler.risk_percent
        assert risk_handler.active_trades["t1"]["risk_amount"] == expected_risk

    def test_close_returns_profit(self, risk_handler):
        risk_handler.register_trade("t1", "XXBTZUSD", 50000, 0.1, 49000)
        pl = risk_handler.close_trade("t1", 55000)
        assert pl == 500  # (55000 - 50000) * 0.1

    def test_close_returns_loss(self, risk_handler):
        risk_handler.register_trade("t1", "XXBTZUSD", 50000, 0.1, 49000)
        pl = risk_handler.close_trade("t1", 45000)
        assert pl == -500  # (45000 - 50000) * 0.1

    def test_close_removes_from_active(self, risk_handler):
        risk_handler.register_trade("t1", "XXBTZUSD", 50000, 0.1, 49000)
        risk_handler.close_trade("t1", 55000)
        assert "t1" not in risk_handler.active_trades

    def test_close_updates_balance(self, risk_handler):
        original = risk_handler.total_balance
        risk_handler.register_trade("t1", "XXBTZUSD", 50000, 0.1, 49000)
        risk_handler.close_trade("t1", 55000)  # profit = 500
        assert risk_handler.total_balance == original + 500

    def test_close_nonexistent_returns_zero(self, risk_handler):
        pl = risk_handler.close_trade("nonexistent", 55000)
        assert pl == 0


# ══════════════════════════════════════════════════════════════
# SET_ORDER_LIMITS
# ══════════════════════════════════════════════════════════════

class TestOrderLimits:

    def test_stores_correctly(self, risk_handler):
        risk_handler.set_order_limits("XXBTZUSD", 0.0001, 100, 0.0001)
        limits = risk_handler.order_limits["XXBTZUSD"]
        assert limits["min_size"] == 0.0001
        assert limits["max_size"] == 100
        assert limits["step_size"] == 0.0001

    def test_alias_works(self, risk_handler):
        """add_symbol_params is a backwards-compatible alias."""
        risk_handler.add_symbol_params("XXBTZUSD", 0.001, 50, 0.001)
        assert "XXBTZUSD" in risk_handler.order_limits

    def test_overwrites_existing(self, risk_handler):
        risk_handler.set_order_limits("XXBTZUSD", 0.001, 50, 0.001)
        risk_handler.set_order_limits("XXBTZUSD", 0.01, 100, 0.01)
        assert risk_handler.order_limits["XXBTZUSD"]["min_size"] == 0.01


# ══════════════════════════════════════════════════════════════
# GET_TOTAL_EXPOSURE
# ══════════════════════════════════════════════════════════════

class TestTotalExposure:

    def test_no_trades_zero_exposure(self, risk_handler):
        assert risk_handler.get_total_exposure() == 0

    def test_with_trades(self, risk_handler):
        """Exposure = sum(risk_amounts) / total_balance."""
        risk_handler.register_trade("t1", "XXBTZUSD", 50000, 0.1, 49000)
        risk_handler.register_trade("t2", "XETHZUSD", 3000, 1.0, 2900)
        exposure = risk_handler.get_total_exposure()
        # Each trade: risk_amount = 10000 * 0.02 = 200 → total = 400
        # exposure = 400 / 10000 = 0.04
        assert abs(exposure - 0.04) < 0.001


# ══════════════════════════════════════════════════════════════
# VOLATILITY TRACKING
# ══════════════════════════════════════════════════════════════

import math


def _feed_prices(handler, symbol, prices):
    for p in prices:
        handler.update_price_history(symbol, p)


def _constant_price_series(start, pct_step, n):
    """A price series that alternates ±pct_step each step — constant vol."""
    out = [start]
    for i in range(n):
        out.append(out[-1] * (1 + pct_step if i % 2 == 0 else 1 - pct_step))
    return out


class TestVolatilityTracking:

    def test_update_price_history_rejects_invalid(self, risk_handler):
        risk_handler.update_price_history("XXBTZUSD", 0)
        risk_handler.update_price_history("XXBTZUSD", -100)
        risk_handler.update_price_history("XXBTZUSD", float("nan"))
        risk_handler.update_price_history("XXBTZUSD", float("inf"))
        assert "XXBTZUSD" not in risk_handler.price_history \
            or len(risk_handler.price_history["XXBTZUSD"]) == 0

    def test_update_price_history_accumulates(self, risk_handler):
        _feed_prices(risk_handler, "XXBTZUSD", [100, 101, 102, 103])
        assert len(risk_handler.price_history["XXBTZUSD"]) == 4

    def test_update_price_history_respects_cap(self, risk_handler):
        cap = risk_handler._history_cap
        _feed_prices(risk_handler, "XXBTZUSD", range(1, cap + 50))
        # deque is bounded — must never exceed cap
        assert len(risk_handler.price_history["XXBTZUSD"]) == cap

    def test_volatility_insufficient_history_returns_zero(self, risk_handler):
        _feed_prices(risk_handler, "XXBTZUSD", [100, 101])
        # Needs at least volatility_lookback // 2 returns
        assert risk_handler.get_volatility("XXBTZUSD") == 0.0

    def test_volatility_is_positive_with_history(self, risk_handler):
        prices = _constant_price_series(100, 0.01, risk_handler.volatility_lookback + 5)
        _feed_prices(risk_handler, "XXBTZUSD", prices)
        vol = risk_handler.get_volatility("XXBTZUSD")
        assert vol > 0

    def test_volatility_scaling_unknown_returns_one(self, risk_handler):
        """No history → scale factor 1.0 (no adjustment)."""
        assert risk_handler.volatility_scaling_factor("XXBTZUSD") == 1.0

    def test_volatility_scaling_clamped(self, risk_handler):
        # Very-high-vol symbol — factor should clamp down to 0.25
        noisy = _constant_price_series(100, 0.20, risk_handler.volatility_lookback + 5)
        _feed_prices(risk_handler, "NOISY", noisy)
        factor = risk_handler.volatility_scaling_factor("NOISY")
        assert 0.25 <= factor <= 2.0
        assert factor == pytest.approx(0.25)

    def test_volatility_scaling_reduces_risk_amount(self, risk_handler):
        """High-vol symbol receives a smaller position than baseline."""
        baseline = risk_handler.calculate_position_size("XXBTZUSD", 50000, 47500)
        noisy = _constant_price_series(50000, 0.20, risk_handler.volatility_lookback + 5)
        _feed_prices(risk_handler, "XXBTZUSD", noisy)
        scaled = risk_handler.calculate_position_size("XXBTZUSD", 50000, 47500)
        assert scaled < baseline


# ══════════════════════════════════════════════════════════════
# CORRELATION TRACKING
# ══════════════════════════════════════════════════════════════

class TestCorrelationTracking:

    def test_correlation_self_is_one(self, risk_handler):
        _feed_prices(risk_handler, "A", [100, 101, 102, 103, 104])
        assert risk_handler.get_correlation("A", "A") == 1.0

    def test_correlation_unknown_symbols_returns_zero(self, risk_handler):
        assert risk_handler.get_correlation("A", "B") == 0.0

    def test_correlation_perfectly_correlated(self, risk_handler):
        # B = A scaled up — same log returns
        n = risk_handler.correlation_lookback + 5
        prices_a = [100 * (1.01 ** i) for i in range(n)]
        prices_b = [200 * (1.01 ** i) for i in range(n)]
        _feed_prices(risk_handler, "A", prices_a)
        _feed_prices(risk_handler, "B", prices_b)
        corr = risk_handler.get_correlation("A", "B")
        assert corr == pytest.approx(1.0, abs=1e-6)

    def test_correlation_perfectly_anticorrelated(self, risk_handler):
        # Use varying log-returns so var != 0; B's returns are the negation
        # of A's returns, producing exact anti-correlation (up to FP noise).
        import random
        n = risk_handler.correlation_lookback + 5
        r = random.Random(13)
        returns = [r.gauss(0, 0.01) for _ in range(n)]
        prices_a = [100.0]
        prices_b = [100.0]
        for ret in returns:
            prices_a.append(prices_a[-1] * math.exp(ret))
            prices_b.append(prices_b[-1] * math.exp(-ret))
        _feed_prices(risk_handler, "A", prices_a)
        _feed_prices(risk_handler, "B", prices_b)
        corr = risk_handler.get_correlation("A", "B")
        assert corr == pytest.approx(-1.0, abs=1e-6)

    def test_correlation_concentration_no_active_trades(self, risk_handler):
        _feed_prices(risk_handler, "A", [100, 101, 102])
        # No open positions → penalty is 1.0
        assert risk_handler.correlation_concentration_penalty("A") == 1.0

    def test_correlation_concentration_uncorrelated_no_penalty(self, risk_handler):
        """Uncorrelated open position → no shrinkage."""
        n = risk_handler.correlation_lookback + 5
        # A trend up, B random walk around 100
        rng_seed = 7
        import random
        r = random.Random(rng_seed)
        prices_a = [100 * (1.005 ** i) for i in range(n)]
        prices_b = [100.0]
        for _ in range(n - 1):
            prices_b.append(prices_b[-1] * (1 + r.gauss(0, 0.001)))
        _feed_prices(risk_handler, "A", prices_a)
        _feed_prices(risk_handler, "B", prices_b)
        risk_handler.register_trade("t1", "B", 100, 1, 99)
        factor = risk_handler.correlation_concentration_penalty("A")
        assert factor == pytest.approx(1.0, abs=0.2) or factor > 0.5

    def test_correlation_concentration_highly_correlated_shrinks(self, risk_handler):
        n = risk_handler.correlation_lookback + 5
        prices = [100 * (1.01 ** i) for i in range(n)]
        _feed_prices(risk_handler, "A", prices)
        _feed_prices(risk_handler, "B", prices)  # identical → corr=1.0
        risk_handler.register_trade("t1", "B", 100, 1, 99)
        factor = risk_handler.correlation_concentration_penalty("A")
        # total = 1.0, threshold default = 0.6 → factor = 0.6/1.0 = 0.6
        assert factor == pytest.approx(risk_handler.max_correlated_exposure, abs=1e-6)

    def test_hard_correlation_block_returns_zero_size(self, risk_handler):
        """With an open position perfectly correlated, new size should be 0."""
        n = risk_handler.correlation_lookback + 5
        prices = [100 * (1.01 ** i) for i in range(n)]
        _feed_prices(risk_handler, "A", prices)
        _feed_prices(risk_handler, "B", prices)  # identical → corr=1.0
        risk_handler.register_trade("t1", "B", 100, 1, 99)
        size = risk_handler.calculate_position_size("A", 100, 95)
        assert size == 0

    def test_can_open_new_position_allowed(self, risk_handler):
        allowed, reason = risk_handler.can_open_new_position("A")
        assert allowed is True
        assert reason == ""

    def test_can_open_new_position_blocked_by_halt(self, risk_handler):
        risk_handler.halt("Test")
        allowed, reason = risk_handler.can_open_new_position("A")
        assert allowed is False
        assert "halt" in reason.lower()

    def test_can_open_new_position_blocked_by_circuit_breaker(self, risk_handler):
        risk_handler.update_balance(12000)
        risk_handler.update_balance(10000)  # 16.7% > 15%
        allowed, reason = risk_handler.can_open_new_position("A")
        assert allowed is False
        assert "circuit breaker" in reason.lower()

    def test_can_open_new_position_blocked_by_max_trades(self, risk_handler):
        for i in range(risk_handler.max_open_trades):
            risk_handler.register_trade(f"t{i}", f"SYM{i}", 100, 1, 99)
        allowed, reason = risk_handler.can_open_new_position("A")
        assert allowed is False
        assert "max open trades" in reason.lower()

    def test_can_open_new_position_blocked_by_correlation(self, risk_handler):
        n = risk_handler.correlation_lookback + 5
        prices = [100 * (1.01 ** i) for i in range(n)]
        _feed_prices(risk_handler, "A", prices)
        _feed_prices(risk_handler, "B", prices)
        risk_handler.register_trade("t1", "B", 100, 1, 99)
        allowed, reason = risk_handler.can_open_new_position("A")
        assert allowed is False
        assert "correlation" in reason.lower()