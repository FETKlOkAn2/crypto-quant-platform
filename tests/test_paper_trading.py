"""
test_paper_trading.py -- Tests for the paper trading engine
============================================================

WHAT IS BEING TESTED?
  The complete paper trading simulation engine:
    - PaperAccount: virtual balances, position tracking, PnL
    - PaperOrderBook: order lifecycle, submission, cancellation
    - PaperExecutionEngine: fills, slippage, fees, spread
    - PaperClient: drop-in Kraken replacement
    - EventBus: event publishing and subscription
    - TradingMode: mode switching

WHY SO MANY TESTS?
  This engine handles simulated money.  If there's a bug in
  position tracking or PnL calculation, every strategy evaluation
  will be wrong.  A paper trading engine that gives false results
  is worse than useless -- it builds false confidence.

RUN:
  pytest tests/test_paper_trading.py -v
============================================================
"""


import pytest

from core.paper_trading.account import PaperAccount
from core.paper_trading.client import PaperClient
from core.paper_trading.data_feed import ReplayDataFeed
from core.paper_trading.events import Event, EventBus, EventType
from core.paper_trading.execution import ExecutionConfig, PaperExecutionEngine
from core.paper_trading.mode import TradingMode
from core.paper_trading.order_book import (
    OrderStatus,
    OrderType,
    PaperOrderBook,
)

# ══════════════════════════════════════════════════════════════
# FIXTURES
# ══════════════════════════════════════════════════════════════

@pytest.fixture
def event_bus():
    """Fresh event bus for each test."""
    return EventBus()


@pytest.fixture
def account(event_bus):
    """Paper account with $10,000 starting balance."""
    return PaperAccount(initial_balance=10_000.0, event_bus=event_bus)


@pytest.fixture
def order_book(event_bus):
    """Empty order book."""
    return PaperOrderBook(event_bus=event_bus)


@pytest.fixture
def deterministic_config():
    """Execution config with no randomness (reproducible tests)."""
    return ExecutionConfig(
        fee_rate=0.0026,
        maker_fee_rate=0.0016,
        slippage_bps=5.0,
        spread_bps=10.0,
        fill_delay_seconds=0.0,
        partial_fill_probability=0.0,
        deterministic=True,
    )


@pytest.fixture
def engine(order_book, account, event_bus, deterministic_config):
    """Execution engine with deterministic config."""
    return PaperExecutionEngine(
        order_book=order_book,
        account=account,
        event_bus=event_bus,
        config=deterministic_config,
    )


@pytest.fixture
def paper_client():
    """PaperClient with deterministic execution for testing."""
    config = ExecutionConfig(
        fee_rate=0.0026,
        maker_fee_rate=0.0016,
        slippage_bps=0.0,      # no slippage for predictable tests
        spread_bps=0.0,        # no spread for predictable tests
        deterministic=True,
    )
    return PaperClient(
        initial_balance=10_000.0,
        granularity="ONE_HOUR",
        execution_config=config,
    )


# ══════════════════════════════════════════════════════════════
# EVENT BUS
# ══════════════════════════════════════════════════════════════

class TestEventBus:

    def test_subscribe_and_publish(self, event_bus):
        """Subscribers should receive published events."""
        received = []
        event_bus.subscribe(EventType.ORDER_FILLED, lambda e: received.append(e))

        event_bus.publish(Event(EventType.ORDER_FILLED, {"order_id": "123"}))

        assert len(received) == 1
        assert received[0].data["order_id"] == "123"

    def test_subscribe_all(self, event_bus):
        """Global subscribers receive every event type."""
        received = []
        event_bus.subscribe_all(lambda e: received.append(e))

        event_bus.publish(Event(EventType.ORDER_FILLED))
        event_bus.publish(Event(EventType.BALANCE_UPDATED))

        assert len(received) == 2

    def test_wrong_type_not_received(self, event_bus):
        """Subscribers only receive their subscribed event type."""
        received = []
        event_bus.subscribe(EventType.ORDER_FILLED, lambda e: received.append(e))

        event_bus.publish(Event(EventType.ORDER_CANCELLED))

        assert len(received) == 0

    def test_handler_error_does_not_crash(self, event_bus):
        """A failing handler should not prevent other handlers from running."""
        received = []

        def bad_handler(e):
            raise RuntimeError("Handler crash")

        def good_handler(e):
            received.append(e)

        event_bus.subscribe(EventType.ORDER_FILLED, bad_handler)
        event_bus.subscribe(EventType.ORDER_FILLED, good_handler)

        # Should not raise
        event_bus.publish(Event(EventType.ORDER_FILLED))

        # Good handler still received the event
        assert len(received) == 1

    def test_history(self, event_bus):
        """Event history should store recent events."""
        event_bus.publish(Event(EventType.ORDER_FILLED))
        event_bus.publish(Event(EventType.ORDER_CANCELLED))

        history = event_bus.get_history()
        assert len(history) == 2

    def test_filtered_history(self, event_bus):
        """get_history with event_type should filter correctly."""
        event_bus.publish(Event(EventType.ORDER_FILLED))
        event_bus.publish(Event(EventType.ORDER_CANCELLED))
        event_bus.publish(Event(EventType.ORDER_FILLED))

        fills = event_bus.get_history(EventType.ORDER_FILLED)
        assert len(fills) == 2


# ══════════════════════════════════════════════════════════════
# PAPER ACCOUNT
# ══════════════════════════════════════════════════════════════

class TestPaperAccount:

    def test_initial_balance(self, account):
        """Account should start with the configured balance."""
        assert account.cash_balance == 10_000.0
        assert account.equity == 10_000.0

    def test_buy_reduces_cash(self, account):
        """A buy fill should reduce cash by cost + fee."""
        account.process_fill("order1", "XXBTZUSD", "buy", 0.1, 50000.0, fee=13.0)

        # Cost: 0.1 * 50000 = 5000, fee: 13
        expected_cash = 10_000.0 - 5000.0 - 13.0
        assert abs(account.cash_balance - expected_cash) < 0.01

    def test_buy_creates_position(self, account):
        """A buy fill should create a position for the symbol."""
        account.process_fill("order1", "XXBTZUSD", "buy", 0.1, 50000.0)

        assert account.get_position_quantity("XXBTZUSD") == 0.1

    def test_sell_increases_cash(self, account):
        """A sell fill should increase cash by proceeds - fee."""
        # First buy
        account.process_fill("order1", "XXBTZUSD", "buy", 0.1, 50000.0, fee=0)
        # Then sell at higher price
        account.process_fill("order2", "XXBTZUSD", "sell", 0.1, 55000.0, fee=0)

        # Proceeds: 0.1 * 55000 = 5500, original cost: 5000
        # Cash: 10000 - 5000 + 5500 = 10500
        assert abs(account.cash_balance - 10_500.0) < 0.01

    def test_sell_realizes_profit(self, account):
        """Selling at a profit should record positive realized PnL."""
        account.process_fill("order1", "XXBTZUSD", "buy", 0.1, 50000.0, fee=0)
        account.process_fill("order2", "XXBTZUSD", "sell", 0.1, 55000.0, fee=0)

        # PnL: (55000 - 50000) * 0.1 = 500
        assert abs(account.total_realized_pnl - 500.0) < 0.01

    def test_sell_realizes_loss(self, account):
        """Selling at a loss should record negative realized PnL."""
        account.process_fill("order1", "XXBTZUSD", "buy", 0.1, 50000.0, fee=0)
        account.process_fill("order2", "XXBTZUSD", "sell", 0.1, 45000.0, fee=0)

        # PnL: (45000 - 50000) * 0.1 = -500
        assert abs(account.total_realized_pnl - (-500.0)) < 0.01

    def test_average_entry_price(self, account):
        """Multiple buys should produce a weighted average entry price."""
        account.process_fill("order1", "XXBTZUSD", "buy", 0.1, 50000.0, fee=0)
        account.process_fill("order2", "XXBTZUSD", "buy", 0.1, 60000.0, fee=0)

        pos = account.get_position("XXBTZUSD")
        # Weighted avg: (0.1*50000 + 0.1*60000) / 0.2 = 55000
        assert pos.avg_entry_price == 55000.0
        assert pos.quantity == 0.2

    def test_partial_sell(self, account):
        """Selling part of a position should leave the rest open."""
        account.process_fill("order1", "XXBTZUSD", "buy", 1.0, 50000.0, fee=0)
        account.process_fill("order2", "XXBTZUSD", "sell", 0.5, 55000.0, fee=0)

        assert account.get_position_quantity("XXBTZUSD") == 0.5
        # Realized PnL: (55000 - 50000) * 0.5 = 2500
        assert abs(account.total_realized_pnl - 2500.0) < 0.01

    def test_mark_to_market(self, account):
        """mark_to_market should update unrealized PnL."""
        account.process_fill("order1", "XXBTZUSD", "buy", 0.1, 50000.0, fee=0)
        account.mark_to_market({"XXBTZUSD": 55000.0})

        pos = account.get_position("XXBTZUSD")
        # Unrealized: (55000 - 50000) * 0.1 = 500
        assert abs(pos.unrealized_pnl - 500.0) < 0.01

    def test_equity_includes_positions(self, account):
        """Equity should include the value of open positions."""
        account.process_fill("order1", "XXBTZUSD", "buy", 0.1, 50000.0, fee=0)
        account.mark_to_market({"XXBTZUSD": 55000.0})

        # Cash: 10000 - 5000 = 5000
        # Position value: 0.1 * 55000 = 5500
        # Equity: 5000 + 5500 = 10500
        assert abs(account.equity - 10_500.0) < 0.01

    def test_fees_tracked(self, account):
        """Total fees should be accumulated correctly."""
        account.process_fill("order1", "XXBTZUSD", "buy", 0.1, 50000.0, fee=13.0)
        account.process_fill("order2", "XXBTZUSD", "sell", 0.1, 50000.0, fee=13.0)

        assert abs(account.total_fees_paid - 26.0) < 0.01

    def test_drawdown_tracking(self, account):
        """Drawdown should be calculated from the high watermark."""
        account.process_fill("order1", "XXBTZUSD", "buy", 0.1, 50000.0, fee=0)
        account.mark_to_market({"XXBTZUSD": 60000.0})  # equity = 11000
        account.mark_to_market({"XXBTZUSD": 40000.0})  # equity = 9000

        # High watermark was 11000, current equity is 9000
        # Drawdown: 1 - 9000/11000 = 0.1818
        assert account.max_drawdown > 0.15

    def test_transaction_history(self, account):
        """Each fill should be recorded in the transaction history."""
        account.process_fill("order1", "XXBTZUSD", "buy", 0.1, 50000.0, fee=13.0)
        account.process_fill("order2", "XXBTZUSD", "sell", 0.1, 55000.0, fee=14.3)

        assert len(account.transactions) == 2
        assert account.transactions[0].side == "buy"
        assert account.transactions[1].side == "sell"

    def test_reset(self, account):
        """Reset should restore initial state."""
        account.process_fill("order1", "XXBTZUSD", "buy", 0.1, 50000.0, fee=0)
        account.reset()

        assert account.cash_balance == 10_000.0
        assert len(account.positions) == 0
        assert len(account.transactions) == 0
        assert account.total_realized_pnl == 0.0

    def test_summary(self, account):
        """get_summary should return a well-structured dict."""
        account.process_fill("order1", "XXBTZUSD", "buy", 0.1, 50000.0, fee=13.0)
        summary = account.get_summary()

        assert "cash_balance" in summary
        assert "equity" in summary
        assert "total_realized_pnl" in summary
        assert "open_positions" in summary
        assert "XXBTZUSD" in summary["open_positions"]


# ══════════════════════════════════════════════════════════════
# PAPER ORDER BOOK
# ══════════════════════════════════════════════════════════════

class TestPaperOrderBook:

    def test_submit_order(self, order_book):
        """Submitting an order should store it in the book."""
        order = order_book.submit_order(
            symbol="XXBTZUSD", side="buy",
            order_type=OrderType.LIMIT, quantity=0.1, price=50000.0,
        )
        assert order.status == OrderStatus.OPEN
        assert order.symbol == "XXBTZUSD"
        assert order.quantity == 0.1

    def test_invalid_side_raises(self, order_book):
        """Invalid side should raise ValueError."""
        with pytest.raises(ValueError, match="Side must be"):
            order_book.submit_order(
                symbol="XXBTZUSD", side="hold",
                order_type=OrderType.LIMIT, quantity=0.1, price=50000.0,
            )

    def test_zero_quantity_raises(self, order_book):
        """Zero quantity should raise ValueError."""
        with pytest.raises(ValueError, match="Quantity must be positive"):
            order_book.submit_order(
                symbol="XXBTZUSD", side="buy",
                order_type=OrderType.LIMIT, quantity=0, price=50000.0,
            )

    def test_limit_without_price_raises(self, order_book):
        """Limit order without price should raise ValueError."""
        with pytest.raises(ValueError, match="Limit orders require a price"):
            order_book.submit_order(
                symbol="XXBTZUSD", side="buy",
                order_type=OrderType.LIMIT, quantity=0.1,
            )

    def test_cancel_order(self, order_book):
        """Cancelling an open order should work."""
        order = order_book.submit_order(
            symbol="XXBTZUSD", side="buy",
            order_type=OrderType.LIMIT, quantity=0.1, price=50000.0,
        )
        result = order_book.cancel_order(order.order_id)
        assert result is True
        assert order.status == OrderStatus.CANCELLED

    def test_cancel_filled_order_fails(self, order_book):
        """Cannot cancel an already-filled order."""
        order = order_book.submit_order(
            symbol="XXBTZUSD", side="buy",
            order_type=OrderType.LIMIT, quantity=0.1, price=50000.0,
        )
        order.add_fill(50000.0, 0.1)  # manually fill it
        result = order_book.cancel_order(order.order_id)
        assert result is False

    def test_edit_order(self, order_book):
        """Editing an order should update its price and quantity."""
        order = order_book.submit_order(
            symbol="XXBTZUSD", side="buy",
            order_type=OrderType.LIMIT, quantity=0.1, price=50000.0,
        )
        edited = order_book.edit_order(order.order_id, new_price=49000.0)
        assert edited.price == 49000.0

    def test_get_open_orders(self, order_book):
        """get_open_orders should return only active orders."""
        order_book.submit_order(
            symbol="XXBTZUSD", side="buy",
            order_type=OrderType.LIMIT, quantity=0.1, price=50000.0,
        )
        cancelled = order_book.submit_order(
            symbol="XETHZUSD", side="sell",
            order_type=OrderType.LIMIT, quantity=1.0, price=3000.0,
        )
        order_book.cancel_order(cancelled.order_id)

        open_orders = order_book.get_open_orders()
        assert len(open_orders) == 1
        assert open_orders[0].symbol == "XXBTZUSD"

    def test_has_open_orders(self, order_book):
        """has_open_orders should reflect order state correctly."""
        assert order_book.has_open_orders() is False

        order_book.submit_order(
            symbol="XXBTZUSD", side="buy",
            order_type=OrderType.LIMIT, quantity=0.1, price=50000.0,
        )
        assert order_book.has_open_orders() is True

    def test_filter_by_symbol(self, order_book):
        """get_open_orders should filter by symbol when specified."""
        order_book.submit_order("XXBTZUSD", "buy", OrderType.LIMIT, 0.1, 50000.0)
        order_book.submit_order("XETHZUSD", "buy", OrderType.LIMIT, 1.0, 3000.0)

        btc_orders = order_book.get_open_orders(symbol="XXBTZUSD")
        assert len(btc_orders) == 1


# ══════════════════════════════════════════════════════════════
# EXECUTION ENGINE
# ══════════════════════════════════════════════════════════════

class TestExecutionEngine:

    def test_market_order_fills_immediately(self, engine, order_book, account):
        """Market order should fill on the next price update."""
        order_book.submit_order(
            symbol="XXBTZUSD", side="buy",
            order_type=OrderType.MARKET, quantity=0.1,
        )
        filled = engine.on_price_update("XXBTZUSD", 50000.0)

        assert len(filled) == 1
        assert filled[0].status == OrderStatus.FILLED

    def test_limit_buy_fills_at_or_below(self, engine, order_book, account):
        """Limit buy should fill when market price <= limit price."""
        order_book.submit_order(
            symbol="XXBTZUSD", side="buy",
            order_type=OrderType.LIMIT, quantity=0.1, price=50000.0,
        )
        # Price is above limit -- should NOT fill
        filled = engine.on_price_update("XXBTZUSD", 51000.0)
        assert len(filled) == 0

        # Price drops to limit -- should fill
        filled = engine.on_price_update("XXBTZUSD", 49000.0)
        assert len(filled) == 1

    def test_limit_sell_fills_at_or_above(self, engine, order_book, account):
        """Limit sell should fill when market price >= limit price."""
        # First buy something
        account.process_fill("setup", "XXBTZUSD", "buy", 0.1, 50000.0, fee=0)

        order_book.submit_order(
            symbol="XXBTZUSD", side="sell",
            order_type=OrderType.LIMIT, quantity=0.1, price=55000.0,
        )
        # Price is below limit -- should NOT fill
        filled = engine.on_price_update("XXBTZUSD", 54000.0)
        assert len(filled) == 0

        # Price rises above limit -- should fill
        filled = engine.on_price_update("XXBTZUSD", 56000.0)
        assert len(filled) == 1

    def test_slippage_applied(self, order_book, account, event_bus):
        """With deterministic slippage, buy price should be higher."""
        config = ExecutionConfig(
            slippage_bps=100.0,  # 1% slippage (large for testing)
            spread_bps=0.0,
            fee_rate=0.0,
            deterministic=True,
        )
        engine = PaperExecutionEngine(order_book, account, event_bus, config)

        order_book.submit_order(
            symbol="XXBTZUSD", side="buy",
            order_type=OrderType.MARKET, quantity=0.1,
        )
        engine.on_price_update("XXBTZUSD", 50000.0)

        # With 1% deterministic slippage on buy, fill price = 50000 * 1.01 = 50500
        filled_order = order_book.get_filled_orders()[0]
        assert filled_order.avg_fill_price > 50000.0

    def test_fees_deducted(self, engine, order_book, account):
        """Trading fees should be deducted from the account."""
        initial_cash = account.cash_balance
        order_book.submit_order(
            symbol="XXBTZUSD", side="buy",
            order_type=OrderType.MARKET, quantity=0.1,
        )
        engine.on_price_update("XXBTZUSD", 50000.0)

        # Cash should be reduced by cost + fee
        # Fee = price * qty * fee_rate (maker for limit, taker for market)
        assert account.cash_balance < initial_cash - 5000.0

    def test_candle_processing(self, engine, order_book, account):
        """process_candle should fill limit orders within candle range."""
        order_book.submit_order(
            symbol="XXBTZUSD", side="buy",
            order_type=OrderType.LIMIT, quantity=0.1, price=48000.0,
        )
        # Candle with low touching the limit price
        filled = engine.process_candle(
            "XXBTZUSD",
            open_price=50000.0,
            high=51000.0,
            low=47500.0,
            close=49000.0,
        )
        assert len(filled) == 1

    def test_candle_no_fill_outside_range(self, engine, order_book, account):
        """Limit orders should NOT fill if candle doesn't reach the price."""
        order_book.submit_order(
            symbol="XXBTZUSD", side="buy",
            order_type=OrderType.LIMIT, quantity=0.1, price=45000.0,
        )
        # Candle never goes below 47000
        filled = engine.process_candle(
            "XXBTZUSD",
            open_price=50000.0,
            high=51000.0,
            low=47000.0,
            close=49000.0,
        )
        assert len(filled) == 0

    def test_insufficient_balance_reduces_quantity(self, engine, order_book, account):
        """A buy order exceeding cash should be partially filled or rejected."""
        order_book.submit_order(
            symbol="XXBTZUSD", side="buy",
            order_type=OrderType.MARKET, quantity=1.0,  # 1 BTC at 50k = $50k > $10k
        )
        engine.on_price_update("XXBTZUSD", 50000.0)

        orders = list(order_book.get_all_orders().values())
        # Order should be rejected, partially filled (reduced qty), or fully filled
        assert orders[0].status in (
            OrderStatus.REJECTED,
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
        )
        # We should not have negative cash
        assert account.cash_balance >= 0
        # If partially filled, the filled amount should be less than requested
        if orders[0].status == OrderStatus.PARTIALLY_FILLED:
            assert orders[0].filled_quantity < 1.0

    def test_spread_simulation(self, engine):
        """get_spread should return bid < mid < ask."""
        engine.on_price_update("XXBTZUSD", 50000.0)

        ask = engine.get_spread("XXBTZUSD", "buy")
        bid = engine.get_spread("XXBTZUSD", "sell")

        assert ask > 50000.0  # ask is above mid
        assert bid < 50000.0  # bid is below mid
        assert ask > bid      # ask > bid always


# ══════════════════════════════════════════════════════════════
# PAPER CLIENT (DROP-IN KRAKEN REPLACEMENT)
# ══════════════════════════════════════════════════════════════

class TestPaperClient:

    def test_initial_balance(self, paper_client):
        """get_account_balance should return initial balance."""
        assert paper_client.get_account_balance() == 10_000.0

    def test_add_order_returns_kraken_format(self, paper_client):
        """add_order should return a Kraken-format response."""
        paper_client.update_price("XXBTZUSD", 50000.0)
        result = paper_client.add_order("buy", "XXBTZUSD", 0.001, 50000.0)

        assert "error" in result
        assert "result" in result
        assert "txid" in result["result"]
        assert len(result["result"]["txid"]) == 1

    def test_buy_reduces_balance(self, paper_client):
        """A buy order should reduce the account balance."""
        paper_client.update_price("XXBTZUSD", 50000.0)
        paper_client.add_order("buy", "XXBTZUSD", 0.1, 50000.0)

        # Balance should be less than initial (cost of 0.1 BTC at 50k = $5000)
        assert paper_client.get_account_balance() < 10_000.0

    def test_get_extended_balance(self, paper_client):
        """After buying, get_extended_balance should show position."""
        paper_client.update_price("XXBTZUSD", 50000.0)
        paper_client.add_order("buy", "XXBTZUSD", 0.1, 50000.0)

        btc_held = paper_client.get_extended_balance("XXBTZUSD")
        assert btc_held == pytest.approx(0.1, abs=0.001)

    def test_sell_closes_position(self, paper_client):
        """Selling should reduce the position."""
        paper_client.update_price("XXBTZUSD", 50000.0)
        paper_client.add_order("buy", "XXBTZUSD", 0.1, 50000.0)
        paper_client.add_order("sell", "XXBTZUSD", 0.1, 50000.0)

        btc_held = paper_client.get_extended_balance("XXBTZUSD")
        assert btc_held == pytest.approx(0.0, abs=0.001)

    def test_any_open_orders_after_fill(self, paper_client):
        """After a filled order, any_open_orders should be False."""
        paper_client.update_price("XXBTZUSD", 50000.0)
        paper_client.add_order("buy", "XXBTZUSD", 0.1, 50000.0)

        # Order should have been filled immediately (price matches)
        assert paper_client.any_open_orders() is False

    def test_get_minimum_order_size(self, paper_client):
        """Should return correct minimum order sizes."""
        assert paper_client.get_minimum_order_size("XXBTZUSD") == 0.0001
        assert paper_client.get_minimum_order_size("XETHZUSD") == 0.01

    def test_get_recent_spreads(self, paper_client):
        """Should return simulated spread prices."""
        paper_client.update_price("XXBTZUSD", 50000.0)
        buy_price = paper_client.get_recent_spreads("XXBTZUSD", "buy")
        sell_price = paper_client.get_recent_spreads("XXBTZUSD", "sell")

        # With 0 spread config, should be close to 50000
        assert abs(buy_price - 50000.0) < 100.0
        assert abs(sell_price - 50000.0) < 100.0

    def test_get_nonce(self, paper_client):
        """Nonces should be unique strings."""
        n1 = paper_client.get_nonce()
        n2 = paper_client.get_nonce()
        assert isinstance(n1, str)
        assert n1 != n2

    def test_get_tradable_asset_pairs(self, paper_client):
        """Should return all configured trading pairs."""
        pairs = paper_client.get_tradable_asset_pairs()
        assert "XXBTZUSD" in pairs
        assert "XETHZUSD" in pairs
        assert len(pairs) >= 14

    def test_get_summary(self, paper_client):
        """get_summary should return a comprehensive dict."""
        paper_client.update_price("XXBTZUSD", 50000.0)
        paper_client.add_order("buy", "XXBTZUSD", 0.01, 50000.0)

        summary = paper_client.get_summary()
        assert "cash_balance" in summary
        assert "equity" in summary
        assert "total_realized_pnl" in summary
        assert "open_positions" in summary

    def test_edit_order(self, paper_client):
        """edit_order should update the order and return Kraken format."""
        paper_client.update_price("XXBTZUSD", 50000.0)
        # Place order at a price that won't fill
        result = paper_client.add_order("buy", "XXBTZUSD", 0.1, 40000.0)
        order_id = result["result"]["txid"][0]

        # Edit the order
        edited = paper_client.edit_order(order_id, "XXBTZUSD", 0.1, 42000.0)
        assert edited is not None
        assert "result" in edited

    def test_reset(self, paper_client):
        """Reset should restore initial state."""
        paper_client.update_price("XXBTZUSD", 50000.0)
        paper_client.add_order("buy", "XXBTZUSD", 0.01, 50000.0)
        paper_client.reset()

        assert paper_client.get_account_balance() == 10_000.0
        assert paper_client.get_extended_balance("XXBTZUSD") == 0.0

    def test_full_trade_cycle(self, paper_client):
        """Complete buy-then-sell cycle should track PnL correctly."""
        paper_client.update_price("XXBTZUSD", 50000.0)
        paper_client.add_order("buy", "XXBTZUSD", 0.1, 50000.0)

        # Price goes up
        paper_client.update_price("XXBTZUSD", 55000.0)
        paper_client.add_order("sell", "XXBTZUSD", 0.1, 55000.0)

        summary = paper_client.get_summary()
        # Should have made a profit
        assert summary["total_realized_pnl"] > 0
        # Balance should be higher than initial (minus fees)
        assert summary["equity"] > 10_000.0


# ══════════════════════════════════════════════════════════════
# TRADING MODE
# ══════════════════════════════════════════════════════════════

class TestTradingMode:

    def test_resolve_paper(self):
        """'paper' should resolve to PAPER mode."""
        mode = TradingMode.resolve("paper")
        assert mode == TradingMode.PAPER

    def test_resolve_backtest(self):
        """'backtest' should resolve to BACKTEST mode."""
        mode = TradingMode.resolve("backtest")
        assert mode == TradingMode.BACKTEST

    def test_resolve_live(self):
        """'live' should resolve to LIVE mode."""
        mode = TradingMode.resolve("live")
        assert mode == TradingMode.LIVE

    def test_resolve_case_insensitive(self):
        """Mode resolution should be case-insensitive."""
        assert TradingMode.resolve("PAPER") == TradingMode.PAPER
        assert TradingMode.resolve("Paper") == TradingMode.PAPER

    def test_resolve_invalid_raises(self):
        """Invalid mode string should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown trading mode"):
            TradingMode.resolve("yolo")

    def test_create_paper_client(self):
        """PAPER mode should create a PaperClient."""
        mode = TradingMode.PAPER
        client = mode.create_client(initial_balance=5000.0)
        assert isinstance(client, PaperClient)
        assert client.get_account_balance() == 5000.0

    def test_create_backtest_client_deterministic(self):
        """BACKTEST mode should create a deterministic PaperClient."""
        mode = TradingMode.BACKTEST
        client = mode.create_client()
        assert isinstance(client, PaperClient)
        assert client.execution_engine.config.deterministic is True

    def test_create_live_client_raises(self):
        """LIVE mode should raise (must use Kraken directly)."""
        mode = TradingMode.LIVE
        with pytest.raises(ValueError, match="Cannot create a simulated client"):
            mode.create_client()

    def test_is_simulated(self):
        """PAPER and BACKTEST should be simulated, LIVE should not."""
        assert TradingMode.PAPER.is_simulated is True
        assert TradingMode.BACKTEST.is_simulated is True
        assert TradingMode.LIVE.is_simulated is False


# ══════════════════════════════════════════════════════════════
# DATA FEED
# ══════════════════════════════════════════════════════════════

class TestReplayDataFeed:

    @pytest.fixture
    def replay_feed(self, sample_ohlcv_df):
        """Replay feed loaded with sample data."""
        return ReplayDataFeed(
            historical_data={"XXBTZUSD": sample_ohlcv_df},
            speed_multiplier=0.0,
        )

    def test_iterate_yields_all_candles(self, replay_feed, sample_ohlcv_df):
        """Iterating should yield one candle per row."""
        candles = list(replay_feed.iterate())
        assert len(candles) == len(sample_ohlcv_df)

    def test_candle_has_correct_fields(self, replay_feed):
        """Each candle should have OHLCV fields."""
        candle = next(replay_feed.iterate())
        assert hasattr(candle, "open")
        assert hasattr(candle, "high")
        assert hasattr(candle, "low")
        assert hasattr(candle, "close")
        assert hasattr(candle, "volume")
        assert candle.symbol == "XXBTZUSD"

    def test_latest_price_updates(self, replay_feed):
        """After iterating, get_latest_price should return the last close."""
        for candle in replay_feed.iterate():
            pass  # exhaust
        price = replay_feed.get_latest_price("XXBTZUSD")
        assert price is not None
        assert price > 0

    def test_reset(self, replay_feed):
        """Reset should allow re-iteration."""
        candles_first = list(replay_feed.iterate())
        replay_feed.reset()
        candles_second = list(replay_feed.iterate())
        assert len(candles_first) == len(candles_second)


# ══════════════════════════════════════════════════════════════
# INTEGRATION: PAPER CLIENT + TRADE CLASS
# ══════════════════════════════════════════════════════════════

class TestIntegration:
    """Test that PaperClient works with the existing Trade pipeline."""

    def test_paper_client_with_risk_handler(self, paper_client):
        """Risk_Handler should work with PaperClient as its client."""
        from core.trading.risk import Risk_Handler
        risk = Risk_Handler(
            client=paper_client,
            risk_percent=0.02,
            max_drawdown=0.15,
            max_open_trades=3,
        )
        assert risk.total_balance == 10_000.0

    def test_paper_client_update_balance(self, paper_client):
        """Risk_Handler.update_balance should read from PaperClient."""
        from core.trading.risk import Risk_Handler
        risk = Risk_Handler(
            client=paper_client,
            risk_percent=0.02,
            max_drawdown=0.15,
            max_open_trades=3,
        )
        # Simulate a buy that changes the balance
        paper_client.update_price("XXBTZUSD", 50000.0)
        paper_client.add_order("buy", "XXBTZUSD", 0.01, 50000.0)

        # update_balance should now read the new (lower) balance
        result = risk.update_balance()
        assert risk.total_balance < 10_000.0

    def test_backtest_replay_integration(self, sample_ohlcv_df):
        """Full backtest with replay feed and paper client."""
        config = ExecutionConfig(
            fee_rate=0.0026,
            slippage_bps=0.0,
            spread_bps=0.0,
            deterministic=True,
        )
        client = PaperClient(
            initial_balance=10_000.0,
            execution_config=config,
        )

        feed = ReplayDataFeed(
            historical_data={"XXBTZUSD": sample_ohlcv_df},
            speed_multiplier=0.0,
        )

        # Simple strategy: buy on candle 50, sell on candle 150
        bought = False
        for i, candle in enumerate(feed.iterate()):
            client.update_price("XXBTZUSD", candle.close)

            if i == 50 and not bought:
                client.add_order("buy", "XXBTZUSD", 0.1, candle.close)
                bought = True
            elif i == 150 and bought:
                client.add_order("sell", "XXBTZUSD", 0.1, candle.close)

        summary = client.get_summary()
        # Should have exactly 2 transactions (1 buy, 1 sell)
        assert summary["num_transactions"] == 2
        # Equity should be defined (might be profit or loss depending on data)
        assert summary["equity"] > 0
