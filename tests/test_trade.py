"""
test_trade.py -- Tests for core/trading/trade.py (Trade class)
=====================================================================

WHY IS THIS IMPORTANT?
  The Trade class executes real trades -- buying and selling crypto.
  A bug here = loss of real money or incorrect orders.

HOW DO WE TEST?
  Trade depends on: risk handler, strategy object, logbook, client,
  database module, and optionally socketio.  WE MOCK THEM ALL.

  Key insight: Trade.__init__ has no side-effects (no API calls).
  API calls happen in _prepare() and execute().
  This makes testing the constructor trivial.

FIXTURES (from conftest.py):
  - mock_client: fake Kraken client
  - risk_handler: Risk_Handler with mock client
  - mock_strategy: fake strategy object
  - mock_logbook: fake LinkedList
  - mock_socketio: fake SocketIO

RUN:
  pytest tests/test_trade.py -v
=====================================================================
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from core.trading.trade import Trade

# ══════════════════════════════════════════════════════════════
# CONSTRUCTOR (__init__)
# ══════════════════════════════════════════════════════════════

class TestTradeInit:

    def test_no_side_effects(self, risk_handler, mock_strategy, mock_logbook, mock_client):
        """Creating a Trade object should NOT call any client methods."""
        # Reset call counters
        mock_client.reset_mock()

        trade = Trade(risk_handler, mock_strategy, mock_logbook)

        # Verify that the client was not called
        mock_client.get_extended_balance.assert_not_called()
        mock_client.get_minimum_order_size.assert_not_called()
        mock_client.add_order.assert_not_called()

    def test_reads_last_close_price(self, risk_handler, mock_strategy, mock_logbook):
        """current_asset_price should equal the last close price."""
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        expected = float(mock_strategy.close.iloc[-1])
        assert trade.current_asset_price == expected

    def test_uses_custom_signals(self, risk_handler, mock_strategy, mock_logbook):
        """If signals= is passed, those should be used."""
        custom_signals = np.array([0, 0, 1, -1])
        trade = Trade(risk_handler, mock_strategy, mock_logbook, signals=custom_signals)
        np.testing.assert_array_equal(trade.signals, custom_signals)

    def test_uses_strategy_signals_by_default(self, risk_handler, mock_strategy, mock_logbook):
        """Without signals=, strat.signals should be used."""
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        np.testing.assert_array_equal(trade.signals, mock_strategy.signals)

    def test_prepared_is_false(self, risk_handler, mock_strategy, mock_logbook):
        """_prepared should be False after __init__."""
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        assert trade._prepared is False


# ══════════════════════════════════════════════════════════════
# _PREPARE (lazy initialization)
# ══════════════════════════════════════════════════════════════

class TestPrepare:

    def _make_trade(self, risk_handler, mock_strategy, mock_logbook):
        """Helper method to create a Trade object."""
        return Trade(risk_handler, mock_strategy, mock_logbook)

    @patch("core.trading.trade.database_interaction")
    def test_calls_balance_methods(self, mock_db, risk_handler, mock_strategy,
                                    mock_logbook, mock_client):
        """_prepare() should call get_balance_to_risk() and get_extended_balance()."""
        trade = self._make_trade(risk_handler, mock_strategy, mock_logbook)
        trade._prepare()
        mock_client.get_extended_balance.assert_called_once_with(mock_strategy.symbol)

    @patch("core.trading.trade.database_interaction")
    def test_sets_prepared_flag(self, mock_db, risk_handler, mock_strategy, mock_logbook):
        """After _prepare(), _prepared should be True."""
        trade = self._make_trade(risk_handler, mock_strategy, mock_logbook)
        trade._prepare()
        assert trade._prepared is True

    @patch("core.trading.trade.database_interaction")
    def test_idempotent(self, mock_db, risk_handler, mock_strategy,
                        mock_logbook, mock_client):
        """Calling _prepare() twice should trigger API calls only once."""
        trade = self._make_trade(risk_handler, mock_strategy, mock_logbook)
        trade._prepare()
        trade._prepare()
        # get_extended_balance is called only in _prepare, so only 1x
        assert mock_client.get_extended_balance.call_count == 1


# ══════════════════════════════════════════════════════════════
# EXECUTE
# ══════════════════════════════════════════════════════════════

class TestExecute:

    @patch("core.trading.trade.database_interaction")
    @patch("core.trading.trade.time")
    def test_buy_signal_sufficient_balance(self, mock_time, mock_db,
                                            risk_handler, mock_strategy,
                                            mock_logbook, mock_client):
        """Signal=1 and sufficient balance -> buy() is called."""
        # Last signal = 1 (BUY)
        mock_strategy.signals = np.array([0, 0, 1])
        mock_client.get_account_balance.return_value = 10000.0
        mock_client.get_minimum_order_size.return_value = 0.0001

        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        trade.execute()

        # Verify that add_order was called (meaning buy() ran)
        mock_client.add_order.assert_called()

    @patch("core.trading.trade.database_interaction")
    @patch("core.trading.trade.time")
    def test_buy_signal_insufficient_balance(self, mock_time, mock_db,
                                              risk_handler, mock_strategy,
                                              mock_logbook, mock_client):
        """Signal=1 but insufficient balance -> buy() is NOT called."""
        mock_strategy.signals = np.array([0, 0, 1])
        # Balance is less than volume_to_risk
        mock_client.get_account_balance.return_value = 0.00001
        mock_client.get_minimum_order_size.return_value = 100

        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        trade.execute()

        # add_order should NOT be called
        mock_client.add_order.assert_not_called()

    @patch("core.trading.trade.database_interaction")
    @patch("core.trading.trade.time")
    def test_sell_signal(self, mock_time, mock_db, risk_handler,
                          mock_strategy, mock_logbook, mock_client):
        """Signal=-1 -> sell() is called."""
        mock_strategy.signals = np.array([0, 0, -1])
        mock_client.get_minimum_order_size.return_value = 0.0001

        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        trade.execute()

        # Verify that add_order was called with type='sell'
        mock_client.add_order.assert_called()
        call_args = mock_client.add_order.call_args
        assert call_args.kwargs.get('type_of_order') == 'sell' or \
               (call_args.args and call_args.args[0] == 'sell')

    @patch("core.trading.trade.database_interaction")
    def test_hold_signal(self, mock_db, risk_handler, mock_strategy,
                          mock_logbook, mock_client):
        """Signal=0 -> monitor_trade() is called (no trade)."""
        mock_strategy.signals = np.array([0, 0, 0])
        mock_client.get_minimum_order_size.return_value = 0.0001

        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        trade.execute()

        # add_order should NOT be called
        mock_client.add_order.assert_not_called()


# ══════════════════════════════════════════════════════════════
# BUY
# ══════════════════════════════════════════════════════════════

class TestBuy:

    @patch("core.trading.trade.database_interaction")
    @patch("core.trading.trade.time")
    def test_calls_add_order(self, mock_time, mock_db, risk_handler,
                              mock_strategy, mock_logbook, mock_client):
        """buy() should call client.add_order() with type='buy'."""
        mock_client.get_minimum_order_size.return_value = 0.0001
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        trade.buy()
        mock_client.add_order.assert_called()

    @patch("core.trading.trade.database_interaction")
    @patch("core.trading.trade.time")
    def test_exports_to_database(self, mock_time, mock_db, risk_handler,
                                  mock_strategy, mock_logbook, mock_client):
        """After an order, trade_export() should be called."""
        mock_client.get_minimum_order_size.return_value = 0.0001
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        trade.buy()
        mock_db.trade_export.assert_called()

    @patch("core.trading.trade.database_interaction")
    @patch("core.trading.trade.time")
    def test_handles_add_order_error(self, mock_time, mock_db, risk_handler,
                                      mock_strategy, mock_logbook, mock_client):
        """If add_order() throws an error, buy() should not crash."""
        mock_client.get_minimum_order_size.return_value = 0.0001
        mock_client.add_order.side_effect = Exception("API Error")
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        # Should not raise an exception
        trade.buy()


# ══════════════════════════════════════════════════════════════
# SELL
# ══════════════════════════════════════════════════════════════

class TestSell:

    @patch("core.trading.trade.database_interaction")
    @patch("core.trading.trade.time")
    def test_calls_add_order_sell(self, mock_time, mock_db, risk_handler,
                                   mock_strategy, mock_logbook, mock_client):
        """sell() should call client.add_order() with type='sell'."""
        mock_client.get_minimum_order_size.return_value = 0.0001
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        trade.sell()
        mock_client.add_order.assert_called()

    @patch("core.trading.trade.database_interaction")
    @patch("core.trading.trade.time")
    def test_uses_total_volume_owned(self, mock_time, mock_db, risk_handler,
                                      mock_strategy, mock_logbook, mock_client):
        """sell() should use total_volume_owned as volume."""
        mock_client.get_minimum_order_size.return_value = 0.0001
        mock_client.get_extended_balance.return_value = 1.5  # we own 1.5 BTC
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        trade.sell()

        call_args = mock_client.add_order.call_args
        # Volume should be 1.5 (total_volume_owned)
        assert call_args.kwargs.get('volume') == 1.5 or \
               (len(call_args.args) > 2 and call_args.args[2] == 1.5)

    @patch("core.trading.trade.database_interaction")
    @patch("core.trading.trade.time")
    def test_the_amend_reprices_the_exit_without_resizing_it(
            self, mock_time, mock_db, risk_handler, mock_strategy,
            mock_logbook, mock_client):
        """The amend loop must not swap the exit size for an entry size.

        It used to resend the order with volume_to_risk — a *fresh entry*
        size from calculate_position_size, unrelated to what is held. Against
        a real venue that sold a different quantity than the position: an
        end-to-end paper run turned a 0.40 BTC exit into a 3.02 BTC sale.
        """
        mock_client.get_minimum_order_size.return_value = 0.0001
        mock_client.get_extended_balance.return_value = 0.40
        # The order must still be resting for the amend loop to run at all.
        mock_client.any_open_orders.side_effect = [True, False, False, False]

        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        trade.sell()

        mock_client.edit_order.assert_called()
        placed = mock_client.add_order.call_args.kwargs.get("volume")
        amended = mock_client.edit_order.call_args.kwargs.get("volume")
        assert amended == placed == 0.40

    @patch("core.trading.trade.database_interaction")
    @patch("core.trading.trade.time")
    def test_the_amend_survives_an_active_circuit_breaker(
            self, mock_time, mock_db, risk_handler, mock_strategy,
            mock_logbook, mock_client):
        """The worst case of the same bug.

        A stop-loss is exactly what trips the drawdown breaker, and while it
        is active calculate_position_size returns 0. Amending to that figure
        set the resting exit to zero size and left the whole position on the
        exchange with no exit, at the moment risk control was supposed to act.
        """
        mock_client.get_minimum_order_size.return_value = 0.0001
        mock_client.get_extended_balance.return_value = 0.40
        mock_client.any_open_orders.side_effect = [True, False, False, False]

        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        trade.volume_to_risk = 0  # what an active breaker produces
        trade.sell()

        amended = mock_client.edit_order.call_args.kwargs.get("volume")
        assert amended == 0.40, "the exit was amended to a non-holding size"

    @patch("core.trading.trade.database_interaction")
    @patch("core.trading.trade.time")
    def test_a_residual_position_keeps_its_stop_registered(
            self, mock_time, mock_db, risk_handler, mock_strategy,
            mock_logbook, mock_client):
        """Do not deregister the stop while the venue still reports a holding.

        Closing unconditionally books a full-size P/L for a sell that may have
        filled partially, and drops the stop for whatever is still held. The
        leftover then reconciles as tracked=0 / actual>0, which is only a WARN
        and never halts — so it would sit there with no exit.
        """
        mock_client.get_minimum_order_size.return_value = 0.0001
        mock_client.get_extended_balance.return_value = 0.40

        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        risk_handler.register_trade(
            trade_id="OPEN-1", symbol=trade.symbol, entry_price=50000.0,
            position_size=0.40, stop_loss_price=49000.0,
            take_profit_price=52000.0,
        )
        assert risk_handler.open_trade_for(trade.symbol) == "OPEN-1"

        trade.sell()  # balance still reports 0.40 held afterwards

        assert risk_handler.open_trade_for(trade.symbol) == "OPEN-1", (
            "the trade was closed in the risk handler while the venue still "
            "reported the position as held"
        )


# ══════════════════════════════════════════════════════════════
# GET_BALANCE_TO_RISK
# ══════════════════════════════════════════════════════════════

class TestPositionSizing:
    """Order volume must come from the risk framework.

    This used to return the exchange's *minimum* order size, so every live
    order was for the smallest amount the venue would accept and the entire
    risk framework was computed and then discarded.
    """

    def test_size_comes_from_risk_not_the_exchange_minimum(
            self, risk_handler, mock_strategy, mock_logbook, mock_client):
        mock_client.get_minimum_order_size.return_value = 0.0001
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        size = trade.get_balance_to_risk()

        assert size != 0.0001, "still returning the exchange minimum"
        entry = trade.current_asset_price
        stop = risk_handler.stop_loss_for(entry)
        expected = risk_handler.calculate_position_size("XXBTZUSD", entry, stop)
        assert size == pytest.approx(expected)

    def test_loss_at_the_stop_matches_the_configured_risk(
            self, risk_handler, mock_strategy, mock_logbook, mock_client):
        """The property that makes sizing meaningful."""
        mock_client.get_minimum_order_size.return_value = 0.0
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        size = trade.get_balance_to_risk()

        entry = trade.current_asset_price
        loss = size * (entry - risk_handler.stop_loss_for(entry))
        target = risk_handler.total_balance * risk_handler.risk_percent
        assert loss == pytest.approx(target, rel=0.01)

    def test_skips_when_risk_size_is_below_the_exchange_minimum(
            self, risk_handler, mock_strategy, mock_logbook, mock_client):
        """Rounding up to the minimum would breach the risk limit, so the
        correct response is to not trade."""
        mock_client.get_minimum_order_size.return_value = 1_000_000.0
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        assert trade.get_balance_to_risk() == 0

    def test_returns_zero_when_trading_is_halted(
            self, risk_handler, mock_strategy, mock_logbook, mock_client):
        risk_handler.halt("test halt")
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        assert trade.get_balance_to_risk() == 0

    def test_returns_zero_when_the_circuit_breaker_is_active(
            self, risk_handler, mock_strategy, mock_logbook, mock_client):
        risk_handler.update_balance(12000)
        risk_handler.update_balance(10000)      # >15% drawdown
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        assert trade.get_balance_to_risk() == 0

    def test_falls_back_when_the_minimum_lookup_fails(
            self, risk_handler, mock_strategy, mock_logbook, mock_client):
        """A failed API call must not crash the trading loop."""
        mock_client.get_minimum_order_size.side_effect = Exception("API Error")
        mock_strategy.symbol = "XXBTZUSD"
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        assert trade._exchange_minimum() == 0.00005      # hardcoded BTC fallback
        assert trade.get_balance_to_risk() > 0

    def test_works_without_prepare_having_been_called(
            self, risk_handler, mock_strategy, mock_logbook, mock_client):
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        assert trade.stop_loss_price is None
        assert trade.get_balance_to_risk() > 0
        assert trade.stop_loss_price is not None


# ══════════════════════════════════════════════════════════════
# STOP-LOSS ENFORCEMENT
# ══════════════════════════════════════════════════════════════

class TestStopLossEnforcement:
    """monitor_trade() used to be an empty stub, so a live position had no
    stop-loss enforcement of any kind."""

    def _open_position(self, risk_handler, entry=30000.0):
        risk_handler.register_trade(
            trade_id="t1", symbol="XXBTZUSD", entry_price=entry,
            position_size=0.1,
            stop_loss_price=risk_handler.stop_loss_for(entry),
            take_profit_price=risk_handler.take_profit_for(entry),
        )

    def test_no_position_means_nothing_to_do(
            self, risk_handler, mock_strategy, mock_logbook):
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        assert trade.monitor_trade() is None

    def test_holds_while_price_is_inside_the_bounds(
            self, risk_handler, mock_strategy, mock_logbook):
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        self._open_position(risk_handler, entry=trade.current_asset_price)
        assert trade.monitor_trade() is None
        assert "t1" in risk_handler.active_trades

    def test_stop_loss_closes_the_position(
            self, risk_handler, mock_strategy, mock_logbook):
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        entry = trade.current_asset_price / 0.95        # price is now 5% below entry
        self._open_position(risk_handler, entry=entry)

        with patch.object(trade, "sell") as mock_sell:
            reason = trade.monitor_trade()

        assert reason == "stop_loss"
        mock_sell.assert_called_once()

    def test_take_profit_closes_the_position(
            self, risk_handler, mock_strategy, mock_logbook):
        trade = Trade(risk_handler, mock_strategy, mock_logbook)
        entry = trade.current_asset_price / 1.10        # price is now 10% above entry
        self._open_position(risk_handler, entry=entry)

        with patch.object(trade, "sell") as mock_sell:
            reason = trade.monitor_trade()

        assert reason == "take_profit"
        mock_sell.assert_called_once()

    def test_exit_signal_respects_a_disabled_take_profit(self, risk_handler):
        risk_handler.take_profit_pct = 0.0
        entry = 30000.0
        risk_handler.register_trade(
            "t1", "XXBTZUSD", entry, 0.1,
            stop_loss_price=risk_handler.stop_loss_for(entry),
            take_profit_price=risk_handler.take_profit_for(entry),
        )
        assert risk_handler.exit_signal("t1", entry * 5) is None
        assert risk_handler.exit_signal("t1", entry * 0.9) == "stop_loss"



# ══════════════════════════════════════════════════════════════
# LIVETRADER CLIENT RESOLUTION
# ══════════════════════════════════════════════════════════════

class TestLiveTraderClientResolution:
    """Paper mode must never construct a live exchange client.

    LiveTrader used to instantiate Kraken() unconditionally and swap in
    the paper client afterwards. By then Risk_Handler had already called
    the live API for an account balance, so starting paper trading
    without real Kraken credentials raised before the swap happened.
    """

    def _trader(self, mode, monkeypatch, tmp_path):
        monkeypatch.setenv("DATABASE_PATH", str(tmp_path))
        from core.trading.livetrader import LiveTrader

        with patch.object(LiveTrader, "_initialize_data_and_params"), \
             patch("core.trading.livetrader.Scanner"), \
             patch("core.trading.livetrader.DF_Manager"):
            return LiveTrader(MagicMock(), strategy_name="RSI", mode=mode)

    def test_paper_mode_never_builds_a_live_client(self, monkeypatch, tmp_path):
        with patch("core.trading.livetrader.Kraken") as mock_kraken:
            trader = self._trader("paper", monkeypatch, tmp_path)
        mock_kraken.assert_not_called()
        assert trader.client is not None

    def test_backtest_mode_never_builds_a_live_client(self, monkeypatch, tmp_path):
        with patch("core.trading.livetrader.Kraken") as mock_kraken:
            self._trader("backtest", monkeypatch, tmp_path)
        mock_kraken.assert_not_called()

    def test_live_mode_builds_the_exchange_client(self, monkeypatch, tmp_path):
        with patch("core.trading.livetrader.Kraken") as mock_kraken, \
             patch("core.trading.livetrader.Risk_Handler"):
            self._trader("live", monkeypatch, tmp_path)
        mock_kraken.assert_called_once()

    def test_defaults_to_paper_when_mode_is_unset(self, monkeypatch, tmp_path):
        monkeypatch.delenv("TRADING_MODE", raising=False)
        with patch("core.trading.livetrader.Kraken") as mock_kraken:
            trader = self._trader(None, monkeypatch, tmp_path)
        mock_kraken.assert_not_called()
        assert trader.mode == "paper"

    def test_paper_client_reports_the_configured_balance(self, monkeypatch, tmp_path):
        monkeypatch.setenv("PAPER_INITIAL_BALANCE", "25000")
        trader = self._trader("paper", monkeypatch, tmp_path)
        assert trader.risk.total_balance == pytest.approx(25000)

    def test_kraken_alias_still_points_at_the_client(self, monkeypatch, tmp_path):
        """Several call sites still say `.kraken`; keep them working."""
        trader = self._trader("paper", monkeypatch, tmp_path)
        assert trader.kraken is trader.client
