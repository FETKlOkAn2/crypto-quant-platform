import datetime
import logging
import time

import core.db_manipulation as database_interaction

logger = logging.getLogger(__name__)

# Order management constants
MAX_ORDER_EDITS = 20          # Maximum edits before cancelling and resubmitting
ORDER_EDIT_INTERVAL = 0.25    # Seconds between order edits
API_TIMEOUT = 30              # Seconds before considering an API call failed


class Trade():
    """
    Encapsulates the logic for executing a single trade (buy / sell / monitor).

    Usage:
        trade = Trade(risk, strat_object, logbook, socketio=socketio)
        trade.execute()          # evaluates the latest signal and acts on it
        # or call individual methods:
        trade.buy()
        trade.sell()
        trade.monitor_trade()
    """

    def __init__(self, risk, strat_object, logbook, socketio=None, signals=None):
        self.risk = risk
        self.strat = strat_object
        self.logbook = logbook
        self.client = self.risk.client
        self.symbol = self.strat.symbol
        self.current_asset_price = float(self.strat.close.iloc[-1])
        self.socketio = socketio

        self.signals = signals if signals is not None else self.strat.signals

        # These are populated lazily by _prepare() on the first execute() call
        # so that constructing a Trade object is side-effect-free.
        self.volume_to_risk = None
        self.total_volume_owned = None
        self.stop_loss_price = None
        self.take_profit_price = None
        self._prepared = False

    # ------------------------------------------------------------------
    # Lazy initialisation — keeps __init__ free of API calls / mutations
    # ------------------------------------------------------------------
    def _prepare(self):
        """Fetch balances and compute the risk-based position size.

        Called once at the start of execute(). Separated from __init__ so
        that constructing a Trade object never triggers network I/O.
        """
        if self._prepared:
            return
        self.stop_loss_price = self.risk.stop_loss_for(self.current_asset_price)
        self.take_profit_price = self.risk.take_profit_for(self.current_asset_price)
        self.volume_to_risk = self.get_balance_to_risk()
        self.total_volume_owned = self.client.get_extended_balance(self.symbol)
        self._prepared = True

    def execute(self):
        """Evaluate the most recent signal and execute the appropriate action."""
        self._prepare()

        # Feed the latest price into the risk handler so volatility and
        # correlation estimates stay current. Safe no-op if unavailable.
        try:
            self.risk.update_price_history(self.symbol, self.current_asset_price)
        except Exception as e:  # pragma: no cover — defensive
            logger.debug("update_price_history failed for %s: %s", self.symbol, e)

        if self.signals[-1] == 1:
            # Pre-flight risk check: halt, circuit breaker, max trades,
            # hard correlation block.
            allowed, reason = self.risk.can_open_new_position(self.symbol)
            if not allowed:
                logger.warning("BUY %s blocked by risk: %s", self.symbol, reason)
                self._emit(f"BUY {self.symbol} blocked by risk: {reason}", "warning")
                return

            if not self.volume_to_risk or self.volume_to_risk <= 0:
                logger.info(
                    "BUY %s skipped — risk sizing returned no position", self.symbol
                )
                self._emit(
                    f"BUY {self.symbol} skipped — position size below the risk "
                    "threshold or the exchange minimum",
                    "warning",
                )
                return

            # Compare like with like: volume is in base units, so the cost of
            # the order is volume x price. The previous check compared a
            # dollar balance against a raw volume.
            account_balance = self.client.get_account_balance()
            order_cost = self.volume_to_risk * self.current_asset_price
            if account_balance <= order_cost:
                logger.warning(
                    "Insufficient balance for %s — need %.2f, have %.2f",
                    self.symbol, order_cost, account_balance,
                )
                self._emit(
                    f"Insufficient balance for {self.symbol}: order needs "
                    f"{order_cost:.2f}, balance is {account_balance:.2f}",
                    "error",
                )
                return

            self.buy()

        elif self.signals[-1] == -1:
            self.sell()

        else:
            self.monitor_trade()

    def buy(self):
        self._prepare()
        logger.info("BUY %s @ %.2f", self.symbol, self.current_asset_price)
        if self.socketio:
            self.socketio.emit('log_update', {
                "message": f"BUY {self.symbol} at price {self.current_asset_price:.2f}",
                "type": "buy",
                "timestamp": datetime.datetime.now().isoformat()
            })
        
        try:
            # Create buy order — use calculated volume, not doubled
            buy_order = self.client.add_order(
                type_of_order='buy',
                symbol=self.symbol,
                volume=self.volume_to_risk,
                price=self.current_asset_price
            )

            if self.socketio:
                self.socketio.emit('log_update', {
                    "message": f"Created buy order for {self.symbol}",
                    "type": "buy",
                    "timestamp": datetime.datetime.now().isoformat()
                })

            time.sleep(1)

            # Edit open orders until filled, with max edit limit
            edit_count = 0
            while self.client.any_open_orders() and edit_count < MAX_ORDER_EDITS:
                try:
                    if buy_order and 'result' in buy_order and 'txid' in buy_order['result']:
                        order_id = buy_order['result']['txid'][0]
                        current_price = self.client.get_recent_spreads(
                            symbol=self.symbol,
                            type_of_order='buy'
                        )

                        if self.socketio:
                            self.socketio.emit('log_update', {
                                "message": f"Editing buy order {order_id} with new price {current_price} (edit {edit_count + 1}/{MAX_ORDER_EDITS})",
                                "type": "buy",
                                "timestamp": datetime.datetime.now().isoformat()
                            })

                        buy_order = self.client.edit_order(
                            order_id=order_id,
                            symbol=self.symbol,
                            volume=self.volume_to_risk,
                            price=current_price,
                            side='buy'
                        )
                    else:
                        logger.error("Invalid buy_order structure or no txid: %s", buy_order)
                        break
                except Exception as e:
                    logger.error("Error while editing order: %s", e)
                    break
                edit_count += 1
                time.sleep(ORDER_EDIT_INTERVAL)

            if edit_count >= MAX_ORDER_EDITS and self.client.any_open_orders():
                logger.warning(
                    "Max order edits (%d) reached for %s buy — order may still be open",
                    MAX_ORDER_EDITS, self.symbol,
                )

            # Export trade details to the database
            if buy_order:
                # Register with the risk handler so the position counts
                # towards exposure limits and, critically, so monitor_trade()
                # has a stop-loss level to enforce. Without this the stop
                # price computed at entry is never checked again.
                try:
                    trade_id = self._order_id(buy_order) or f"{self.symbol}-{time.time():.0f}"
                    self.risk.register_trade(
                        trade_id=trade_id,
                        symbol=self.symbol,
                        entry_price=self.current_asset_price,
                        position_size=self.volume_to_risk,
                        stop_loss_price=self.stop_loss_price,
                        take_profit_price=self.take_profit_price,
                    )
                    logger.info(
                        "Registered %s: %.8f units @ %.2f, stop %.2f, target %s",
                        self.symbol, self.volume_to_risk, self.current_asset_price,
                        self.stop_loss_price or 0.0,
                        f"{self.take_profit_price:.2f}" if self.take_profit_price else "none",
                    )
                except Exception as e:
                    logger.error("Failed to register trade with risk handler: %s", e)

                try:
                    database_interaction.trade_export(
                        buy_order,
                        balance=self.client.get_account_balance()
                    )
                    
                    if self.socketio:
                        balance = self.client.get_account_balance()
                        self.socketio.emit('log_update', {
                            "message": f"Buy order completed for {self.symbol}. New balance: {balance}",
                            "type": "buy",
                            "timestamp": datetime.datetime.now().isoformat()
                        })
                        
                except Exception as e:
                    logger.error("Error while exporting trade: %s", e)
                    if self.socketio:
                        self.socketio.emit('log_update', {
                            "message": f"Error while exporting trade: {e}",
                            "type": "error",
                            "timestamp": datetime.datetime.now().isoformat()
                        })
            else:
                logger.warning("Buy order is None, skipping export.")
                if self.socketio:
                    self.socketio.emit('log_update', {
                        "message": "Buy order is None, skipping export.",
                        "type": "error",
                        "timestamp": datetime.datetime.now().isoformat()
                    })
        except Exception as e:
            logger.error("Error in buy method: %s", e)
            if self.socketio:
                self.socketio.emit('log_update', {
                    "message": f"Error in buy method: {e}",
                    "type": "error",
                    "timestamp": datetime.datetime.now().isoformat()
                })

    @staticmethod
    def _order_id(order):
        """Extract the exchange order id, or None if the shape is unexpected."""
        try:
            return order['result']['txid'][0]
        except (KeyError, IndexError, TypeError):
            return None

    def sell(self):
        self._prepare()
        logger.info("SELL %s @ %.2f", self.symbol, self.current_asset_price)
        if self.socketio:
            self.socketio.emit('log_update', {
                "message": f"SELL {self.symbol} at price {self.current_asset_price:.2f}",
                "type": "sell",
                "timestamp": datetime.datetime.now().isoformat()
            })
        
        try:
            sell_order = self.client.add_order(
                type_of_order='sell',
                symbol=self.symbol,
                volume=self.total_volume_owned,
                price=self.current_asset_price,
                pickle=True
            )
            
            if self.socketio:
                self.socketio.emit('log_update', {
                    "message": f"Created sell order for {self.symbol}",
                    "type": "sell",
                    "timestamp": datetime.datetime.now().isoformat()
                })
                
            time.sleep(1)

            edit_count = 0
            while self.client.any_open_orders() and edit_count < MAX_ORDER_EDITS:
                try:
                    order_id = sell_order['result']['txid'][0]
                    current_price = self.client.get_recent_spreads(
                        symbol=self.symbol,
                        type_of_order='sell'
                    )

                    if self.socketio:
                        self.socketio.emit('log_update', {
                            "message": f"Editing sell order {order_id} with new price {current_price} (edit {edit_count + 1}/{MAX_ORDER_EDITS})",
                            "type": "sell",
                            "timestamp": datetime.datetime.now().isoformat()
                        })

                    # total_volume_owned, not volume_to_risk. This amend
                    # exists to chase the price, not to resize the exit.
                    # volume_to_risk is a *fresh entry* size from
                    # Risk_Handler.calculate_position_size and has nothing to
                    # do with what is held: amending to it either sells more
                    # than the position (a 0.40 BTC exit became a 3.02 BTC
                    # sale in test) or, while the drawdown breaker is active
                    # and calculate_position_size returns 0, amends the exit
                    # to zero size and leaves the whole position with no exit
                    # at the exact moment risk control is supposed to act.
                    sell_order = self.client.edit_order(
                        order_id=order_id,
                        symbol=self.symbol,
                        volume=self.total_volume_owned,
                        price=current_price,
                        side='sell'
                    )
                except Exception as e:
                    if self.socketio:
                        self.socketio.emit('log_update', {
                            "message": f"Error editing sell order: {e}",
                            "type": "error",
                            "timestamp": datetime.datetime.now().isoformat()
                        })
                    break
                edit_count += 1
                time.sleep(ORDER_EDIT_INTERVAL)

            if edit_count >= MAX_ORDER_EDITS and self.client.any_open_orders():
                logger.warning(
                    "Max order edits (%d) reached for %s sell — order may still be open",
                    MAX_ORDER_EDITS, self.symbol,
                )
                
            database_interaction.trade_export(sell_order, balance=self.client.get_account_balance())

            # Release the position from the risk handler so it stops counting
            # against exposure limits and the correlation checks — but only
            # once the venue agrees the position is actually gone.
            #
            # Closing unconditionally books a full-size P/L for a sell that
            # may have filled partially or not at all, and deregisters the
            # stop-loss for whatever is still held. The leftover then shows up
            # in reconciliation as tracked=0 / actual>0, which classifies as
            # WARN and never halts, so the residual sits on the exchange with
            # no stop and no take-profit.
            open_id = self.risk.open_trade_for(self.symbol)
            if open_id is not None:
                residual = self._remaining_holding()
                if residual is not None and residual > self._dust_threshold():
                    logger.error(
                        "Not closing %s in the risk handler: %.8f still held "
                        "after the sell. The stop stays registered so the "
                        "residual keeps its exit.",
                        self.symbol, residual,
                    )
                else:
                    try:
                        pnl = self.risk.close_trade(open_id, self.current_asset_price)
                        logger.info("Closed %s at %.2f — P/L %.2f",
                                    self.symbol, self.current_asset_price, pnl)
                    except Exception as e:
                        logger.error("Failed to close trade in risk handler: %s", e)

            if self.socketio:
                balance = self.client.get_account_balance()
                self.socketio.emit('log_update', {
                    "message": f"Sell order completed for {self.symbol}. New balance: {balance}",
                    "type": "sell",
                    "timestamp": datetime.datetime.now().isoformat()
                })
                
        except Exception as e:
            logger.error("Error in sell method: %s", e)
            if self.socketio:
                self.socketio.emit('log_update', {
                    "message": f"Error in sell method: {e}",
                    "type": "error",
                    "timestamp": datetime.datetime.now().isoformat()
                })
        
    def monitor_trade(self):
        """Enforce stop-loss and take-profit on any open position.

        Called on every tick where the strategy emits no signal. This
        method was previously a stub, which meant a live position had no
        stop-loss enforcement of any kind: the risk handler recorded a
        stop price that nothing ever checked.

        Returns:
            str | None: ``"stop_loss"`` or ``"take_profit"`` if the
            position was closed, otherwise None.
        """
        self._prepare()

        trade_id = self.risk.open_trade_for(self.symbol)
        if trade_id is None:
            logger.debug("Monitoring %s @ %.2f (no open position)",
                         self.symbol, self.current_asset_price)
            return None

        reason = self.risk.exit_signal(trade_id, self.current_asset_price)
        if reason is None:
            logger.debug("Monitoring %s @ %.2f (position open, within bounds)",
                         self.symbol, self.current_asset_price)
            self._emit(
                f"Monitoring {self.symbol} at {self.current_asset_price:.2f}",
                "monitor",
            )
            return None

        logger.warning(
            "%s triggered for %s at %.2f — closing position",
            reason.replace("_", " ").upper(), self.symbol, self.current_asset_price,
        )
        self._emit(
            f"{reason.replace('_', ' ').title()} triggered for {self.symbol} "
            f"at {self.current_asset_price:.2f} — closing position",
            "sell" if reason == "take_profit" else "error",
        )

        # sell() closes the position in the risk handler on success.
        self.sell()
        return reason

    def _emit(self, message, log_type):
        """Send a log line to the frontend, if a socket is attached."""
        if not self.socketio:
            return
        try:
            self.socketio.emit('log_update', {
                "message": message,
                "type": log_type,
                "timestamp": datetime.datetime.now().isoformat(),
            })
        except Exception as exc:      # pragma: no cover - transport failure
            logger.debug("socket emit failed: %s", exc)

    def get_balance_to_risk(self):
        """Return the order volume for this trade, in units of the base asset.

        This used to return the exchange's *minimum* order size, which meant
        the entire risk framework — position sizing, volatility scaling,
        correlation penalties, drawdown reduction — was computed and then
        discarded, and every live order was for the smallest amount the venue
        would accept.

        The size now comes from ``Risk_Handler.calculate_position_size``, so
        that a loss at the stop is approximately ``risk_percent`` of the
        account.

        If the risk-based size falls below the exchange minimum, this returns
        0 and the trade is skipped. Rounding *up* to the minimum would breach
        the risk limit the sizing exists to enforce — the correct response to
        "this position is too small to be worth the risk" is not to trade.
        """
        # Callable independently of _prepare(), so derive the stop if needed.
        if self.stop_loss_price is None:
            self.stop_loss_price = self.risk.stop_loss_for(self.current_asset_price)

        size = self.risk.calculate_position_size(
            symbol=self.symbol,
            entry_price=self.current_asset_price,
            stop_loss_price=self.stop_loss_price,
        )

        minimum = self._exchange_minimum()
        if minimum and 0 < size < minimum:
            logger.warning(
                "Skipping %s: risk-based size %.8f is below the exchange "
                "minimum %.8f. Trading the minimum would exceed the configured "
                "%.1f%% risk per trade.",
                self.symbol, size, minimum, self.risk.risk_percent * 100,
            )
            return 0

        return size

    def _remaining_holding(self):
        """How much of *symbol* the venue still reports as held, or None.

        Returns None when the balance cannot be read. Callers treat that as
        "unknown", not as "zero" — deregistering a stop-loss because an API
        call failed is exactly the wrong direction to fail in.
        """
        try:
            return float(self.client.get_extended_balance(self.symbol))
        except Exception as exc:
            logger.error(
                "Could not read the remaining %s balance after the sell: %s. "
                "Treating the position as still open.", self.symbol, exc,
            )
            return None

    def _dust_threshold(self):
        """Below this, a residual is rounding, not a position.

        The venue minimum is the natural line: anything under it cannot be
        sold anyway, so holding it is not a risk the stop-loss can act on.
        """
        return self._exchange_minimum() or 0.0

    def _exchange_minimum(self):
        """Smallest order the venue will accept for this symbol."""
        # Hardcoded safety net so a failed API call doesn't crash the loop.
        _FALLBACK_MINIMUMS = {
            'XXBTZUSD': 0.00005,
            'XETHZUSD': 0.002,
            'XDGUSD': 30,
            'SHIBUSD': 200000,
            'AVAXUSD': 0.1,
            'BCHUSD': 0.01,
            'LINKUSD': 0.2,
            'UNIUSD': 0.5,
            'XLTCZUSD': 0.05,
            'XXLMZUSD': 40,
            'XETCZUSD': 0.3,
            'AAVEUSD': 0.03,
            'XTZUSD': 4,
            'COMPUSD': 0.1,
        }
        try:
            minimum = self.client.get_minimum_order_size(self.symbol)
            if minimum:
                return minimum
        except Exception as exc:
            logger.debug("get_minimum_order_size failed for %s: %s", self.symbol, exc)
        return _FALLBACK_MINIMUMS.get(self.symbol, 0)