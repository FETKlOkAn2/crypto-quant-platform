import logging
import math
import threading
from collections import deque
from datetime import datetime

logger = logging.getLogger(__name__)


class Risk_Handler:
    """
    Risk management framework for position sizing and drawdown protection.

    This is an extensible foundation — not a complete institutional risk system.
    Implement your own risk policies by subclassing or configuring the parameters.

    Halt mechanism
    --------------
    Trading can be paused at runtime without restarting the process:

        rh = Risk_Handler(initial_balance=10000)
        rh.halt("Unusual volatility detected")   # blocks all new trades
        rh.resume()                               # lifts the manual halt

    A halt is also triggered automatically when max_drawdown is breached
    (circuit breaker). Manual halts and the circuit breaker are independent
    — both must be clear for new trades to be allowed.

    Volatility-adjusted sizing
    --------------------------
    Feed latest prices per symbol via ``update_price_history(symbol, price)``.
    Once enough samples accumulate (``volatility_lookback``), positions are
    scaled by ``volatility_target / realized_volatility`` so that higher-vol
    symbols get smaller positions and lower-vol symbols get larger ones.
    The scaling factor is clamped to ``[0.25, 2.0]``.

    Correlation-based concentration limits
    --------------------------------------
    With ≥ ``correlation_lookback`` price samples for two symbols, pairwise
    correlation is computed on log returns. A new position's size is shrunk
    (and eventually blocked) when it would concentrate exposure in a basket
    already highly correlated with open positions — see
    ``correlation_concentration_penalty`` and ``can_open_new_position``.
    """

    def __init__(
        self,
        client=None,
        initial_balance=10_000.0,
        risk_percent=0.02,
        max_drawdown=0.15,
        max_open_trades=3,
        transaction_fee=0.001,
        slippage=0.0005,
        kelly_fraction=0.25,
        volatility_lookback=30,
        volatility_target=0.02,
        correlation_lookback=60,
        max_correlated_exposure=0.6,
        correlation_block_threshold=0.85,
        scale_in_threshold=0.02,
        stop_loss_pct=0.02,
        take_profit_pct=0.04,
    ):
        """
        Initialize the Risk Handler.

        Args:
            client:                      Trading client API connection.
            initial_balance:             Starting balance. Defaults to 10_000 for paper trading /
                                         backtesting. Pass explicitly in production to avoid surprises.
            risk_percent:                Fraction of account to risk per trade (default: 2%).
            max_drawdown:                Maximum allowed drawdown before reducing sizes (default: 15%).
            max_open_trades:             Maximum concurrent open trades (default: 3).
            transaction_fee:             Per-trade transaction fee (default: 0.1%).
            slippage:                    Estimated slippage per trade (default: 0.05%).
            kelly_fraction:              Fractional Kelly multiplier (default: 0.25).
            volatility_lookback:         Number of recent price samples used to estimate
                                         per-symbol realized volatility (default: 30).
            volatility_target:           Target per-period realized volatility — symbols
                                         with higher realized vol are shrunk toward this
                                         number, lower-vol symbols are scaled up
                                         (default: 0.02, i.e. 2%).
            correlation_lookback:        Minimum shared sample count required before a
                                         pairwise correlation is considered reliable
                                         (default: 60).
            max_correlated_exposure:     Soft threshold on the sum of absolute pairwise
                                         correlations between the candidate symbol and
                                         active positions — positions above this face a
                                         shrinking penalty (default: 0.6).
            correlation_block_threshold: Hard threshold; if any active position has
                                         |correlation| with the candidate above this,
                                         ``can_open_new_position`` returns False
                                         (default: 0.85).
            scale_in_threshold:          Fractional price move above the last entry
                                         at which a strategy running ``with_sizing``
                                         adds to an open position (default: 0.02,
                                         i.e. pyramid every +2%). This is a *price
                                         threshold*, not a position size.
            stop_loss_pct:               Fractional adverse move at which an open
                                         position is closed (default: 0.02, i.e. 2%
                                         below entry for a long). This is what makes
                                         position sizing meaningful — without a stop,
                                         "risk 2% per trade" has no defined loss.
            take_profit_pct:             Fractional favourable move at which a position
                                         is closed (default: 0.04). Set to 0 to disable.

        Raises:
            ValueError: If client is provided but returns a non-positive balance.
            ValueError: If initial_balance is explicitly set to a non-positive number.
        """
        self.client = client
        self.risk_percent = risk_percent
        self.max_drawdown = max_drawdown
        self.max_open_trades = max_open_trades
        self.transaction_fee = transaction_fee
        self.slippage = slippage
        self.kelly_fraction = kelly_fraction
        self.scale_in_threshold = float(scale_in_threshold)
        self.stop_loss_pct = float(stop_loss_pct)
        self.take_profit_pct = float(take_profit_pct)

        # Volatility / correlation parameters
        self.volatility_lookback = int(volatility_lookback)
        self.volatility_target = float(volatility_target)
        self.correlation_lookback = int(correlation_lookback)
        self.max_correlated_exposure = float(max_correlated_exposure)
        self.correlation_block_threshold = float(correlation_block_threshold)

        self.current_drawdown = 0.0
        self.active_trades = {}
        self.order_limits = {}
        self.strategy_params = {}

        # Price history per symbol → bounded deque of the last ``history_cap`` prices.
        # Cap = max(vol_lookback, corr_lookback) + buffer so one log can serve both.
        self._history_cap = max(self.volatility_lookback, self.correlation_lookback) + 1
        self.price_history: dict[str, deque] = {}

        # Runtime halt state
        self._halt_lock = threading.Lock()
        self._manual_halt = False
        self._halt_reason: str | None = None

        # --- Balance resolution ---
        # Client takes priority. initial_balance is used for backtesting/paper trading.
        if client is not None:
            fetched = self.client.get_account_balance()  # let exceptions propagate
            if fetched <= 0:
                raise ValueError(
                    f"Client returned non-positive balance ({fetched}). "
                    "Ensure the account is funded before initializing Risk_Handler."
                )
            self.total_balance = fetched
        else:
            if not isinstance(initial_balance, (int, float)) or initial_balance <= 0:
                raise ValueError(
                    f"initial_balance must be a positive number, got: {initial_balance!r}"
                )
            self.total_balance = float(initial_balance)

        self.initial_balance = self.total_balance
        self.balance_high_watermark = self.total_balance

        logging.info(
            "Risk Handler initialized — balance: %.2f, risk/trade: %.1f%%, max drawdown: %.1f%%",
            self.total_balance, self.risk_percent * 100, self.max_drawdown * 100,
        )
        if client is not None:
            logging.info("Client: %s", self.client.__class__.__name__)

    # ------------------------------------------------------------------
    # Runtime Halt
    # ------------------------------------------------------------------

    @property
    def is_halted(self) -> bool:
        """True if trading is blocked by either a manual halt or the circuit breaker."""
        return self._manual_halt or self.is_circuit_breaker_active

    @property
    def is_circuit_breaker_active(self) -> bool:
        """True if current drawdown has breached max_drawdown threshold."""
        return self.current_drawdown >= self.max_drawdown

    def halt(self, reason: str = "Manual halt") -> None:
        """
        Immediately block all new trades.

        Thread-safe. Can be called from a monitoring thread, webhook handler,
        or admin endpoint without restarting the process.

        Args:
            reason: Human-readable explanation stored in logs and halt_reason.
        """
        with self._halt_lock:
            self._manual_halt = True
            self._halt_reason = reason
        logger.warning("TRADING HALTED — %s", reason)

    def resume(self) -> None:
        """
        Lift a manual halt.

        Does NOT override the circuit breaker — if max_drawdown is still
        breached, new trades remain blocked until balance recovers.
        """
        with self._halt_lock:
            self._manual_halt = False
            self._halt_reason = None
        logger.info(
            "Manual halt lifted. Circuit breaker: %s",
            "ACTIVE" if self.is_circuit_breaker_active else "clear",
        )

    @property
    def halt_reason(self) -> str | None:
        """Returns the current halt reason, or None if not manually halted."""
        return self._halt_reason

    # ------------------------------------------------------------------
    # Volatility & Correlation Tracking
    # ------------------------------------------------------------------

    def update_price_history(self, symbol: str, price: float) -> None:
        """
        Record the latest market price for *symbol*.

        Feed this once per trading cycle for every symbol you track so that
        volatility and correlation estimates remain current. The history is
        a bounded deque — older samples are dropped automatically.

        Args:
            symbol: Trading pair symbol.
            price:  Latest observed price (close, mark, mid — caller's choice,
                    just be consistent).
        """
        if price is None or price <= 0 or not math.isfinite(float(price)):
            return
        hist = self.price_history.get(symbol)
        if hist is None:
            hist = deque(maxlen=self._history_cap)
            self.price_history[symbol] = hist
        hist.append(float(price))

    def _log_returns(self, symbol: str, lookback: int) -> list[float]:
        """Return up to *lookback* most recent log returns for *symbol*."""
        hist = self.price_history.get(symbol)
        if hist is None or len(hist) < 2:
            return []
        # We need lookback+1 prices to produce lookback returns
        prices = list(hist)[-(lookback + 1):]
        returns = []
        for a, b in zip(prices, prices[1:]):
            if a > 0 and b > 0:
                returns.append(math.log(b / a))
        return returns

    def get_volatility(self, symbol: str) -> float:
        """
        Realized volatility (stdev of log returns) for *symbol* over the
        configured ``volatility_lookback`` window.

        Returns ``0.0`` when there isn't enough history yet — callers should
        treat zero as "unknown" and skip any volatility-based adjustment.
        """
        returns = self._log_returns(symbol, self.volatility_lookback)
        if len(returns) < max(2, self.volatility_lookback // 2):
            return 0.0
        n = len(returns)
        mean = sum(returns) / n
        variance = sum((r - mean) ** 2 for r in returns) / (n - 1)
        return math.sqrt(variance)

    def volatility_scaling_factor(self, symbol: str) -> float:
        """
        Multiplicative size adjustment for *symbol* based on realized vol.

        Returns ``volatility_target / realized_vol`` clamped to ``[0.25, 2.0]``
        so a single bad sample can't push sizing into absurd territory.
        Returns ``1.0`` when volatility is unknown (insufficient history).
        """
        vol = self.get_volatility(symbol)
        if vol <= 0:
            return 1.0
        factor = self.volatility_target / vol
        return max(0.25, min(2.0, factor))

    def get_correlation(self, symbol_a: str, symbol_b: str) -> float:
        """
        Pearson correlation of log returns between *symbol_a* and *symbol_b*
        on their overlapping history.

        Returns ``0.0`` when either symbol lacks enough data or the
        overlap is shorter than ``correlation_lookback``.
        """
        if symbol_a == symbol_b:
            return 1.0
        ra = self._log_returns(symbol_a, self.correlation_lookback)
        rb = self._log_returns(symbol_b, self.correlation_lookback)
        n = min(len(ra), len(rb))
        if n < max(3, self.correlation_lookback // 2):
            return 0.0
        ra = ra[-n:]
        rb = rb[-n:]
        mean_a = sum(ra) / n
        mean_b = sum(rb) / n
        num = sum((a - mean_a) * (b - mean_b) for a, b in zip(ra, rb))
        den_a = math.sqrt(sum((a - mean_a) ** 2 for a in ra))
        den_b = math.sqrt(sum((b - mean_b) ** 2 for b in rb))
        if den_a == 0 or den_b == 0:
            return 0.0
        return num / (den_a * den_b)

    def correlation_concentration_penalty(self, symbol: str) -> float:
        """
        Multiplicative size penalty based on correlation with *active* trades.

        Formula:
            total = sum(|corr(symbol, open_symbol)|) over distinct open symbols
            penalty = 1.0                       if total <= max_correlated_exposure
                    = max_correlated_exposure / total    otherwise

        So a candidate highly correlated with existing positions is shrunk
        proportionally. Returns ``1.0`` when there are no other active
        positions or when correlations can't yet be computed.
        """
        active_symbols = {
            trade["symbol"]
            for tid, trade in self.active_trades.items()
            if trade.get("symbol") and trade["symbol"] != symbol
        }
        if not active_symbols:
            return 1.0
        total = 0.0
        for other in active_symbols:
            total += abs(self.get_correlation(symbol, other))
        if total <= self.max_correlated_exposure:
            return 1.0
        # Shrink so that effective correlated exposure lands at the threshold.
        return self.max_correlated_exposure / total

    def can_open_new_position(self, symbol: str) -> tuple[bool, str]:
        """
        Composite pre-flight check for opening a new position in *symbol*.

        Combines:
          - manual halt
          - circuit breaker (drawdown)
          - max open trades
          - hard correlation block (any active position with
            |corr| >= ``correlation_block_threshold``)

        Returns:
            (allowed, reason). *reason* is an empty string when allowed.
        """
        if self._manual_halt:
            return False, f"manual halt: {self._halt_reason}"
        if self.is_circuit_breaker_active:
            return False, (
                f"circuit breaker active (drawdown "
                f"{self.current_drawdown * 100:.2f}% >= max "
                f"{self.max_drawdown * 100:.2f}%)"
            )
        if len(self.active_trades) >= self.max_open_trades:
            return False, f"max open trades reached ({self.max_open_trades})"

        for tid, trade in self.active_trades.items():
            other = trade.get("symbol")
            if not other or other == symbol:
                continue
            corr = abs(self.get_correlation(symbol, other))
            if corr >= self.correlation_block_threshold:
                return False, (
                    f"correlation block: |corr({symbol}, {other})|={corr:.2f} "
                    f">= {self.correlation_block_threshold:.2f}"
                )
        return True, ""

    # ------------------------------------------------------------------
    # Position Sizing
    # ------------------------------------------------------------------

    def stop_loss_for(self, entry_price: float, side: str = "long") -> float:
        """Stop-loss price for a position entered at *entry_price*."""
        if entry_price <= 0:
            return 0.0
        if side == "short":
            return entry_price * (1 + self.stop_loss_pct)
        return entry_price * (1 - self.stop_loss_pct)

    def take_profit_for(self, entry_price: float, side: str = "long") -> float | None:
        """Take-profit price, or None when take-profit is disabled."""
        if entry_price <= 0 or self.take_profit_pct <= 0:
            return None
        if side == "short":
            return entry_price * (1 - self.take_profit_pct)
        return entry_price * (1 + self.take_profit_pct)

    def exit_signal(self, trade_id: str, current_price: float) -> str | None:
        """Whether an open trade should be closed at *current_price*.

        Returns ``"stop_loss"``, ``"take_profit"`` or None. This is the
        function a monitoring loop calls each tick; without it, position
        sizing is theatre, because the loss it sizes against never gets
        enforced.
        """
        trade = self.active_trades.get(trade_id)
        if not trade or current_price <= 0:
            return None

        stop = trade.get("stop_loss_price")
        target = trade.get("take_profit_price")

        if stop and current_price <= stop:
            return "stop_loss"
        if target and current_price >= target:
            return "take_profit"
        return None

    def open_trade_for(self, symbol: str) -> str | None:
        """Return the id of an open trade on *symbol*, if any."""
        for trade_id, trade in self.active_trades.items():
            if trade.get("symbol") == symbol:
                return trade_id
        return None

    @property
    def percent_to_size(self) -> float:
        """Deprecated alias for :attr:`scale_in_threshold`.

        The old name was used for two incompatible things — a price
        threshold for pyramiding, and a dollar position size — which is
        how it ended up defined as neither. Kept so external strategy
        code written against the old attribute keeps working.
        """
        return self.scale_in_threshold

    def entry_value(self, symbol: str | None = None) -> float:
        """Dollar value to allocate to a single new entry.

        This is the sizing figure the backtester and the live trader
        both consume: ``balance × risk_percent``, then scaled by the
        same drawdown, volatility and correlation adjustments that
        :meth:`calculate_position_size` applies.

        Returns 0.0 when trading is halted, so callers get "do not
        trade" through the same channel as "trade nothing".

        Args:
            symbol: Used for volatility and correlation adjustment.
                When None, only balance and drawdown are considered.

        Returns:
            Dollar value for one entry (never negative).
        """
        if self.is_halted:
            return 0.0
        if self.total_balance <= 0:
            return 0.0

        value = self.total_balance * self.risk_percent

        if self.current_drawdown > self.max_drawdown / 2:
            reduction = 1 - (self.current_drawdown / self.max_drawdown)
            value *= max(0.25, reduction)

        if symbol:
            value *= self.volatility_scaling_factor(symbol)
            value *= self.correlation_concentration_penalty(symbol)

        return max(0.0, value)

    def calculate_position_size(self, symbol, entry_price, stop_loss_price):
        """
        Calculate optimal position size based on risk parameters.

        Incorporates:
        - Manual halt check
        - Circuit breaker check (returns 0 if active)
        - Drawdown-based position reduction
        - Volatility-adjusted sizing (scales risk by target_vol / realized_vol)
        - Correlation concentration penalty (shrinks sizes highly correlated
          with already-open positions; blocks entirely above the hard
          ``correlation_block_threshold``)
        - Fee and slippage deduction
        - Exchange order-limit validation

        Args:
            symbol:           Trading pair symbol
            entry_price:      Planned entry price
            stop_loss_price:  Planned stop loss price

        Returns:
            float: Position size in **units of the base asset** (e.g. BTC),
            not dollars. This is the unit exchanges expect for order
            volume, the unit ``set_order_limits`` constrains, and the unit
            :meth:`close_trade` multiplies by a price delta to get P/L.
            Returns 0 if the trade should not be taken.
        """
        # Manual halt check
        if self._manual_halt:
            logger.warning(
                "New trade blocked — manual halt active: %s", self._halt_reason
            )
            return 0

        # Circuit breaker
        if self.is_circuit_breaker_active:
            logger.warning(
                "Circuit breaker ACTIVE (drawdown %.2f%% >= max %.2f%%) — blocking new trade",
                self.current_drawdown * 100, self.max_drawdown * 100,
            )
            return 0

        if not entry_price or not stop_loss_price:
            logger.warning(
                "Position sizing needs both an entry price (%r) and a stop-loss "
                "price (%r)", entry_price, stop_loss_price,
            )
            return 0
        if entry_price <= 0 or stop_loss_price <= 0:
            logger.warning("Invalid prices provided for position sizing")
            return 0

        if self.total_balance <= 0:
            logger.warning("No balance available for position sizing")
            return 0

        # Hard correlation block before we compute anything further
        for tid, trade in self.active_trades.items():
            other = trade.get("symbol")
            if not other or other == symbol:
                continue
            corr = abs(self.get_correlation(symbol, other))
            if corr >= self.correlation_block_threshold:
                logger.warning(
                    "New trade blocked — |corr(%s, %s)|=%.2f >= %.2f",
                    symbol, other, corr, self.correlation_block_threshold,
                )
                return 0

        # Calculate risk amount based on current balance
        risk_amount = self.total_balance * self.risk_percent

        # Apply drawdown protection (gradual reduction)
        if self.current_drawdown > self.max_drawdown / 2:
            reduction_factor = 1 - (self.current_drawdown / self.max_drawdown)
            risk_amount *= max(0.25, reduction_factor)
            logger.info(
                "Reducing position size due to drawdown of %.2f%% (factor: %.2f)",
                self.current_drawdown * 100, reduction_factor,
            )

        # Volatility-adjusted sizing — quieter symbols scale up, louder shrink
        vol_factor = self.volatility_scaling_factor(symbol)
        if vol_factor != 1.0:
            risk_amount *= vol_factor
            logger.info(
                "Volatility scaling for %s: factor=%.2f (realized vol=%.4f, target=%.4f)",
                symbol, vol_factor, self.get_volatility(symbol), self.volatility_target,
            )

        # Correlation concentration penalty — multi-asset diversification
        corr_factor = self.correlation_concentration_penalty(symbol)
        if corr_factor != 1.0:
            risk_amount *= corr_factor
            logger.info(
                "Correlation penalty for %s: factor=%.2f (max_correlated_exposure=%.2f)",
                symbol, corr_factor, self.max_correlated_exposure,
            )

        # Dollars lost per unit held if the stop is hit. Keeping this in
        # price terms (rather than as a fraction of entry) is what makes
        # the result come out in base units: dollars ÷ dollars-per-unit.
        risk_per_unit = abs(entry_price - stop_loss_price)
        if risk_per_unit <= 0:
            logger.warning("Stop loss is at the entry price — no risk per unit")
            return 0

        position_size = risk_amount / risk_per_unit

        # Deduct transaction costs (round trip: entry + exit)
        round_trip_cost = 2 * (self.transaction_fee + self.slippage)
        position_size *= (1 - round_trip_cost)

        # Apply exchange order limits if available
        if symbol in self.order_limits:
            min_size = self.order_limits[symbol].get("min_size", 0)
            max_size = self.order_limits[symbol].get("max_size", float("inf"))
            step_size = self.order_limits[symbol].get("step_size", 0.00001)

            position_size = round(position_size / step_size) * step_size
            position_size = max(min_size, min(position_size, max_size))

        # Apply maximum open trades limit
        if len(self.active_trades) >= self.max_open_trades:
            logger.warning("Maximum open trades limit reached (%d)", self.max_open_trades)
            return 0

        return position_size

    def calculate_kelly_position_size(self, win_rate, avg_win, avg_loss):
        """
        Calculate position size using the Kelly Criterion.

        Uses fractional Kelly (kelly_fraction) to reduce volatility.
        Result is clamped to [MIN_POSITION_PCT, MAX_POSITION_PCT] of balance.

        Args:
            win_rate: Historical win rate (0.0 to 1.0)
            avg_win:  Average winning trade return (positive)
            avg_loss: Average losing trade return (positive, absolute value)

        Returns:
            float: Dollar amount to risk on the trade
        """
        MAX_POSITION_PCT = 0.10  # Never risk more than 10% of account
        MIN_POSITION_PCT = 0.01  # Don't bother with less than 1%

        if avg_loss <= 0 or avg_win <= 0 or not 0 < win_rate < 1:
            logger.warning(
                "Invalid Kelly inputs: win_rate=%.2f, avg_win=%.4f, avg_loss=%.4f",
                win_rate, avg_win, avg_loss,
            )
            return self.total_balance * MIN_POSITION_PCT

        # Kelly formula: f* = (p * b - q) / b
        # where p = win_rate, q = 1 - p, b = avg_win / avg_loss
        b = avg_win / avg_loss
        kelly_full = win_rate - ((1 - win_rate) / b)

        # Fractional Kelly for safety
        kelly_fraction = kelly_full * self.kelly_fraction

        # Clamp to reasonable bounds
        position_pct = max(MIN_POSITION_PCT, min(kelly_fraction, MAX_POSITION_PCT))

        position_dollars = position_pct * self.total_balance
        logger.info(
            "Kelly sizing: full=%.4f, fractional=%.4f, position=%.2f (%.1f%% of balance)",
            kelly_full, kelly_fraction, position_dollars, position_pct * 100,
        )
        return position_dollars

    # ------------------------------------------------------------------
    # Balance Management
    # ------------------------------------------------------------------

    def update_balance(self, new_balance=None):
        """
        Update account balance and recalculate drawdown.

        Args:
            new_balance: New balance value, or None to fetch from client.

        Returns:
            bool: True if max drawdown has been exceeded (circuit breaker active).
        """
        previous_balance = self.total_balance

        if new_balance is not None:
            self.total_balance = new_balance
        elif self.client is not None:
            try:
                self.total_balance = self.client.get_account_balance()
            except Exception as e:
                logger.error("Error updating balance: %s", e)
                return self.is_circuit_breaker_active

        # Update high watermark
        if self.total_balance > self.balance_high_watermark:
            self.balance_high_watermark = self.total_balance

        # Calculate current drawdown
        if self.balance_high_watermark > 0:
            self.current_drawdown = 1 - (self.total_balance / self.balance_high_watermark)
        else:
            self.current_drawdown = 0.0

        logger.info("Balance updated: %s -> %s", previous_balance, self.total_balance)
        logger.info("Current drawdown: %.2f%%", self.current_drawdown * 100)

        if self.is_circuit_breaker_active:
            logger.warning(
                "CIRCUIT BREAKER ACTIVE — drawdown %.2f%% >= max %.2f%%. "
                "No new trades will be opened.",
                self.current_drawdown * 100, self.max_drawdown * 100,
            )
            return True
        return False

    # ------------------------------------------------------------------
    # Trade Registration
    # ------------------------------------------------------------------

    def register_trade(self, trade_id, symbol, entry_price, position_size,
                       stop_loss_price, take_profit_price=None):
        """
        Register a new active trade.

        Args:
            trade_id:          Unique trade identifier
            symbol:            Trading pair symbol
            entry_price:       Entry price
            position_size:     Position size
            stop_loss_price:   Stop loss price
            take_profit_price: Take profit price (optional)
        """
        self.active_trades[trade_id] = {
            "symbol": symbol,
            "entry_time": datetime.now(),
            "entry_price": entry_price,
            "position_size": position_size,
            "stop_loss_price": stop_loss_price,
            "take_profit_price": take_profit_price,
            "risk_amount": self.total_balance * self.risk_percent,
        }
        logger.info("Trade registered: %s on %s with %s units", trade_id, symbol, position_size)

    def close_trade(self, trade_id, exit_price):
        """
        Close an active trade and calculate profit/loss.

        Args:
            trade_id:   Unique trade identifier
            exit_price: Exit price

        Returns:
            float: Profit/loss amount
        """
        if trade_id not in self.active_trades:
            logger.warning("Trade %s not found in active trades", trade_id)
            return 0

        trade = self.active_trades[trade_id]
        profit_loss = (exit_price - trade["entry_price"]) * trade["position_size"]

        logger.info("Trade closed: %s with P/L: %s", trade_id, profit_loss)
        del self.active_trades[trade_id]

        self.update_balance(self.total_balance + profit_loss)
        return profit_loss

    # ------------------------------------------------------------------
    # Exchange Order Limits
    # ------------------------------------------------------------------

    def set_order_limits(self, symbol, min_size, max_size, step_size):
        """
        Set exchange order-size constraints for *symbol*.

        Args:
            symbol:    Trading pair symbol (e.g. 'XXBTZUSD')
            min_size:  Minimum order size allowed by the exchange
            max_size:  Maximum order size allowed by the exchange
            step_size: Minimum size increment (lot step)
        """
        self.order_limits[symbol] = {
            "min_size": min_size,
            "max_size": max_size,
            "step_size": step_size,
        }
        logger.info(
            "Order limits for %s: min=%s, max=%s, step=%s",
            symbol, min_size, max_size, step_size,
        )

    # Backwards-compatible alias so existing callers still work.
    add_symbol_params = set_order_limits

    # ------------------------------------------------------------------
    # Exposure
    # ------------------------------------------------------------------

    def get_total_exposure(self):
        """
        Calculate total exposure across all active trades.

        Returns:
            float: Total exposure as percentage of account (0.0 to 1.0+)
        """
        if not self.active_trades or self.total_balance <= 0:
            return 0

        total_risk = sum(trade["risk_amount"] for trade in self.active_trades.values())
        return total_risk / self.total_balance