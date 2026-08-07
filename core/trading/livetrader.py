# mypy: disable-error-code=import-untyped
# pylint: disable=C0114
import asyncio
import datetime as dt
import logging
import os
import time
import traceback

import core.db_manipulation as database_interaction
from core.trading.log import LinkedList
from core.trading.reconciliation import Reconciler
from core.trading.risk import Risk_Handler
from core.trading.scanner import Scanner
from core.trading.trade import Trade
from core.utils.dataframe_manager import DF_Manager
from core.wrappers.base import check_conformance
from core.wrappers.kraken_wrapper import Kraken

logger = logging.getLogger(__name__)

# Default strategy used when none is specified.
_DEFAULT_STRATEGY_NAME = "RSI_ADX"

# Reconcile on the first cycle and every Nth thereafter. Each pass is a
# balance call per symbol, so this trades API budget against how long a
# mismatch can go unnoticed.
RECONCILE_EVERY_N_CYCLES = int(os.environ.get("RECONCILE_EVERY_N_CYCLES", "5"))


class LiveTrader:
    """
    LiveTrader class responsible for managing live trading operations,
    including data fetching, strategy execution, and communication with frontend.

    Strategy selection is dynamic: any strategy registered via
    ``@register_strategy`` (and therefore present in ``STRATEGY_MAP``)
    can be used.  The strategy is selected at construction via
    *strategy_name* (default ``RSI_ADX``).

    The exchange client is resolved at construction from *mode*, so a
    paper-mode trader never constructs a live exchange client. This used
    to instantiate ``Kraken()`` unconditionally and swap in the paper
    client afterwards — by which point ``Risk_Handler`` had already
    called the live API for an account balance, so paper trading could
    not start at all without real Kraken credentials.
    """

    def __init__(self, socketio, strategy_name=None, mode=None, client=None):
        """Initialize the LiveTrader with required components and connections.

        Args:
            socketio: The Flask-SocketIO instance for real-time updates.
            strategy_name: Name of the strategy class to use.  If *None*,
                falls back to ``RSI_ADX``.  Must be a key in the
                webapp's ``STRATEGY_MAP``.
            mode: ``"paper"``, ``"backtest"`` or ``"live"``.  Defaults to
                the ``TRADING_MODE`` environment variable, then ``"paper"``.
            client: Pre-built exchange client. Overrides *mode*; mainly
                for tests and for callers wiring their own venue.
        """
        self.socketio = socketio
        self.counter = 0
        self.running = True  # Single status flag for consistency
        self.trades = []
        self.graph_callback = None
        self.mode = (mode or os.environ.get("TRADING_MODE", "paper")).strip().lower()

        # ── Strategy discovery via the webapp registry ────────────
        self.strat_classes = {}
        self._load_strategy_classes()

        self.strategy_name = strategy_name or _DEFAULT_STRATEGY_NAME
        self._strategy_cls = self._resolve_strategy(self.strategy_name)

        # Initialize core components
        self._init_core_components(client=client)

        # Send initial connection message
        self.log("LiveTrader initialized and ready", "info")
        self.log(f"Using strategy: {self._strategy_cls.__name__}", "info")

        # Initialize data and parameters
        self._initialize_data_and_params()

    #-----------------
    # Initialization Methods
    #-----------------
    
    def _init_core_components(self, client=None):
        """Build the exchange client, risk handler and data plumbing.

        Only ``mode == "live"`` constructs a real exchange client, so a
        paper or backtest run needs no exchange credentials at all.
        """
        self.client = client or self._build_client()

        # An incomplete venue fails here, with a list of what is missing,
        # rather than part-way through a trading cycle with an AttributeError.
        check_conformance(self.client)

        # Kept as an alias: plenty of call sites still say `.kraken`.
        self.kraken = self.client

        self.risk = Risk_Handler(self.client)
        self.reconciler = Reconciler(client=self.client, risk=self.risk)
        self.last_reconciliation = None
        self.scanner = Scanner(client=self.client, socketio=self.socketio)
        self.df_manager = DF_Manager(self.scanner)
        self.scanner.assign_attribute(df_manager=self.df_manager)
        self.logbook = LinkedList()

    def _build_client(self):
        """Return the exchange client for the configured mode and venue."""
        if self.mode == "live":
            venue = os.environ.get("EXCHANGE", "kraken").strip().lower()
            self.log(
                f"LIVE MODE on {venue} — real orders will be placed", "warning"
            )
            if venue == "kraken":
                return Kraken(granularity=self.granularity_or_default())
            if venue == "coinbase":
                from core.wrappers.coinbase_execution import (
                    CoinbaseExecutionClient,
                )
                return CoinbaseExecutionClient(
                    granularity=self.granularity_or_default()
                )
            raise ValueError(
                f"Unknown EXCHANGE {venue!r}. Supported: kraken, coinbase. "
                "Add a venue by implementing core.wrappers.base.ExchangeClient."
            )

        from core.paper_trading.mode import TradingMode

        initial_balance = float(os.environ.get("PAPER_INITIAL_BALANCE", "10000"))
        resolved = TradingMode.resolve(self.mode)
        self.log(
            f"{resolved.value.upper()} mode — simulated fills, "
            f"starting balance {initial_balance:,.0f}",
            "info",
        )
        return resolved.create_client(initial_balance=initial_balance)

    def granularity_or_default(self) -> str:
        """Granularity for the exchange client.

        Read from the environment rather than the data manager, which does
        not exist yet when the client is constructed.
        """
        return os.environ.get("TRADING_GRANULARITY", "ONE_HOUR")

    def _initialize_data_and_params(self):
        """Initialize data and strategy parameters."""
        try:
            self.update_candle_data()
            self.load_strategy_params_for_strategy()
            self.log("Initial data loaded successfully", "info")
        except Exception as e:
            self.log(f"Error during initialization: {str(e)}", "error")
            self.log(traceback.format_exc(), "error")

    def _load_strategy_classes(self):
        """Populate ``self.strat_classes`` from the webapp strategy registry.

        Uses the ``STRATEGY_MAP`` built by ``backtest_service.discover_strategies()``
        which walks ``core/strategies/`` and finds every ``@register_strategy``-
        decorated class.  This replaces the previous ad-hoc ``os.walk`` +
        ``importlib.util`` approach and ensures LiveTrader and the webapp see
        exactly the same set of strategies.
        """
        try:
            from core.webapp.services.backtest_service import STRATEGY_MAP
            self.strat_classes = dict(STRATEGY_MAP)
            logger.info("LiveTrader loaded %d strategies from registry", len(self.strat_classes))
        except Exception as e:
            logger.warning("Could not load strategies from registry: %s", e)
            self.strat_classes = {}

    def _resolve_strategy(self, name):
        """Resolve a strategy class by name from ``self.strat_classes``.

        Args:
            name: Strategy class name (e.g. ``"RSI_ADX"``).

        Returns:
            The strategy class.

        Raises:
            ValueError: If the strategy cannot be resolved.
        """
        cls = self.strat_classes.get(name)
        if cls is not None:
            return cls

        # The default must always resolve, even if registry discovery failed.
        if name == _DEFAULT_STRATEGY_NAME:
            from core.strategies.double.rsi_adx import RSI_ADX
            return RSI_ADX

        available = sorted(self.strat_classes.keys()) if self.strat_classes else ["(none)"]
        raise ValueError(
            f"Unknown strategy '{name}'. Available: {', '.join(available)}"
        )

    #-----------------
    # Logging and Status Methods
    #-----------------
    
    def log(self, message, log_type="info"):
        """Log a message to the console and emit to the frontend."""
        print(f"[{log_type.upper()}] {message}")  # Console logging
        try:
            # Emit via socketio with namespace if needed
            self.socketio.emit('log_update', {
                "message": message,
                "type": log_type,
                "timestamp": dt.datetime.now().isoformat()
            })
        except Exception as e:
            print(f"Error emitting log: {e}")

    def get_status(self):
        """Return current trading status."""
        return {
            "running": self.running,
            "symbols": list(self.df_manager.dict_df.keys()) if hasattr(self, 'df_manager') and hasattr(self.df_manager, 'dict_df') else [],
            "counter": self.counter,
        }

    def stop(self):
        """Stop the trading loop."""
        self.running = False
        self.log("Live trading stopped", "info")
        self.socketio.emit('trading_status', {"status": "inactive"})

    #-----------------
    # Data Loading Methods
    #-----------------
    
    def load_strategy_params_for_strategy(self):
        """Load strategy parameters for each symbol.

        Uses ``self._strategy_cls`` (resolved at construction from the
        webapp strategy registry) instead of a hardcoded strategy class.
        """
        try:
            for symb in self.scanner.kraken_crypto:
                self.log(f"Loading parameters for {symb}", "info")
                try:
                    strat = self._strategy_cls(dict_df=None, risk_object=self.risk)
                    strat.symbol = symb
                    
                    params = database_interaction.get_best_params(
                        strat,
                        self.df_manager,
                        live_trading=True,
                        best_of_all_granularities=True,
                        minimum_trades=4
                    )
                    
                    self.log(f'Best params for {symb}: {params}', "info")
                    self.risk.strategy_params[symb] = params
                    self.df_manager.set_next_update(symb, initial=True)
                except Exception as e:
                    self.log(f"Error loading params for {symb}: {str(e)}", "error")
        except Exception as e:
            self.log(f"Error in load_strategy_params: {str(e)}", "error")

    def update_candle_data(self):
        """Update candle data for all cryptocurrencies."""
        try:
            self.log("Updating candle data, this may take a moment...", "info")
            
            # Create callback function for logging
            def send_log(message):
                self.log(message, "info")
            
            # Get candles with correct parameters
            self.scanner.coinbase.get_candles_for_db(
                self.scanner.coinbase_crypto,
                self.scanner.granularity,
                days=30,
                callback=send_log,
                socketio=self.socketio
            )
            
            self.log("Candle data updated successfully", "info")
        except Exception as e:
            self.log(f"Error updating candle data: {str(e)}", "error")
            self.log(traceback.format_exc(), "error")

    #-----------------
    # Trading Logic Methods
    #-----------------
    
    def process_symbol(self, symbol):
        """Process a single trading symbol with progress updates."""
        try:
            # Skip if not time to update
            if dt.datetime.now() <= self.df_manager.next_update_time.get(symbol, dt.datetime.now()):
                self.log(f"Skipping {symbol} - Next update at {self.df_manager.next_update_time.get(symbol, dt.datetime.now()).strftime('%H:%M:%S')}", "info")
                return False
            
            self.log(f"Processing {symbol}", "info")
            
            # Update data with progress tracking
            self._update_progress(symbol, 10, "Fetching data...")
            
            # Update data
            self.df_manager.data_for_live_trade(symbol=symbol, update=True)
            current_dict = {symbol: self.df_manager.dict_df[symbol]}
            
            self._update_progress(symbol, 30, "Processing strategy...")
            
            # Instantiate strategy (dynamically resolved from registry)
            strat = self._strategy_cls(current_dict, self.risk, with_sizing=True)
            
            self._update_progress(symbol, 50, "Calculating indicators...")
            
            # Use the parameters specific to this symbol
            params = self.risk.strategy_params.get(symbol, (14, 14, 20, 80))
            strat.custom_indicator(strat.close, *params)
            
            self._update_progress(symbol, 70, "Analyzing signals...")
            
            # Process signals and generate graph
            signal_type = self._process_signal(strat, symbol)
            
            self._update_progress(symbol, 90, "Executing trade...")
            
            # Execute trade logic
            self.log(f"Executing {signal_type.upper()} signal for {symbol} at {float(strat.close.iloc[-1]):.2f}", signal_type)
            
            trade = Trade(risk=self.risk, strat_object=strat, logbook=self.logbook)
            trade.execute()
            
            # Set next update time
            self.df_manager.set_next_update(symbol)
            next_update = self.df_manager.next_update_time[symbol].strftime("%H:%M:%S")
            
            self.log(f"Next update for {symbol} scheduled at {next_update}", "info")
            
            # Complete progress
            self._update_progress(symbol, 100, f"Complete. Next update: {next_update}")
            
            # Also emit trade status for other UI components
            self._emit_trade_status(symbol, signal_type, strat.close.iloc[-1], next_update)
            
            return True
            
        except Exception as e:
            self.log(f"Error processing {symbol}: {str(e)}", "error")
            self.log(traceback.format_exc(), "error")
            return False

    def _process_signal(self, strat, symbol):
        """Process signals and generate graph for a strategy."""
        # Get signal type (buy, sell, monitor)
        signal_type = "monitor"
        if hasattr(strat, 'signals') and len(strat.signals) > 0:
            if strat.signals[-1] == 1:
                signal_type = "buy"
            elif strat.signals[-1] == -1:
                signal_type = "sell"
        
        # Generate graph if callback exists
        if self.graph_callback:
            try:
                self._update_progress(symbol, 80, "Generating graph...")
                
                fig = strat.graph(self.graph_callback)
                self.log(f"Graph return value for {symbol}: {fig is not None}", "debug")
                
                # Send graph to frontend if available
                if fig:
                    try:
                        import base64

                        import plotly.io as pio
                        img_bytes = pio.to_image(fig, format="png")
                        graph_base64 = base64.b64encode(img_bytes).decode('utf-8')
                        self.socketio.emit('graph_update', {
                            'symbol': symbol,
                            'graph': graph_base64
                        })
                        
                        self.log(f"Generated graph for {symbol}", "info")
                        return signal_type  # Return the signal type here
                    except Exception as e:
                        self.log(f"Error generating graph for {symbol}: {str(e)}", "error")
            except Exception as e:
                self.log(f"Error in graph generation for {symbol}: {str(e)}", "error")
                
        return signal_type

    def reconcile(self):
        """Check tracked positions against the exchange.

        A critical mismatch halts the risk handler, which blocks new
        positions on the next signal. Never raises — a failure here must
        not take down the trading loop it exists to protect.
        """
        symbols = list(getattr(self.df_manager, "dict_df", {}).keys())
        report = self.reconciler.reconcile(extra_symbols=symbols)
        self.last_reconciliation = report

        if report.status == "critical":
            self.log(f"RECONCILIATION: {report.summary}", "error")
        elif report.status == "warn":
            self.log(f"Reconciliation: {report.summary}", "warning")
        else:
            self.log(f"Reconciliation: {report.summary}", "info")

        try:
            self.socketio.emit("reconciliation", report.as_dict())
        except Exception as exc:      # pragma: no cover - transport failure
            logger.debug("Could not emit reconciliation: %s", exc)

        return report

    def on_message(self):
        """Main trading logic executed on each cycle."""
        try:
            self.log(f"Trading cycle {self.counter} started", "info")
            self.socketio.emit('trading_status', {"status": "active"})

            # Reconcile before acting on any signal. Every risk check below
            # reasons about positions we believe we hold; if that belief is
            # wrong, acting on it makes things worse rather than better.
            if self.counter % RECONCILE_EVERY_N_CYCLES == 0:
                self.reconcile()

            # Create a list of symbols to avoid modification during iteration
            symbols = list(self.df_manager.dict_df.keys())
            
            for symbol in symbols:
                self.process_symbol(symbol)
                # Small delay between symbols to prevent rate limiting
                time.sleep(0.5)

            self.counter += 1
            self.log(f"Trading cycle {self.counter-1} completed", "info")
            
        except Exception as e:
            self.log(f"Error in trading cycle: {str(e)}", "error")
            self.log(traceback.format_exc(), "error")

    #-----------------
    # Async Methods
    #-----------------
    
    async def fetch_data_periodically(self):
        """Fetch data and execute trading logic periodically."""
        self.log("Starting periodic data fetching", "info")
        
        while self.running:
            try:
                start_time = time.time()
                
                # Execute trading logic
                self.on_message()
                
                # Calculate sleep time based on execution time
                execution_time = time.time() - start_time
                sleep_time = max(10, self.kraken.time_to_wait - execution_time)  # At least 10 seconds
                
                self.log(f"Execution time: {execution_time:.2f}s. Sleeping for {sleep_time:.2f}s", "info")
                
                # Send heartbeat during wait time
                self._emit_heartbeat(sleep_time)
                
                # Wait before next cycle
                await asyncio.sleep(sleep_time)
                
            except Exception as e:
                self.log(f"Error in fetch cycle: {str(e)}", "error")
                self.log(traceback.format_exc(), "error")
                await asyncio.sleep(30)  # Wait 30 seconds before retry after error
        
        self.log("Periodic data fetching stopped", "info")

    async def main(self, graph_callback=None):
        """Main entry point for LiveTrader."""
        try:
            # Set graph callback
            self.graph_callback = graph_callback or (lambda fig, strat: None)
            if graph_callback is None:
                self.log("Warning: graph_callback is None. Assigning a default placeholder.", "info")
                
            # Update trading status
            self.socketio.emit('trading_status', {"status": "active"})
            self.log("Live trading started", "monitor")
            
            # Start periodic data fetching
            await self.fetch_data_periodically()
            
        except Exception as e:
            self.log(f"Critical error in LiveTrader: {str(e)}", "error")
            self.log(traceback.format_exc(), "error")
            self.socketio.emit('trading_status', {"status": "inactive"})
            
    #-----------------
    # Helper Methods
    #-----------------
    
    def _update_progress(self, symbol, progress, eta):
        """Update progress for a symbol."""
        self.socketio.emit('progress_update', {
            'symbol': symbol,
            'progress': progress,
            'eta': eta
        })
    
    def _emit_trade_status(self, symbol, signal_type, price, next_update):
        """Emit trade status for UI components."""
        self.socketio.emit('trade_status', {
            'symbol': symbol,
            'action': signal_type.upper(),
            'price': float(price),
            'time': dt.datetime.now().isoformat(),
            'next_update': next_update
        })
        
    def _emit_heartbeat(self, sleep_time):
        """Emit heartbeat with next cycle information."""
        self.socketio.emit('heartbeat', {
            'timestamp': dt.datetime.now().isoformat(),
            'next_cycle': (dt.datetime.now() + dt.timedelta(seconds=sleep_time)).isoformat()
        })