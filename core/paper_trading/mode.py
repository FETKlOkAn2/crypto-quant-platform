"""
mode.py -- Trading mode switcher
=================================

WHAT DOES THIS DO?
  Provides a clean way to switch between LIVE, PAPER, and BACKTEST
  modes with minimal code changes.

  Instead of if/else blocks scattered everywhere, you call:
    mode = TradingMode.resolve("paper")
    client = mode.create_client(initial_balance=10000)

  The mode object knows how to create the right client, configure
  the right data feed, and set the right execution parameters.

USAGE IN YOUR MAIN LOOP:
  # In __main__.py or LiveTrader:
  mode = TradingMode.resolve(os.getenv("TRADING_MODE", "paper"))

  if mode == TradingMode.LIVE:
      client = Kraken(granularity="ONE_HOUR")
  elif mode == TradingMode.PAPER:
      client = PaperClient(initial_balance=10000)
  elif mode == TradingMode.BACKTEST:
      client = PaperClient(
          initial_balance=10000,
          execution_config=ExecutionConfig(deterministic=True),
      )

  # From here on, all code is identical regardless of mode:
  risk = Risk_Handler(client=client)
  trade = Trade(risk=risk, strat_object=strategy, logbook=logbook)
  trade.execute()

CONFIGURATION:
  Set the trading mode via environment variable:
    export TRADING_MODE=paper    # or "live" or "backtest"

  Or pass it directly:
    mode = TradingMode.resolve("paper")
"""

import enum
import logging
import os
from typing import Any, Dict, Optional

from core.paper_trading.client import PaperClient
from core.paper_trading.execution import ExecutionConfig

logger = logging.getLogger(__name__)


class TradingMode(enum.Enum):
    """The three supported trading modes."""

    LIVE = "live"
    PAPER = "paper"
    BACKTEST = "backtest"

    @classmethod
    def resolve(cls, mode_str: Optional[str] = None) -> "TradingMode":
        """Resolve a mode from a string or environment variable.

        Priority:
          1. Explicit mode_str argument
          2. TRADING_MODE environment variable
          3. Default to PAPER (safest default)

        Args:
            mode_str: "live", "paper", or "backtest" (case-insensitive).

        Returns:
            TradingMode enum value.

        Raises:
            ValueError: If the mode string is not recognized.
        """
        raw = mode_str or os.getenv("TRADING_MODE", "paper")
        raw = raw.strip().lower()

        try:
            return cls(raw)
        except ValueError:
            valid = [m.value for m in cls]
            raise ValueError(
                f"Unknown trading mode '{raw}'. Valid modes: {valid}"
            )

    def create_client(
        self,
        initial_balance: float = 10_000.0,
        granularity: str = "ONE_HOUR",
        execution_config: Optional[ExecutionConfig] = None,
        **kwargs: Any,
    ):
        """Create the appropriate client for this trading mode.

        For LIVE mode, this raises an error because you should
        create a Kraken client directly (it needs API keys).

        For PAPER mode, creates a PaperClient with realistic
        execution parameters.

        For BACKTEST mode, creates a PaperClient with deterministic
        execution (no randomness, instant fills).

        Args:
            initial_balance: Starting cash for paper/backtest modes.
            granularity: Candle timeframe.
            execution_config: Custom execution config (overrides defaults).
            **kwargs: Additional keyword arguments passed to PaperClient.

        Returns:
            A client object (PaperClient for paper/backtest modes).

        Raises:
            ValueError: If called for LIVE mode.
        """
        if self == TradingMode.LIVE:
            raise ValueError(
                "Cannot create a simulated client for LIVE mode. "
                "Import and instantiate Kraken directly:\n"
                "  from core.wrappers.kraken_wrapper import Kraken\n"
                "  client = Kraken(granularity='ONE_HOUR')"
            )

        if execution_config is None:
            if self == TradingMode.BACKTEST:
                execution_config = ExecutionConfig(
                    fee_rate=0.0026,
                    maker_fee_rate=0.0016,
                    slippage_bps=3.0,
                    spread_bps=5.0,
                    fill_delay_seconds=0.0,
                    partial_fill_probability=0.0,
                    deterministic=True,
                )
            else:  # PAPER
                execution_config = ExecutionConfig(
                    fee_rate=0.0026,
                    maker_fee_rate=0.0016,
                    slippage_bps=5.0,
                    spread_bps=10.0,
                    fill_delay_seconds=0.0,
                    partial_fill_probability=0.0,
                    deterministic=False,
                )

        client = PaperClient(
            initial_balance=initial_balance,
            granularity=granularity,
            execution_config=execution_config,
            **kwargs,
        )

        logger.info(
            "Created %s client with $%.2f balance (%s execution)",
            self.value.upper(),
            initial_balance,
            "deterministic" if execution_config.deterministic else "stochastic",
        )

        return client

    @property
    def is_simulated(self) -> bool:
        """Whether this mode uses simulated execution."""
        return self in (TradingMode.PAPER, TradingMode.BACKTEST)

    @property
    def is_live(self) -> bool:
        """Whether this mode uses real exchange execution."""
        return self == TradingMode.LIVE

    def get_default_config(self) -> Dict[str, Any]:
        """Return a dict of default configuration for this mode.

        Useful for displaying settings in the UI.
        """
        if self == TradingMode.LIVE:
            return {
                "mode": "live",
                "exchange": "kraken",
                "real_money": True,
                "description": "Real trading with real money on Kraken exchange.",
            }
        elif self == TradingMode.PAPER:
            return {
                "mode": "paper",
                "real_money": False,
                "fee_rate": 0.0026,
                "slippage_bps": 5.0,
                "spread_bps": 10.0,
                "description": (
                    "Simulated trading with real market data. "
                    "No real orders placed. Includes realistic "
                    "fees, slippage, and spread."
                ),
            }
        else:  # BACKTEST
            return {
                "mode": "backtest",
                "real_money": False,
                "deterministic": True,
                "fee_rate": 0.0026,
                "slippage_bps": 3.0,
                "spread_bps": 5.0,
                "description": (
                    "Historical data replay with deterministic "
                    "execution. Reproducible results for strategy "
                    "evaluation."
                ),
            }
