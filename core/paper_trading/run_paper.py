"""
run_paper.py -- Spusti paper trading (simuláciu)
=================================================

USAGE:
    python run_paper.py

CO TO ROBI:
    Presne to isté čo __main__.py (live trading), ale namiesto
    skutočného Krakenu používa PaperClient.  Žiadne reálne
    objednávky sa neodošlú.  Žiadne reálne peniaze.

    Každý cyklus vypíše:
      - aký signál vidí (BUY / SELL / HOLD)
      - aktuálny stav účtu (cash, pozície, PnL)
      - simulované objednávky a naplnenia

PREPÍNANIE NA LIVE:
    Jednoducho spusti: python -m core
    (to je tvoj pôvodný __main__.py s reálnym Krakenom)

JAK TO FUNGUJE:
    1. Namiesto Kraken() sa vytvorí PaperClient(initial_balance=10000)
    2. PaperClient má rovnaké metódy: add_order(), get_account_balance()...
    3. Trade, Risk_Handler, Strategy -- všetko funguje rovnako
    4. Jediný rozdiel: objednávky sa simulujú, nie posielajú na burzu
"""

import asyncio
import datetime as dt
import logging
import time

import core.db_manipulation as database_interaction

# THIS IS THE ONLY DIFFERENCE FROM __main__.py:
# Instead of:  from core.wrappers.kraken_wrapper import Kraken
# We use:      from core.paper_trading import PaperClient
from core.paper_trading import PaperClient
from core.strategies.double.rsi_adx import RSI_ADX
from core.trading.log import LinkedList
from core.trading.risk import Risk_Handler
from core.trading.scanner import Scanner
from core.trading.trade import Trade
from core.utils.dataframe_manager import DF_Manager

logger = logging.getLogger(__name__)


class PaperTradingApp:
    """Paper trading version of TradingApp.

    Identical to TradingApp in __main__.py except it uses PaperClient
    instead of Kraken.  No real orders are placed.
    """

    def __init__(self, initial_balance: float = 10_000.0):
        self.counter = 0

        # ────────────────────────────────────────────────────
        # THIS LINE IS THE ONLY CHANGE:
        #   Live:   self.kraken = Kraken()
        #   Paper:  self.kraken = PaperClient(initial_balance=10000)
        # ────────────────────────────────────────────────────
        self.kraken = PaperClient(
            initial_balance=initial_balance,
            granularity="ONE_HOUR",
        )

        # Everything below is IDENTICAL to __main__.py
        self.risk = Risk_Handler(self.kraken)
        self.scanner = Scanner(client=self.kraken)
        self.df_manager = DF_Manager(self.scanner)
        self.scanner.assign_attribute(df_manager=self.df_manager)
        self.logbook = LinkedList()

    def setup(self):
        """Fetch initial candle data and load strategy parameters."""
        logger.info("Downloading 30 days of candle data...")
        self.scanner.coinbase.get_candles_for_db(
            self.scanner.coinbase_crypto,
            self.kraken.granularity,
            days=30,
        )

        for symbol in self.scanner.kraken_crypto:
            strat = RSI_ADX(dict_df=None, risk_object=self.risk)
            strat.symbol = symbol
            params = database_interaction.get_best_params(
                strat,
                self.df_manager,
                live_trading=True,
                best_of_all_granularities=True,
                minimum_trades=3,
            )
            self.risk.strategy_params[symbol] = params
            self.df_manager.set_next_update(symbol, initial=True)

        logger.info("Setup complete. Starting paper trading loop...")

    def on_message(self):
        """One trading cycle -- identical to __main__.py."""
        logger.info("--- cycle %d ---", self.counter)

        for k in list(self.df_manager.dict_df.keys()):
            if dt.datetime.now() <= self.df_manager.next_update_time[k]:
                continue

            logger.info("Processing %s", k)
            self.df_manager.data_for_live_trade(symbol=k, update=True)
            current_dict = {k: self.df_manager.dict_df[k]}

            # Feed latest price to paper client so execution engine knows it
            latest_close = float(self.df_manager.dict_df[k]["close"].iloc[-1])
            self.kraken.update_price(k, latest_close)

            # Also record it in the Risk_Handler so volatility / correlation
            # estimates have data to work with across symbols.
            self.risk.update_price_history(k, latest_close)

            # Use CPU strategy (RSI_ADX) to avoid GPU dependency
            strat = RSI_ADX(current_dict, self.risk, with_sizing=True)
            strat.custom_indicator(strat.close, *self.risk.strategy_params[k])

            trade = Trade(
                risk=self.risk,
                strat_object=strat,
                logbook=self.logbook,
            )
            trade.execute()

            self.df_manager.set_next_update(k)
            logger.info(
                "Next update for %s: %s", k, self.df_manager.next_update_time[k]
            )
            time.sleep(0.5)

        # Print account summary every cycle
        summary = self.kraken.get_summary()
        logger.info(
            "ACCOUNT: cash=$%.2f  equity=$%.2f  PnL=$%.2f  drawdown=%.2f%%",
            summary["cash_balance"],
            summary["equity"],
            summary["total_realized_pnl"],
            summary["current_drawdown_pct"],
        )
        if summary["open_positions"]:
            for sym, pos in summary["open_positions"].items():
                logger.info(
                    "  POSITION: %s  qty=%.6f  entry=$%.2f  unrealized=$%.2f",
                    sym, pos["quantity"], pos["avg_entry_price"], pos["unrealized_pnl"],
                )

        self.counter += 1

    async def run_forever(self):
        """Async loop -- identical to __main__.py."""
        while True:
            start_time = time.time()
            self.on_message()
            execution_time = time.time() - start_time
            sleep_time = max(0, self.kraken.time_to_wait - execution_time)
            logger.info(
                "Execution: %.2fs — sleeping %.2fs", execution_time, sleep_time,
            )
            await asyncio.sleep(sleep_time)


async def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    print("=" * 60)
    print("  PAPER TRADING MODE")
    print("  No real money. No real orders. Safe simulation.")
    print("  Starting balance: $10,000.00")
    print("=" * 60)
    print()

    app = PaperTradingApp(initial_balance=10_000.0)
    app.setup()
    await app.run_forever()


if __name__ == "__main__":
    asyncio.run(main())
