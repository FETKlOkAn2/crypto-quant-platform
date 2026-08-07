# NOTE: this module used to do
#     sys.path.append(.../core)
# which put core/ on sys.path and let core/mcp/ shadow the *installed* mcp
# package for anything imported afterwards. The package is importable as
# core.backtesting via pyproject's pythonpath; the hack was never needed.
import gc

#pd.set_option('display.max_rows', None)
#pd.set_option('display.max_columns', None)
import logging
import time

import core.db_manipulation as database_interaction
import core.utils.utils as utils
from core.backtesting.hyper import Hyper
from core.config.constants import COINBASE_SYMBOLS, TIMEFRAMES
from core.strategies.combined_strategy import Combined_Strategy
from core.trading.log import LinkedList
from core.trading.risk import Risk_Handler

# logging.basicConfig(level=logging.DEBUG)
logging.getLogger("numba").setLevel(logging.WARNING)
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("numpy").setLevel(logging.WARNING)

# Set your own logging level if needed
logging.basicConfig(level=logging.INFO) 


class Backtest():
    def __init__(self):
        self.symbols = COINBASE_SYMBOLS
        self.granularities = TIMEFRAMES
        self.product = ['XTZ-USD']
        self.granularity = 'ONE_MINUTE'
        

    def run_multiple_strategy(self, symbol: str, granularity: str, num_days: int, sizing:bool, graph_callback =None, strategies:list = []):
        logbook = LinkedList()
        dict_df = database_interaction.get_historical_from_db(granularity=granularity, symbols=symbol, num_days=num_days)
        risk = Risk_Handler()

        #for sym, df in df_dict.items():
            #current_dict_df = {sym:df}

        combined_strat = Combined_Strategy(dict_df, risk, sizing,*strategies)
        combined_strat.generate_combined_signals()
        combined_strat.graph(graph_callback)
        combined_strat.generate_backtest()
        print(combined_strat.portfolio.stats(silence_warnings=True))

        logbook.insert_beginning(combined_strat)
        
        logbook.export_multiple_pf_to_db(is_combined=True)



    def run_basic_backtest(self, symbol, granularity, strategy_obj, num_days,
                           sizing, best_params=True, graph_callback=None):
        """Run a single backtest and return ``(stats, graph_base64)``.

        Args:
            best_params: Load previously optimised parameters from the hyper
                results table. Only parameters fitted on data ending *before*
                this backtest's window are eligible; when none qualify, the
                strategy's defaults are used. This is what stops a backtest
                being scored with parameters fitted on the period it is
                measuring.

                For an honest out-of-sample assessment use
                :func:`core.backtesting.walk_forward.run_walk_forward`
                instead — a single backtest with pre-fitted parameters
                answers "what would this have returned", not "does this work".
        """
        dict_df = database_interaction.get_historical_from_db(
            granularity=granularity,
            symbols=symbol,
            num_days=num_days
        )
        if not dict_df:
            raise ValueError("No historical data found for the given parameters.")

        stats = {}
        graph_base64 = None

        logging.info(f"Running backtest for {len(dict_df)} symbols")

        for key, value in dict_df.items():
            try:
                current_dict = {key: value}
                risk = Risk_Handler()
                strat = strategy_obj(
                    dict_df=current_dict,
                    risk_object=risk,
                    with_sizing=sizing,
                )

                
                if best_params:
                    # Only parameters fitted on data ending before this
                    # backtest's window may be used. Without the cutoff this
                    # would happily load parameters optimised on the very
                    # period being scored, and report the result as if it
                    # meant something.
                    window_start = value.index[0] if len(value.index) else None
                    logging.info(
                        "Loading parameters for %s fitted before %s",
                        strat.__class__.__name__, window_start,
                    )
                    params = database_interaction.get_best_params(
                        strat, minimum_trades=4, fitted_before=window_start,
                    )
                    logging.info("Parameters: %s", params)
                    strat.custom_indicator(None, *params)
                else:
                    try:
                        logging.info(f"Running custom indicator for {strat.__class__.__name__}")
                        strat.custom_indicator()
                    except Exception as e:
                        logging.error(f"Error running custom indicator: {e}")
                        logging.error(f"Error running custom indicator: {e}")
                        continue
                try:
                    logging.info(f"Graphing for {strat.__class__.__name__}")
                    strat.graph()
                except Exception as e:
                    logging.error(f"Error graphing: {e}")
                    logging.error(f"Error graphing: {e}")    

                try:
                    logging.info(f"Generating backtest for {strat.__class__.__name__}") 
                    strat.generate_backtest()
                    logging.info(f"Portfolio after backtest: {strat.portfolio}")
                    pf = strat.portfolio
                    stats = pf.stats().to_dict()
                except Exception as e:
                    logging.error(f"Error in backtest iteration for {key}: {e}")

                if graph_callback:
                    try:
                        fig = pf.plot(subplots=['orders'])
                        graph_base64 = graph_callback(fig)
                    except Exception as e:
                        logging.error(f"Graph generation failed: {e}")
                        logging.error(f"Graph generation failed: {e}")
                        graph_base64 = ""

            except Exception as e:
                logging.error(f"Error in backtest iteration for {key}: {e}")

        if not stats:
            stats = {"error": "No stats generated"}
        if not graph_base64:
            logging.info("No graph generated")
            graph_base64 = ""

        return stats, graph_base64


            # fig = pf.plot(subplots = [
            # 'orders',
            # 'trade_pnl',
            # 'cum_returns',
            # 'drawdowns',
            # 'underwater',
            # 'gross_exposure'])
            # fig.update_layout(
            #     title={
            #         'text': f"{strat.__class__.__name__} for {strat.symbol} on {strat.granularity} timeframe",  # Replace with your desired title
            #         'x': 0.5,  # Centers the title
            #         'xanchor': 'center',
            #         'yanchor': 'top'
            #     },
            #     margin={
            #         't': 100  # Adjust the top margin to create space for the title
            #     }
            # )
                

    def run_hyper(self, strategy_obj, param_ranges):
        """Runs hyperparameter optimization for a given strategy and parameter ranges."""
        
        risk = Risk_Handler()

        for granularity in self.granularities:
            days = 25 if granularity == 'ONE_MINUTE' else \
                100 if granularity == 'FIVE_MINUTE' else \
                250 if granularity == 'FIFTEEN_MINUTE' else 365

            dict_df = database_interaction.get_historical_from_db(
                granularity=granularity,
                symbols=self.symbols,
                num_days=days  # Use `days` based on granularity
            )

            print(f'...Running hyper on {len(self.symbols)} symbols')

            start_time = time.time()
            for i, (key, value) in enumerate(dict_df.items()):
                current_dict = {key: value}

                # Initialize the provided strategy dynamically
                strat = strategy_obj(current_dict, risk_object=risk, with_sizing=True)

                # Run hyperparameter optimization with dynamic ranges
                hyper = Hyper(
                    strategy_object=strat,
                    close=strat.close,
                    **param_ranges  # Pass dynamic parameter ranges
                )

                # Export hyperparameter results to the database
                database_interaction.export_hyper_to_db(
                    strategy=strat,
                    hyper=hyper
                )

                print(f"Execution Time: {time.time() - start_time}")
                utils.progress_bar_with_eta(
                    progress=i,
                    data=dict_df.keys(),
                    start_time=start_time
                )

                # Cleanup to free memory
                del hyper
                gc.collect()

    def chunk_dataframe(slef, df, chunk_size):
        """
        Splits a DataFrame into smaller chunks of specified size.

        Args:
            df (pd.DataFrame): The DataFrame to chunk.
            chunk_size (int): The size of each chunk.

        Yields:
            pd.DataFrame: A chunk of the original DataFrame.
        """
        for start_idx in range(0, len(df), chunk_size):
            yield df.iloc[start_idx:start_idx + chunk_size]

    # NOTE: process_symbol() and run_optimization_tests() were removed.
    # They implemented "walk-forward" by writing every candidate parameter
    # set to a shared hyper_results table and then reading the globally
    # best row back out, which meant an out-of-sample window could be
    # scored with parameters fitted on the test period itself.
    # Use core.backtesting.walk_forward.run_walk_forward() instead — it
    # selects parameters in memory, per training window, with a purge gap.

    def run_optuna_backtest(self, symbol, granularity, strategy_obj, num_days, sizing, params):
        print(f"Running Optuna Backtest for {symbol} on {granularity}")
        print(f"Parameters: {params}")
        dict_df = database_interaction.get_historical_from_db(
            granularity=granularity,
            symbols=symbol,
            num_days=num_days
        )
        if not dict_df:
            raise ValueError("No historical data found for the given parameters.")

        for key, value in dict_df.items():
            try:
                current_dict = {key: value}
                risk = Risk_Handler()

                # Initialize strategy with the dictionary and sizing
                strat = strategy_obj(
                    dict_df=current_dict,
                    risk_object=risk,
                    with_sizing=sizing,
                )

                # Apply the Optuna parameters
                strat.custom_indicator(**params)

                # Run backtest
                strat.generate_backtest()
                pf = strat.portfolio

                # Return relevant performance metrics
                stats = pf.stats().to_dict()
                print(f"Stats for {symbol}: {stats}")
                return stats
            except Exception as e:
                logging.error(f"Error in backtest for {key}: {e}")
                return {"error": str(e)}

        return {"error": "No data processed"}
    

