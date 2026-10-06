from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import vectorbt as vbt

from core.config import annualisation
from core.config.constants import GRANULARITY_TO_FREQ
from core.strategies.strategy import Strategy

logger = logging.getLogger(__name__)

# Pin vectorbt's annualisation to ours rather than trusting its default,
# which is another library's global setting and can move under a version bump.
annualisation.apply_to_vectorbt()

_GRANULARITY_FREQ: dict[str, str] = GRANULARITY_TO_FREQ

class Hyper(Strategy):
    """Hyper-parameter optimisation backtest runner.

    Wraps a pre-aligned AIStrategy and runs a single vectorbt backtest for
    one parameter combination.  Alignment is expected to have been performed
    by the caller (via ``AIStrategy.align_components()``) *before* Hyper is
    instantiated — this class does not re-align data.
    """

    def __init__(self, strategy_object, **kwargs) -> None:
        dict_df = {strategy_object.symbol: strategy_object.df}
        super().__init__(dict_df=dict_df)

        self.strategy    = strategy_object
        self.risk_object = self.strategy.risk_object
        self.with_sizing = self.strategy.with_sizing

        possible_inputs = {"open", "high", "low", "close", "volume"}
        self.input_names: list[str]  = []
        self.inputs:      list        = []
        self.params:      dict        = {}

        for key, value in kwargs.items():
            if key in possible_inputs:
                self.input_names.append(key)
                self.inputs.append(value)
                setattr(self, key, value)
            else:
                self.params[key] = value
                logger.debug("Param: %s = %s", key, value)

        # Build → signal → portfolio in one guarded block so partial state
        # never leaks to callers.
        self.ind     = self._build_indicator_factory()
        self.res     = self._generate_signals()
        self._assert_valid_result()
        self.entries, self.exits = self._convert_signals()
        self.pf      = self._run_portfolio()
        self.returns = self.pf.total_return()
        self.max     = self.returns.max()

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #
    def _build_indicator_factory(self) -> vbt.IndicatorFactory:
        return vbt.IndicatorFactory(
            class_name="Custom",
            short_name="cust",
            input_names=self.input_names,
            param_names=list(self.params.keys()),
            output_names=["value"],
        ).from_apply_func(self.strategy.custom_indicator, to_2d=False)

    def _generate_signals(self):
        try:
            logger.debug("Generating signals with params: %s", self.params)
            return self.ind.run(*self.inputs, **self.params, param_product=True)
        except Exception as exc:
            logger.error("Signal generation error: %s", exc, exc_info=True)
            raise

    def _assert_valid_result(self) -> None:
        """Raise early with an actionable message if shapes don't match."""
        if self.res is None or not hasattr(self.res, "value"):
            raise ValueError(
                "IndicatorFactory returned None or an object without a 'value' "
                "attribute.  Check that custom_indicator() returns a pd.Series."
            )
        sig_len   = self.res.value.shape[0]
        close_len = self.close.shape[0]
        if sig_len != close_len:
            raise ValueError(
                f"Shape mismatch after signal generation: "
                f"signals={sig_len} rows, close={close_len} rows. "
                "Ensure align_components() was called before creating Hyper."
            )

    def _convert_signals(self) -> tuple[pd.Series | pd.DataFrame, pd.Series | pd.DataFrame]:
        return self.res.value == 1.0, self.res.value == -1.0

    def _run_portfolio(self) -> vbt.Portfolio:
        init_cash  = self.risk_object.total_balance if self.risk_object else 10_000
        size       = None
        size_type  = None
        accumulate = False

        if self.with_sizing and self.risk_object is not None:
            size = (
                pd.Series(np.nan, index=self.entries.index)
                if isinstance(self.entries, pd.Series)
                else pd.DataFrame(np.nan, index=self.entries.index, columns=self.entries.columns)
            )
            # Dollar value per entry, straight from the risk framework, so a
            # backtest sizes positions the same way live trading would.
            size[self.entries] = self.risk_object.entry_value(self.symbol)
            size[self.exits]   = np.inf
            size_type          = "value"
            accumulate         = True

        freq = _GRANULARITY_FREQ.get(self.granularity)
        if freq is None:
            logger.warning("Unsupported granularity '%s' — defaulting to 1h", self.granularity)
            freq = "1h"

        # Final shape guard — belt-and-suspenders before handing off to vbt.
        if self.close.shape[0] != self.entries.shape[0]:
            raise ValueError(
                f"close ({self.close.shape[0]}) and entries ({self.entries.shape[0]}) "
                "row counts differ immediately before portfolio creation.  "
                "This should not happen if align_components() was called upstream."
            )

        # Transaction costs come from the risk framework rather than a
        # literal, so a backtest reflects the fee tier and slippage the
        # deployment is actually configured for.
        if self.risk_object is not None:
            fees = self.risk_object.transaction_fee
            slippage = self.risk_object.slippage
        else:
            fees, slippage = 0.001, 0.0005

        return vbt.Portfolio.from_signals(
            close=self.close,
            entries=self.entries,
            exits=self.exits,
            size=size,
            freq=freq,
            size_type=size_type,
            accumulate=accumulate,
            init_cash=init_cash,
            fees=fees,
            slippage=slippage,
        )