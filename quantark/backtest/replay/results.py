"""
Result container for OTC autocallable backtests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from datetime import datetime

import pandas as pd

from quantark.util.io import atomic_write_json

from .schema import (
    DROPPED_QUOTE_COLUMNS,
    HEDGE_ATTRIBUTION_COLUMNS,
    HEDGE_LEG_COLUMNS,
    HEDGE_STRESS_COLUMNS,
)


def _risk_frame(rows, columns, *, indexed: bool) -> "pd.DataFrame":
    """A carry risk frame with FIXED columns, even when it has no rows.

    ``_frame`` above derives its columns from the rows, which is right for
    the legacy frames but would make an empty risk frame column-less: a
    reader could not then tell "no exposure" from "never measured".  This
    helper is separate so the legacy behaviour is untouched.

    ``indexed`` follows each result class's own convention: the single
    result indexes by date, the book result keeps ``date`` as a column.
    """
    frame = pd.DataFrame(rows, columns=list(columns))
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.set_index("date") if indexed else frame


class AutocallableBacktestResults:
    """DataFrame-oriented backtest result container."""

    def __init__(
        self,
        *,
        config: Any,
        states: list[dict[str, Any]],
        greeks: list[dict[str, Any]],
        rebalances: list[dict[str, Any]],
        trades: list[dict[str, Any]],
        actions: list[dict[str, Any]],
        surfaces: list[dict[str, Any]],
        daily_event_summary: list[dict[str, Any]],
        event_probabilities: list[dict[str, Any]],
        calibration_records: Optional[list[dict[str, Any]]] = None,
        run_info: Optional[dict[str, Any]] = None,
        explain_frames=None,
        hedge_legs=None,
        hedge_attribution=None,
        hedge_stresses=None,
        dropped_quotes=None,
    ) -> None:
        self.config = config
        # Carry risk frames: empty with fixed columns when recording is off,
        # so a reader never has to guess whether a missing column means "no
        # exposure" or "never measured".
        self._hedge_legs = [dict(r) for r in (hedge_legs or [])]
        self._hedge_attribution = [dict(r) for r in (hedge_attribution or [])]
        self._hedge_stresses = [dict(r) for r in (hedge_stresses or [])]
        self._dropped_quotes = [dict(r) for r in (dropped_quotes or [])]
        self._run_info = dict(run_info or {})
        self._states = states
        self._greeks = greeks
        self._rebalances = rebalances
        self._trades = trades
        self._actions = actions
        self._surfaces = surfaces
        self._daily_event_summary = daily_event_summary
        self._event_probabilities = event_probabilities
        self._calibration_records = [dict(r) for r in (calibration_records or [])]
        self._run_info = dict(run_info or {})
        # (explain_df, reconciliation_df) from the PnL explain recorder, or None
        self._explain_frames = explain_frames

    @staticmethod
    def _frame(rows: list[dict[str, Any]], index: str | None = None) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        if index is not None and index in df.columns:
            df[index] = pd.to_datetime(df[index])
            df = df.set_index(index)
        return df

    @property
    def hedge_legs_df(self) -> pd.DataFrame:
        """One row per date and futures coordinate, held or not."""
        return _risk_frame(self._hedge_legs, HEDGE_LEG_COLUMNS, indexed=True)

    @property
    def hedge_attribution_df(self) -> pd.DataFrame:
        """One daily exposure and P&L-attribution row."""
        return _risk_frame(
            self._hedge_attribution, HEDGE_ATTRIBUTION_COLUMNS, indexed=True
        )

    @property
    def hedge_stresses_df(self) -> pd.DataFrame:
        """One row per scheduled finite scenario."""
        return _risk_frame(self._hedge_stresses, HEDGE_STRESS_COLUMNS, indexed=True)

    @property
    def dropped_quotes_df(self) -> pd.DataFrame:
        """One row per futures quote left out of a day's curve."""
        return _risk_frame(self._dropped_quotes, DROPPED_QUOTE_COLUMNS, indexed=True)

    @property
    def explain_df(self) -> pd.DataFrame:
        """Daily PnL explain rows (empty, fixed columns, when the explain is off)."""
        if self._explain_frames is None:
            from quantark.pnlexplain.base import rows_to_frame
            return rows_to_frame([], date=datetime(1970, 1, 1)).iloc[0:0]
        return self._explain_frames[0]

    @property
    def explain_reconciliation_df(self) -> pd.DataFrame:
        """Daily explain reconciliation (empty, fixed columns, when the explain is off)."""
        if self._explain_frames is None:
            from quantark.pnlexplain.equity.recorder import RECON_COLUMNS
            return pd.DataFrame(columns=RECON_COLUMNS)
        return self._explain_frames[1]

    @property
    def states_df(self) -> pd.DataFrame:
        return self._frame(self._states, "date")

    @property
    def greeks_df(self) -> pd.DataFrame:
        return self._frame(self._greeks, "date")

    @property
    def rebalance_df(self) -> pd.DataFrame:
        return self._frame(self._rebalances, "date")

    @property
    def trades_df(self) -> pd.DataFrame:
        return self._frame(self._trades, "date")

    @property
    def actions_df(self) -> pd.DataFrame:
        return self._frame(self._actions, "date")

    @property
    def surfaces_df(self) -> pd.DataFrame:
        return self._frame(self._surfaces, "date")

    @property
    def daily_event_summary_df(self) -> pd.DataFrame:
        return self._frame(self._daily_event_summary, "date")

    @property
    def event_probability_df(self) -> pd.DataFrame:
        return self._frame(self._event_probabilities, "date")

    @property
    def calibration_records(self) -> list[dict[str, Any]]:
        """Per-day vol-model calibration records (empty for BSM runs).

        One entry per priced day: date, variant, surface_date, surface_sha,
        cache_hit, calibration_seconds, pricing_seconds, plus the
        variant-specific calibration record (LV stats / Heston params +
        fit metrics / SLV leverage stats).
        """
        return [dict(r) for r in self._calibration_records]

    # ------------------------------------------------------------------
    # BaseBacktestResults interface (thin adapters over the *_df frames),
    # so OTC results are interchangeable with equity/FI results.
    # ------------------------------------------------------------------

    def get_total_pnl(self) -> float:
        """Total P&L (product + hedge mark-to-market, net of costs)."""
        states = self.states_df
        if states.empty or "total_pnl" not in states.columns:
            return 0.0
        return float(states["total_pnl"].iloc[-1])

    def get_total_return(self) -> float:
        """Total P&L as a fraction of the initial portfolio value."""
        states = self.states_df
        if states.empty or "portfolio_value" not in states.columns:
            return 0.0
        initial = float(states["portfolio_value"].iloc[0])
        if initial == 0.0:
            return 0.0
        return self.get_total_pnl() / initial

    def get_pnl_series(self) -> pd.Series:
        """P&L time series, indexed by date."""
        states = self.states_df
        if states.empty or "total_pnl" not in states.columns:
            return pd.Series(dtype=float)
        return states["total_pnl"]

    def get_value_series(self) -> pd.Series:
        """Portfolio value time series, indexed by date."""
        states = self.states_df
        if states.empty or "portfolio_value" not in states.columns:
            return pd.Series(dtype=float)
        return states["portfolio_value"]

    def get_hedge_trades(self) -> pd.DataFrame:
        """Executed futures hedge trades."""
        return self.trades_df

    def get_lifecycle_events(self) -> pd.DataFrame:
        """Realized lifecycle events (KO/KI/coupon/maturity), one row each.

        Adapts the OTC action log to the shared lifecycle-events schema by
        exposing the event kind under an ``event_type`` column (matching the
        equity engine's ``get_lifecycle_events``).
        """
        actions = self.actions_df
        if actions.empty:
            return actions
        if "action_type" in actions.columns:
            actions = actions.rename(columns={"action_type": "event_type"})
        return actions

    @property
    def metrics(self):
        """Cross-asset performance metrics over the protocol accessors."""
        from quantark.backtest.metrics import CorePerformanceMetrics

        return CorePerformanceMetrics(self)

    def get_summary(self) -> dict[str, Any]:
        states = self.states_df
        if states.empty:
            return {"num_days": 0, "total_pnl": 0.0}
        return {
            "num_days": int(len(states)),
            "start_date": states.index.min(),
            "end_date": states.index.max(),
            "initial_portfolio_value": float(states["portfolio_value"].iloc[0]),
            "final_portfolio_value": float(states["portfolio_value"].iloc[-1]),
            "total_pnl": float(states["total_pnl"].iloc[-1]),
            "num_trades": int(len(self._trades)),
            "num_actions": int(len(self._actions)),
            **self._run_info,
        }

    def export_to_excel(self, filepath: str) -> None:
        with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
            self.states_df.to_excel(writer, sheet_name="States")
            self.greeks_df.to_excel(writer, sheet_name="Greeks")
            self.rebalance_df.to_excel(writer, sheet_name="Rebalances")
            self.trades_df.to_excel(writer, sheet_name="Trades")
            self.actions_df.to_excel(writer, sheet_name="Actions")
            self.daily_event_summary_df.to_excel(writer, sheet_name="DailyEvents")
            self.event_probability_df.to_excel(writer, sheet_name="EventProb")
            if not self.surfaces_df.empty:
                self.surfaces_df.to_excel(writer, sheet_name="Surfaces")

    def export_surfaces_to_parquet(self, filepath: str) -> None:
        self.surfaces_df.to_parquet(filepath)

    def export_calibration_records(self, filepath: str) -> None:
        """Persist per-day calibration records as one JSON file per run.

        The payload is the bare list of per-day records (date, variant,
        surface_sha, timings, ...).  Written atomically (tmp + os.replace).
        """
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, self.calibration_records)


class BookBacktestResults:
    def __init__(self, *, config, states, greeks, rebalances, trades, actions,
                 daily_event_summary, event_probabilities, surfaces, products_meta,
                 calibration_records=None, run_info=None, explain_frames=None,
                 hedge_legs=None, hedge_attribution=None, hedge_stresses=None,
                 dropped_quotes=None):
        self.config = config
        self._hedge_legs = [dict(r) for r in (hedge_legs or [])]
        self._hedge_attribution = [dict(r) for r in (hedge_attribution or [])]
        self._hedge_stresses = [dict(r) for r in (hedge_stresses or [])]
        self._dropped_quotes = [dict(r) for r in (dropped_quotes or [])]
        self._states = states
        self._greeks = greeks
        self._rebalances = rebalances
        self._trades = trades
        self._actions = actions
        self._daily_event_summary = daily_event_summary
        self._event_probabilities = event_probabilities
        self._surfaces = surfaces
        self._products_meta = products_meta
        self._calibration_records = [dict(r) for r in (calibration_records or [])]
        self._run_info = dict(run_info or {})
        # (explain_df, reconciliation_df) from the PnL explain recorder, or None
        self._explain_frames = explain_frames

    @staticmethod
    def _frame(rows, index=None):
        df = pd.DataFrame(rows)
        if index and not df.empty:
            df = df.set_index(index)
        return df

    def explain_df(self) -> pd.DataFrame:
        """Daily PnL explain rows (empty, fixed columns, when the explain is off)."""
        if self._explain_frames is None:
            from quantark.pnlexplain.base import rows_to_frame
            return rows_to_frame([], date=datetime(1970, 1, 1)).iloc[0:0]
        return self._explain_frames[0]

    def explain_reconciliation_df(self) -> pd.DataFrame:
        """Daily explain reconciliation (empty, fixed columns, when the explain is off)."""
        if self._explain_frames is None:
            from quantark.pnlexplain.equity.recorder import RECON_COLUMNS
            return pd.DataFrame(columns=RECON_COLUMNS)
        return self._explain_frames[1]

    def states_df(self): return self._frame(self._states)
    def greeks_df(self): return self._frame(self._greeks)
    def rebalances_df(self): return self._frame(self._rebalances)
    def trades_df(self): return self._frame(self._trades)
    def actions_df(self): return self._frame(self._actions)
    def daily_event_summary_df(self): return self._frame(self._daily_event_summary)

    def hedge_legs_df(self):
        """One row per date and futures coordinate, held or not."""
        return _risk_frame(self._hedge_legs, HEDGE_LEG_COLUMNS, indexed=False)

    def hedge_attribution_df(self):
        """One daily exposure and P&L-attribution row."""
        return _risk_frame(
            self._hedge_attribution, HEDGE_ATTRIBUTION_COLUMNS, indexed=False
        )

    def hedge_stresses_df(self):
        """One row per scheduled finite scenario."""
        return _risk_frame(self._hedge_stresses, HEDGE_STRESS_COLUMNS, indexed=False)

    def dropped_quotes_df(self):
        """One row per futures quote left out of a day's curve."""
        return _risk_frame(self._dropped_quotes, DROPPED_QUOTE_COLUMNS, indexed=False)

    def event_probability_df(self): return self._frame(self._event_probabilities)
    def surfaces_df(self): return self._frame(self._surfaces)

    @property
    def calibration_records(self):
        """Per-day vol-model calibration records (empty for BSM runs)."""
        return [dict(r) for r in self._calibration_records]

    def export_calibration_records(self, filepath: str) -> None:
        from pathlib import Path

        from quantark.util.io import atomic_write_json

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, self.calibration_records)

    # ------------------------------------------------------------------
    # BaseBacktestResults protocol adapters (book-level series)
    # ------------------------------------------------------------------

    def get_total_pnl(self):
        states = self.states_df()
        if states.empty or "total_pnl" not in states.columns:
            return 0.0
        return float(states["total_pnl"].iloc[-1])

    def get_total_return(self):
        states = self.states_df()
        if states.empty or "portfolio_value" not in states.columns:
            return 0.0
        initial = float(states["portfolio_value"].iloc[0])
        if initial == 0.0:
            return 0.0
        return self.get_total_pnl() / initial

    def get_pnl_series(self):
        states = self.states_df()
        if states.empty or "total_pnl" not in states.columns:
            return pd.Series(dtype=float)
        return states.set_index("date")["total_pnl"]

    def get_value_series(self):
        states = self.states_df()
        if states.empty or "portfolio_value" not in states.columns:
            return pd.Series(dtype=float)
        return states.set_index("date")["portfolio_value"]

    def get_hedge_trades(self):
        return self.trades_df()

    def get_lifecycle_events(self):
        actions = self.actions_df()
        if actions.empty:
            return actions
        if "action_type" in actions.columns:
            actions = actions.rename(columns={"action_type": "event_type"})
        return actions

    @property
    def metrics(self):
        """Cross-asset performance metrics over the protocol accessors."""
        from quantark.backtest.metrics import CorePerformanceMetrics

        return CorePerformanceMetrics(self)

    def get_summary(self):
        states = self.states_df()
        if states.empty:
            return {"num_days": 0, "num_trades": len(self._trades), "total_pnl": 0.0,
                    "num_products": len(self._products_meta), "num_lifecycle_events": len(self._actions)}
        return {
            "num_days": int(len(states)),
            "start_date": str(states["date"].iloc[0]),
            "end_date": str(states["date"].iloc[-1]),
            "initial_portfolio_value": float(states["portfolio_value"].iloc[0]),
            "final_portfolio_value": float(states["portfolio_value"].iloc[-1]),
            "total_pnl": float(states["total_pnl"].iloc[-1]),
            "product_pnl": float(states["product_pnl"].iloc[-1]),
            "hedge_pnl": float(states["hedge_pnl"].iloc[-1]),
            "transaction_costs": float(states["transaction_costs"].iloc[-1]),
            "num_trades": int(len(self._trades)),
            "num_products": len(self._products_meta),
            "num_lifecycle_events": len(self._actions),
            **self._run_info,
        }


# Compatible alias set (canonical names above).
ReplayBacktestResults = BookBacktestResults
