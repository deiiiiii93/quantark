"""
Autocallable risk profile report (Snowball-first).

Generates:
- PV/Greeks surfaces with a focus on dividend/basis risk
- risk-neutral event probabilities and cashflow attribution (MC analyzer)
- historical replay and parametric shock PnL distributions (spot/q shocks applied to today)
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import math
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from quantark.asset.equity.analysis.autocallable_path_analyzer import (
    AutocallablePathAnalyzer,
    ShockPnLDistribution,
)
from quantark.asset.equity.engine.event_stats import checked_event_statistics
from quantark.asset.equity.engine.base_engine import BaseEngine
from quantark.asset.equity.engine.event_stats import EventStatistics
from quantark.asset.equity.engine.mc.phoenix_mc_engine import PhoenixMCEngine
from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine
from quantark.asset.equity.engine.pde.ki_termination_snowball_pde_solver import KITerminationSnowballPDESolver
from quantark.asset.equity.engine.pde.ko_reset_snowball_pde_solver import KOResetSnowballPDESolver
from quantark.asset.equity.engine.pde.phoenix_pde_solver import PhoenixPDESolver
from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
from quantark.asset.equity.engine.quad.engine_switch import (
    QuadEngineChoice,
    check_quad_engine_params,
    create_quad_v2_engine_for_type,
    quad_v2_refusal_hint,
)
from quantark.asset.equity.engine.quad.v1.ki_termination import KITerminationSnowballQuadEngine
from quantark.asset.equity.engine.quad.v1.ko_reset import KOResetSnowballQuadEngine
from quantark.asset.equity.engine.quad.v1.phoenix import PhoenixQuadEngine
from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine
from quantark.asset.equity.param import MCParams, PDEParams, QuadParams
from quantark.asset.equity.param.quad_v2_params import QuadV2Params
from quantark.asset.equity.product.option.ki_termination_snowball_option import KnockInTerminationSnowballOption
from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption
from quantark.asset.equity.product.option.phoenix_option import PhoenixOption
from quantark.asset.equity.product.option.snowball_option import SnowballOption
from quantark.asset.equity.report.plotting import save_heatmap, save_line_plot
from quantark.asset.equity.report.surfaces import (
    GridSpec,
    SurfaceSet,
    build_q_grid,
    build_spot_grid,
    build_vol_grid,
    compute_surfaces_from_pv,
    derivative_1d,
)
from quantark.asset.equity.riskmeasures import (
    BucketedGreekCoordinate,
    BucketedGreekDifferenceMode,
    BucketedGreeksRequest,
    GreeksCalculator,
)
from quantark.asset.equity.riskmeasures.greeks.theta_shift import bumped_value, shift_for_theta
from quantark.param import FlatVolSurface, SpotQuote
from quantark.param import capabilities
from quantark.param.vol.vol_surface import is_flat_vol_surface, is_term_vol_surface
from quantark.param.carry import Carry, FlatDividendYield
from quantark.priceenv import PricingEnvironment
from quantark.priceenv.clock_validation import apply_declared_quoting, is_clock_wrapped
from quantark.util.enum import EquityGreek
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import safe_divide, safe_log, safe_sqrt, same_instant
from quantark.portfolio import Portfolio
from quantark.stresstest.equity.config import EquityStressConfig
from quantark.stresstest.equity.engine import EquityStressEngine
from quantark.stresstest.scenario.scenario import Scenario
from quantark.stresstest.scenario.scenario_builder import ScenarioBuilder
from quantark.stresstest.stress.stress_types import StressType


@dataclass(frozen=True)
class ReportResult:
    report_path: Path
    output_dir: Path


@dataclass(frozen=True)
class SkewSmileShock:
    skew: float = 0.0
    smile: float = 0.0


@dataclass(frozen=True)
class StressScenario:
    name: str
    spot_shock: float
    vol_shock: float
    q_shift: float


def _clone_env(
    env: PricingEnvironment,
    *,
    spot: Optional[float] = None,
    vol: Optional[float] = None,
    q: Optional[float] = None,
    vol_surface: Optional[object] = None,
    div_yield: Optional[object] = None,
    valuation_date: Optional[datetime] = None,
) -> PricingEnvironment:
    new_env = PricingEnvironment(
        rate_curve=env.rate_curve,
        valuation_date=valuation_date or env.valuation_date,
        spot_quote=env.spot_quote,
        vol_surface=env.vol_surface,
        div_yield=env.div_yield,
        day_count_convention=env.day_count_convention,
        bus_days_in_year=env.bus_days_in_year,
        holiday_time_adjustment=env.holiday_time_adjustment,
        calendar=env.calendar,
        rate_curve_quoting=env.rate_curve_quoting,
        div_yield_quoting=env.div_yield_quoting,
        trading_clock_horizon=env.trading_clock_horizon,
    )
    if spot is not None:
        new_env.spot_quote = SpotQuote(spot=float(spot))
    if vol_surface is not None:
        new_env.vol_surface = vol_surface
    elif vol is not None:
        new_env.vol_surface = FlatVolSurface(volatility=float(vol))
    if div_yield is not None:
        new_env.div_yield = div_yield
    elif q is not None:
        new_env.div_yield = FlatDividendYield(div_yield=float(q))
    if div_yield is not None or q is not None:
        # a scenario q is quoted like the environment's dividend yield (0.15.0 spec D16)
        apply_declared_quoting(new_env, "div_yield")
    return new_env


def _shift_dividend_yield(
    base_div_yield: Carry, shift: float
) -> Carry:
    """Parallel shift of the dividend yield under the report's |q| <= 1 policy (``_shifted_div``).

    SIGNED: the ``max(0.0, .)`` zero floor that used to clamp continuous and
    term yields here had survived the library-wide removal in b410a30f and
    contradicted this report's own direct shifted-yield paths, so a
    "q - 300bp" scenario on a 1% yield silently priced q = 0.
    """
    if shift == 0.0:
        return base_div_yield
    return _shifted_div(base_div_yield, shift)


def _shifted_div(base_div_yield: Carry, shift: float) -> Carry:
    """The carry object with its dividend view moved by ``shift`` (``Carry.adjusted``: ``q + shift``), under the
    report's signed-carry policy ``|shift| <= 1`` and ``|q + shift| <= 1``.

    The shift is per calendar year: a TradingClock wrapper's ``adjusted`` moves its calendar-quoted inner and keeps
    its own trading clock (spec D16). The output bound is checked on the values the yield can take
    (``capabilities.dividend_extremes``: a flat yield, the default term curve); a yield without a finite description
    there (carry input, composites) is not bounded here -- the shifted values are exactly the old wrapper's.
    """
    if not math.isfinite(float(shift)) or abs(float(shift)) > 1.0:
        raise ValidationError(f"shift must be finite with magnitude <= 1.0, got {shift}")
    inner = base_div_yield.inner if is_clock_wrapped(base_div_yield) else base_div_yield
    # TODO(params 0.19.0): bound a carry-input / composite yield's shifted dividend view (needs its value range)
    for q in capabilities.dividend_extremes(inner, float(shift)) or ():
        if not math.isfinite(q) or abs(q) > 1.0:
            raise ValidationError(f"bumped dividend yield magnitude must be <= 1.0, got {q}")
    return base_div_yield.adjusted(float(shift))


def _scale_vol_surface(base_surface: object, scale: float) -> object:
    """Every implied vol of ``base_surface`` multiplied by ``scale``.

    Flat and term vols scale natively (the node / flat vol times ``scale``; an already adjusted one composes onto
    its ``iv_scale`` / ``iv_shift`` fields instead of dropping them); every other surface takes the ``iv_scale``
    field (``adjusted(scale=...)``, the arithmetic of the report's removed 0.18 scale wrapper; a trading-clock
    surface scales its trading-quoted inner, spec 0.19.0 A1)."""
    if is_term_vol_surface(base_surface) or is_flat_vol_surface(base_surface):
        return base_surface.scaled(scale)
    return base_surface.adjusted(scale=scale)


#: (product class, engine class) in match order, most derived first; the replay engine factory's routing. A KO-reset
#: and a knock-in-termination snowball ARE SnowballOptions, so they precede it (the plain snowball's engines ignore
#: schedule 2 and the termination: a 2Y monthly KO-reset read 20-83 bp of notional rich on them).
_V1_ENGINES = ((PhoenixOption, PhoenixQuadEngine), (KnockOutResetSnowballOption, KOResetSnowballQuadEngine),
               (KnockInTerminationSnowballOption, KITerminationSnowballQuadEngine), (SnowballOption, SnowballQuadEngine))
_PDE_ENGINES = ((PhoenixOption, PhoenixPDESolver), (KnockOutResetSnowballOption, KOResetSnowballPDESolver),
                (KnockInTerminationSnowballOption, KITerminationSnowballPDESolver), (SnowballOption, SnowballPDESolver))
#: one MC engine prices the snowball family (KO-reset and knock-in termination included); Phoenix has its own
_MC_ENGINES = ((PhoenixOption, PhoenixMCEngine), (SnowballOption, SnowballMCEngine))


def _own_engine(product: Any, table) -> type:
    """``product``'s engine class from ``table`` (first match); no product is a plain snowball."""
    if product is None:
        return table[-1][1]
    for product_class, engine_class in table:
        if isinstance(product, product_class):
            return engine_class
    raise ValidationError(f"the autocallable risk report has no engine for {type(product).__name__}")


def _select_snowball_pricing_engine(
    *,
    preference: Sequence[str],
    quad_params: Optional[QuadParams],
    pde_params: Optional[PDEParams],
    mc_params: Optional[MCParams],
    quad_engine: QuadEngineChoice = "v2",
    quad_v2_params: Optional[QuadV2Params] = None,
    product: Any = None,
) -> Tuple[BaseEngine, str]:
    """The first engine of ``preference`` ("quad", "pde", "mc") that builds.

    "quad" is QUAD V2 by default (0.19.1, spec D2/D3): ``product``'s own V2 engine (Snowball / Phoenix / KO-reset;
    a plain Snowball when no product is given) from ``quad_v2_params`` (default ``QuadV2Params()``). Under
    ``quad_engine="v1"`` it is ``product``'s own QUAD V1 engine, from ``quad_params`` (default
    ``QuadParams(grid_points=301)``). "pde" and "mc" are likewise ``product``'s own: a Phoenix, a KO-reset and a
    ``KnockInTerminationSnowballOption`` never get the plain snowball's engines (those ignore schedule 2, the coupon
    legs and the termination). The routing is the replay engine factory's (``create_autocallable_engine``); only a
    plain snowball, or no product, builds the plain snowball's. A control of the family the switch does not build raises naming the switch, checked
    BEFORE the preference loop so it is never swallowed into another engine.
    """
    check_quad_engine_params(quad_engine, quad_params, quad_v2_params, owner="the autocallable risk report")
    if quad_params is None:
        # Report surfaces may require hundreds to thousands of reprices; use a smaller
        # quadrature grid by default to keep runtime reasonable.
        quad_params = QuadParams(grid_points=301)
    if pde_params is None:
        pde_params = PDEParams()
    if mc_params is None:
        mc_params = MCParams()

    tried = []
    for name in preference:
        engine_name = name.lower()
        tried.append(engine_name)
        if engine_name == "quad" and quad_engine == "v2":
            # outside the try: a product V2 has no engine for refuses naming the switch, never falls to PDE / MC
            product_type = type(product) if product is not None else SnowballOption
            return create_quad_v2_engine_for_type(product_type, quad_v2_params), "quad"
        try:
            if engine_name == "quad":
                return _own_engine(product, _V1_ENGINES)(params=quad_params), "quad"
            if engine_name == "pde":
                return _own_engine(product, _PDE_ENGINES)(params=pde_params), "pde"
            if engine_name == "mc":
                return _own_engine(product, _MC_ENGINES)(params=mc_params), "mc"
        except Exception:
            continue

    raise ValidationError(f"Unable to select a Snowball engine from preference={list(preference)} (tried={tried})")


def _skew_smile_pnl(
    *,
    product: SnowballOption,
    pricing_env: PricingEnvironment,
    engine: BaseEngine,
    skew_smile_shock: Optional[SkewSmileShock],
    base_pv: float,
) -> Optional[float]:
    """PnL of the skew / smile shock, or ``None`` without one.

    The shocked market is the params composite ``vol_surface.with_skew_smile(skew, smile)`` (0.19.0), a true smile:
    QUAD V2 refuses it (a coverage limit), and the refusal fails closed naming ``quad_engine='v1'`` (D4a).
    """
    if skew_smile_shock is None or (skew_smile_shock.skew == 0.0 and skew_smile_shock.smile == 0.0):
        return None
    if pricing_env.vol_surface is None:
        raise ValidationError("vol_surface is required for skew/smile shocks.")
    skewed_surface = pricing_env.vol_surface.with_skew_smile(
        skew=skew_smile_shock.skew,
        smile=skew_smile_shock.smile,
    )
    skewed_env = _clone_env(pricing_env, vol_surface=skewed_surface)
    with quad_v2_refusal_hint(engine):
        return float(engine.price(product, skewed_env)) - base_pv


def _bumped_maturity(product, time_bump: float, bumped_date, bumped_env) -> float:
    """The product's maturity one theta step on (the as-of outcome does not move it)."""
    aged = copy.deepcopy(product)
    aged.time_shift(time_bump, bumped_date, bumped_env, keep_landing=True)
    return aged.get_maturity(bumped_env)


def _compute_pv_surface_sq(
    *,
    product: SnowballOption,
    pricing_env: PricingEnvironment,
    engine: BaseEngine,
    spot_grid: np.ndarray,
    q_grid: np.ndarray,
    base_div_yield: Carry,
    base_q: float,
    theta_step: Optional[Tuple[float, datetime]] = None,
) -> np.ndarray:
    """PV over spot x q. With ``theta_step = (time_bump, bumped_date)``, ``product``
    and ``pricing_env`` are the as-of ones and each point is the theta step's
    bumped value: the as-of outcome decided at that point's spot (spec
    2026-10-07 theta boundary)."""
    pv = np.zeros((spot_grid.size, q_grid.size), dtype=float)
    for j, q in enumerate(q_grid):
        shift = float(q) - float(base_q)
        div_yield = _shifted_div(base_div_yield, shift)
        for i, s in enumerate(spot_grid):
            env = _clone_env(pricing_env, spot=float(s), div_yield=div_yield)
            if theta_step is None:
                with quad_v2_refusal_hint(engine):
                    pv[i, j] = float(engine.price(product, env))
            else:
                step = shift_for_theta(product, env, *theta_step)
                with quad_v2_refusal_hint(engine):
                    pv[i, j] = bumped_value(engine, step)
    return pv


def _compute_point_surfaces_sq(
    *,
    product: SnowballOption,
    pricing_env: PricingEnvironment,
    engine: BaseEngine,
    greeks_calculator: GreeksCalculator,
    spot_grid: np.ndarray,
    q_grid: np.ndarray,
    base_div_yield: Carry,
    base_q: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pv = np.zeros((spot_grid.size, q_grid.size), dtype=float)
    delta = np.zeros_like(pv)
    rhoq = np.zeros_like(pv)
    v_sq = np.zeros_like(pv)
    greek_list = [
        EquityGreek.PRICE,
        EquityGreek.DELTA,
        EquityGreek.DIVIDEND_RHO,
        EquityGreek.DELTA_Q,
    ]
    for j, q in enumerate(q_grid):
        shift = float(q) - float(base_q)
        div_yield = _shift_dividend_yield(base_div_yield, shift)
        for i, s in enumerate(spot_grid):
            env = _clone_env(pricing_env, spot=float(s), div_yield=div_yield)
            with quad_v2_refusal_hint(engine):
                greeks = greeks_calculator.calculate(
                    product, env, engine, greeks=greek_list
                )
            pv[i, j] = float(greeks["price"])
            delta[i, j] = float(greeks["delta"])
            rhoq[i, j] = float(greeks["dividend_rho"])
            v_sq[i, j] = float(greeks["delta_q"])
    return pv, delta, rhoq, v_sq


def _compute_pv_surface_sv(
    *,
    product: SnowballOption,
    pricing_env: PricingEnvironment,
    engine: BaseEngine,
    spot_grid: np.ndarray,
    vol_grid: np.ndarray,
    q: float,
    base_vol: float,
    base_div_yield: Carry,
    base_q: float,
) -> np.ndarray:
    if pricing_env.vol_surface is None:
        raise ValidationError("vol_surface is required for vol surfaces.")
    if base_vol <= 0:
        raise ValidationError(f"base_vol must be positive, got {base_vol}")
    pv = np.zeros((spot_grid.size, vol_grid.size), dtype=float)
    shift = float(q) - float(base_q)
    div_yield = _shifted_div(base_div_yield, shift)
    for j, vol in enumerate(vol_grid):
        scale = float(vol) / float(base_vol)
        vol_surface = pricing_env.vol_surface.adjusted(scale=scale)
        for i, s in enumerate(spot_grid):
            env = _clone_env(
                pricing_env,
                spot=float(s),
                vol_surface=vol_surface,
                div_yield=div_yield,
            )
            with quad_v2_refusal_hint(engine):
                pv[i, j] = float(engine.price(product, env))
    return pv


def _compute_point_surfaces_sv(
    *,
    product: SnowballOption,
    pricing_env: PricingEnvironment,
    engine: BaseEngine,
    greeks_calculator: GreeksCalculator,
    spot_grid: np.ndarray,
    vol_grid: np.ndarray,
    q: float,
    base_vol: float,
    base_div_yield: Carry,
    base_q: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if pricing_env.vol_surface is None:
        raise ValidationError("vol_surface is required for vol surfaces.")
    if base_vol <= 0:
        raise ValidationError(f"base_vol must be positive, got {base_vol}")
    pv = np.zeros((spot_grid.size, vol_grid.size), dtype=float)
    rhoq = np.zeros_like(pv)
    vanna = np.zeros_like(pv)
    volga = np.zeros_like(pv)
    shift = float(q) - float(base_q)
    div_yield = _shift_dividend_yield(base_div_yield, shift)
    greek_list = [
        EquityGreek.PRICE,
        EquityGreek.DIVIDEND_RHO,
        EquityGreek.VANNA,
        EquityGreek.VOLGA,
    ]
    for j, vol in enumerate(vol_grid):
        scale = float(vol) / float(base_vol)
        vol_surface = _scale_vol_surface(pricing_env.vol_surface, scale)
        for i, s in enumerate(spot_grid):
            env = _clone_env(
                pricing_env,
                spot=float(s),
                vol_surface=vol_surface,
                div_yield=div_yield,
            )
            with quad_v2_refusal_hint(engine):
                greeks = greeks_calculator.calculate(
                    product, env, engine, greeks=greek_list
                )
            pv[i, j] = float(greeks["price"])
            rhoq[i, j] = float(greeks["dividend_rho"])
            vanna[i, j] = float(greeks["vanna"])
            volga[i, j] = float(greeks["volga"])
    return pv, rhoq, vanna, volga


def _compute_delta_surface_sq(
    *,
    product: SnowballOption,
    pricing_env: PricingEnvironment,
    engine: BaseEngine,
    greeks_calculator: GreeksCalculator,
    spot_grid: np.ndarray,
    q_grid: np.ndarray,
    base_div_yield: Carry,
    base_q: float,
    theta_step: Optional[Tuple[float, datetime]] = None,
) -> np.ndarray:
    """Delta over spot x q; ``theta_step`` as in ``_compute_pv_surface_sq`` (a
    contract the as-of date ended is a fixed receivable: delta 0)."""
    delta = np.zeros((spot_grid.size, q_grid.size), dtype=float)
    greek_list = [EquityGreek.DELTA]
    for j, q in enumerate(q_grid):
        shift = float(q) - float(base_q)
        div_yield = _shift_dividend_yield(base_div_yield, shift)
        for i, s in enumerate(spot_grid):
            env = _clone_env(pricing_env, spot=float(s), div_yield=div_yield)
            point_product = product
            if theta_step is not None:
                step = shift_for_theta(product, env, *theta_step)
                if step.terminated:
                    continue
                point_product, env = step.product, step.env
            with quad_v2_refusal_hint(engine):
                greeks = greeks_calculator.calculate(
                    point_product, env, engine, greeks=greek_list
                )
            delta[i, j] = float(greeks["delta"])
    return delta


#: the cash fields ``EventStatistics.reconciliation_error`` sums (its value means nothing when one is flagged)
_RECONCILED_CASH = (
    "observations.discounted_cash", "coupons.discounted_cash", "maturity.discounted_cash",
    "ki_settlement.discounted_cash", "receivables",
)
#: every statistic the report shows besides ``pv`` (read through ``EventStatistics.require``)
_REPORTED_STATISTICS = (
    "observations.times", "observations.probability", "observations.survival", "observations.discounted_cash",
    "knock_in.probability", "ki_settlement.probability",
) + _RECONCILED_CASH


def _statistic(stats: EventStatistics, path: str) -> tuple[Any, Optional[str]]:
    """``(value, None)`` for an available statistic, ``(None, reason)`` for one listed in ``unavailable``."""
    reason = stats.flag(path)
    if reason is not None:
        return None, reason
    return stats.require(path), None


def _statistic_text(stats: EventStatistics, path: str) -> str:
    value, reason = _statistic(stats, path)
    return f"unavailable ({reason})" if reason is not None else f"{float(value):.6f}"


def _reconciliation_text(stats: EventStatistics) -> str:
    """``pv - Σ outcome cash``, or unavailable when a summed cash field is flagged (it would sum a stand-in)."""
    for path in _RECONCILED_CASH:
        reason = stats.flag(path)
        if reason is not None:
            return f"unavailable ({reason})"
    return f"{stats.reconciliation_error:.6g}"


def _unavailable_text(stats: EventStatistics) -> str:
    """The reported statistics the producer flags, with their reasons ("" when none is flagged)."""
    flagged = [f"{path} ({stats.flag(path)})" for path in dict.fromkeys(_REPORTED_STATISTICS) if stats.flag(path)]
    return f"- Unavailable statistics: {'; '.join(flagged)}\n" if flagged else ""


def _standard_error_text(stats: EventStatistics) -> str:
    """The PV's MC standard error from independent batch means (the ``total_discounted_cash`` estimate, which is the
    MC ``pv`` to round-off), the reason when an MC producer has none, "" for a deterministic engine."""
    errors = stats.standard_errors
    if errors is not None and "total_discounted_cash" in errors:
        return f"- PV standard error (MC, independent batch means): {float(errors['total_discounted_cash']):.6f}\n"
    reason = stats.unavailable.get("standard_errors")
    return f"- PV standard error: unavailable ({reason})\n" if reason is not None else ""


def _ko_cash(stats: EventStatistics) -> np.ndarray:
    """Expected discounted KO cash per observation row; NaN where the producer flags it unavailable."""
    cash, _reason = _statistic(stats, "observations.discounted_cash")
    return np.full(stats.observations.size, np.nan) if cash is None else np.asarray(cash, dtype=float)


def _render_event_stats_table(stats: EventStatistics) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ko_time": stats.require("observations.times"),
            "p_ko": stats.require("observations.probability"),
            "p_survive": stats.require("observations.survival"),
            "ed_ko_cf": _ko_cash(stats),
        }
    )


def _render_conditional_cashflow_table(
    ko_times: Sequence[float],
    ko_prob: Sequence[float],
    expected_discounted_ko_cf: Sequence[float],
) -> pd.DataFrame:
    ko_prob_arr = np.asarray(ko_prob, dtype=float)
    expected_cf = np.asarray(expected_discounted_ko_cf, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        conditional_cf = np.where(ko_prob_arr > 0, expected_cf / ko_prob_arr, np.nan)
    return pd.DataFrame(
        {
            "ko_time": np.asarray(ko_times, dtype=float),
            "p_ko": ko_prob_arr,
            "ed_ko_cf": expected_cf,
            "conditional_ed_ko_cf": conditional_cf,
        }
    )


def _format_shock_label(value: float) -> str:
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.0%}"


def _extract_stress(scenario: Scenario, parameters: set[str]):
    for stress in scenario.stresses:
        if stress.parameter.lower() in parameters:
            return stress
    return None


def _format_stress_value(stress) -> str:
    if stress is None:
        return "n/a"
    if stress.stress_type == StressType.PERCENTAGE:
        return f"{stress.stress_value:+.0%}"
    if stress.stress_type == StressType.ABSOLUTE:
        return f"{stress.stress_value:+.4f}"
    return f"{stress.stress_value:.4f}"


def _coerce_skew_smile_shock(value: Optional[object]) -> Optional[SkewSmileShock]:
    if value is None:
        return None
    if isinstance(value, SkewSmileShock):
        return value
    if isinstance(value, dict):
        return SkewSmileShock(
            skew=float(value.get("skew", 0.0)),
            smile=float(value.get("smile", 0.0)),
        )
    raise ValidationError("skew_smile_shock must be SkewSmileShock or dict with skew/smile.")


def _build_simple_scenario(
    *,
    name: str,
    spot_shock: float,
    vol_shock: float,
    q_shift: float,
    base_q: Optional[float] = None,
) -> Scenario:
    if base_q is not None and q_shift < 0.0:
        q_shift = max(q_shift, -float(base_q) + 1e-6)
    return (
        ScenarioBuilder()
        .name(name)
        .description("Autocallable report stress scenario")
        .spot_stress(spot_shock)
        .vol_stress(vol_shock)
        .div_yield_stress(q_shift, stress_type=StressType.ABSOLUTE)
        .build()
    )


def _coerce_stress_scenarios(
    value: Optional[object], *, base_q: Optional[float] = None
) -> Sequence[Scenario]:
    if value is None:
        return []
    if isinstance(value, list):
        scenarios: list[Scenario] = []
        for item in value:
            if isinstance(item, Scenario):
                scenarios.append(item)
            elif isinstance(item, StressScenario):
                scenarios.append(
                    _build_simple_scenario(
                        name=item.name,
                        spot_shock=item.spot_shock,
                        vol_shock=item.vol_shock,
                        q_shift=item.q_shift,
                        base_q=base_q,
                    )
                )
            elif isinstance(item, dict):
                if "stresses" in item:
                    builder = ScenarioBuilder().name(
                        str(item.get("name", "Scenario"))
                    ).description(str(item.get("description", "")))
                    for stress in item.get("stresses", []):
                        stress_type_raw = stress.get("stress_type", "percentage")
                        if isinstance(stress_type_raw, StressType):
                            stress_type = stress_type_raw
                        else:
                            stress_type = StressType(str(stress_type_raw).lower())
                        builder = builder.add_stress(
                            parameter=str(stress.get("parameter", "")),
                            stress_value=float(stress.get("stress_value", 0.0)),
                            stress_type=stress_type,
                            description=stress.get("description"),
                        )
                    scenarios.append(builder.build())
                else:
                    scenarios.append(
                        _build_simple_scenario(
                            name=str(item.get("name", "Scenario")),
                            spot_shock=float(item.get("spot_shock", 0.0)),
                            vol_shock=float(item.get("vol_shock", 0.0)),
                            q_shift=float(item.get("q_shift", 0.0)),
                            base_q=base_q,
                        )
                    )
            else:
                raise ValidationError("stress_scenarios entries must be dict or Scenario.")
        return scenarios
    raise ValidationError("stress_scenarios must be a list of dicts or Scenario.")


def _first_barrier_value(value: Optional[object]) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, list):
        return float(value[0]) if value else None
    return float(value)


def _next_barrier_snapshot(
    *,
    barriers: Sequence[Optional[float]],
    observation_times: Sequence[Optional[float]],
    fallback_barrier: Optional[float],
    fallback_time: float,
    breached_above: Optional[bool] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """``(level, time)`` of the next observation.

    ``breached_above`` (the barrier is breached at or above its level -- an up note's knock-out, a reverse note's
    knock-in -- or below it): when several records share the next env instant (e.g. a US BUSINESS_DAYS holiday
    collapsed onto the day before; 0.16.0 DCN/dated D1/D14), they are one observation at one spot, so the instant's
    breach region is the union of theirs and its level the most reachable one (the lowest for ``breached_above``,
    else the highest) -- not the instant's first record's. A single record at the next instant is read as before.
    """
    times = [float(t) for t in observation_times if t is not None and t > 0.0]
    barrier = next((float(b) for b in barriers if b is not None), fallback_barrier)
    if times:
        if breached_above is not None and len(barriers) == len(observation_times):
            instant = [float(b) for b, t in zip(barriers, observation_times)
                       if b is not None and t is not None and t > 0.0 and same_instant(t, times[0])]
            if len(instant) > 1:
                barrier = min(instant) if breached_above else max(instant)
        return barrier, times[0]
    return barrier, fallback_time


def _barrier_distance_metrics(
    *,
    spot: float,
    barrier: Optional[float],
    time_to_barrier: Optional[float],
    pricing_env: PricingEnvironment,
    product: SnowballOption,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if barrier is None or time_to_barrier is None or time_to_barrier <= 0.0:
        return None, None, None
    vol = float(pricing_env.get_vol(product.strike, time_to_barrier))
    pct_distance = safe_divide(barrier, spot, fallback=0.0) - 1.0
    denom = vol * safe_sqrt(time_to_barrier)
    sigma_distance = safe_divide(safe_log(barrier / spot), denom, fallback=0.0)
    return barrier, pct_distance, sigma_distance


def _extract_barrier_profile(
    *,
    product: SnowballOption,
    pricing_env: PricingEnvironment,
    barrier_type: str,
) -> Tuple[Sequence[Optional[float]], Sequence[Optional[float]]]:
    try:
        if barrier_type == "ko":
            profile = product.get_ko_observation_profile(pricing_env)
        else:
            profile = product.get_ki_observation_profile(pricing_env)
        return (
            profile.get("barriers", []),
            profile.get("observation_times", []),
        )
    except Exception:
        config = product.barrier_config
        if barrier_type == "ko":
            times = config.ko_observation_dates or []
            if isinstance(config.ko_barrier, list):
                barriers = config.ko_barrier
            else:
                barriers = [config.ko_barrier] if config.ko_barrier is not None else []
                if times:
                    barriers = barriers * len(times)
            return barriers, times
        times = config.ki_observation_dates or []
        if isinstance(config.ki_barrier, list):
            barriers = config.ki_barrier
        else:
            barriers = [config.ki_barrier] if config.ki_barrier is not None else []
            if times:
                barriers = barriers * len(times)
        return barriers, times


def _format_barrier_watch(
    label: str,
    barrier: Optional[float],
    time_to_barrier: Optional[float],
    pct_distance: Optional[float],
    sigma_distance: Optional[float],
) -> str:
    if barrier is None or time_to_barrier is None or pct_distance is None or sigma_distance is None:
        return f"- {label}: n/a"
    return (
        f"- {label}: level={barrier:.6f}, T={time_to_barrier:.3f}y, "
        f"dist={pct_distance:.2%}, sigma={sigma_distance:.3f}"
    )


def _nearest_index(grid: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(grid - value)))


def _is_post_ki_state(spot: float, ki_level: Optional[float], is_reverse: bool) -> bool:
    if ki_level is None:
        return False
    if is_reverse:
        return spot >= ki_level
    return spot <= ki_level


def _compute_scenario_ladder(
    product: SnowballOption,
    pricing_env: PricingEnvironment,
    engine: BaseEngine,
    spot_shocks: Sequence[float],
    vol_shocks: Sequence[float],
) -> Tuple[pd.DataFrame, float, Tuple[float, float]]:
    base_spot = pricing_env.spot
    if pricing_env.vol_surface is None:
        raise ValidationError("vol_surface is required for scenario ladder.")
    with quad_v2_refusal_hint(engine):
        base_pv = float(engine.price(product, pricing_env))

    rows = [_format_shock_label(s) for s in spot_shocks]
    cols = [_format_shock_label(v) for v in vol_shocks]
    ladder = pd.DataFrame(index=rows, columns=cols, dtype=float)

    worst_pnl = 0.0
    worst_cell = (0.0, 0.0)
    first = True

    for s_shock in spot_shocks:
        for v_shock in vol_shocks:
            spot = base_spot * (1.0 + s_shock)
            vol_surface = pricing_env.vol_surface.adjusted(scale=1.0 + float(v_shock))
            env = _clone_env(pricing_env, spot=spot, vol_surface=vol_surface)
            with quad_v2_refusal_hint(engine):
                pv = float(engine.price(product, env))
            pnl = pv - base_pv
            ladder.loc[_format_shock_label(s_shock), _format_shock_label(v_shock)] = pnl
            if first or pnl < worst_pnl:
                worst_pnl = pnl
                worst_cell = (s_shock, v_shock)
                first = False

    return ladder, float(worst_pnl), worst_cell


def _compute_stress_scenarios(
    *,
    product: SnowballOption,
    pricing_env: PricingEnvironment,
    engine: BaseEngine,
    base_pv: float,
    scenarios: Sequence[Scenario],
) -> pd.DataFrame:
    if pricing_env.vol_surface is None:
        raise ValidationError("vol_surface is required for stress scenarios.")

    portfolio = Portfolio(
        portfolio_name="autocallable-report",
        pricing_environments={"UNDERLYING": pricing_env},
    )
    portfolio.add_position(
        product=product,
        quantity=1.0,
        entry_price=base_pv,
        underlying="UNDERLYING",
        engine=engine,
        entry_timestamp=pricing_env.valuation_date,
    )
    stress_engine = EquityStressEngine(
        config=EquityStressConfig(calculate_greeks=False, export_formats=[])
    )
    with quad_v2_refusal_hint(engine):
        results = stress_engine.run_static_scenarios(portfolio, scenarios)

    rows = []
    for scenario_result in results.scenario_results:
        scenario = scenario_result.scenario
        spot_stress = _format_stress_value(_extract_stress(scenario, {"spot"}))
        vol_stress = _format_stress_value(
            _extract_stress(scenario, {"volatility", "vol"})
        )
        div_stress = _format_stress_value(
            _extract_stress(scenario, {"dividend_yield", "dividend", "div_yield"})
        )
        rows.append(
            {
                "scenario": scenario.name,
                "spot_stress": spot_stress,
                "vol_stress": vol_stress,
                "div_yield_stress": div_stress,
                "pnl": scenario_result.portfolio_pnl,
            }
        )
    return pd.DataFrame(rows)


def _compute_barrier_zoom_surfaces(
    *,
    product: SnowballOption,
    pricing_env: PricingEnvironment,
    engine: BaseEngine,
    barrier_level: float,
    vol_grid: np.ndarray,
    base_vol: float,
    base_div_yield: Carry,
    spot_nodes: int = 21,
    band_width: float = 0.02,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if pricing_env.vol_surface is None:
        raise ValidationError("vol_surface is required for barrier-zoom surfaces.")
    if base_vol <= 0:
        raise ValidationError(f"base_vol must be positive, got {base_vol}")
    spot_min = barrier_level * (1.0 - band_width)
    spot_max = barrier_level * (1.0 + band_width)
    spot_grid = np.linspace(spot_min, spot_max, spot_nodes)
    pv = np.zeros((spot_grid.size, vol_grid.size), dtype=float)
    for j, vol in enumerate(vol_grid):
        scale = float(vol) / float(base_vol)
        vol_surface = pricing_env.vol_surface.adjusted(scale=scale)
        for i, spot in enumerate(spot_grid):
            env = _clone_env(
                pricing_env,
                spot=float(spot),
                vol_surface=vol_surface,
                div_yield=base_div_yield,
            )
            with quad_v2_refusal_hint(engine):
                pv[i, j] = float(engine.price(product, env))

    delta = derivative_1d(pv, spot_grid, axis=0)
    gamma = derivative_1d(delta, spot_grid, axis=0)
    vega = derivative_1d(pv, vol_grid, axis=1)
    return spot_grid, vol_grid, gamma, vega


def _compute_vanna_volga(
    pv_sv: np.ndarray, spot_grid: np.ndarray, vol_grid: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    delta = derivative_1d(pv_sv, spot_grid, axis=0)
    vega = derivative_1d(pv_sv, vol_grid, axis=1)
    vanna = derivative_1d(delta, vol_grid, axis=1)
    volga = derivative_1d(vega, vol_grid, axis=1)
    return vanna, volga


def _compute_bucketed_greeks(
    product: SnowballOption,
    pricing_env: PricingEnvironment,
    engine: BaseEngine,
    *,
    vol_bump: float = 0.01,
    div_bump: float = 1e-4,
) -> pd.DataFrame:
    request = BucketedGreeksRequest(
        coordinates=(
            BucketedGreekCoordinate.VOL_TENOR_VEGA,
            BucketedGreekCoordinate.CARRY_RHOQ,
        ),
        vol_bump=vol_bump,
        carry_bump=div_bump,
        difference_mode_overrides={
            BucketedGreekCoordinate.VOL_TENOR_VEGA: (
                BucketedGreekDifferenceMode.ONE_SIDED_UP
            ),
            BucketedGreekCoordinate.CARRY_RHOQ: (
                BucketedGreekDifferenceMode.ONE_SIDED_UP
            ),
        },
    )
    with quad_v2_refusal_hint(engine):
        result = GreeksCalculator().calculate_bucketed_greeks(product, pricing_env, engine, request)
    # one row per pillar (0.19.0 PILLAR default, spec C7): the two coordinates name their pillars alike
    # (``node_<tenor>y``) whether a market's own nodes or a flat market's bucket ends; a pillar only one coordinate
    # has leaves the other column NaN; the row is labelled with its bucket where one coordinate converted a bucket
    by_pillar: dict = {}
    for point in result.points:
        row = by_pillar.setdefault(point.name.split(".", 1)[1], {
            "maturity": point.maturity, "bucket": None, "bucket_vega": math.nan, "bucket_rho_q": math.nan,
        })
        if row["bucket"] is None and point.bucket is not None:
            row["bucket"] = point.bucket
        if point.status != "ok":       # a failed node (both bump directions unpriceable) stays NaN
            continue
        if point.coordinate is BucketedGreekCoordinate.VOL_TENOR_VEGA:
            row["bucket_vega"] = float(point.derivative)
        else:
            row["bucket_rho_q"] = float(point.reported)
    rows = []
    for key, row in sorted(by_pillar.items(), key=lambda kv: kv[1]["maturity"]):
        rows.append(
            {
                "bucket": row["bucket"] if row["bucket"] is not None else key,
                "bucket_vega": row["bucket_vega"],
                "bucket_rho_q": row["bucket_rho_q"],
                "bucket_rho_b": -row["bucket_rho_q"],
            }
        )

    return pd.DataFrame(rows)


def _df_to_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False, floatfmt=".6g")
    except Exception:
        return "```\n" + df.to_string(index=False) + "\n```"


def _render_pnl_summary(title: str, dist: ShockPnLDistribution) -> str:
    s = dist.summary()
    if s.get("count", 0.0) == 0.0:
        return f"### {title}\n\nNo data.\n"
    return (
        f"### {title}\n\n"
        f"- count: {int(s['count'])}\n"
        f"- mean: {s['mean']:.6f}\n"
        f"- std: {s['std']:.6f}\n"
        f"- p01/p05/p50/p95/p99: {s['p01']:.6f}, {s['p05']:.6f}, {s['p50']:.6f}, {s['p95']:.6f}, {s['p99']:.6f}\n"
    )


def _surface_payload(
    *,
    key: str,
    label: str,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    x_label: str,
    y_label: str,
    z_label: str,
) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "x": [_payload_value(v) for v in x],
        "y": [_payload_value(v) for v in y],
        "z": [
            [_payload_value(v) for v in row]
            for row in np.asarray(z, dtype=float).tolist()
        ],
        "x_label": x_label,
        "y_label": y_label,
        "z_label": z_label,
    }


def _payload_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.isoformat()
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, np.generic):
        return _payload_value(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, int | str | bool):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _records_payload(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty:
        return []
    rows = df.reset_index(drop=True).to_dict(orient="records")
    return [
        {str(key): _payload_value(value) for key, value in row.items()}
        for row in rows
    ]


def _compute_simple_stress_table(
    *,
    product: SnowballOption,
    pricing_env: PricingEnvironment,
    engine: BaseEngine,
    base_pv: float,
    base_q: float,
    base_div_yield: Carry,
) -> pd.DataFrame:
    if pricing_env.vol_surface is None:
        return pd.DataFrame()

    scenarios = [
        StressScenario(
            name="Black Monday",
            spot_shock=-0.20,
            vol_shock=0.50,
            q_shift=max(-0.02, -base_q + 1e-6),
        ),
        StressScenario(
            name="Slow Bleed",
            spot_shock=-0.05,
            vol_shock=-0.10,
            q_shift=0.0,
        ),
        StressScenario(
            name="Vol Spike",
            spot_shock=-0.03,
            vol_shock=0.30,
            q_shift=0.005,
        ),
        StressScenario(
            name="Relief Rally",
            spot_shock=0.08,
            vol_shock=-0.15,
            q_shift=0.0,
        ),
    ]
    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        shocked_spot = pricing_env.spot * (1.0 + scenario.spot_shock)
        div_yield = _shift_dividend_yield(base_div_yield, scenario.q_shift)
        vol_surface = _scale_vol_surface(
            pricing_env.vol_surface, 1.0 + scenario.vol_shock
        )
        env = _clone_env(
            pricing_env,
            spot=shocked_spot,
            vol_surface=vol_surface,
            div_yield=div_yield,
        )
        with quad_v2_refusal_hint(engine):
            pv = float(engine.price(product, env))
        rows.append(
            {
                "scenario": scenario.name,
                "spot_shock": scenario.spot_shock,
                "vol_shock": scenario.vol_shock,
                "q_shift": scenario.q_shift,
                "pv": pv,
                "pnl": pv - base_pv,
            }
        )
    return pd.DataFrame(rows)


def build_snowball_risk_snapshot(
    *,
    product: SnowballOption,
    pricing_env: PricingEnvironment,
    engine: BaseEngine,
    label: str,
    grid_spec: Optional[GridSpec] = None,
    high_accuracy_surfaces: bool = False,
) -> dict[str, Any]:
    """Build serializable full-suite risk surfaces for a Snowball snapshot."""
    if grid_spec is None:
        grid_spec = GridSpec(spot_nodes=9, q_nodes=7, vol_nodes=7)

    maturity = product.get_maturity(pricing_env)
    if maturity < 0:
        raise ValidationError(f"Product maturity must be non-negative, got {maturity}")

    base_spot = pricing_env.spot
    base_q = pricing_env.get_div_yield(maturity)
    base_vol = pricing_env.get_vol(product.strike, maturity)
    base_div_yield: Carry
    if pricing_env.div_yield is None:
        base_div_yield = FlatDividendYield(div_yield=0.0)
    else:
        base_div_yield = pricing_env.div_yield

    spot_grid = build_spot_grid(base_spot, grid_spec)
    q_grid = build_q_grid(base_q, grid_spec)
    vol_grid = build_vol_grid(base_vol, grid_spec)
    greeks_calculator = (
        GreeksCalculator(params=engine.params) if high_accuracy_surfaces else None
    )

    if greeks_calculator is None:
        pv_sq = _compute_pv_surface_sq(
            product=product,
            pricing_env=pricing_env,
            engine=engine,
            spot_grid=spot_grid,
            q_grid=q_grid,
            base_div_yield=base_div_yield,
            base_q=base_q,
        )
        pv_sv = _compute_pv_surface_sv(
            product=product,
            pricing_env=pricing_env,
            engine=engine,
            spot_grid=spot_grid,
            vol_grid=vol_grid,
            q=base_q,
            base_vol=base_vol,
            base_div_yield=base_div_yield,
            base_q=base_q,
        )
        pv_sv_q_up = _compute_pv_surface_sv(
            product=product,
            pricing_env=pricing_env,
            engine=engine,
            spot_grid=spot_grid,
            vol_grid=vol_grid,
            q=base_q + grid_spec.q_bump_for_rho,
            base_vol=base_vol,
            base_div_yield=base_div_yield,
            base_q=base_q,
        )
        surfaces = compute_surfaces_from_pv(
            spot_grid=spot_grid,
            q_grid=q_grid,
            vol_grid=vol_grid,
            pv_sq=pv_sq,
            pv_sv=pv_sv,
            pv_sv_q_up=pv_sv_q_up,
            q_bump_for_rho=grid_spec.q_bump_for_rho,
        )
        vanna_sv, volga_sv = _compute_vanna_volga(pv_sv, spot_grid, vol_grid)
    else:
        pv_sq, delta_sq, rhoq_sq, v_sq = _compute_point_surfaces_sq(
            product=product,
            pricing_env=pricing_env,
            engine=engine,
            greeks_calculator=greeks_calculator,
            spot_grid=spot_grid,
            q_grid=q_grid,
            base_div_yield=base_div_yield,
            base_q=base_q,
        )
        pv_sv, rhoq_sv, vanna_sv, volga_sv = _compute_point_surfaces_sv(
            product=product,
            pricing_env=pricing_env,
            engine=engine,
            greeks_calculator=greeks_calculator,
            spot_grid=spot_grid,
            vol_grid=vol_grid,
            q=base_q,
            base_vol=base_vol,
            base_div_yield=base_div_yield,
            base_q=base_q,
        )
        surfaces = SurfaceSet(
            spot_grid=spot_grid,
            q_grid=q_grid,
            vol_grid=vol_grid,
            pv_sq=pv_sq,
            delta_sq=delta_sq,
            rhoq_sq=rhoq_sq,
            v_sq=v_sq,
            pv_sv=pv_sv,
            rhoq_sv=rhoq_sv,
        )

    gamma_sq = derivative_1d(surfaces.delta_sq, spot_grid, axis=0)
    vega_sv = derivative_1d(surfaces.pv_sv, vol_grid, axis=1)

    charm_sq = None
    color_sq = None
    theta_base = None
    time_bump = float(grid_spec.time_bump_years)
    if time_bump > 0.0:
        bumped_date = pricing_env.valuation_date + timedelta(days=int(time_bump * 365))
        bumped_env = _clone_env(pricing_env, valuation_date=bumped_date)
        bumped_maturity = _bumped_maturity(product, time_bump, bumped_date, bumped_env)
        if bumped_maturity > 0.0:
            theta_step = (time_bump, bumped_date)
            step = shift_for_theta(product, pricing_env, *theta_step)
            with quad_v2_refusal_hint(engine):
                pv_bumped = bumped_value(engine, step)
                theta_base = (pv_bumped - float(engine.price(product, pricing_env))) / time_bump
            bumped_div_yield = (
                FlatDividendYield(div_yield=0.0)
                if bumped_env.div_yield is None
                else bumped_env.div_yield
            )
            bumped_q = bumped_env.get_div_yield(bumped_maturity)
            if greeks_calculator is None:
                pv_sq_bumped = _compute_pv_surface_sq(
                    product=product,
                    pricing_env=pricing_env,
                    engine=engine,
                    spot_grid=spot_grid,
                    q_grid=q_grid,
                    base_div_yield=bumped_div_yield,
                    base_q=bumped_q,
                    theta_step=theta_step,
                )
                delta_bumped = derivative_1d(pv_sq_bumped, spot_grid, axis=0)
            else:
                delta_bumped = _compute_delta_surface_sq(
                    product=product,
                    pricing_env=pricing_env,
                    engine=engine,
                    greeks_calculator=greeks_calculator,
                    spot_grid=spot_grid,
                    q_grid=q_grid,
                    base_div_yield=bumped_div_yield,
                    base_q=bumped_q,
                    theta_step=theta_step,
                )
            gamma_bumped = derivative_1d(delta_bumped, spot_grid, axis=0)
            charm_sq = (delta_bumped - surfaces.delta_sq) / time_bump
            color_sq = (gamma_bumped - gamma_sq) / time_bump

    with quad_v2_refusal_hint(engine):
        base_pv = float(engine.price(product, pricing_env))
    spot_idx = _nearest_index(spot_grid, base_spot)
    q_idx = _nearest_index(q_grid, base_q)
    vol_idx = _nearest_index(vol_grid, base_vol)
    base_metrics = {
        "pv": base_pv,
        "spot": base_spot,
        "q": base_q,
        "vol": base_vol,
        "delta": float(surfaces.delta_sq[spot_idx, q_idx]),
        "gamma": float(gamma_sq[spot_idx, q_idx]),
        "vega": float(vega_sv[spot_idx, vol_idx]),
        "rhoq": float(surfaces.rhoq_sq[spot_idx, q_idx]),
        "rhob": float(-surfaces.rhoq_sq[spot_idx, q_idx]),
        "theta": theta_base,
    }

    ko_barriers, ko_times = _extract_barrier_profile(
        product=product, pricing_env=pricing_env, barrier_type="ko"
    )
    ki_barriers, ki_times = _extract_barrier_profile(
        product=product, pricing_env=pricing_env, barrier_type="ki"
    )
    ko_level, ko_time = _next_barrier_snapshot(
        barriers=ko_barriers,
        observation_times=ko_times,
        fallback_barrier=_first_barrier_value(product.barrier_config.ko_barrier),
        fallback_time=maturity,
        breached_above=not product.is_reverse,
    )
    ki_level, ki_time = _next_barrier_snapshot(
        barriers=ki_barriers,
        observation_times=ki_times,
        fallback_barrier=_first_barrier_value(product.barrier_config.ki_barrier),
        fallback_time=maturity,
        breached_above=bool(product.is_reverse),
    )
    _, ko_pct, ko_sigma = _barrier_distance_metrics(
        spot=base_spot,
        barrier=ko_level,
        time_to_barrier=ko_time,
        pricing_env=pricing_env,
        product=product,
    )
    _, ki_pct, ki_sigma = _barrier_distance_metrics(
        spot=base_spot,
        barrier=ki_level,
        time_to_barrier=ki_time,
        pricing_env=pricing_env,
        product=product,
    )

    ladder_spot_shocks = [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10]
    ladder_vol_shocks = [-0.05, 0.0, 0.05]
    ladder_df, ladder_worst_pnl, ladder_worst_cell = _compute_scenario_ladder(
        product,
        pricing_env,
        engine,
        ladder_spot_shocks,
        ladder_vol_shocks,
    )
    bucketed_df = _compute_bucketed_greeks(product, pricing_env, engine)
    stress_df = _compute_simple_stress_table(
        product=product,
        pricing_env=pricing_env,
        engine=engine,
        base_pv=base_pv,
        base_q=base_q,
        base_div_yield=base_div_yield,
    )

    surface_payloads = [
        _surface_payload(
            key="pv_spot_div",
            label="PV vs Spot x Dividend",
            x=q_grid,
            y=spot_grid,
            z=surfaces.pv_sq,
            x_label="Dividend yield q",
            y_label="Spot",
            z_label="PV",
        ),
        _surface_payload(
            key="delta_spot_div",
            label="Delta vs Spot x Dividend",
            x=q_grid,
            y=spot_grid,
            z=surfaces.delta_sq,
            x_label="Dividend yield q",
            y_label="Spot",
            z_label="Delta",
        ),
        _surface_payload(
            key="gamma_spot_div",
            label="Gamma vs Spot x Dividend",
            x=q_grid,
            y=spot_grid,
            z=gamma_sq,
            x_label="Dividend yield q",
            y_label="Spot",
            z_label="Gamma",
        ),
        _surface_payload(
            key="rhoq_spot_div",
            label="Dividend Rho vs Spot x Dividend",
            x=q_grid,
            y=spot_grid,
            z=surfaces.rhoq_sq,
            x_label="Dividend yield q",
            y_label="Spot",
            z_label="RhoQ",
        ),
        _surface_payload(
            key="rhob_spot_div",
            label="Basis Rho vs Spot x Dividend",
            x=q_grid,
            y=spot_grid,
            z=-surfaces.rhoq_sq,
            x_label="Dividend yield q",
            y_label="Spot",
            z_label="RhoB",
        ),
        _surface_payload(
            key="cross_s_q",
            label="Spot-Dividend Cross Sensitivity",
            x=q_grid,
            y=spot_grid,
            z=surfaces.v_sq,
            x_label="Dividend yield q",
            y_label="Spot",
            z_label="d2V/dSdq",
        ),
        _surface_payload(
            key="rhoq_spot_vol",
            label="Dividend Rho vs Spot x Vol",
            x=vol_grid,
            y=spot_grid,
            z=surfaces.rhoq_sv,
            x_label="Volatility",
            y_label="Spot",
            z_label="RhoQ",
        ),
        _surface_payload(
            key="vanna_spot_vol",
            label="Vanna vs Spot x Vol",
            x=vol_grid,
            y=spot_grid,
            z=vanna_sv,
            x_label="Volatility",
            y_label="Spot",
            z_label="Vanna",
        ),
        _surface_payload(
            key="volga_spot_vol",
            label="Volga vs Spot x Vol",
            x=vol_grid,
            y=spot_grid,
            z=volga_sv,
            x_label="Volatility",
            y_label="Spot",
            z_label="Volga",
        ),
    ]
    if charm_sq is not None and color_sq is not None:
        surface_payloads.extend(
            [
                _surface_payload(
                    key="charm_spot_div",
                    label="Charm vs Spot x Dividend",
                    x=q_grid,
                    y=spot_grid,
                    z=charm_sq,
                    x_label="Dividend yield q",
                    y_label="Spot",
                    z_label="Charm",
                ),
                _surface_payload(
                    key="color_spot_div",
                    label="Color vs Spot x Dividend",
                    x=q_grid,
                    y=spot_grid,
                    z=color_sq,
                    x_label="Dividend yield q",
                    y_label="Spot",
                    z_label="Color",
                ),
            ]
        )

    barrier_surfaces: list[dict[str, Any]] = []
    for barrier_key, barrier_label, barrier_level in [
        ("ko", "KO", ko_level),
        ("ki", "KI", ki_level),
    ]:
        if barrier_level is None:
            continue
        zoom_spot, zoom_vol, zoom_gamma, zoom_vega = _compute_barrier_zoom_surfaces(
            product=product,
            pricing_env=pricing_env,
            engine=engine,
            barrier_level=barrier_level,
            vol_grid=vol_grid,
            base_vol=base_vol,
            base_div_yield=base_div_yield,
        )
        barrier_surfaces.extend(
            [
                _surface_payload(
                    key=f"barrier_{barrier_key}_gamma",
                    label=f"{barrier_label} Barrier Zoom Gamma",
                    x=zoom_vol,
                    y=zoom_spot,
                    z=zoom_gamma,
                    x_label="Volatility",
                    y_label="Spot",
                    z_label="Gamma",
                ),
                _surface_payload(
                    key=f"barrier_{barrier_key}_vega",
                    label=f"{barrier_label} Barrier Zoom Vega",
                    x=zoom_vol,
                    y=zoom_spot,
                    z=zoom_vega,
                    x_label="Volatility",
                    y_label="Spot",
                    z_label="Vega",
                ),
            ]
        )

    with quad_v2_refusal_hint(engine):
        produced = engine.calculate_event_stats(product, pricing_env)
    conditional_cashflows: list[dict[str, Any]] = []
    if produced is not None:
        engine_stats = checked_event_statistics(produced)
        conditional_cashflows = _records_payload(
            _render_conditional_cashflow_table(
                engine_stats.require("observations.times"),
                engine_stats.require("observations.probability"),
                _ko_cash(engine_stats),
            )
        )

    return {
        "label": label,
        "valuation_date": pricing_env.valuation_date.isoformat(),
        "surface_mode": "point-greeks" if high_accuracy_surfaces else "finite-difference",
        "base": base_metrics,
        "barrier_watch": {
            "ko_level": ko_level,
            "ko_time": ko_time,
            "ko_pct_distance": ko_pct,
            "ko_sigma_distance": ko_sigma,
            "ki_level": ki_level,
            "ki_time": ki_time,
            "ki_pct_distance": ki_pct,
            "ki_sigma_distance": ki_sigma,
        },
        "surfaces": surface_payloads,
        "barrier_surfaces": barrier_surfaces,
        "scenario_ladder": {
            "spot_shocks": [_format_shock_label(v) for v in ladder_spot_shocks],
            "vol_shocks": [_format_shock_label(v) for v in ladder_vol_shocks],
            "z": ladder_df.astype(float).values.tolist(),
            "rows": list(ladder_df.index),
            "columns": list(ladder_df.columns),
            "worst_pnl": ladder_worst_pnl,
            "worst_cell": {
                "spot_shock": _format_shock_label(ladder_worst_cell[0]),
                "vol_shock": _format_shock_label(ladder_worst_cell[1]),
            },
        },
        "stress_table": _records_payload(stress_df),
        "bucketed_greeks": _records_payload(bucketed_df),
        "conditional_cashflows": conditional_cashflows,
    }


def generate_snowball_risk_report(
    *,
    product: SnowballOption,
    pricing_env: PricingEnvironment,
    output_dir: Path,
    grid_spec: Optional[GridSpec] = None,
    engine_preference: Sequence[str] = ("quad", "pde", "mc"),
    quad_params: Optional[QuadParams] = None,
    quad_engine: QuadEngineChoice = "v2",
    quad_v2_params: Optional[QuadV2Params] = None,
    pde_params: Optional[PDEParams] = None,
    mc_params: Optional[MCParams] = None,
    analyzer_mc_params: Optional[MCParams] = None,
    historical_spot: Optional[Sequence[float]] = None,
    historical_q: Optional[Sequence[float]] = None,
    skew_smile_shock: Optional[SkewSmileShock] = None,
    stress_scenarios: Optional[Sequence[object]] = None,
    high_accuracy_surfaces: bool = False,
) -> ReportResult:
    if grid_spec is None:
        grid_spec = GridSpec()
    skew_smile_shock = _coerce_skew_smile_shock(skew_smile_shock)

    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    maturity = product.get_maturity(pricing_env)
    if maturity < 0:
        raise ValidationError(f"Product maturity must be non-negative, got {maturity}")

    base_spot = pricing_env.spot
    base_q = pricing_env.get_div_yield(maturity)
    base_vol = pricing_env.get_vol(product.strike, maturity)
    if pricing_env.div_yield is None:
        base_div_yield: Carry = FlatDividendYield(div_yield=0.0)
    else:
        base_div_yield = pricing_env.div_yield
    if stress_scenarios is None or len(stress_scenarios) == 0:
        stress_scenarios = _coerce_stress_scenarios(
            [
                {
                    "name": "Black Monday",
                    "spot_shock": -0.20,
                    "vol_shock": 0.50,
                    "q_shift": -0.02,
                },
                {
                    "name": "Slow Bleed (1M)",
                    "spot_shock": -0.05,
                    "vol_shock": -0.10,
                    "q_shift": 0.0,
                },
            ],
            base_q=base_q,
        )
    else:
        stress_scenarios = _coerce_stress_scenarios(stress_scenarios, base_q=base_q)

    ko_barriers, ko_times = _extract_barrier_profile(
        product=product, pricing_env=pricing_env, barrier_type="ko"
    )
    ki_barriers, ki_times = _extract_barrier_profile(
        product=product, pricing_env=pricing_env, barrier_type="ki"
    )
    ko_barrier, ko_time = _next_barrier_snapshot(
        barriers=ko_barriers,
        observation_times=ko_times,
        fallback_barrier=_first_barrier_value(product.barrier_config.ko_barrier),
        fallback_time=maturity,
        breached_above=not product.is_reverse,
    )
    ki_barrier, ki_time = _next_barrier_snapshot(
        barriers=ki_barriers,
        observation_times=ki_times,
        fallback_barrier=_first_barrier_value(product.barrier_config.ki_barrier),
        fallback_time=maturity,
        breached_above=bool(product.is_reverse),
    )
    ko_level, ko_pct, ko_sigma = _barrier_distance_metrics(
        spot=base_spot,
        barrier=ko_barrier,
        time_to_barrier=ko_time,
        pricing_env=pricing_env,
        product=product,
    )
    ki_level, ki_pct, ki_sigma = _barrier_distance_metrics(
        spot=base_spot,
        barrier=ki_barrier,
        time_to_barrier=ki_time,
        pricing_env=pricing_env,
        product=product,
    )
    barrier_watch = "Barrier Watch:\n" + "\n".join(
        [
            _format_barrier_watch("Next KO", ko_level, ko_time, ko_pct, ko_sigma),
            _format_barrier_watch("Next KI", ki_level, ki_time, ki_pct, ki_sigma),
        ]
    )

    engine, engine_used = _select_snowball_pricing_engine(
        preference=engine_preference,
        quad_params=quad_params,
        quad_engine=quad_engine,
        quad_v2_params=quad_v2_params,
        pde_params=pde_params,
        mc_params=mc_params,
        product=product,
    )
    with quad_v2_refusal_hint(engine):
        base_pv = float(engine.price(product, pricing_env))
    skew_smile_pnl = _skew_smile_pnl(product=product, pricing_env=pricing_env, engine=engine,
                                     skew_smile_shock=skew_smile_shock, base_pv=base_pv)

    spot_grid = build_spot_grid(base_spot, grid_spec)
    q_grid = build_q_grid(base_q, grid_spec)
    vol_grid = build_vol_grid(base_vol, grid_spec)

    greeks_calculator = (
        GreeksCalculator(params=engine.params) if high_accuracy_surfaces else None
    )

    if greeks_calculator is None:
        pv_sq = _compute_pv_surface_sq(
            product=product,
            pricing_env=pricing_env,
            engine=engine,
            spot_grid=spot_grid,
            q_grid=q_grid,
            base_div_yield=base_div_yield,
            base_q=base_q,
        )
        pv_sv = _compute_pv_surface_sv(
            product=product,
            pricing_env=pricing_env,
            engine=engine,
            spot_grid=spot_grid,
            vol_grid=vol_grid,
            q=base_q,
            base_vol=base_vol,
            base_div_yield=base_div_yield,
            base_q=base_q,
        )
        pv_sv_q_up = _compute_pv_surface_sv(
            product=product,
            pricing_env=pricing_env,
            engine=engine,
            spot_grid=spot_grid,
            vol_grid=vol_grid,
            q=base_q + grid_spec.q_bump_for_rho,
            base_vol=base_vol,
            base_div_yield=base_div_yield,
            base_q=base_q,
        )
        surfaces = compute_surfaces_from_pv(
            spot_grid=spot_grid,
            q_grid=q_grid,
            vol_grid=vol_grid,
            pv_sq=pv_sq,
            pv_sv=pv_sv,
            pv_sv_q_up=pv_sv_q_up,
            q_bump_for_rho=grid_spec.q_bump_for_rho,
        )
        vanna_sv, volga_sv = _compute_vanna_volga(pv_sv, spot_grid, vol_grid)
    else:
        pv_sq, delta_sq, rhoq_sq, v_sq = _compute_point_surfaces_sq(
            product=product,
            pricing_env=pricing_env,
            engine=engine,
            greeks_calculator=greeks_calculator,
            spot_grid=spot_grid,
            q_grid=q_grid,
            base_div_yield=base_div_yield,
            base_q=base_q,
        )
        pv_sv, rhoq_sv, vanna_sv, volga_sv = _compute_point_surfaces_sv(
            product=product,
            pricing_env=pricing_env,
            engine=engine,
            greeks_calculator=greeks_calculator,
            spot_grid=spot_grid,
            vol_grid=vol_grid,
            q=base_q,
            base_vol=base_vol,
            base_div_yield=base_div_yield,
            base_q=base_q,
        )
        surfaces = SurfaceSet(
            spot_grid=spot_grid,
            q_grid=q_grid,
            vol_grid=vol_grid,
            pv_sq=pv_sq,
            delta_sq=delta_sq,
            rhoq_sq=rhoq_sq,
            v_sq=v_sq,
            pv_sv=pv_sv,
            rhoq_sv=rhoq_sv,
        )
    gamma_sq = derivative_1d(surfaces.delta_sq, spot_grid, axis=0)

    charm_sq = None
    color_sq = None
    theta_base = None
    time_bump = float(grid_spec.time_bump_years)
    if time_bump > 0.0:
        bumped_date = pricing_env.valuation_date + timedelta(days=int(time_bump * 365))
        bumped_env = _clone_env(pricing_env, valuation_date=bumped_date)
        bumped_maturity = _bumped_maturity(product, time_bump, bumped_date, bumped_env)
        if bumped_maturity > 0.0:
            theta_step = (time_bump, bumped_date)
            step = shift_for_theta(product, pricing_env, *theta_step)
            with quad_v2_refusal_hint(engine):
                pv_bumped = bumped_value(engine, step)
            theta_base = (pv_bumped - base_pv) / time_bump
            if bumped_env.div_yield is None:
                bumped_div_yield: Carry = FlatDividendYield(div_yield=0.0)
            else:
                bumped_div_yield = bumped_env.div_yield
            bumped_q = bumped_env.get_div_yield(bumped_maturity)
            if greeks_calculator is None:
                pv_sq_bumped = _compute_pv_surface_sq(
                    product=product,
                    pricing_env=pricing_env,
                    engine=engine,
                    spot_grid=spot_grid,
                    q_grid=q_grid,
                    base_div_yield=bumped_div_yield,
                    base_q=bumped_q,
                    theta_step=theta_step,
                )
                delta_bumped = derivative_1d(pv_sq_bumped, spot_grid, axis=0)
            else:
                delta_bumped = _compute_delta_surface_sq(
                    product=product,
                    pricing_env=pricing_env,
                    engine=engine,
                    greeks_calculator=greeks_calculator,
                    spot_grid=spot_grid,
                    q_grid=q_grid,
                    base_div_yield=bumped_div_yield,
                    base_q=bumped_q,
                    theta_step=theta_step,
                )
            gamma_bumped = derivative_1d(delta_bumped, spot_grid, axis=0)
            charm_sq = (delta_bumped - surfaces.delta_sq) / time_bump
            color_sq = (gamma_bumped - gamma_sq) / time_bump

    vega_sv = derivative_1d(pv_sv, vol_grid, axis=1)
    spot_idx = _nearest_index(spot_grid, base_spot)
    q_idx = _nearest_index(q_grid, base_q)
    vol_idx = _nearest_index(vol_grid, base_vol)
    if greeks_calculator is None:
        base_delta = float(surfaces.delta_sq[spot_idx, q_idx])
        base_gamma = float(gamma_sq[spot_idx, q_idx])
        base_vega = float(vega_sv[spot_idx, vol_idx])
    else:
        with quad_v2_refusal_hint(engine):
            base_greeks = greeks_calculator.calculate(
                product,
                pricing_env,
                engine,
                greeks=[EquityGreek.DELTA, EquityGreek.GAMMA, EquityGreek.VEGA],
            )
        base_delta = float(base_greeks["delta"])
        base_gamma = float(base_greeks["gamma"])
        base_vega = float(base_greeks["vega"])
    status = "Safe Zone"
    if ki_sigma is not None and abs(ki_sigma) < 0.5:
        status = "Knock-In Danger Zone"
    elif ko_sigma is not None and abs(ko_sigma) < 0.5:
        status = "Knock-Out Likely"

    barrier_zoom_lines = []
    if ko_level is not None:
        ko_spot_grid, ko_vol_grid, ko_gamma, ko_vega = _compute_barrier_zoom_surfaces(
            product=product,
            pricing_env=pricing_env,
            engine=engine,
            barrier_level=ko_level,
            vol_grid=vol_grid,
            base_vol=base_vol,
            base_div_yield=base_div_yield,
        )
        save_heatmap(
            x=ko_spot_grid,
            y=ko_vol_grid,
            z=ko_gamma,
            title="KO Barrier Zoom Gamma vs Spot×Vol",
            xlabel="Volatility σ",
            ylabel="Spot",
            colorbar_label="Gamma",
            path=plots_dir / "barrier_ko_gamma.png",
        )
        save_heatmap(
            x=ko_spot_grid,
            y=ko_vol_grid,
            z=ko_vega,
            title="KO Barrier Zoom Vega vs Spot×Vol",
            xlabel="Volatility σ",
            ylabel="Spot",
            colorbar_label="Vega",
            path=plots_dir / "barrier_ko_vega.png",
        )
        barrier_zoom_lines.append("- KO barrier: `plots/barrier_ko_gamma.png`, `plots/barrier_ko_vega.png`")

    if ki_level is not None:
        ki_spot_grid, ki_vol_grid, ki_gamma, ki_vega = _compute_barrier_zoom_surfaces(
            product=product,
            pricing_env=pricing_env,
            engine=engine,
            barrier_level=ki_level,
            vol_grid=vol_grid,
            base_vol=base_vol,
            base_div_yield=base_div_yield,
        )
        save_heatmap(
            x=ki_spot_grid,
            y=ki_vol_grid,
            z=ki_gamma,
            title="KI Barrier Zoom Gamma vs Spot×Vol",
            xlabel="Volatility σ",
            ylabel="Spot",
            colorbar_label="Gamma",
            path=plots_dir / "barrier_ki_gamma.png",
        )
        save_heatmap(
            x=ki_spot_grid,
            y=ki_vol_grid,
            z=ki_vega,
            title="KI Barrier Zoom Vega vs Spot×Vol",
            xlabel="Volatility σ",
            ylabel="Spot",
            colorbar_label="Vega",
            path=plots_dir / "barrier_ki_vega.png",
        )
        barrier_zoom_lines.append("- KI barrier: `plots/barrier_ki_gamma.png`, `plots/barrier_ki_vega.png`")

    barrier_zoom_section = "No barrier zoom plots generated."
    if barrier_zoom_lines:
        barrier_zoom_section = "\n".join(barrier_zoom_lines)

    # Scenario ladder
    ladder_spot_shocks = [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10]
    ladder_vol_shocks = [-0.05, 0.0, 0.05]
    ladder_df, ladder_worst_pnl, ladder_worst_cell = _compute_scenario_ladder(
        product,
        pricing_env,
        engine,
        ladder_spot_shocks,
        ladder_vol_shocks,
    )
    stress_df = _compute_stress_scenarios(
        product=product,
        pricing_env=pricing_env,
        engine=engine,
        base_pv=base_pv,
        scenarios=stress_scenarios,
    )

    # Bucketed Greeks
    bucketed_df = _compute_bucketed_greeks(product, pricing_env, engine)

    # Risk-neutral event stats / cashflow attribution: the engine's statistics (read as
    # EventStatistics), else the MC path analyzer's (the same type).
    with quad_v2_refusal_hint(engine):
        produced = engine.calculate_event_stats(product, pricing_env)
    analyzer: Optional[AutocallablePathAnalyzer] = None
    if produced is not None:
        event_stats = checked_event_statistics(produced)
    else:
        if analyzer_mc_params is None:
            analyzer_mc_params = MCParams(num_paths=20000, time_steps=252)
        analyzer = AutocallablePathAnalyzer(
            mc_params=analyzer_mc_params, q_bump=grid_spec.q_bump_for_rho
        )
        event_stats = analyzer.analyze_snowball_risk_neutral(product, pricing_env)
    event_df = _render_event_stats_table(event_stats)

    prob_ki_text = _statistic_text(event_stats, "knock_in.probability")
    prob_ki_settle_text = _statistic_text(event_stats, "ki_settlement.probability")
    prob_ko_total = float(np.sum(event_stats.require("observations.probability")))
    conditional_df = _render_conditional_cashflow_table(
        event_stats.require("observations.times"),
        event_stats.require("observations.probability"),
        _ko_cash(event_stats),
    )

    post_ki = _is_post_ki_state(base_spot, ki_level, product.is_reverse)
    if post_ki:
        lifecycle_context = (
            "Post-KI state (spot beyond KI barrier). Focus on Delta/Gamma and recovery risk.\n"
            f"- Recovery probability (proxy: KO before maturity): {prob_ko_total:.6f}"
        )
    else:
        lifecycle_context = (
            "Pre-KI state. Focus on KO vs KI probabilities.\n"
            f"- P(KO before maturity): {prob_ko_total:.6f}\n"
            f"- P(KI before any KO): {prob_ki_text}\n"
            f"- P(matured knocked in): {prob_ki_settle_text}"
        )

    # Historical replay (optional): apply shocks to today's state (no roll-down)
    hist_section = ""
    if historical_spot is not None and historical_q is not None:
        if analyzer is None:
            if analyzer_mc_params is None:
                analyzer_mc_params = MCParams(num_paths=20000, time_steps=252)
            analyzer = AutocallablePathAnalyzer(
                mc_params=analyzer_mc_params, q_bump=grid_spec.q_bump_for_rho
            )

        def price_from_shock(spot_mult: float, q_shift: float) -> float:
            div_yield = _shifted_div(base_div_yield, q_shift)
            shocked_env = _clone_env(
                pricing_env, spot=base_spot * spot_mult, div_yield=div_yield
            )
            with quad_v2_refusal_hint(engine):
                return float(engine.price(product, shocked_env))

        dist = analyzer.historical_shock_pnl(
            base_price=base_pv,
            price_fn=price_from_shock,
            spot_series=historical_spot,
            q_series=historical_q,
            horizon_steps=1,
        )
        hist_section = _render_pnl_summary("Historical Shock PnL (1-step)", dist)
    else:
        hist_section = "## Historical analysis\nNo historical series provided."

    # Plots
    save_line_plot(
        x=spot_grid,
        y=surfaces.pv_sq[:, int(len(q_grid) / 2)],
        title="PV vs Spot (q fixed at q0)",
        xlabel="Spot",
        ylabel="PV",
        path=plots_dir / "pv_vs_spot.png",
    )
    save_heatmap(
        x=spot_grid,
        y=q_grid,
        z=surfaces.rhoq_sq,
        title="DividendRho (per 1% q) vs Spot×Dividend",
        xlabel="Dividend yield q",
        ylabel="Spot",
        colorbar_label="RhoQ",
        path=plots_dir / "rhoq_spot_div.png",
    )
    save_heatmap(
        x=spot_grid,
        y=vol_grid,
        z=surfaces.rhoq_sv,
        title="DividendRho (per 1% q) vs Spot×Vol",
        xlabel="Volatility σ",
        ylabel="Spot",
        colorbar_label="RhoQ",
        path=plots_dir / "rhoq_spot_vol.png",
    )
    save_heatmap(
        x=spot_grid,
        y=q_grid,
        z=surfaces.delta_sq,
        title="Delta vs Spot×Dividend",
        xlabel="Dividend yield q",
        ylabel="Spot",
        colorbar_label="Delta",
        path=plots_dir / "delta_spot_div.png",
    )
    save_heatmap(
        x=spot_grid,
        y=q_grid,
        z=surfaces.v_sq,
        title="Cross Sensitivity ∂²V/(∂S∂q) vs Spot×Dividend",
        xlabel="Dividend yield q",
        ylabel="Spot",
        colorbar_label="V_Sq",
        path=plots_dir / "cross_s_q.png",
    )
    save_heatmap(
        x=spot_grid,
        y=vol_grid,
        z=vanna_sv,
        title="Vanna ∂²V/(∂S∂σ) vs Spot×Vol",
        xlabel="Volatility σ",
        ylabel="Spot",
        colorbar_label="Vanna",
        path=plots_dir / "vanna_spot_vol.png",
    )
    save_heatmap(
        x=spot_grid,
        y=vol_grid,
        z=volga_sv,
        title="Volga ∂²V/(∂σ²) vs Spot×Vol",
        xlabel="Volatility σ",
        ylabel="Spot",
        colorbar_label="Volga",
        path=plots_dir / "volga_spot_vol.png",
    )
    charm_color_section = "Charm/Color not computed."
    if charm_sq is not None and color_sq is not None:
        save_heatmap(
            x=spot_grid,
            y=q_grid,
            z=charm_sq,
            title="Charm ∂Δ/∂t vs Spot×Dividend",
            xlabel="Dividend yield q",
            ylabel="Spot",
            colorbar_label="Charm",
            path=plots_dir / "charm_spot_div.png",
        )
        save_heatmap(
            x=spot_grid,
            y=q_grid,
            z=color_sq,
            title="Color ∂Γ/∂t vs Spot×Dividend",
            xlabel="Dividend yield q",
            ylabel="Spot",
            colorbar_label="Color",
            path=plots_dir / "color_spot_div.png",
        )
        charm_color_section = "- `plots/charm_spot_div.png`, `plots/color_spot_div.png`"

    # Markdown report
    report_md = output_dir / "risk_report.md"
    event_table_md = _df_to_markdown(event_df)

    stress_passed = (
        (stress_df["pnl"] > -0.5 * base_pv).all() if not stress_df.empty else True
    )
    stress_status = "passes" if stress_passed else "fails"

    basis_rho_note = (
        "Basis mapping (China index futures): define carry/basis `b = r - q`, so `RhoB = ∂V/∂b = -∂V/∂q = -RhoQ`."
    )
    ladder_md = _df_to_markdown(ladder_df)
    stress_md = _df_to_markdown(stress_df)
    bucketed_md = _df_to_markdown(bucketed_df)
    conditional_md = _df_to_markdown(conditional_df)
    if skew_smile_shock is None or (
        skew_smile_shock.skew == 0.0 and skew_smile_shock.smile == 0.0
    ):
        skew_smile_block = "Skew/smile shock not configured."
    else:
        skew_smile_block = (
            "Skew/smile shock model: "
            "`vol = base + skew * ln(K/S) + smile * ln(K/S)^2`\n"
            f"- skew: {skew_smile_shock.skew:.6f}\n"
            f"- smile: {skew_smile_shock.smile:.6f}\n"
            f"- PV impact: {skew_smile_pnl:.6f}"
        )
    theta_line = f"{theta_base:.6f}" if theta_base is not None else "n/a"
    executive_block = (
        f"- Status: {status}\n"
        f"- PV: {base_pv:.6f}; Delta: {base_delta:.6f}; Gamma: {base_gamma:.6f}; "
        f"Vega: {base_vega:.6f}; Theta: {theta_line}\n"
        f"{barrier_watch}"
    )
    # pv is read directly: it is the engine's price() (never listed in unavailable)
    event_block = (
        f"- PV (event statistics; statistics: {event_stats.provenance.statistics_model}): {event_stats.pv:.6f}\n"
        f"{_standard_error_text(event_stats)}"
        f"- P(KI before any KO): {prob_ki_text}\n"
        f"- P(matured knocked in): {prob_ki_settle_text}\n"
        f"- PV reconciliation error (PV - sum(expected discounted cashflows)): {_reconciliation_text(event_stats)}\n"
        f"{_unavailable_text(event_stats)}\n"
        f"{event_table_md}"
    )
    surface_mode = "point-greeks" if greeks_calculator is not None else "finite-difference"
    content = f"""# Autocallable Risk Profile Report (Snowball)

**Generated**: {datetime.now().isoformat(timespec="seconds")}

## 1. Executive Dashboard (Traffic Light)
*Goal: Instant situational awareness for the trader/manager.*

{executive_block}

**Risk Interpretation**: [ADD INTERPRETATION: e.g., The product is currently in a {status.lower()}. Main risk is { "gamma-pinning near KO" if "KO" in status else "delta-buyback on KI" if "KI" in status else "theta decay" }.]

## 2. Product & Market Snapshot
- **Engine used**: `{engine_used}`
- **Pricing Mode**: {"point-greeks" if greeks_calculator is not None else "finite-difference"}
- **PV (Base)**: {base_pv:.6f}
- **Spot S0**: {base_spot:.6f}
- **Dividend q0**: {base_q:.6f}
- **Vol σ0**: {base_vol:.6f}

## 3. Barrier Risk (Zoom)
*Goal: Understand "cliff-edge" effects near barriers.*

- Barrier zoom grid: ±2% around KO/KI level, spot nodes=21
{barrier_zoom_section}

**Interpretation**: Near-barrier Gamma spikes indicate significant hedging costs if the underlying oscillates around the barrier level.

## 4. Required Surfaces & Greeks
*Goal: Visualize sensitivities across the spot/vol/dividend space.*

- Surface mode: {surface_mode}
- **Dividend / Basis Risk**: {basis_rho_note}
- **DividendRho surfaces**: `plots/rhoq_spot_div.png`, `plots/rhoq_spot_vol.png`
- **Delta & Cross-Gamma**: `plots/delta_spot_div.png`, `plots/cross_s_q.png`
- **Advanced Volatility Risk**: Vanna/Volga surfaces: `plots/vanna_spot_vol.png`, `plots/volga_spot_vol.png`
- {skew_smile_block}
- **Higher-Order Time Greeks**: {charm_color_section}

**Interpretation**: High Vanna suggests that your Delta hedge will become unstable if volatility spikes.

## 5. Scenario Ladder (Spot × Vol)
*Goal: PnL impact of discrete market moves.*

- Spot shocks: {', '.join(_format_shock_label(s) for s in ladder_spot_shocks)}
- Vol shocks: {', '.join(_format_shock_label(v) for v in ladder_vol_shocks)}
- **Worst Case**: {_format_shock_label(ladder_worst_cell[0])} spot × {_format_shock_label(ladder_worst_cell[1])} vol results in PnL of **{ladder_worst_pnl:.6f}**.

{ladder_md}

**Interpretation**: The portfolio's largest vulnerability is a correlated move in spot and vol.

## 6. Bucketed Greeks (Term Structure)
*Goal: Identify risk concentration along the maturity curve.*

- Bucketed Vega is per +1 vol point (0.01).
- Bucketed Dividend Rho is per +1% dividend yield (0.01); Basis Rho = -Dividend Rho.

{bucketed_md}

**Interpretation**: Risk is concentrated in the {bucketed_df.iloc[bucketed_df['bucket_vega'].abs().argmax()]['bucket'] if not bucketed_df.empty else "long-end"} bucket.

## 7. Risk-Neutral Event Stats & Cashflow
*Goal: Expected lifecycle and cashflow timing.*

### Lifecycle Context
{lifecycle_context}

{event_block}

### Conditional Cashflow Projection
*Expected payoff given that Knock-Out occurs at each specific observation date.*

{conditional_md}

## 8. Historical & Stress Analysis
*Goal: Resilience against extreme market shocks.*

### Stress Scenarios
{stress_md}

{hist_section}

**Interpretation**: Stress tests indicate the product {stress_status} basic resilience checks at a 50% equity loss threshold.
"""
    report_md.write_text(content, encoding="utf-8")

    return ReportResult(report_path=report_md, output_dir=output_dir)


def _load_input_module(path: Path):
    spec = importlib.util.spec_from_file_location("risk_report_input", str(path))
    if spec is None or spec.loader is None:
        raise ValidationError(f"Unable to load input module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[misc]
    return module


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Snowball autocallable risk profile report.")
    p.add_argument("--input", type=str, required=True, help="Path to a python file providing build_product/build_env.")
    p.add_argument("--out", type=str, default=".gemini/tmp/snowball_risk_report", help="Output directory for report artifacts.")
    p.add_argument("--engine", type=str, default="quad,pde,mc", help="Engine preference order, comma-separated.")
    p.add_argument(
        "--quad-engine",
        choices=("v2", "v1"),
        default="v2",
        help="QUAD family for the 'quad' engine: v2 (default) or v1 (QUAD V1, QuadParams(grid_points=301)).",
    )
    p.add_argument("--paths", type=int, default=20000, help="MC paths for event stats.")
    p.add_argument("--steps", type=int, default=252, help="MC time steps for event stats.")
    p.add_argument("--fast", action="store_true", help="Use smaller grids for quicker runs.")
    p.add_argument("--spot-nodes", type=int, default=None, help="Override spot grid nodes.")
    p.add_argument("--q-nodes", type=int, default=None, help="Override dividend grid nodes.")
    p.add_argument("--vol-nodes", type=int, default=None, help="Override vol grid nodes.")
    p.add_argument(
        "--high-accuracy",
        action="store_true",
        help="Compute surfaces using per-node GreeksCalculator (slower, higher fidelity).",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    input_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()

    module = _load_input_module(input_path)
    if not hasattr(module, "build_product") or not hasattr(module, "build_pricing_env"):
        raise ValidationError("Input module must define build_product() and build_pricing_env().")

    product = module.build_product()
    env = module.build_pricing_env()
    if not isinstance(product, SnowballOption):
        raise ValidationError(f"build_product() must return SnowballOption for now, got {type(product).__name__}")
    if not isinstance(env, PricingEnvironment):
        raise ValidationError(f"build_pricing_env() must return PricingEnvironment, got {type(env).__name__}")

    hist_spot = getattr(module, "historical_spot", None)
    hist_q = getattr(module, "historical_q", None)
    skew_smile = _coerce_skew_smile_shock(getattr(module, "skew_smile_shock", None))
    stress_scenarios = getattr(module, "stress_scenarios", None)
    high_accuracy_surfaces = bool(
        getattr(module, "high_accuracy_surfaces", False)
    ) or bool(args.high_accuracy)

    grid = GridSpec()
    if args.fast:
        grid = GridSpec(spot_nodes=11, q_nodes=11, vol_nodes=11)
    if args.spot_nodes is not None:
        grid = replace(grid, spot_nodes=int(args.spot_nodes))
    if args.q_nodes is not None:
        grid = replace(grid, q_nodes=int(args.q_nodes))
    if args.vol_nodes is not None:
        grid = replace(grid, vol_nodes=int(args.vol_nodes))

    analyzer_params = MCParams(num_paths=int(args.paths), time_steps=int(args.steps))
    generate_snowball_risk_report(
        product=product,
        pricing_env=env,
        output_dir=out_dir,
        grid_spec=grid,
        engine_preference=[e.strip() for e in str(args.engine).split(",") if e.strip()],
        quad_engine=args.quad_engine,
        analyzer_mc_params=analyzer_params,
        historical_spot=hist_spot,
        historical_q=hist_q,
        skew_smile_shock=skew_smile,
        stress_scenarios=stress_scenarios,
        high_accuracy_surfaces=high_accuracy_surfaces,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
