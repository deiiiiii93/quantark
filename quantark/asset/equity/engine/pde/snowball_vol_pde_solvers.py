"""Snowball PDE solvers under Local Vol / Heston / Heston-SLV processes."""

from __future__ import annotations

import dataclasses
from copy import deepcopy
from typing import Dict, Optional

import numpy as np

from quantark.asset.equity.engine.base_engine import BaseEngine
from quantark.asset.equity.engine.event_stats import StatisticsProvenance, StatisticsRefused
from quantark.asset.equity.engine.pde.core.components import resolve_stepper
from quantark.asset.equity.engine.pde.grid.config import DAMPING_DEFAULTS
from quantark.asset.equity.engine.pde.core.prepare import Operation, OutputRequest
from quantark.asset.equity.engine.pde._legacy_bump import LegacyBumpCloneMixin
from quantark.asset.equity.engine.pde.core.adapters.snowball import Heston2DSnowballAdapter, LocalVolSnowballAdapter
from quantark.asset.equity.engine.pde.local_vol_surface import LocalVolSurfaceMixin
from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
from quantark.asset.equity.engine.pde.ki_termination_snowball_pde_solver import KITerminationSnowballPDESolver
from quantark.asset.equity.product.option.ki_termination_snowball_option import KnockInTerminationSnowballOption
from quantark.asset.equity.engine.pde.vol_continuous_ki import (
    Heston2DBarrierCrossingMixin,
    SLVBarrierLeverageMixin,
)
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.base_equity_product import BaseEquityProduct
from quantark.asset.equity.product.option.snowball_option import SnowballOption
from quantark.priceenv import PricingEnvironment, TermMarketContext
from quantark.priceenv.term_sampling import TermCoefficients
from quantark.util.enum import ObservationType
from quantark.util.enum.engine_enums import ADIScheme, EngineType
from quantark.util.exceptions import PricingError, ValidationError
from quantark.util.numerical import is_close, is_zero, same_instant
from quantark.volmodels.adi_core import HestonSLVADICore
from quantark.volmodels.heston import HestonParams
from quantark.volmodels.localvol import LocalVolSurface
from quantark.volmodels.slv.leverage import LeverageSurface


def event_damped_step_keys(stepper, event_maps, n_t: int):
    """Integer step keys that run as damped Douglas ADI restarts.

    After each discrete event key the next ``stepper.event_damping_steps``
    steps run at ``stepper.event_theta`` -- the 2D counterpart of the 1D
    stepper's schedule. ``stepper`` is the resolved built-in
    ``CrankNicolson`` (``resolve_stepper``); the event count is independent
    of the terminal count, as in 1D. Events at
    the maturity node (tau key 0) are excluded because the terminal start-up
    owns the payoff discontinuity; the valuation-date key ``n_t`` is excluded
    by the ``<= n_t`` clip below. Continuous KI has no discrete keys, so it
    never triggers damping. Returns ``None`` when event damping is off (0).
    """
    ers = int(stepper.event_damping_steps)
    if ers <= 0:
        return None
    event_keys: set[int] = set()
    for stream in ("ko", "ki", "coupon"):
        stream_map = event_maps.get(stream)
        if stream_map:
            event_keys |= set(stream_map.keys())
    keys: set[int] = set()
    for k in event_keys:
        if k == 0:
            continue
        for step in range(1, ers + 1):
            if k + step <= n_t:
                keys.add(k + step)
    return keys or None


def price_folded_2d(solver, product, pricing_env, overlay, lifecycle_state=None) -> float:
    """``price_folded`` of a 2D Heston/SLV two-surface solver (cash-leg folding spec D4, D5).

    An empty overlay is ``solver.price`` bitwise. Otherwise the valuation-instant short-circuits fold
    as ``price`` takes them (an expired product refuses: no event is left to carry cash; a knock-out
    decided at valuation pays the deciding record's cash, discounted as its payoff is), and a live
    trade runs ``price``'s own 2D march with ``overlay`` bound one to one to the solve's knock-out
    records and maturity branches on the solver's per-solve fold state. The march adds the cash where
    the product's own cash goes (knock-out record payoffs at the step hooks, the branch terminal
    surfaces, the 1D Dirichlet rows the boundary hook reuses); the state is cleared on every exit, so
    every other solve on the instance is unfolded. ``overlay.constant_pv`` is not included.
    """
    if overlay.is_empty:
        return solver.price(product, pricing_env, lifecycle_state=lifecycle_state)
    from quantark.asset.equity.engine.settlement_support import validate_settlement_capability

    validate_settlement_capability(solver, product, lifecycle_state)
    solver._check_product_type(product)
    if pricing_env is None:
        raise ValidationError(f"PricingEnvironment is required for {solver._solver_name}")
    solver._validate_product(product)
    # the solver's own product refusals run before the short-circuits, as in ``price`` (CP3)
    refuse = getattr(solver, "_refuse_unsupported_product", None)
    if refuse is not None:
        refuse(product)
    T = float(product.get_maturity(pricing_env))
    if T <= 0.0 or is_zero(T):
        solver._refuse_expired_fold()
    decision = solver._valuation_decision(product, pricing_env)
    terminating = isinstance(product, KnockInTerminationSnowballOption)
    # a note its knock-in ends: its own family binds the cash of the knock-in records, as it seeds the march
    family = KITerminationSnowballPDESolver(solver.params) if terminating else solver
    if decision.knocked_out:
        return float(solver._get_immediate_ko_payoff(product, pricing_env)) + float(
            family._folded_knock_out_cash(product, pricing_env, decision, overlay)
        )
    if terminating and decision.terminated_at_knock_in:
        return float(solver.price(product, pricing_env)) + float(
            family._folded_termination_cash(product, pricing_env, decision, overlay)
        )
    solver._fold = family._bind_fold(product, pricing_env, overlay)
    try:
        return float(solver.price(product, pricing_env))
    finally:
        solver._fold = None


class LocalVolSnowballPDESolver(LocalVolSurfaceMixin, SnowballPDESolver):

    """Two-surface Snowball PDE with Dupire local volatility on the S grid."""

    engine_type = EngineType.PDE
    _solver_name = "LocalVolSnowballPDESolver"
    _adapter_class = LocalVolSnowballAdapter

    def __init__(
        self,
        params: Optional[PDEParams] = None,
        local_vol_surface: Optional[LocalVolSurface] = None,
        enable_profiling: bool = False,
    ):
        super().__init__(params=params, enable_profiling=enable_profiling)
        self._init_local_vol(local_vol_surface)

    def _run(self, product, pricing_env, request, *, lifecycle_state=None):
        if isinstance(product, KnockInTerminationSnowballOption):
            from .ki_termination_vol_pde_solvers import LocalVolKITerminationSnowballPDESolver

            surface = self._active_lv_surface if self._active_lv_surface is not None else self._prebuilt
            solver = LocalVolKITerminationSnowballPDESolver(self.params, surface)
            solver._frozen_base_layout = self._frozen_base_layout
            solver._session_artefacts = self._session_artefacts
            return solver._with_surface(pricing_env, lambda: solver._run(
                product, pricing_env, request, lifecycle_state=lifecycle_state))
        return super()._run(product, pricing_env, request, lifecycle_state=lifecycle_state)

    def price(self, product: BaseEquityProduct, pricing_env: PricingEnvironment) -> float:
        return self._with_surface(
            pricing_env,
            lambda: SnowballPDESolver.price(self, product, pricing_env),
        )

    def price_folded(self, product, pricing_env, overlay, *, lifecycle_state=None) -> float:
        """``SnowballPDESolver.price_folded`` inside the surface scope ``price`` runs in."""
        return self._with_surface(
            pricing_env,
            lambda: SnowballPDESolver.price_folded(
                self, product, pricing_env, overlay, lifecycle_state=lifecycle_state
            ),
        )

    def calculate_greeks(
        self, product: BaseEquityProduct, pricing_env: PricingEnvironment
    ) -> Dict[str, float]:
        return self._with_surface(
            pricing_env,
            lambda: SnowballPDESolver.calculate_greeks(self, product, pricing_env),
        )

    def calculate_event_stats(self, product, pricing_env, **kwargs):
        return self._with_surface(
            pricing_env,
            lambda: SnowballPDESolver.calculate_event_stats(
                self, product, pricing_env, **kwargs
            ),
        )

    def _session_outputs(self, product, pricing_env, **kwargs):
        return self._with_surface(
            pricing_env,
            lambda: SnowballPDESolver._session_outputs(
                self, product, pricing_env, **kwargs
            ),
        )


class _Heston2DSnowballPDEBase(LegacyBumpCloneMixin, Heston2DBarrierCrossingMixin, SnowballPDESolver):

    """Shared 2-D (log-spot, variance) ADI machinery for the Snowball solvers.

    ``v0_boundary`` defaults to ``"degenerate_pde"``, diverging from the ADI
    core's own ``"neumann"`` default.  Concentrated grids use a regime-aware
    variance axis: power grading near ``v=0`` in ordinary/low-Feller regimes,
    and a path-focused grid with exact theta/v0 nodes when vol-of-vol collapses.
    ``v_grid_power=0`` remains an explicit legacy cross-check; uniform grids
    resolve to that ungraded setting because grading requires non-uniform
    stencils.  The variance drift defaults to an adaptive M-matrix-preserving
    stencil shared by both halves of the ADI split.
    """

    engine_type = EngineType.PDE
    _solver_name = "Heston2DSnowballPDESolver"
    _adapter_class = Heston2DSnowballAdapter
    #: ``price_folded`` folds on this route's own 2D ADI march (``price_folded_2d``)
    supports_cash_leg_folding = True
    #: ``price()`` reads the value surface of the native march (``core.interpolate``): the native statistics' ``pv``
    #: is read the same way (unified event statistics D23)
    _native_pv_from_surface = True
    DEFAULT_V_GRID_POWER = 2.5
    DEFAULT_BARRIER_GREEK_STEPS_PER_TICK = 8
    PRODUCTION_BARRIER_GREEK_STEPS_PER_TICK = 16
    PRODUCTION_GREEK_MIN_N_X = 300
    PRODUCTION_GREEK_MIN_N_V = 135
    PRODUCTION_GREEK_MIN_STEPS_PER_YEAR = 1600
    PRODUCTION_BARRIER_GREEK_MIN_N_X = 600
    DENSE_KI_EVENTS_PER_YEAR = 120.0

    def __init__(
        self,
        model_params: HestonParams,
        params: Optional[PDEParams] = None,
        n_x: int = 200,
        n_v: int = 100,
        n_t: int = 100,
        scheme: ADIScheme | str = ADIScheme.CRAIG_SNEYD,
        grid_style: str = "concentrated",
        grid_focus: str = "auto",
        pin_critical_spots: bool = False,
        v0_boundary: str = "degenerate_pde",
        v_grid_power: Optional[float] = None,
        variance_grid_mode: str = "auto",
        v_drift_scheme: str = "adaptive_upwind",
        barrier_greek_steps_per_tick: int = DEFAULT_BARRIER_GREEK_STEPS_PER_TICK,
        greek_min_n_x: int = 0,
        greek_min_n_v: int = 0,
        greek_min_steps_per_year: int = 0,
        barrier_greek_min_n_x: int = 0,
        statistics: str = "native",
        column_backend: str = "auto",
    ):
        if not isinstance(model_params, HestonParams):
            raise ValidationError("model_params must be a HestonParams")
        # Native ADI statistics are the default; the legacy surrogate remains explicit.
        if statistics not in ("native", "refuse", "flat_vol_surrogate"):
            raise ValidationError(
                f"statistics must be 'native', 'refuse' or 'flat_vol_surrogate', got {statistics!r}"
            )
        self._statistics = statistics
        if column_backend not in ("auto", "scalar"):
            raise ValidationError("column_backend must be auto or scalar")
        self.column_backend = column_backend
        super().__init__(params=params or PDEParams())
        try:
            scheme = ADIScheme[scheme.upper()] if isinstance(scheme, str) else scheme
        except KeyError:
            raise ValidationError(f"unknown ADI scheme: {scheme}")
        if scheme == ADIScheme.MCS:
            raise ValidationError("MCS is not implemented for the Heston/SLV Snowball PDE")
        if grid_focus not in {"auto", "ko", "ki", "strike", "spot"}:
            raise ValidationError(
                "grid_focus must be one of: auto, ko, ki, strike, spot"
            )
        if grid_style not in {"uniform", "concentrated"}:
            raise ValidationError(
                "grid_style must be 'uniform' or 'concentrated'"
            )
        if v0_boundary not in ("neumann", "degenerate_pde"):
            raise ValidationError(
                "v0_boundary must be 'neumann' or 'degenerate_pde'"
            )
        if variance_grid_mode not in {"legacy", "power", "path_focused", "auto"}:
            raise ValidationError(
                "variance_grid_mode must be one of: legacy, power, "
                "path_focused, auto"
            )
        if v_drift_scheme not in {
            "centered", "adaptive_upwind", "semi_lagrangian", "auto"
        }:
            raise ValidationError(
                "v_drift_scheme must be 'centered', 'adaptive_upwind', "
                "'semi_lagrangian', or 'auto'"
            )
        if (
            isinstance(barrier_greek_steps_per_tick, bool)
            or not isinstance(barrier_greek_steps_per_tick, (int, np.integer))
            or int(barrier_greek_steps_per_tick) < 0
        ):
            raise ValidationError(
                "barrier_greek_steps_per_tick must be a non-negative integer"
            )
        for name, value in (
            ("greek_min_n_x", greek_min_n_x),
            ("greek_min_n_v", greek_min_n_v),
            ("greek_min_steps_per_year", greek_min_steps_per_year),
            ("barrier_greek_min_n_x", barrier_greek_min_n_x),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or int(value) < 0
            ):
                raise ValidationError(f"{name} must be a non-negative integer")
        explicit_v_grid_power = v_grid_power is not None
        if explicit_v_grid_power:
            try:
                resolved_v_grid_power = float(v_grid_power)
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    "v_grid_power must be a finite value >= 1, or 0 to disable"
                ) from exc
        else:
            resolved_v_grid_power = 0.0
        if (
            not np.isfinite(resolved_v_grid_power)
            or resolved_v_grid_power < 0.0
            or 0.0 < resolved_v_grid_power < 1.0
        ):
            raise ValidationError(
                "v_grid_power must be a finite value >= 1, or 0 to disable"
            )
        if grid_style == "uniform" and resolved_v_grid_power > 0.0:
            raise ValidationError(
                "v_grid_power requires grid_style='concentrated'"
            )
        if grid_style == "uniform" and variance_grid_mode in {
            "power",
            "path_focused",
        }:
            raise ValidationError(
                "variance_grid_mode power/path_focused requires "
                "grid_style='concentrated'"
            )

        resolved_variance_grid_mode = str(variance_grid_mode)
        if grid_style == "uniform":
            resolved_variance_grid_mode = "legacy"
            resolved_v_grid_power = 0.0
        elif explicit_v_grid_power and resolved_v_grid_power > 0.0:
            # Preserve the long-standing explicit power control.
            resolved_variance_grid_mode = "power"
        elif (
            explicit_v_grid_power
            and resolved_v_grid_power == 0.0
            and resolved_variance_grid_mode == "auto"
        ):
            # Preserve ``v_grid_power=0`` as an explicit legacy opt-out.
            resolved_variance_grid_mode = "legacy"
        elif resolved_variance_grid_mode == "auto":
            sigma_eff = float(getattr(self, "eta", 1.0)) * float(model_params.sigma)
            if sigma_eff == 0.0:
                feller_ratio = float("inf")
            else:
                feller_ratio = (
                    2.0
                    * float(model_params.kappa)
                    * float(model_params.theta)
                    / (sigma_eff * sigma_eff)
                )
            state_separation = abs(
                float(model_params.v0) - float(model_params.theta)
            ) / max(float(model_params.v0), float(model_params.theta), 1e-12)
            if feller_ratio >= 25.0 and (
                state_separation >= 0.10 or abs(sigma_eff) <= 0.01
            ):
                resolved_variance_grid_mode = "path_focused"
            else:
                resolved_variance_grid_mode = "power"
                resolved_v_grid_power = self.DEFAULT_V_GRID_POWER
        elif resolved_variance_grid_mode == "power" and resolved_v_grid_power == 0.0:
            resolved_v_grid_power = self.DEFAULT_V_GRID_POWER
        self.model_params = model_params
        self.n_x = int(n_x)
        self.n_v = int(n_v)
        self.n_t = int(n_t)
        self.scheme = scheme
        self.grid_style = grid_style
        self.grid_focus = grid_focus
        self.pin_critical_spots = bool(pin_critical_spots)
        self.v0_boundary = str(v0_boundary)
        self.v_grid_power = float(resolved_v_grid_power)
        self.variance_grid_mode = resolved_variance_grid_mode
        self.v_drift_scheme = str(v_drift_scheme)
        self.barrier_greek_steps_per_tick = int(
            barrier_greek_steps_per_tick
        )
        self.greek_min_n_x = int(greek_min_n_x)
        self.greek_min_n_v = int(greek_min_n_v)
        self.greek_min_steps_per_year = int(greek_min_steps_per_year)
        self.barrier_greek_min_n_x = int(barrier_greek_min_n_x)

    def representative_vol(self, product, pricing_env) -> float:
        # sqrt(var_eff) with var_eff ported VERBATIM from the adi_core x-width
        # computation (max of theta, v0, 0.25*sig_eff^2, 0.04; eta=1 here).
        p = self.model_params
        var_eff = max(p.theta, p.v0, 0.25 * (p.sigma * p.sigma), 0.04)
        return float(np.sqrt(var_eff))

    # 2D S-axis binder + frozen layout, SEPARATE from the base 1D slots: the
    # x-axis is bound at (points=n_x, num_std=8) — the ADI solve
    # configuration — while inherited 1D sub-paths (event-stats machinery)
    # keep the base-config _frozen_base_layout.
    _layer_binder_2d = None
    _frozen_x_layout = None

    def _layer_binder(self):
        binder = self._layer_binder_2d
        if binder is None:
            from quantark.asset.equity.engine.pde.grid import GridBinder, GridConfig

            binder = GridBinder(
                "standard",
                GridConfig(points=int(self.n_x), num_std=8.0),
                cache_enabled=self._is_cache_enabled(),
            )
            self._layer_binder_2d = binder
        return binder

    def _layer_x_nodes(self, product: SnowballOption, env: PricingEnvironment, T: float):
        """S-axis nodes from the declarative grid layer (spec 4.6, Phase 3).

        One spatial builder for 1D and 2D: spot/strike/barrier concentration,
        bump-stable, shareable. num_std=8 preserves the certified adi_core
        domain width (8*sqrt(var_eff*T)); the time axis stays the solver's
        uniform ADI grid (event-aligned 2D time is a recorded deferral).
        Bump clones route through ``resolve_bound_layout`` so the frozen
        S-axis is reused by identity (and misuse fails closed) exactly like
        the 1D path.
        """
        from quantark.asset.equity.engine.pde.grid import resolve_bound_layout

        market = self.market_snapshot(product, env)
        # the environment grid_request resolves date schedules against, as the
        # 1D adapter's solve state stashes it (W12)
        self._stash_grid_request_env(env)
        request = self.grid_request(product, market, float(T))
        layout = resolve_bound_layout(
            self._layer_binder(), self._frozen_x_layout, request, market
        )
        return layout.spatial.x

    def explain(self, product, pricing_env, *, lifecycle_state=None):
        """The 1D core's plan would describe the implied-vol problem, not this 2D solve."""
        raise PricingError(
            "explain covers the 1D core routes; the 2D Heston/SLV solvers move onto the core in sub-project 3"
        )

    def _bump_transient_attrs(self) -> tuple:
        return super()._bump_transient_attrs() + (
            "_layer_binder_2d",
            "_frozen_x_layout",
        )

    def create_bump_context(self, product, pricing_env):
        """Freeze BOTH grid slots: the base 1D layout (inherited machinery)
        and the 2D S-axis layout at the ADI solve configuration."""
        clone = super().create_bump_context(product, pricing_env)
        if clone is self:
            return clone
        tau = product.get_maturity(pricing_env)
        market = clone.market_snapshot(product, pricing_env)
        clone._stash_grid_request_env(pricing_env)
        request = clone.grid_request(product, market, tau)
        clone._frozen_x_layout = clone._layer_binder().bind(request, market)
        return clone

    def _make_core(self, product: SnowballOption, env: PricingEnvironment, T: float, time_grid=None):
        t_grid = np.linspace(0.0, float(T), self.n_t + 1) if time_grid is None else np.asarray(time_grid, dtype=float)
        market = TermMarketContext.from_env(
            env,
            t_grid,
            ref_strike=None,
        )
        x_nodes = self._layer_x_nodes(product, env, T)
        return HestonSLVADICore(
            float(env.spot),
            float(product.strike),
            T,
            float(env.get_rate(T)),
            float(env.get_div_yield(T)),
            self.model_params,
            self.n_x,
            self.n_v,
            len(t_grid) - 1,
            market_context=market,
            leverage=None,
            eta=1.0,
            grid_style=self.grid_style,
            v0_boundary=self.v0_boundary,
            v_grid_power=self.v_grid_power,
            variance_grid_mode=self.variance_grid_mode,
            v_drift_scheme=self.v_drift_scheme,
            barrier_concentrate=self._grid_concentration_spot(product, env),
            critical_spots=(
                self._grid_critical_spots(product, env)
                if self.pin_critical_spots
                else None
            ),
            x_nodes=x_nodes,
        )

    def _primary_barrier(self, product: SnowballOption) -> float:
        ko_barriers = self._positive_levels(product.barrier_config.ko_barrier)
        if not ko_barriers:
            return float(product.strike)
        return float(min(ko_barriers) if product.is_reverse else max(ko_barriers))

    @staticmethod
    def _positive_levels(value) -> list[float]:
        if value is None:
            return []
        if isinstance(value, np.ndarray):
            raw_values = value.ravel()
        elif isinstance(value, (list, tuple)):
            raw_values = value
        else:
            raw_values = [value]
        levels = []
        for raw in raw_values:
            try:
                level = float(raw)
            except (TypeError, ValueError):
                continue
            if np.isfinite(level) and level > 0.0:
                levels.append(level)
        return levels

    @staticmethod
    def _dedupe_levels(levels: list[float], tol: float = 1e-10) -> list[float]:
        out: list[float] = []
        for level in sorted(levels):
            if not out or abs(level - out[-1]) > tol:
                out.append(float(level))
        return out

    def _primary_ki_barrier(self, product: SnowballOption) -> Optional[float]:
        ki_barriers = self._positive_levels(product.barrier_config.ki_barrier)
        if not ki_barriers:
            return None
        return float(max(ki_barriers) if product.is_reverse else min(ki_barriers))

    def _auto_grid_focus(self, product: SnowballOption) -> str:
        # The KO level is still pinned as a critical point. The concentration
        # center is set around the KI transition when it exists because the
        # two-surface Snowball value is most grid-sensitive around that state
        # switch and the terminal downside kink.
        if product.has_ki_barrier:
            return "ki"
        return "strike"

    def _grid_concentration_spot(
        self, product: SnowballOption, env: PricingEnvironment
    ) -> float:
        focus = self._auto_grid_focus(product) if self.grid_focus == "auto" else self.grid_focus
        if focus == "ko":
            return self._primary_barrier(product)
        if focus == "ki":
            ki_barrier = self._primary_ki_barrier(product)
            return float(ki_barrier if ki_barrier is not None else product.strike)
        if focus == "spot":
            return float(env.spot)
        return float(product.strike)

    def _grid_critical_spots(
        self, product: SnowballOption, env: PricingEnvironment
    ) -> list[float]:
        levels = [
            float(env.spot),
            float(product.initial_price),
            float(product.strike),
        ]
        levels.extend(self._positive_levels(product.barrier_config.ko_barrier))
        levels.extend(self._positive_levels(product.barrier_config.ki_barrier))

        call_strike = getattr(product.payoff_config, "call_strike", None)
        if call_strike is not None:
            levels.extend(self._positive_levels(call_strike))
        airbag_barrier = getattr(product.airbag_config, "airbag_barrier", None)
        if airbag_barrier is not None:
            levels.extend(self._positive_levels(airbag_barrier))
        airbag_strike = getattr(product.airbag_config, "airbag_strike", None)
        if airbag_strike is not None:
            levels.extend(self._positive_levels(airbag_strike))
        return self._dedupe_levels(levels)

    def calculate_event_stats(
        self,
        product,
        pricing_env,
        *,
        npv: Optional[float] = None,
        streams: Optional[frozenset] = None,
    ):
        if not isinstance(product, self._event_stats_product_type()):
            return None
        if pricing_env is None:
            return None
        if float(product.get_maturity(pricing_env)) <= 0.0:
            return None
        terminating = isinstance(product, KnockInTerminationSnowballOption)
        if terminating and self._statistics == "native":
            decision = self._valuation_decision(product, pricing_env)
            if decision.knocked_out or decision.terminated_at_knock_in:
                stats = KITerminationSnowballPDESolver(self.params).calculate_event_stats(
                    product, pricing_env, streams=streams, npv=npv)
                return dataclasses.replace(stats, provenance=StatisticsProvenance(self._price_model, self._price_model))
        if self._statistics == "native":
            from .vol_model_statistics import native_adi
            return native_adi(self, product, pricing_env, event_stats=True, streams=streams, npv=npv)
        if self._statistics == "refuse":
            raise StatisticsRefused(
                f"statistics for a 2D solver are not native; pass statistics='flat_vol_surrogate' to "
                f"{type(self).__name__} to receive the flat-vol 1D statistics with their provenance"
            )
        pde_pv = float(npv) if npv is not None else float(self.price(product, pricing_env))
        # the 1D statistics group at the strike-implied vol, pv from the 2D solve (§8)
        family = KITerminationSnowballPDESolver(self.params) if terminating else self
        stats = family._run(product, pricing_env, OutputRequest(
            Operation.EVENT_STATS, price=False, event_stats=True,
            external_pv=pde_pv, streams=streams))
        if stats is None:
            return None
        return dataclasses.replace(stats, provenance=StatisticsProvenance("flat_vol_1d", self._price_model))

    def _session_outputs(
        self,
        product,
        pricing_env,
        want_events: bool = False,
        want_grid: bool = False,
        streams: Optional[frozenset] = None,
    ):
        """One 2D value solve; never exposes a 1D grid solution.

        Behavior note (deliberate, 2026-07-16): for an EXPIRED product the
        shared ``price_with_events`` wrapper now clamps the trivial
        distribution to maturity 0.0 (matching 1D semantics) where the old
        2D override passed the negative tau through.
        """
        from quantark.cashleg.event_distribution import EventDistribution, knock_in_was_carried

        from quantark.asset.equity.engine.pde.base_pde_solver import (
            PDESessionOutputs,
        )

        if want_events and self._statistics == "native":
            stats = self.calculate_event_stats(product, pricing_env, streams=streams)
            if stats is not None:
                return PDESessionOutputs(npv=float(stats.pv), solution=None,
                    event_stats=stats, event_distribution=EventDistribution.from_statistics(
                        stats, knock_in_carried=knock_in_was_carried(product)))

        npv = float(self.price(product, pricing_env))
        stats = None
        dist = None
        if want_events:
            stats = self.calculate_event_stats(
                product, pricing_env, npv=npv, streams=streams
            )
            if stats is not None:
                dist = EventDistribution.from_statistics(stats, knock_in_carried=knock_in_was_carried(product))
        return PDESessionOutputs(
            npv=npv, solution=None, event_stats=stats, event_distribution=dist
        )

    def calculate_greeks(
        self, product: BaseEquityProduct, pricing_env: PricingEnvironment
    ) -> Dict[str, float]:
        self._check_product_type(product)
        if pricing_env is None:
            raise ValidationError(
                f"PricingEnvironment is required for {self._solver_name}"
            )
        self._validate_product(product)

        policy = self.greek_time_grid_policy(product, pricing_env)
        risk_engine = self
        if any(
            int(policy[f"resolved_{axis}"]) != int(getattr(self, axis))
            for axis in ("n_x", "n_v", "n_t")
        ):
            risk_engine = self._bump_clone()
            risk_engine.n_x = int(policy["resolved_n_x"])
            risk_engine.n_v = int(policy["resolved_n_v"])
            risk_engine.n_t = int(policy["resolved_n_t"])

        bump_config = risk_engine.params.get_effective_bump_config()
        delta_bump = float(bump_config.spot_bump)
        gamma_bump = float(
            bump_config.gamma_spot_bump
            if bump_config.gamma_spot_bump is not None
            else delta_bump
        )
        spot = float(pricing_env.spot)
        relative_bumps = sorted({delta_bump, gamma_bump})
        shifted_envs = {0.0: pricing_env}
        for bump in relative_bumps:
            for sign in (-1.0, 1.0):
                env = deepcopy(pricing_env)
                env.spot_quote.spot = spot * (1.0 + sign * bump)
                shifted_envs[sign * bump] = env

        # A frozen Heston/SLV operator and payoff surface are independent of
        # the readout spot.  Reuse one V0/V1 march only when every stencil
        # point has the same deterministic valuation-date state.  A t=0 KO,
        # terminal payoff, or continuous/discrete t=0 KI crossing falls back
        # to the general bump-and-reprice implementation.
        signatures = {
            shift: risk_engine._valuation_state_signature(product, env)
            for shift, env in shifted_envs.items()
        }
        if len(set(signatures.values())) != 1:
            return BaseEngine.calculate_greeks(
                risk_engine, product, pricing_env
            )
        signature = next(iter(signatures.values()))
        if signature[0] != "live":
            return BaseEngine.calculate_greeks(
                risk_engine, product, pricing_env
            )

        bump_engine = risk_engine.create_bump_context(product, pricing_env)
        if bump_engine is None:
            bump_engine = risk_engine
        T = float(product.get_maturity(pricing_env))
        core, surface = bump_engine._solve_live_surface(
            product,
            pricing_env,
            T,
            knocked_in=bool(signature[1]),
        )
        for env in shifted_envs.values():
            shifted_spot = float(env.spot)
            if not (core.S_grid[0] <= shifted_spot <= core.S_grid[-1]):
                raise ValidationError(
                    "spot Greek stencil falls outside the frozen Heston/SLV "
                    "Snowball PDE grid"
                )

        prices = {
            shift: float(
                core.interpolate(
                    surface,
                    np.log(float(env.spot)),
                    bump_engine.model_params.v0,
                )
            )
            for shift, env in shifted_envs.items()
        }
        base_price = prices[0.0]
        delta_h = spot * delta_bump
        gamma_h = spot * gamma_bump
        result = {
            "price": base_price,
            "delta": (
                prices[delta_bump] - prices[-delta_bump]
            ) / (2.0 * delta_h),
            "gamma": (
                prices[gamma_bump]
                - 2.0 * base_price
                + prices[-gamma_bump]
            ) / (gamma_h * gamma_h),
        }
        if not all(np.isfinite(value) for value in result.values()):
            raise PricingError("Heston/SLV Snowball Greek readout is non-finite")
        return result

    def _valuation_state_signature(
        self,
        product: SnowballOption,
        pricing_env: PricingEnvironment,
    ) -> tuple[str, bool]:
        spot = float(pricing_env.spot)
        T = float(product.get_maturity(pricing_env))
        if T <= 0.0 or is_zero(T):
            return ("terminal", False)
        decision = self._valuation_decision(product, pricing_env)
        if decision.knocked_out:
            return ("immediate_ko", False)
        if getattr(decision, "terminated_at_knock_in", False):
            return ("ki_termination", False)
        ki_continuous = (
            product.barrier_config.ki_continuous
            or product.barrier_config.ki_observation_type
            == ObservationType.CONTINUOUS
        )
        return (
            "live",
            bool(
                self._is_knocked_in_at_valuation(
                    product,
                    spot,
                    pricing_env,
                    ki_continuous=ki_continuous,
                )
            ),
        )

    @staticmethod
    def _clock_basis(
        event_times: list[float],
        maturity: float,
        preferred_basis: int,
    ) -> Optional[int]:
        values = np.asarray([float(maturity), *event_times], dtype=float)
        candidates = tuple(
            dict.fromkeys((int(preferred_basis), 365, 252, 360, 366))
        )
        for basis in candidates:
            if basis <= 0:
                continue
            ticks = values * float(basis)
            if np.max(np.abs(ticks - np.rint(ticks))) <= 1e-8:
                return int(basis)
        return None

    def greek_time_grid_policy(
        self,
        product: SnowballOption,
        pricing_env: PricingEnvironment,
    ) -> dict:
        """Resolve the deterministic production grid used by spot Greeks.

        Generic S/V/time floors let a production engine retain its PV-certified
        medium grid while its one-surface delta/gamma solve uses the stronger
        certification candidate. In addition, a dense discrete KI schedule
        can impose a stricter exactly aligned time mesh when the finite-bump
        stencil straddles the barrier.

        Dense discrete KI schedules repeatedly inject a state-switch kink.
        When the declared finite-bump stencil straddles that barrier, use at
        least eight ADI steps per underlying schedule tick and choose a total
        step count that exactly aligns the common ACT/365 or 252-day clock.
        Other states retain the price-certified grid unchanged.
        """
        T = (
            float(product.get_maturity(pricing_env))
            if isinstance(product, SnowballOption) and pricing_env is not None
            else 0.0
        )
        resolved_n_x = max(int(self.n_x), int(self.greek_min_n_x))
        resolved_n_v = max(int(self.n_v), int(self.greek_min_n_v))
        resolved_n_t = int(self.n_t)
        if T > 0.0 and self.greek_min_steps_per_year > 0:
            resolved_n_t = max(
                resolved_n_t,
                int(np.ceil(self.greek_min_steps_per_year * T)),
            )
        reasons = []
        if resolved_n_x > self.n_x or resolved_n_v > self.n_v:
            reasons.append("production Greek spatial floor")
        if resolved_n_t > self.n_t:
            reasons.append("production Greek time-density floor")
        base = {
            "configured_n_x": int(self.n_x),
            "configured_n_v": int(self.n_v),
            "configured_n_t": int(self.n_t),
            "resolved_n_x": resolved_n_x,
            "resolved_n_v": resolved_n_v,
            "resolved_n_t": resolved_n_t,
            "refined": bool(reasons),
            "reason": "; ".join(reasons) if reasons else (
                "production stencil does not require Greek-grid refinement"
            ),
            "clock_basis": None,
            "steps_per_tick": int(self.barrier_greek_steps_per_tick),
            "minimum_steps_per_year": int(self.greek_min_steps_per_year),
            "barrier_minimum_n_x": int(self.barrier_greek_min_n_x),
        }
        if self.barrier_greek_steps_per_tick <= 0:
            if not reasons:
                base["reason"] = (
                    "barrier-adjacent Greek time refinement is disabled"
                )
            return base
        if not isinstance(product, SnowballOption) or pricing_env is None:
            return base
        bc = product.barrier_config
        if (
            bc.ki_continuous
            or bc.ki_observation_type != ObservationType.DISCRETE
            or not product.has_ki_barrier
        ):
            return base
        if T <= 0.0 or is_zero(T):
            return base

        ki_records = [
            rec
            for rec in product.resolve_ki_observations(pricing_env)
            if rec.observation_time is not None
            and -1e-12 <= float(rec.observation_time) <= T + 1e-12
        ]
        ki_times = sorted(
            {
                round(float(rec.observation_time), 12)
                for rec in ki_records
            }
        )
        if len(ki_times) / T < self.DENSE_KI_EVENTS_PER_YEAR:
            return base

        bump_config = self.params.get_effective_bump_config()
        relative_bump = max(
            float(bump_config.spot_bump),
            float(
                bump_config.gamma_spot_bump
                if bump_config.gamma_spot_bump is not None
                else bump_config.spot_bump
            ),
        )
        spot = float(pricing_env.spot)
        lo, hi = spot * (1.0 - relative_bump), spot * (1.0 + relative_bump)
        barriers = [
            float(rec.barrier)
            for rec in ki_records
            if rec.barrier is not None and np.isfinite(float(rec.barrier))
        ]
        if not any(lo <= barrier <= hi for barrier in barriers):
            return base

        event_times = list(ki_times)
        for rec in product.resolve_ko_observations(pricing_env):
            if (
                rec.observation_time is not None
                and -1e-12 <= float(rec.observation_time) <= T + 1e-12
            ):
                event_times.append(round(float(rec.observation_time), 12))
        basis = self._clock_basis(
            event_times,
            T,
            int(getattr(self.params, "bus_days_in_year", 252)),
        )
        if basis is not None:
            ticks = int(round(T * basis))
        else:
            # Unknown clocks still receive the same density floor; without a
            # provable rational clock the report exposes ``clock_basis=None``.
            ticks = max(len(ki_times), int(np.ceil(365.0 * T)))
        resolved = max(
            int(base["resolved_n_t"]),
            int(self.barrier_greek_steps_per_tick) * max(ticks, 1),
        )
        resolved_n_x = max(
            int(base["resolved_n_x"]),
            int(self.barrier_greek_min_n_x),
        )
        if resolved_n_x > int(base["resolved_n_x"]):
            reasons.append("dense-KI finite-bump spatial floor")
        if resolved > int(base["resolved_n_t"]):
            reasons.append(
                "finite-bump stencil straddles a dense discrete KI; "
                "time grid aligned and refined"
            )
        base.update(
            {
                "resolved_n_t": resolved,
                "resolved_n_x": resolved_n_x,
                "refined": bool(reasons),
                "reason": "; ".join(reasons),
                "clock_basis": basis,
            }
        )
        return base

    def price(self, product: BaseEquityProduct, pricing_env: PricingEnvironment) -> float:
        self._check_product_type(product)
        if pricing_env is None:
            raise ValidationError(f"PricingEnvironment is required for {self._solver_name}")
        self._validate_product(product)

        spot = float(pricing_env.spot)
        T = float(product.get_maturity(pricing_env))
        if isinstance(product, KnockInTerminationSnowballOption):
            decision = self._valuation_decision(product, pricing_env)
            if T <= 0.0 or is_zero(T) or decision.terminated_at_knock_in or decision.knocked_out:
                return KITerminationSnowballPDESolver(self.params).price(product, pricing_env)
        if T <= 0.0 or is_zero(T):
            return self._calculate_terminal_value(product, spot, pricing_env)
        if self._valuation_decision(product, pricing_env).knocked_out:
            return self._get_immediate_ko_payoff(product, pricing_env)
        # Valuation-date readout state: events at t=0 are deterministic at
        # the known spot, so the readout uses the smooth 0+ surface captured
        # by the hooks instead of interpolating across the nodal t=0 jump.
        self._t0_pre_U = None

        ki_continuous = (
            product.barrier_config.ki_continuous
            or product.barrier_config.ki_observation_type == ObservationType.CONTINUOUS
        )
        knocked_in = self._is_knocked_in_at_valuation(
            product, spot, pricing_env, ki_continuous=ki_continuous
        )
        core, read_surface = self._solve_live_surface(
            product, pricing_env, T, knocked_in=knocked_in
        )
        return float(
            core.interpolate(read_surface, np.log(spot), self.model_params.v0)
        )

    def price_folded(self, product, pricing_env, overlay, *, lifecycle_state=None) -> float:
        """Per-unit NPV with ``overlay``'s cash legs folded into the 2D march (``price_folded_2d``)."""
        return price_folded_2d(self, product, pricing_env, overlay, lifecycle_state)

    def _solve_live_surface(
        self,
        product: SnowballOption,
        pricing_env: PricingEnvironment,
        T: float,
        *,
        knocked_in: bool,
    ):
        """Solve the live V0/V1 system and return its reusable readout surface."""
        from .vol_model_statistics import native_adi
        return native_adi(self, product, pricing_env, fold=self._fold, return_surface=True)

    def _capture_t0_pre_event_surface(self, U, tau, T, event_maps) -> None:
        """Capture the smooth 0+ surface before valuation-date events land.

        Continuous KI is excluded: its value function is continuous at the
        barrier, so there is no t=0 jump to shield the readout from."""
        if not self._use_cell_average_events():
            return
        # tau vs T, not current_time vs 0: tau accumulates FP step
        # increments, so a relative is_close against zero can never fire.
        if not same_instant(float(tau), float(T)):
            return
        k = self._hook_tau_key(tau, event_maps["dt"])
        if k is None:
            return
        has_events = bool(event_maps["ko"].get(k))
        if not has_events and not self._ki_continuous:
            has_events = event_maps["ki"].get(k) is not None
        if has_events:
            self._t0_pre_U = np.array(U, copy=True)

    def _prepare_state(self, product, pricing_env, T: float, ki_continuous: bool) -> None:
        self._total_tau = float(T)
        self._structured_terminal_delay_df = self._terminal_delay_df(
            product, pricing_env
        )
        self._ki_edge_memo = None  # per-solve (``_knock_in_edge_terms``)
        self._is_reverse = product.is_reverse
        self._ki_continuous = bool(ki_continuous)
        self._ki_barrier = 0.0
        self._ki_barrier_by_tidx.clear()
        self._ki_fp = None  # rebuilt once the ADI core (and its V grid) exists
        if product.has_ki_barrier:
            ki_barrier = product.barrier_config.ki_barrier
            self._ki_barrier = float(ki_barrier[0] if isinstance(ki_barrier, list) else ki_barrier)

    def _terminal_surface(self, core, product, env, knocked_in: bool) -> np.ndarray:
        if knocked_in:
            values = [product.get_maturity_payoff_v1(float(s), env) for s in core.S_grid]
        else:
            values = [product.get_maturity_payoff_v0(float(s), env) for s in core.S_grid]
        values = np.asarray(values, dtype=float) * self._structured_terminal_delay_df
        if self._fold is not None:
            # the branch's folded maturity cash, discounted as its redemption (determination -> payment)
            values = values + (self._fold.ki * self._fold.ki_df if knocked_in
                               else self._fold.no_ki * self._fold.no_ki_df)
        return np.repeat(values[:, None], core.V_grid.size, axis=1)

    def _boundary_hook(self, core, product, env, knocked_in: bool):
        def hook(U, tau):
            grid = np.zeros((core.S_grid.size, 1), dtype=float)
            if knocked_in:
                self._set_boundary_conditions_v1(
                    grid, core.X_grid, core.S_grid, 0, float(tau), product, env
                )
            else:
                # V1 is solved first, so it keeps no grid beside V0: the continuous-KI copy row reads V1's rows
                self._set_boundary_conditions_v0_beside_v1_rows(
                    grid, core.X_grid, core.S_grid, 0, float(tau), product, env
                )
            U[0, :] = grid[0, 0]
            U[-1, :] = grid[-1, 0]
            return U

        return hook

    def _build_event_maps(self, product, env, T: float, dt: float):
        ko_by_key: dict[int, list] = {}
        for rec in self._get_cached_ko_records(env, product):
            if rec.observation_time is None:
                continue
            obs_time = float(rec.observation_time)
            if -1e-12 <= obs_time <= T + 1e-12:
                key = self._integer_tau_key(T - obs_time, dt)
                ko_by_key.setdefault(key, []).append(rec)

        ki_by_key: dict[int, float] = {}
        if product.has_ki_barrier and not self._ki_continuous:
            profile = self._get_cached_ki_profile(env, product)
            times = profile.get("observation_times") or []
            barriers = profile.get("barriers") or []
            for obs_time, barrier in zip(times, barriers):
                if obs_time is None or barrier is None:
                    continue
                obs_time = float(obs_time)
                if -1e-12 <= obs_time <= T + 1e-12:
                    ki_by_key[self._integer_tau_key(T - obs_time, dt)] = float(barrier)

        return {"ko": ko_by_key, "ki": ki_by_key, "dt": float(dt)}

    @staticmethod
    def _integer_tau_key(tau: float, dt: float) -> int:
        if dt <= 0:
            raise ValidationError("ADI time step must be positive")
        return int(round(max(float(tau), 0.0) / float(dt)))

    @staticmethod
    def _hook_tau_key(tau: float, dt: float) -> Optional[int]:
        if dt <= 0:
            return None
        k_float = float(tau) / float(dt)
        k = int(round(k_float))
        if abs(k_float - k) > 1e-8:
            return None
        return k

    @staticmethod
    def _snapshot_key(tau: float) -> float:
        return round(float(tau), 12)

    def _apply_ko(self, U, core, product, env, T: float, tau: float, event_maps):
        k = self._hook_tau_key(tau, event_maps["dt"])
        if k is None:
            return U
        for rec in event_maps["ko"].get(k, []):
            if rec.barrier is None:
                continue
            cashflow = rec.payoff if rec.payoff is not None else 0.0
            if self._fold is not None:
                # folded knock-out cash rides with the record's payoff on both surfaces (one schedule)
                cashflow = float(cashflow) + self._fold_ko_cash(rec, ("alive", "ki"))
            current_time = max(T - float(tau), 0.0)
            value = self._cashflow_value_at_time(
                pricing_env=env,
                cashflow=cashflow,
                current_time=current_time,
                settlement_time=rec.settlement_time,
            )
            # An observation at the valuation date (current_time == 0) is
            # deterministic — apply the exact inclusive trigger, not a cell
            # average [2026-07-23 review, finding 2]. Compare tau against T
            # (two O(1) numbers): tau accumulates FP step increments, so
            # current_time lands at ~1e-16 rather than 0.0, and a relative
            # is_close against zero can never fire.
            at_valuation = same_instant(float(tau), float(T))
            if self._use_cell_average_events() and not at_valuation:
                U = self._project_event_values(
                    core.S_grid, float(rec.barrier), product.is_reverse, True,
                    U, float(value),
                )
                continue
            mask = self._event_nodal_mask(
                core.S_grid, float(rec.barrier), product.is_reverse, True,
                at_valuation=at_valuation,
            )
            U[mask, :] = float(value)
        return U

    def _should_apply_ki(self, tau: float, event_maps) -> tuple[bool, Optional[float]]:
        if self._ki_continuous:
            return True, float(self._ki_barrier)
        k = self._hook_tau_key(tau, event_maps["dt"])
        if k is None:
            return False, None
        barrier = event_maps["ki"].get(k)
        if barrier is None:
            return False, None
        return True, float(barrier)

    def _v1_hook(self, core, product, env, T, event_maps, snapshots):
        def hook(U, tau):
            self._capture_t0_pre_event_surface(U, tau, T, event_maps)
            U = self._apply_ko(U, core, product, env, T, tau, event_maps)
            snapshots[self._snapshot_key(tau)] = np.array(U, copy=True)
            return U

        return hook

    def _v0_hook(self, core, product, env, T, event_maps, snapshots):
        def hook(U, tau):
            self._capture_t0_pre_event_surface(U, tau, T, event_maps)
            U = self._apply_ko(U, core, product, env, T, tau, event_maps)
            if product.has_ki_barrier:
                should_apply, barrier = self._should_apply_ki(tau, event_maps)
                if should_apply and barrier is not None:
                    key = self._snapshot_key(tau)
                    v1 = snapshots.get(key)
                    if v1 is None:
                        raise PricingError("missing V1 snapshot for Heston/SLV Snowball KI jump")
                    # Continuous KI stays a nodal mask (continuous-barrier
                    # treatment); only discretely observed KI events project —
                    # and a valuation-date observation is deterministic, so it
                    # is applied with the exact inclusive trigger.
                    ki_discrete = not self._ki_continuous
                    # tau vs T, not current_time vs 0: see _apply_ko.
                    at_valuation = same_instant(float(tau), float(T))
                    if (
                        self._use_cell_average_events()
                        and ki_discrete
                        and not at_valuation
                    ):
                        U = self._project_event_values(
                            core.S_grid, barrier, product.is_reverse, False, U, v1
                        )
                    else:
                        mask = self._event_nodal_mask(
                            core.S_grid, barrier, product.is_reverse, False,
                            at_valuation=(at_valuation and ki_discrete),
                        )
                        U[mask, :] = v1[mask, :]
                        U = self._apply_continuous_ki_correction(
                            U, core, tau, barrier, v1
                        )
            return U

        return hook


class HestonSnowballPDESolver(_Heston2DSnowballPDEBase):
    """Two-surface Snowball PDE under the Heston stochastic-volatility model."""

    _solver_name = "HestonSnowballPDESolver"
    _price_model = "heston_adi_2d"


class HestonSLVSnowballPDESolver(SLVBarrierLeverageMixin, _Heston2DSnowballPDEBase):
    """Two-surface Snowball PDE under Heston-SLV using a calibrated leverage surface."""

    _solver_name = "HestonSLVSnowballPDESolver"
    _price_model = "slv_adi_2d"

    def __init__(
        self,
        model_params: HestonParams,
        leverage_surface: LeverageSurface,
        eta: float = 1.0,
        **kwargs,
    ):
        if not isinstance(leverage_surface, LeverageSurface):
            raise ValidationError("leverage_surface must be a calibrated LeverageSurface")
        if eta < 0:
            raise ValidationError("eta must be non-negative")
        # Set before the base constructor so its automatic variance-grid
        # classifier uses the effective SLV vol-of-vol eta*sigma.
        self.eta = float(eta)
        super().__init__(model_params=model_params, **kwargs)
        self.leverage_surface = leverage_surface

    def _make_core(self, product: SnowballOption, env: PricingEnvironment, T: float, time_grid=None):
        t_grid = np.linspace(0.0, float(T), self.n_t + 1) if time_grid is None else np.asarray(time_grid, dtype=float)
        market = TermMarketContext.from_env(
            env,
            t_grid,
            ref_strike=None,
        )
        x_nodes = self._layer_x_nodes(product, env, T)
        return HestonSLVADICore(
            float(env.spot),
            float(product.strike),
            T,
            float(env.get_rate(T)),
            float(env.get_div_yield(T)),
            self.model_params,
            self.n_x,
            self.n_v,
            len(t_grid) - 1,
            market_context=market,
            leverage=self.leverage_surface,
            eta=self.eta,
            grid_style=self.grid_style,
            v0_boundary=self.v0_boundary,
            v_grid_power=self.v_grid_power,
            variance_grid_mode=self.variance_grid_mode,
            v_drift_scheme=self.v_drift_scheme,
            barrier_concentrate=self._grid_concentration_spot(product, env),
            critical_spots=(
                self._grid_critical_spots(product, env)
                if self.pin_critical_spots
                else None
            ),
            x_nodes=x_nodes,
        )
