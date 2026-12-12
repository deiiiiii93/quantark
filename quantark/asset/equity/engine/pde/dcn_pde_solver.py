"""DCN two-surface PDE engine on the shared 1D core (spec 3C §5.4) - independent cross-check of MC.

V1 = knocked-in surface (no coupons ever; KO still live; terminal = loss leg discounted from settlement_date).
V0 = never-knocked-in surface (coupons + KO; projected onto V1 below the KI barrier at every daily date). Backward
event order at each observation date: coupon injection -> KO overwrite -> KI projection (the reverse of the MC
forward event priority KI -> KO -> coupon, so the two engines are path-equivalent). ``core/adapters/dcn.py`` holds
the family: the events as cell-average projections (the legacy nodal masks under ``event_projection="nodal"``) and
Dirichlet rows from the contract's certain edge outcomes.

Deterministic by construction: no Monte Carlo imports (the DCN grid context lives in the neutral product-side
module ``dcn_grid``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from quantark.asset.equity.engine.capabilities import SettlementSupport
from quantark.asset.equity.engine.pde.base_pde_solver import BasePDESolver
from quantark.asset.equity.engine.pde.core.adapters.dcn import DCNAdapter
from quantark.asset.equity.engine.pde.core.prepare import Operation, OutputRequest, prepare, run
from quantark.asset.equity.engine.pde.grid import GridRequest
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.param.pde_removed_names import (
    REMOVED_DCN_NAMES,
    reject_removed_kwargs,
)
from quantark.asset.equity.product.option.dcn_grid import build_dcn_grid_context
from quantark.util.enum.engine_enums import EngineType
from quantark.util.exceptions import PricingError, ValidationError


@dataclass(frozen=True)
class DCNPDEResult:
    pv: float
    direction_sign: float
    num_space_nodes: int
    num_time_steps: int

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def apply_dcn_events(
    v0: np.ndarray,
    v1: np.ndarray,
    cpn_mask: np.ndarray,
    ko_mask: np.ndarray,
    ki_mask: np.ndarray,
    coupon_amount: Optional[float],
    ko_amount: Optional[float],
):
    """Backward event operator at one observation date (spec WP1.4 order):
    (1) coupon injection on V0, (2) KO overwrite on both surfaces, (3) KI
    projection ``V0 := V1`` below the KI barrier. ``None`` amount = that
    event type is not active at this date."""
    if coupon_amount is not None:
        v0 = np.where(cpn_mask, v0 + coupon_amount, v0)
    if ko_amount is not None:
        v0 = np.where(ko_mask, ko_amount, v0)
        v1 = np.where(ko_mask, ko_amount, v1)
    v0 = np.where(ki_mask, v1, v0)
    return v0, v1


class DCNPDEEngine(BasePDESolver):
    """Two-surface DCN PDE on the shared core (spec 3C §5.4): the shared presets (200 / 400 / 800 points, 4 / 4 / 8
    steps per day), the cell-average projection of each daily event, half-step damping, Dirichlet rows from the
    contract's certain edge outcomes, the core's readout. Deterministic: no Monte Carlo."""

    engine_type = EngineType.PDE
    settlement_support = SettlementSupport.EVENT_AND_TERMINAL
    supports_lifecycle_state = True  # DCNLifecycleState (W14), read by DCNAdapter
    supports_cash_leg_folding = True
    _adapter_class = DCNAdapter

    def __init__(self, params: Optional[PDEParams] = None, **removed):
        reject_removed_kwargs(type(self).__name__, removed, REMOVED_DCN_NAMES)
        if params is not None and not isinstance(params, PDEParams):
            # 0.5's first positional argument was num_space_nodes.
            raise ValidationError(
                f"{type(self).__name__}(params=...) takes a PDEParams, got "
                f"{type(params).__name__} {params!r}; the positional node count "
                f"was removed in 0.6.0: {REMOVED_DCN_NAMES['num_space_nodes']}"
            )
        super().__init__(params)
        # the environment ``grid_request`` (which takes none) builds the DCN grid on: stashed by the solve-state
        # preamble every solve and bump clone runs first (the snowball solver's pattern)
        self._grid_request_env = None

    def _uses_grid_layer(self) -> bool:
        return True

    def _prepare_solve_state(self, product, pricing_env):
        self._grid_request_env = pricing_env
        return super()._prepare_solve_state(product, pricing_env)

    def grid_request(self, product, market, tau) -> GridRequest:
        # The DCN PDE horizon is the final observation date from the grid
        # context, not the product's nominal maturity; the passed tau is
        # superseded so external validation compares on equal footing.
        env = self._grid_request_env
        if env is None:
            raise ValidationError(
                "the DCN grid is built on a pricing environment's clock, but the grid was requested without one: "
                "run the solve-state preamble (_prepare_solve_state) before grid_request"
            )
        ctx = build_dcn_grid_context(product, env)
        tau = float(ctx.times[-1])
        interior = tuple(
            float(t) for t in ctx.times[1:-1] if 0.0 < float(t) < tau
        )
        criticals = [
            market.spot,
            float(product.ki_barrier),
            float(product.ko_barrier),
            float(product.coupon_barrier),
        ]
        return GridRequest(
            tau=tau,
            bound_anchors=(market.spot, float(product.initial_price)),
            critical_prices=tuple(p for p in criticals if p and p > 0),
            hard_lower=None,
            hard_upper=None,
            event_times=interior,
            day_count=market.bus_days_in_year,
            refinement=self._time_refinement(product),
            # DCNEvents.rows: the lower edge is a certain knock-in at the next date, the upper a certain knock-out
            # at the next eligible observation; the domain reaches past both barriers however short the tenor
            enclosed_prices=tuple(float(p) for p in (product.ki_barrier, product.ko_barrier) if p and p > 0),
        )

    def get_critical_points(self, product, pricing_env):
        return sorted({float(product.ki_barrier), float(product.ko_barrier), float(product.coupon_barrier)})

    def set_boundary_conditions(self, grid, x_vec, s_vec, t_idx, tau, product, pricing_env):
        raise PricingError("DCNAdapter.boundaries writes both surfaces; the single-surface hook is not used")

    def price(self, product, pricing_env, *, lifecycle_state=None) -> float:
        return self._run(product, pricing_env, OutputRequest(Operation.PRICE), lifecycle_state=lifecycle_state)

    def price_folded(self, product, pricing_env, overlay, *, lifecycle_state=None) -> float:
        """Per-unit PV with ``overlay``'s (buyer-view) cash legs folded into both surfaces (ship spec D4, D9).

        One PRICE march on the plain solve's layout: knock-out cash joins each knock-out observation's coupon
        (interior events, the terminal date, the knock-out edge rows), maturity cash the terminal column of each
        survivor branch (alive: never knocked in; ki: the loss leg) and the edge rows that carry it, all before
        ``direction_sign``; a valuation-date row that ends the contract pays its decided event's cash.
        ``overlay.constant_pv`` is not included. An empty overlay is ``price()`` bitwise; a knocked-out or
        matured lifecycle state refuses a non-empty one (CapabilityError).
        """
        if overlay.is_empty:
            return self.price(product, pricing_env, lifecycle_state=lifecycle_state)
        return float(self._run(product, pricing_env, OutputRequest(Operation.PRICE, fold=overlay),
                               lifecycle_state=lifecycle_state))

    def solve_value_surface(self, product, pricing_env, *, extra_times, frozen_layout=None, lifecycle_state=None):
        """``BasePDESolver.solve_value_surface`` on the DCN's own time axis: ``extra_times`` are year fractions on
        the axis of its event times (the environment's, ``build_dcn_grid_context``), in ``[0, T]`` with ``T`` the
        final observation date (the grid's horizon, not the product's nominal maturity). Slabs ``alive`` and
        ``ki`` carry ``direction_sign``; neither carries the lifecycle state's pending receivables nor a coupon
        decided at the valuation instant (build-instant cash, scenario-grid spec A1).

        Raises:
            CapabilityError: a knocked-out or matured lifecycle state, the final observation date, a knock-out at
                the valuation instant (no grid).
            ValidationError: a node outside ``[0, T]``.
        """
        return self._solve_value_surface(product, pricing_env, extra_times, frozen_layout,
                                         lifecycle_state=lifecycle_state)

    def calculate_greeks(self, product, pricing_env, *, lifecycle_state=None):
        return self._run(product, pricing_env, OutputRequest(Operation.GREEKS, greeks=True),
                         lifecycle_state=lifecycle_state)

    # -- event statistics (unified event statistics spec T15) --
    def _statistics(self, product, pricing_env, lifecycle_state):
        """``(price, EventStatistics or None)`` from one price march and the forward pass over it
        (``pde/dcn_statistics.py``)."""
        from quantark.asset.equity.engine.pde.dcn_statistics import dcn_1d_statistics
        return dcn_1d_statistics(self, product, pricing_env, lifecycle_state=lifecycle_state)

    def calculate_event_stats(self, product, pricing_env, *, streams=None, lifecycle_state=None):
        """The DCN's ``EventStatistics`` (``pv`` is ``price()``, D23): every outcome and the per-date knock-in table
        from the exact forward adjoint of the price's own march, times on DCN ``price()``'s axis (the environment's).

        ``None`` for a knocked-out or matured lifecycle state with nothing left unpaid (spec AC17). ``streams`` is
        accepted and nothing is pruned: the knock-out, coupon and survivor outcomes come from the same forward pass
        as the knock-in statistics, which no cheaper route produces (as the DCN MC engines).

        Raises:
            AdjointUnavailable: the march has no exact transpose (a custom stepper, a nonlinear readout).
        """
        return self._statistics(product, pricing_env, lifecycle_state)[1]

    def price_with_events(self, product, pricing_env, emit_distribution=True, streams=None, *,
                          lifecycle_state=None):
        """NPV (``price()``) and the DCN's event distribution (``EventDistribution.from_statistics``); a knocked-out
        or matured lifecycle state has no event left (``EventDistribution.ended``, spec AC17).
        ``emit_distribution=False`` gets the maturity-only distribution without statistics."""
        from quantark.asset.equity.engine.settlement_support import validate_settlement_capability
        from quantark.cashleg.event_distribution import EventDistribution, PricingResult, knock_in_was_carried

        validate_settlement_capability(self, product, lifecycle_state)
        if not emit_distribution:
            npv = self.price(product, pricing_env, lifecycle_state=lifecycle_state)
            return PricingResult(npv=npv, event_distribution=EventDistribution.trivial(
                max(float(product.get_maturity(pricing_env)), 0.0)))
        pv, stats = self._statistics(product, pricing_env, lifecycle_state)
        dist = EventDistribution.ended() if stats is None else EventDistribution.from_statistics(
            stats, knock_in_carried=knock_in_was_carried(product, lifecycle_state))
        return PricingResult(npv=pv, event_distribution=dist)

    def price_detailed(self, product, pricing_env, *, lifecycle_state=None, **removed) -> DCNPDEResult:
        reject_removed_kwargs(f"{type(self).__name__}.price_detailed", removed, REMOVED_DCN_NAMES)
        problem = prepare(self, product, pricing_env, OutputRequest(Operation.PRICE), lifecycle_state=lifecycle_state,
                          frozen=self._frozen_base_layout, session=self._session_artefacts)
        pv = float(run(problem))
        if problem.terminal is not None:     # the final observation date (W10): settled, no grid
            return DCNPDEResult(pv=pv, direction_sign=product.direction_sign, num_space_nodes=0, num_time_steps=0)
        return DCNPDEResult(pv=pv, direction_sign=product.direction_sign,
                            num_space_nodes=len(problem.layout.spatial.x),
                            num_time_steps=int(problem.layout.time.actual_steps))
