"""Intraday value surfaces: one position's (S, t) claim map from ONE resolved context (scenario-grid spec D1, D5,
D9, A1, A4, A6-A10, AC13).

``prepare_surface`` resolves the position's intraday context once at the build instant and prices it through the
intraday PDE route, so the plan carries exactly the solver the route priced with (``outcome.engine_used``, the refined
clone when the route refined; spec A6) together with the route's diagnostics. ``solve_value_surfaces`` then solves
that solver's value surface (``BasePDESolver.solve_value_surface``) with the column instants as time nodes and reads
every column onto a reporting spot axis with the solver's own readout (spec A8): ``pv`` by its price read (linear in
ln S), ``delta`` and ``gamma`` by its local-cubic stencil at each reporting spot -- never differences across reporting
spots, and the same method on a shared or an own mesh.

Conventions:

- A column instant is a calendar year fraction from the build instant (``0.0`` is now). One within
  ``same_instant`` of an event of the twin is solved at that event's OWN float (spec A7), never a recomputed one.
- ``pre`` is the solver's column after the node's diffusion and before its discrete events, ``post`` the column after
  them (what the march carries; it includes cash fixed at THAT instant, spec A1). Where no event sits at the column
  they are equal, bit for bit. An American exercise is not an event (spec A10).
- Values are per contract, as the engine prices them (no quantity). ``pv`` is the contingent claim only: the
  build instant's pending receivables and paid cash are the plan's scalars, outside every column.
- A memory Phoenix's ``alive`` / ``ki`` slabs are at ZERO arrears; the claim owing ``m`` (cash) more is
  ``slab + m x unit`` with the ``*_unit`` slabs. The build instant's arrears are ``arrears0`` (not folded in).
"""
from __future__ import annotations

import time
from copy import deepcopy
from math import ceil
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

from quantark.execution.errors import CapabilityError
from quantark.intraday.context import IntradayValuationContext, resolve_context
from quantark.intraday.events import EventKind, monitoring_of
from quantark.intraday.request import IntradayValuationRequest
from quantark.priceenv import PricingEnvironment
from quantark.util.exceptions import PricingError, ValidationError
from quantark.util.numerical import is_close, same_instant, snap_to_anchors

__all__ = ["MEASURES", "IntradaySurface", "SurfaceEvent", "SurfacePlan", "bind_shared_surface_layouts",
           "prepare_surface", "solve_value_surfaces"]

#: The measures of a surface slab, in array order (axis 0 of every ``pre`` / ``post`` array).
MEASURES: Tuple[str, ...] = ("pv", "delta", "gamma")

#: Vega is reported per +1 vol point (0.01 of absolute vol) of the inner trading-quoted surface (spec A4).
_VOL_POINT = 0.01

#: Column intervals re-solved before each event inside the solved columns (``_refine_pre_event_columns``).
#: Measured 2026-12-11 (scenario-grid investigation): refining only the last interval before maturity still left a
#: discrete up-and-out barrier failing at the close two intervals before its intermediate observation (1.60 bp);
#: three intervals left 0 failing closes on a vanilla, an American and that barrier, and took a 20-position
#: benchmark book from 5 gate failures to 0.
PRE_EVENT_REFINED_INTERVALS = 3

#: Steps per business day the refined intervals carry at least. Measured on a vanilla expiring inside the horizon
#: (gap to the gate reference at its last close): 4 steps/day 1.58 bp, 16 0.14 bp, 64 0.028 bp, while doubling or
#: quadrupling the points changed nothing (1.62 / 1.63 bp); the barrier still failed at 32 steps/day (1.53x the delta
#: tolerance) and passed at 64. A solver already at or above this density is not refined.
PRE_EVENT_STEPS_PER_DAY = 64.0


@dataclass(frozen=True)
class SurfaceEvent:
    """The twin's events at one remaining instant inside its life.

    ``tau`` is the twin's own float for that instant (spec A7); ``levels`` are the spot levels at which the outcome
    of that instant's events changes (knock-out, knock-in and coupon barriers, the strike of a terminal payoff);
    ``kinds`` are the event kinds there (``EventKind`` values, in timeline order).
    """

    timestamp: datetime
    tau: float
    levels: Tuple[float, ...]
    kinds: Tuple[str, ...]


@dataclass(frozen=True, eq=False)
class SurfacePlan:
    """Everything a position's value surfaces are solved from, resolved once at the build instant.

    ``covered`` is False with a ``reason`` when no exact value surface exists: no intraday PDE route for the
    engine/product, a contract terminated at the build instant, a claim decided at the valuation instant without a
    grid, a product the solver prices without one (static replication, an outcome known at valuation), or a
    strike-dependent inner vol surface. The scalars that are known are filled in either way.

    Fields (per contract, as the engine prices):
        context: the resolved ``IntradayValuationContext`` (None only when it could not be resolved).
        solver: the solver the intraday PDE route priced with (``outcome.engine_used``; refined when it refined).
        twin: the float-time numerical twin; env: the numerical environment (``TradingClockVolSurface``).
        spot0, built_at, maturity_tau: the build spot, the aware build instant, the twin's maturity (years).
        contingent_pv0: the route's price; pending_receivable_pv0, paid_cash0: the build instant's cash scalars.
        resolution: the route's numerical diagnostics; method: the route's method label.
        events: every remaining event instant inside the twin's life (``SurfaceEvent``), increasing in ``tau``.
        continuous_levels: levels monitored continuously (reported once, not per instant).
        ki_levels: the levels (of ``events`` and ``continuous_levels``) that only knock-in events use.
        states: the slabs available ("alive", "ki"); default_state: the reconstructed lifecycle's.
        arrears0: a memory Phoenix's arrears at the build instant in the unit the unit slab multiplies (cash);
            arrears_count0: the missed periods it counts; arrears_period_cash: the cash of one missed period when
            every period pays the same coupon (a fixed period fraction, or a per-period rate), else 0.0: a count
            of missed periods then has no cash value and readers must not convert one.
        has_arrears_unit: a memory Phoenix (unit slabs exist); hard_bounded: an absorbing domain edge (continuous
            knock-out or touch, a part of a continuous knock-in); composite: a knock-in barrier (parts on own meshes).
    """

    covered: bool
    reason: str = ""
    context: Optional[IntradayValuationContext] = None
    solver: Any = None
    twin: Any = None
    env: Optional[PricingEnvironment] = None
    spot0: Optional[float] = None
    built_at: Optional[datetime] = None
    maturity_tau: Optional[float] = None
    contingent_pv0: Optional[float] = None
    pending_receivable_pv0: float = 0.0
    paid_cash0: float = 0.0
    resolution: Mapping[str, object] = field(default_factory=dict)
    method: str = ""
    events: Tuple[SurfaceEvent, ...] = ()
    continuous_levels: Tuple[float, ...] = ()
    ki_levels: Tuple[float, ...] = ()
    states: Tuple[str, ...] = ()
    default_state: Optional[str] = None
    arrears0: float = 0.0
    arrears_count0: int = 0
    arrears_period_cash: float = 0.0
    has_arrears_unit: bool = False
    hard_bounded: bool = False
    composite: bool = False
    #: state -> the solver's slab key (a knocked-in barrier's vanilla twin answers ``alive`` for the ``ki`` state)
    slab_keys: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "resolution", MappingProxyType(dict(self.resolution)))
        object.__setattr__(self, "slab_keys", MappingProxyType(dict(self.slab_keys)))

    def node_taus(self, taus: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """``(nodes, live)`` for column instants ``taus``: each instant within ``same_instant`` of an event of the
        twin, of now or of maturity becomes that instant's own float; ``live`` is False past maturity.

        Raises:
            ValidationError: the plan is not covered; ``taus`` empty, non-finite, negative or not strictly
                increasing (also after snapping two instants onto one event).
        """
        self._require_covered()
        values = np.asarray([float(t) for t in taus], dtype=float) if len(taus) else np.zeros(0)
        if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
            raise ValidationError(f"column instants must be a non-empty 1D sequence of finite floats, got {taus!r}")
        if any(t < 0.0 and not same_instant(t, 0.0) for t in values):
            raise ValidationError(f"column instants are year fractions from the build instant (>= 0), got {taus!r}")
        anchors = [0.0, float(self.maturity_tau)] + [e.tau for e in self.events]
        nodes = snap_to_anchors(values, anchors)
        if np.any(np.diff(nodes) <= 0.0):
            raise ValidationError(f"column instants must be strictly increasing (after placing each instant on its "
                                  f"event's own time), got {taus!r} -> {nodes.tolist()!r}")
        live = nodes <= float(self.maturity_tau)
        return nodes, live

    def shared_member(self, taus: Sequence[float]):
        """The ``SharedSurfaceMember`` this position's value surface joins a shared mesh with: the plan's solver
        (the copy ``solve_value_surfaces`` solves with), twin and numerical environment with the live column
        instants as extra times (the same nodes ``solve_value_surfaces`` passes, so the shared layout is reused by
        identity).

        Raises:
            ValidationError: the plan is not covered, or the position can never join a shared mesh: a knock-in
                composite (its parts solve on their own meshes, spec A9) or a hard-bounded product (absorbing domain
                edges), each solving on its own mesh. ``bind_shared_surface_layout``'s own refusals propagate.
        """
        from quantark.asset.equity.engine.pde.base_pde_solver import SharedSurfaceMember

        self._require_covered()
        if self.composite:
            raise ValidationError(f"{type(self.twin).__name__}: a knock-in composite solves its parts on their own "
                                  "mesh (spec A9), never on a shared one")
        if self.hard_bounded:
            raise ValidationError(f"{type(self.twin).__name__}: a hard-bounded product (continuous knock-out or touch: "
                                  "an absorbing domain edge) solves on its own mesh")
        nodes, live = self.node_taus(taus)
        return SharedSurfaceMember(_surface_solver(self), self.twin, self.env, tuple(float(t) for t in nodes[live]))

    def _require_covered(self) -> None:
        if not self.covered:
            raise ValidationError(f"the surface plan is not covered: {self.reason}")


@dataclass(frozen=True, eq=False)
class IntradaySurface:
    """One position's value surfaces on (column instant, reporting spot), per contract.

    Arrays: ``pre[state]`` / ``post[state]`` have shape ``(3, n_t, n_s)`` with measures in ``MEASURES`` order;
    ``pre_unit`` / ``post_unit`` (memory Phoenix only, else None) likewise, the value of one more unit (cash) of
    arrears; ``vega_pre`` / ``vega_post`` (and ``*_unit``) shape ``(n_t, n_s)`` when a ``vol_bump`` was given, else
    None. Columns past maturity are zero with ``live[k]`` False.

    ``taus`` are the instants as given, ``node_taus`` the floats solved (an event's own time where one was within
    ``same_instant``); ``event_columns`` maps a column index to the levels of the plan's events at that instant;
    ``layouts`` is what to pass back as ``frozen_layout`` (a ``Layout``, or a tuple per part for a composite);
    ``mesh_points`` the spatial node count (the largest part's for a composite); ``solve_seconds`` the wall time of
    the solves and reads.
    """

    taus: np.ndarray
    node_taus: np.ndarray
    spots: np.ndarray
    live: np.ndarray
    states: Tuple[str, ...]
    default_state: str
    arrears0: float
    pre: Mapping[str, np.ndarray]
    post: Mapping[str, np.ndarray]
    pre_unit: Optional[Mapping[str, np.ndarray]]
    post_unit: Optional[Mapping[str, np.ndarray]]
    vega_pre: Optional[Mapping[str, np.ndarray]]
    vega_post: Optional[Mapping[str, np.ndarray]]
    vega_pre_unit: Optional[Mapping[str, np.ndarray]]
    vega_post_unit: Optional[Mapping[str, np.ndarray]]
    vol_bump: Optional[float]
    event_columns: Mapping[int, Tuple[float, ...]]
    layouts: Any
    mesh_points: int
    built_at: datetime
    spot0: float
    solve_seconds: float
    measures: Tuple[str, ...] = MEASURES


# --- prepare --------------------------------------------------------------------------------------------------------

def _pending_pv(ctx) -> float:
    from quantark.asset.equity.engine.settlement_support import pending_receivable_pv

    state = ctx.numerical.lifecycle_state
    return float(pending_receivable_pv(state, ctx.pricing_env)) if state is not None else 0.0


def _knocked_in_barrier(ctx) -> bool:
    """A barrier option knocked in before the build instant: its twin is the European vanilla (``_barrier_twin``)."""
    from quantark.asset.equity.product.option.barrier_option import BarrierOption
    from quantark.asset.equity.product.option.european_vanilla_option import EuropeanVanillaOption

    return isinstance(ctx.request.product, BarrierOption) and isinstance(ctx.numerical.product, EuropeanVanillaOption)


def _terminal_levels(twin) -> Tuple[float, ...]:
    """The spot levels where the twin's terminal payoff kinks: its strike (a DCN: its loss strike)."""
    from quantark.asset.equity.product.option.dcn_option import DCNOption

    level = twin.k_loss if isinstance(twin, DCNOption) else getattr(twin, "strike", None)
    return () if level is None else (float(level),)


def _surface_events(ctx) -> Tuple[SurfaceEvent, ...]:
    """The twin's remaining events grouped by instant, each instant at the twin's own float (spec A7)."""
    num = ctx.numerical
    twin = num.product
    knocked_in_barrier = _knocked_in_barrier(ctx)
    by_instant = {}
    for event in num.remaining_events:
        if knocked_in_barrier and event.kind is not EventKind.TERMINAL:
            continue            # the vanilla twin has no barrier left to observe
        tau = float(num.event_taus[event.event_id])
        if tau > float(num.maturity_tau):
            continue
        entry = by_instant.setdefault(tau, (event.timestamp, [], []))
        entry[1].append(event.kind.value)
        if event.kind is EventKind.TERMINAL:
            entry[2].extend(_terminal_levels(twin))
        elif event.barrier is not None:
            entry[2].append(float(event.barrier))
    return tuple(SurfaceEvent(timestamp=ts, tau=tau, levels=tuple(sorted(set(levels))), kinds=tuple(kinds))
                 for tau, (ts, kinds, levels) in sorted(by_instant.items()))


def _continuous_levels(ctx) -> Tuple[float, ...]:
    if _knocked_in_barrier(ctx):
        return ()
    timeline = ctx.timeline
    levels = set()
    if timeline.continuous_ki_barrier is not None:
        levels.add(float(timeline.continuous_ki_barrier))
    if timeline.continuous_barrier is not None:
        levels.add(float(timeline.continuous_barrier.level))
    return tuple(sorted(levels))


def _ki_levels(ctx) -> Tuple[float, ...]:
    """The levels only knock-in events use: every KI event barrier and the continuous KI barrier, less any level a
    knock-out, coupon or terminal event (or a continuous knock-out) also uses. Display only: a knocked-in note's
    ladder drops these, and a level shared with another event stays."""
    if _knocked_in_barrier(ctx):
        return ()                # the vanilla twin observes no barrier at all
    num = ctx.numerical
    ki, other = set(), set()
    for event in num.remaining_events:
        if float(num.event_taus[event.event_id]) > float(num.maturity_tau):
            continue             # outside the twin's life, as in _surface_events
        if event.kind is EventKind.TERMINAL:
            other.update(_terminal_levels(num.product))
        elif event.barrier is not None:
            (ki if event.kind is EventKind.KI else other).add(float(event.barrier))
    timeline = ctx.timeline
    if timeline.continuous_ki_barrier is not None:
        ki.add(float(timeline.continuous_ki_barrier))
    if timeline.continuous_barrier is not None:
        other.add(float(timeline.continuous_barrier.level))
    return tuple(sorted(ki - other))


def _probe_value_surface(solver, twin, env) -> Tuple[bool, bool]:
    """(composite, hard_bounded) of the value surface ``solver`` would solve for ``twin``, without marching it.

    Raises:
        CapabilityError: no grid exists (static replication, an outcome known at valuation): the solver's own
            refusal, or ``None`` geometry.
    """
    from quantark.asset.equity.engine.pde.core.prepare import Operation, OutputRequest, request_geometry

    probe = deepcopy(solver)
    request = OutputRequest(Operation.VALUE_SURFACE, value_surface=True, extra_times=())
    composite = probe.adapter.value_surface_composite(twin, env, request, None)
    if composite is not None:
        requests = [getattr(part, "grid_request", None) for part in composite.parts]
        hard = any(r is not None and (r.hard_lower is not None or r.hard_upper is not None) for r in requests)
        return True, hard
    geometry = request_geometry(probe, twin, env, request)
    if geometry is None:
        raise CapabilityError(f"{type(solver).__name__} prices this product without a grid (static replication or "
                              "an outcome known at valuation)")
    grid_request = geometry[0]
    return False, grid_request.hard_lower is not None or grid_request.hard_upper is not None


def _family_states(ctx, solver, composite) -> Tuple[Tuple[str, ...], Mapping[str, str]]:
    from quantark.asset.equity.engine.pde import PhoenixPDESolver, SnowballPDESolver
    from quantark.asset.equity.engine.pde.dcn_pde_solver import DCNPDEEngine

    if composite:
        return ("alive", "ki"), {"alive": "alive", "ki": "ki"}
    if _knocked_in_barrier(ctx):
        return ("ki",), {"ki": "alive"}
    if isinstance(solver, (SnowballPDESolver, PhoenixPDESolver, DCNPDEEngine)):
        return ("alive", "ki"), {"alive": "alive", "ki": "ki"}
    return ("alive",), {"alive": "alive"}


def _phoenix_arrears(ctx, solver) -> Tuple[bool, float, int, float]:
    """(has unit slabs, arrears cash at build, missed periods, cash of one period) of a memory Phoenix."""
    from quantark.asset.equity.engine.pde import PhoenixPDESolver

    twin = ctx.numerical.product
    if not (isinstance(solver, PhoenixPDESolver) and bool(getattr(twin, "has_memory_coupon", False))):
        return False, 0.0, 0, 0.0
    state = ctx.numerical.lifecycle_state
    count = int(getattr(state, "coupon_memory_count", 0) or 0) if state is not None else 0
    product = ctx.request.product
    # One cash per missed period exists only when every record's own coupon fraction is the same (a fixed fraction
    # with no per-record factors, or a per-period rate); otherwise 0.0: a count then has no cash value.
    records = product.barrier_config.ko_observation_schedule.records
    try:
        fractions = [float(product.coupon_period_fraction(i)) for i in range(len(records))]
    except ValidationError:
        fractions = []
    equal = bool(fractions) and all(is_close(f, fractions[0]) for f in fractions)
    period = float(product.get_coupon_payoff(0, year_fraction=fractions[0])) if equal else 0.0
    return True, float(twin.coupon_config.initial_coupon_arrears or 0.0), count, period


def _terminates_at_knock_in(product) -> bool:
    from quantark.asset.equity.product.option.ki_termination_snowball_option import KnockInTerminationSnowballOption

    return type(product) is KnockInTerminationSnowballOption


def prepare_surface(engine, request: IntradayValuationRequest) -> SurfacePlan:
    """Resolve ``request``'s intraday context once and price it through the intraday PDE route (spec D1, A6).

    The request's greeks are ignored. Returns a covered ``SurfacePlan`` carrying the route's solver, or an uncovered
    one with the reason (see ``SurfacePlan``); it never raises for an uncovered position.

    Raises:
        ValidationError: an invalid request (what ``resolve_context`` refuses as invalid input).
    """
    from quantark.intraday.capability import require_capability
    from quantark.intraday.engines import route_for
    from quantark.intraday.engines.base import decided_at_valuation, decides_at_valuation
    from quantark.intraday.engines.pde import PDERoute

    if not isinstance(request, IntradayValuationRequest):
        raise ValidationError(f"prepare_surface takes an IntradayValuationRequest, got {type(request).__name__}")
    try:
        ctx = resolve_context(request)
    except CapabilityError as exc:
        return SurfacePlan(False, f"the intraday context cannot be resolved: {exc}")
    num = ctx.numerical
    known = dict(context=ctx, twin=num.product, env=ctx.pricing_env, spot0=ctx.spot, built_at=ctx.valuation_timestamp,
                 maturity_tau=float(num.maturity_tau), pending_receivable_pv0=_pending_pv(ctx),
                 paid_cash0=float(num.paid_cash))

    def uncovered(reason: str) -> SurfacePlan:
        return SurfacePlan(False, reason, **known)

    try:
        require_capability(request.product, engine, monitoring=monitoring_of(ctx.timeline), outputs=("price",))
        route = route_for(ctx, engine)
    except CapabilityError as exc:
        return uncovered(str(exc))
    if not isinstance(route, PDERoute):
        return uncovered(f"{type(engine).__name__} prices intraday through {type(route).__name__}, not a 1D PDE "
                         "route: no value surface")
    if num.terminated:
        return uncovered("the contract is terminated at the build instant: only cash remains (paid or pending)")
    if _terminates_at_knock_in(request.product):
        return uncovered(f"{type(request.product).__name__}: a knock-in ends the note (its second PDE surface is the "
                         "knock-in settlement target, not a knocked-in state to roll into); no value surface")
    if getattr(request.product, "has_reset_trigger", False):
        return uncovered(f"{type(request.product).__name__} with a reset trigger: its triggered state has no "
                         "value-surface slab on the PDE engine; no value surface")
    inner = ctx.request.pricing_env.vol_surface
    if bool(getattr(inner, "is_smile", False)):
        return uncovered(f"the inner vol surface {type(inner).__name__} is strike-dependent (its type's is_smile): "
                         "the 1D PDE map takes flat and term-structure vol only")
    if decides_at_valuation(num.product) and decided_at_valuation(ctx):
        return uncovered("the claim is decided at the valuation instant (every remaining event is now): no grid")
    outcome = route.price(ctx, engine)
    solver = outcome.engine_used
    if solver is None:
        return uncovered(f"the route priced without a solver ({outcome.method}): no grid")
    try:
        composite, hard = _probe_value_surface(solver, num.product, ctx.pricing_env)
    except CapabilityError as exc:
        return uncovered(f"no value surface: {exc}")
    if outcome.numerical.get("resolution") == "not_solved":
        return uncovered("the claim is decided at the valuation instant without a grid (an event at the build "
                         "instant decides it on the known spot)")
    states, keys = _family_states(ctx, solver, composite)
    has_unit, arrears0, count, period = _phoenix_arrears(ctx, solver)
    return SurfacePlan(
        True, "", solver=solver, contingent_pv0=float(outcome.contingent_pv), resolution=dict(outcome.numerical),
        method=outcome.method, events=_surface_events(ctx), continuous_levels=_continuous_levels(ctx),
        ki_levels=_ki_levels(ctx), states=states,
        default_state="ki" if num.knocked_in else states[0], arrears0=arrears0, arrears_count0=count,
        arrears_period_cash=period, has_arrears_unit=has_unit, hard_bounded=hard, composite=composite,
        slab_keys=keys, **known)


# --- reading onto the reporting spot axis --------------------------------------------------------------------------

@dataclass(frozen=True)
class _Bound:
    side: str
    level: float
    values: np.ndarray          # per solver column of the part


def _single_bounds(sol, key) -> Tuple[_Bound, ...]:
    """A single solution's hard bounds: its layout request's absorbing edges, valued by the slab's edge row."""
    request, post = sol.layout.request, sol.post[key]
    bounds = []
    if request.hard_lower is not None:
        bounds.append(_Bound("lower", float(request.hard_lower), post[0, :]))
    if request.hard_upper is not None:
        bounds.append(_Bound("upper", float(request.hard_upper), post[-1, :]))
    return tuple(bounds)


def _standard_delta_gamma(x, matrix, spot) -> Tuple[np.ndarray, np.ndarray]:
    """``StandardReadout.delta_gamma`` (``core.components.delta_gamma``) at ``spot`` for every column of ``matrix``
    at once: the same local cubic around the query, solved for all columns in one call."""
    from quantark.asset.equity.engine.pde.core.components import delta_gamma

    if len(x) < 4:
        pairs = [delta_gamma(matrix[:, c], x, np.log(spot), spot) for c in range(matrix.shape[1])]
        return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    x_target = np.log(spot)
    start = int(np.clip(np.searchsorted(x, x_target) - 2, 0, len(x) - 4))
    offsets = x[start:start + 4] - float(x_target)
    scale = float(np.max(np.abs(offsets)))
    z = offsets / scale
    values = matrix[start:start + 4, :]
    coefficients = np.linalg.solve(np.vander(z, 4, increasing=True), values - values[1])
    dv_dx = coefficients[1] / scale
    d2v_dx2 = 2.0 * coefficients[2] / (scale * scale)
    return dv_dx / spot, (d2v_dx2 - dv_dx) / (spot * spot)


def _read_matrix(readout, layout, matrix, cols, spots, bounds, *, pv_only=False):
    """Read columns ``cols`` of ``matrix`` (n_x, n_t) at every reporting spot: arrays (len(cols), n_s) of pv, delta
    and gamma. A spot at or beyond a hard bound takes the bound's value with zero delta and gamma; any other spot
    outside the mesh raises ``ValidationError`` (no extrapolation)."""
    from quantark.asset.equity.engine.pde.core.components import StandardReadout

    x = np.asarray(layout.spatial.x, dtype=float)
    sub = np.ascontiguousarray(matrix[:, cols])
    m, n_s = len(cols), len(spots)
    pv, delta, gamma = np.zeros((m, n_s)), np.zeros((m, n_s)), np.zeros((m, n_s))
    standard = type(readout) is StandardReadout
    for j, spot in enumerate(spots):
        bound = next((b for b in bounds if (spot >= b.level if b.side == "upper" else spot <= b.level)), None)
        if bound is not None:
            pv[:, j] = bound.values[cols]
            continue
        x_target = np.log(spot)
        if x_target < x[0] or x_target > x[-1]:
            raise ValidationError(f"reporting spot {spot!r} is outside the solver mesh domain "
                                  f"[{float(np.exp(x[0]))!r}, {float(np.exp(x[-1]))!r}]: no extrapolation")
        for c in range(m):
            pv[c, j] = readout.price(sub[:, c], spot, layout)
        if pv_only:
            continue
        if standard:
            delta[:, j], gamma[:, j] = _standard_delta_gamma(x, sub, spot)
        else:
            for c in range(m):
                delta[c, j], gamma[c, j] = readout.delta_gamma(sub[:, c], spot, layout)
    return pv, delta, gamma


def _american_floor(twin, env, t, cols, spots, layout, matrix, read) -> None:
    """Apply the exercise obstacle at each read spot, as ``price()`` does at the spot (spec A10, AC13).

    The obstacle of column ``k`` is ``intrinsic(S) x delay_dfs[k]`` (the march's exercise value at node ``k``,
    ``resolve_american_exercise_timings`` on the solve's own time nodes; column 0 is ``price()``'s valuation obstacle),
    applied where node ``k`` is exercise-eligible. ``pv = max(read, obstacle)``. Where the obstacle binds at the read
    spot -- the floor is above the read value, or both mesh nodes bracketing the spot sit on the obstacle (exercised
    in the march) -- delta and gamma are the obstacle's: ``d intrinsic / dS x delay``, zero gamma; never the stencil
    of interpolated values.
    """
    from quantark.asset.equity.engine.settlement_support import resolve_american_exercise_timings

    pv, delta, gamma = read
    timings = resolve_american_exercise_timings(twin, env, t)
    strike, multiplier, call = float(twin.strike), float(twin.contract_multiplier), bool(twin.is_call())
    x, s_nodes = np.asarray(layout.spatial.x, dtype=float), np.asarray(layout.spatial.s, dtype=float)
    node_intrinsic = np.maximum(s_nodes - strike, 0.0) if call else np.maximum(strike - s_nodes, 0.0)
    for c, k in enumerate(cols):
        if not bool(timings.eligible[k]):
            continue
        delay = float(timings.delay_dfs[k])
        exercised = matrix[:, k] == node_intrinsic * multiplier * delay
        for j, spot in enumerate(spots):
            obstacle = twin.intrinsic_value(spot) * delay
            i = int(np.clip(np.searchsorted(x, np.log(spot)), 1, len(x) - 1))
            binds = obstacle >= pv[c, j] or (obstacle > 0.0 and exercised[i - 1] and exercised[i])
            if not binds:
                continue
            pv[c, j] = max(pv[c, j], obstacle)
            in_the_money = (spot > strike) if call else (spot < strike)
            delta[c, j] = ((1.0 if call else -1.0) * multiplier * delay) if in_the_money else 0.0
            gamma[c, j] = 0.0


def _read_solution(plan, sol, nodes, spots, readout, *, pv_only=False):
    """{side: {slab name: (3, n_live, n_s)}} of a single solution at ``nodes``; slab names are the plan's states and
    ``<state>_unit`` for a memory Phoenix."""
    from quantark.asset.equity.product.option.american_option import AmericanOption

    cols = [int(sol.step_of[float(t)]) for t in nodes]
    american = isinstance(plan.twin, AmericanOption)
    out = {"pre": {}, "post": {}}
    for state, key in plan.slab_keys.items():
        slabs = [(state, key)]
        if plan.has_arrears_unit:
            slabs.append((f"{state}_unit", f"{key}_arrears_unit"))
        for name, solver_key in slabs:
            bounds = _single_bounds(sol, solver_key)
            pre = _read_matrix(readout, sol.layout, sol.pre[solver_key], cols, spots, bounds, pv_only=pv_only)
            if american:
                _american_floor(plan.twin, plan.env, sol.t, cols, spots, sol.layout, sol.pre[solver_key], pre)
            if np.array_equal(sol.pre[solver_key][:, cols], sol.post[solver_key][:, cols]):
                post = pre
            else:
                post = _read_matrix(readout, sol.layout, sol.post[solver_key], cols, spots, bounds, pv_only=pv_only)
                if american:
                    _american_floor(plan.twin, plan.env, sol.t, cols, spots, sol.layout, sol.post[solver_key], post)
            out["pre"][name], out["post"][name] = np.stack(pre), np.stack(post)
    return out


def _read_composite(plan, comp, nodes, spots, readout, *, pv_only=False):
    """{side: {"alive", "ki": (3, n_live, n_s)}} of a knock-in composite (spec A9): every part read at its own column
    for the same instant, extended beyond its hard bounds with the bound values, then ``combine`` (pv) and
    ``combine(..., derivative=True)`` (delta, gamma) for ``alive``, ``knocked_in`` of the ki part for ``ki``."""
    out = {"pre": {}, "post": {}}
    for side in ("pre", "post"):
        reads = []
        for part, bounds in zip(comp.parts, comp.bounds):
            cols = [int(part.step_of[float(t)]) for t in nodes]
            hard = tuple(_Bound(b.side, float(b.level), np.asarray(b.values, dtype=float)) for b in bounds)
            reads.append(_read_matrix(readout, part.layout, getattr(part, side)["alive"], cols, spots, hard,
                                      pv_only=pv_only))
        alive = np.zeros((3, len(nodes), len(spots)))
        for c, t in enumerate(nodes):
            for m in range(3):
                alive[m, c] = comp.combine(tuple(read[m][c] for read in reads), float(t), derivative=m > 0)
        ki = np.stack([comp.knocked_in(reads[comp.ki_part][m]) for m in range(3)])
        out[side]["alive"], out[side]["ki"] = alive, ki
    return out


def _surface_solver(plan):
    """A copy of the plan's solver whose ``GridConfig.max_steps`` is the intraday route's step ceiling.

    The time builder fills every interval between nodes with at least one day of steps (``max(1 day, length) x
    steps_per_day``), so each column instant adds up to a day's worth of steps; the route lifts ``max_steps`` to
    exactly its own fill, which a surface's extra nodes then overflow (the builder refuses, never scales). Only the
    cap moves: the density (or budget), the points and every other knob are the route's, so a solve with no extra
    node is the route's grid. A fill above the ceiling still raises the builder's ``ValidationError``.
    """
    from dataclasses import replace

    from quantark.asset.equity.engine.pde.grid import GridConfig
    from quantark.intraday.resolution import INTRADAY_PDE_MAX_STEPS

    solver = deepcopy(plan.solver)
    if int(solver.grid_binder.config.max_steps) < INTRADAY_PDE_MAX_STEPS:
        grid = solver.params.grid if solver.params.grid is not None else GridConfig()
        solver.params.grid = replace(grid, max_steps=INTRADAY_PDE_MAX_STEPS)
        solver._grid_binder = None
    return solver


def _solve(plan, env, nodes, frozen, hidden=()):
    """One solve with ``nodes`` as read columns; ``hidden`` are extra time nodes that are marched but never read."""
    times = tuple(sorted({float(t) for t in nodes} | {float(t) for t in hidden})) if hidden else \
        tuple(float(t) for t in nodes)
    return _surface_solver(plan).solve_value_surface(plan.twin, env, extra_times=times, frozen_layout=frozen)


# --- the spatial domain: every reporting spot as far from the edge as the route puts its own spot -----------------

def _axis_reach(request, market, config, spots: np.ndarray) -> Tuple[float, float]:
    """``(x_lo, x_hi)`` in log spot: the route's own auto-bounds around the reporting axis ends.

    The auto-bounds put a solve's domain edges ``h`` (``num_std x sigma sqrt(tau)`` plus the drift, floored at
    +/-10%) beyond its lowest and highest anchor, then a few cells past every critical price within twice that reach
    (a barrier the solve must hold); a solve's anchors are its spot and strike. The intraday route valuing the
    contract at a reporting spot ``S`` anchors on ``S``. This is those bounds with the axis ends as the anchors, on
    the request's own tau, critical prices, market snapshot and grid config (``space._auto_bounds``; hard bounds and
    explicit ``GridConfig.bounds`` included, so a configured edge is kept). A 3-day DCN needs the critical-price
    margin: from S = 90 its knock-in barrier 75 is in reach, and an edge at 81.6 (the envelope alone) read delta at
    90 off by 23000x the tolerance."""
    from dataclasses import replace

    from quantark.asset.equity.engine.pde.grid.space import _auto_bounds

    ends = replace(request, bound_anchors=(float(spots[0]), float(spots[-1])))
    x_lo, x_hi, _, _ = _auto_bounds(ends, market, config, float(request.tau))
    return float(x_lo), float(x_hi)


def _extended_outward(spatial, x_lo: float, x_hi: float, hard_lower, hard_upper):
    """``spatial`` with cells appended past its edges until they reach ``x_lo`` / ``x_hi``, or None when neither
    edge moves.

    Every node of ``spatial`` is kept exactly (``x`` and ``s``, its interior spacing and concentration untouched);
    the appended cells have the size of the edge cell they continue, so the spacing ratio and every critical
    price's local spacing are unchanged. A side with a hard bound (an absorbing edge) never moves. The new edge
    passes the target by less than one cell."""
    from dataclasses import replace

    x, s = np.asarray(spatial.x, dtype=float), np.asarray(spatial.s, dtype=float)
    below = 0 if hard_lower is not None or x_lo >= x[0] else int(ceil((x[0] - x_lo) / (x[1] - x[0])))
    above = 0 if hard_upper is not None or x_hi <= x[-1] else int(ceil((x_hi - x[-1]) / (x[-1] - x[-2])))
    if below == 0 and above == 0:
        return None
    x_below = x[0] - (x[1] - x[0]) * np.arange(below, 0, -1, dtype=float)
    x_above = x[-1] + (x[-1] - x[-2]) * np.arange(1, above + 1, dtype=float)
    new_x = np.concatenate([x_below, x, x_above])
    new_s = np.concatenate([np.exp(x_below), s, np.exp(x_above)])
    new_dx = np.diff(new_x)
    for array in (new_x, new_s, new_dx):
        array.setflags(write=False)
    return replace(spatial, x=new_x, s=new_s, dx=new_dx, bounds=(float(new_s[0]), float(new_s[-1])))


def _reaching_layout(layout, market, config, spots: np.ndarray):
    """``layout`` with its spatial mesh extended outward to the reporting axis's reach (``_axis_reach``,
    ``_extended_outward``), its time layout, request and config key kept; or None when it already reaches."""
    from quantark.asset.equity.engine.pde.grid import Layout

    request = layout.request
    x_lo, x_hi = _axis_reach(request, market, config, spots)
    spatial = _extended_outward(layout.spatial, x_lo, x_hi, request.hard_lower, request.hard_upper)
    if spatial is None:
        return None
    return Layout(spatial=spatial, time=layout.time, request=request, config_key=layout.config_key)


def _reporting_layout(plan, nodes: np.ndarray, spots: np.ndarray):
    """The layout(s) the base solve marches on so that every reporting spot has the route's own reach: the layout
    the solve binds itself (the route's grid at the build instant, each part's for a knock-in composite) with cells
    appended outward past the axis ends (``_reaching_layout``). ``None`` when every layout already reaches: the
    solve then binds its own layout.

    Every node the route's mesh has is kept, so a reporting spot inside the route's mesh reads the same nodes, time
    layout and stencil as the route; only the far boundary moves outward. The request is the solve's own, so the
    layout is reused by identity."""
    from quantark.asset.equity.engine.pde.core.prepare import Operation, OutputRequest, request_geometry

    solver = _surface_solver(plan)
    request = OutputRequest(Operation.VALUE_SURFACE, value_surface=True,
                            extra_times=tuple(sorted(float(t) for t in nodes)))
    composite = solver.adapter.value_surface_composite(plan.twin, plan.env, request, None)
    if composite is not None:
        parts = [(p.solver, p.layout, p.market) for p in composite.parts]
    else:
        geometry = request_geometry(solver, plan.twin, plan.env, request)
        parts = [(solver, None if geometry is None else solver.grid_binder.bind(*geometry),
                  None if geometry is None else geometry[1])]
    layouts = tuple(None if layout is None else _reaching_layout(layout, market, part_solver.grid_binder.config, spots)
                    for part_solver, layout, market in parts)
    if all(layout is None for layout in layouts):
        return None
    if composite is not None:       # a part that already reaches marches the layout it would bind itself
        return tuple(own if reach is None else reach for (_, own, _), reach in zip(parts, layouts))
    return layouts[0]


def bind_shared_surface_layouts(plans: Sequence[SurfacePlan], taus: Sequence[float], spots: Sequence[float], *,
                                points: Optional[int] = None):
    """One shared spatial mesh for ``plans`` (``bind_shared_surface_layout`` on their ``shared_member(taus)``) that
    also reaches past the reporting axis ``spots`` as the route does past its own spot.

    The members, the chosen grid config, the market snapshot, the union mesh and each member's own time layout are
    ``bind_shared_surface_layout``'s; the union mesh is then extended outward (``_extended_outward``: every union
    node kept, edge-sized cells appended) to the axis ends' envelope on the union geometry, and every member's layout
    is re-validated against it. The union mesh is not any member's own route mesh (it concentrates on every member's
    critical prices over the union domain), so a member's route nodes are not preserved by sharing itself; the
    gate's own-mesh fallback covers a member the union serves worse. Returns one ``Layout`` per plan, in order.

    Raises:
        what ``bind_shared_surface_layout``, ``SurfacePlan.shared_member`` and the mesher raise.
    """
    from dataclasses import fields

    from quantark.asset.equity.engine.pde.base_pde_solver import bind_shared_surface_layout
    from quantark.asset.equity.engine.pde.core.prepare import Operation, OutputRequest, request_geometry
    from quantark.asset.equity.engine.pde.grid import GridConfig, Layout, validate_external_layout
    from quantark.asset.equity.engine.pde.grid.binder import union_request, widest_market
    from quantark.asset.equity.engine.pde.grid.config import ACCURACY_PROFILES
    from quantark.asset.equity.product.option.barrier_option import BarrierOption

    spots = _validated_spots(spots)
    members = [plan.shared_member(taus) for plan in plans]
    layouts = bind_shared_surface_layout(members, points=points)
    spatial = layouts[0].spatial
    if (points is None and spatial.transport_theta is not None and len(members) > 1
            and any(isinstance(member.product, BarrierOption) for member in members)):
        base = GridConfig(**dict(zip((field.name for field in fields(GridConfig)), layouts[0].config_key)))
        target = min(ACCURACY_PROFILES["high"]["points"], base.max_points)
        if len(spatial.x) < target:
            layouts = bind_shared_surface_layout(members, points=target)
    requests = [layout.request for layout in layouts]
    markets = []
    for m in members:
        request = OutputRequest(Operation.VALUE_SURFACE, value_surface=True,
                                extra_times=tuple(sorted(float(t) for t in m.extra_times)))
        markets.append(request_geometry(m.solver, m.product, m.pricing_env, request)[1])
    # the union binder's resolved config is every returned layout's config key (GridConfig.key: fields in order)
    config = GridConfig(**dict(zip((f.name for f in fields(GridConfig)), layouts[0].config_key)))
    x_lo, x_hi = _axis_reach(union_request(requests), widest_market(requests, markets, config), config, spots)
    spatial = _extended_outward(layouts[0].spatial, x_lo, x_hi, None, None)
    if spatial is None:
        return layouts
    out = []
    for layout, market in zip(layouts, markets):
        rebuilt = Layout(spatial=spatial, time=layout.time, request=layout.request, config_key=layout.config_key)
        validate_external_layout(rebuilt, layout.request, market)
        out.append(rebuilt)
    return tuple(out)


def _layouts_of(sol):
    if hasattr(sol, "parts"):
        return tuple(part.layout for part in sol.parts)
    return sol.layout


def _read(plan, sol, nodes, spots, readout, *, pv_only=False):
    if hasattr(sol, "parts"):
        return _read_composite(plan, sol, nodes, spots, readout, pv_only=pv_only)
    return _read_solution(plan, sol, nodes, spots, readout, pv_only=pv_only)


def _vol_bumped_env(plan, b: float, direction: float):
    """The numerical environment with the INNER trading-quoted vol surface shifted by ``direction x b``, built exactly
    as the intraday desk vega builds its cell (``bump_envs.build_vol_bumped_env`` on the clock-wrapped surface)."""
    from quantark.asset.equity.riskmeasures.greeks import bump_envs

    strike = float(getattr(plan.twin, "strike", plan.env.spot) or plan.env.spot)
    unit_vol = bump_envs.bump_unit_vol(plan.env, strike, max(float(plan.maturity_tau), 0.0))
    return bump_envs.build_vol_bumped_env(plan.env, plan.twin, unit_vol, b, direction=direction)


def _validated_spots(spots) -> np.ndarray:
    values = np.asarray([float(s) for s in spots], dtype=float) if len(spots) else np.zeros(0)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValidationError(f"reporting spots must be a non-empty 1D sequence of positive finite floats, "
                              f"got {spots!r}")
    if np.any(np.diff(values) <= 0.0):
        raise ValidationError("reporting spots must be strictly increasing")
    return values


def _solve_surfaces(plan: SurfacePlan, taus: Sequence[float], spots: Sequence[float], *,
                    vol_bump: Optional[float] = None, frozen_layout=None, hidden=()) -> IntradaySurface:
    """The base solve(s) of ``solve_value_surfaces``, without the pre-event refinement (see there for the solves,
    the vega and what raises). ``hidden`` are extra time nodes every solve marches and none reads."""
    from quantark.intraday.greeks import zero_variance_clock

    if not isinstance(plan, SurfacePlan):
        raise ValidationError(f"solve_value_surfaces takes a SurfacePlan, got {type(plan).__name__}")
    plan._require_covered()
    started = time.perf_counter()
    taus_in = np.asarray([float(t) for t in taus], dtype=float)
    nodes, live = plan.node_taus(taus)
    spots = _validated_spots(spots)
    if vol_bump is not None and (not np.isfinite(float(vol_bump)) or float(vol_bump) <= 0.0):
        raise ValidationError(f"vol_bump must be a positive finite absolute vol, got {vol_bump!r}")
    solved = nodes[live]
    readout = plan.solver.params.readout
    if frozen_layout is None:
        marched = sorted({float(t) for t in solved} | {float(t) for t in hidden})
        frozen_layout = _reporting_layout(plan, np.asarray(marched), spots)
    base = _solve(plan, plan.env, solved, frozen_layout, hidden)
    if plan.slab_keys[plan.default_state] != base.state_at_valuation:
        raise PricingError(f"the value surface's state at valuation {base.state_at_valuation!r} is not the "
                           f"reconstructed lifecycle's {plan.default_state!r}")
    layouts = _layouts_of(base)
    mesh_points = (max(len(p.x) for p in base.parts) if hasattr(base, "parts") else len(base.x))
    read = _read(plan, base, solved, spots, readout)
    del base

    n_t, n_s = len(nodes), len(spots)
    live_idx = np.flatnonzero(live)

    def full(values):
        out = np.zeros(values.shape[:-2] + (n_t, n_s))
        out[..., live_idx, :] = values
        return out

    unit_names = [f"{s}_unit" for s in plan.states] if plan.has_arrears_unit else []
    slabs = {side: {name: full(read[side][name]) for name in list(plan.states) + unit_names}
             for side in ("pre", "post")}

    vega = None
    if vol_bump is not None:
        b = float(vol_bump)
        if zero_variance_clock(plan.context):
            vega = {side: {name: np.zeros((n_t, n_s)) for name in slabs[side]} for side in ("pre", "post")}
        else:
            bumped = []
            for direction in (1.0, -1.0):
                sol = _solve(plan, _vol_bumped_env(plan, b, direction), solved, layouts, hidden)
                bumped.append(_read(plan, sol, solved, spots, readout, pv_only=True))
                del sol
            vega = {side: {name: full((bumped[0][side][name][0] - bumped[1][side][name][0]) / (2.0 * b) * _VOL_POINT)
                           for name in slabs[side]} for side in ("pre", "post")}

    def states_of(side_map):
        return MappingProxyType({s: side_map[s] for s in plan.states})

    def units_of(side_map):
        return MappingProxyType({s: side_map[f"{s}_unit"] for s in plan.states}) if plan.has_arrears_unit else None

    levels_at = {e.tau: e.levels for e in plan.events}
    event_columns = {int(k): levels_at[float(nodes[k])] for k in live_idx if float(nodes[k]) in levels_at}
    return IntradaySurface(
        taus=taus_in, node_taus=nodes, spots=spots, live=live, states=plan.states, default_state=plan.default_state,
        arrears0=float(plan.arrears0), pre=states_of(slabs["pre"]), post=states_of(slabs["post"]),
        pre_unit=units_of(slabs["pre"]), post_unit=units_of(slabs["post"]),
        vega_pre=None if vega is None else states_of(vega["pre"]),
        vega_post=None if vega is None else states_of(vega["post"]),
        vega_pre_unit=None if vega is None else units_of(vega["pre"]),
        vega_post_unit=None if vega is None else units_of(vega["post"]),
        vol_bump=None if vol_bump is None else float(vol_bump), event_columns=MappingProxyType(event_columns),
        layouts=layouts, mesh_points=int(mesh_points), built_at=plan.built_at, spot0=float(plan.spot0),
        solve_seconds=time.perf_counter() - started)


def _pre_event_mult(plan) -> int:
    """How many sub-intervals each refined interval is cut into so that it carries at least
    ``PRE_EVENT_STEPS_PER_DAY``: 1 (no refinement) for a solver already at that density or on a step budget."""
    steps_per_day = _surface_solver(plan).grid_binder.config.steps_per_day
    if steps_per_day is None:                   # a time_steps budget: the density is not the solver's knob
        return 1
    return int(ceil(PRE_EVENT_STEPS_PER_DAY / float(steps_per_day)))


def _pre_event_intervals(plan, solved: np.ndarray) -> Tuple[Tuple[float, float], ...]:
    """The ``PRE_EVENT_REFINED_INTERVALS`` column intervals before every event of the plan inside the solved columns,
    as ``(start, end)``; an interval starting at the build instant is never one (column 0 stays the base solve's)."""
    horizon = float(np.max(solved))
    events = sorted({float(e.tau) for e in plan.events if 0.0 < float(e.tau) <= horizon})
    if not events:
        return ()
    points = sorted({float(t) for t in solved} | set(events))
    chosen = set()
    for tau in events:
        k = points.index(tau)
        chosen.update(i for i in range(max(0, k - PRE_EVENT_REFINED_INTERVALS), k) if points[i] > 0.0)
    return tuple((points[i], points[i + 1]) for i in sorted(chosen))


def _pre_event_hidden(plan, intervals, mult: int) -> Tuple[float, ...]:
    """The hidden nodes cutting each refined interval so that it carries at least ``PRE_EVENT_STEPS_PER_DAY`` steps
    per trading day of the clock the solve marches on.

    The time builder fills every node interval with ``max(1, its length in days) x steps_per_day`` steps, uniform in
    the solve's calendar time. An interval of ``n`` trading days is therefore cut into ``ceil(mult x max(1, n))``
    pieces, each holding ``1 / (mult x max(1, n))`` of the interval's trading time, so each gets at least
    ``steps_per_day`` steps over at most ``1 / mult`` of a trading day. On the intraday variance clock (a vol surface
    with a ``time_map``: trading time ``u = time_map.to_trading(tau)``, ``days_per_year`` trading days a year) the
    pieces are equal in ``u`` and placed by ``time_map.to_calendar``; this is where the variance accrues, so a holiday
    folded into one overnight gets few steps and the sessions after it many. On a calendar clock (no ``time_map``)
    trading time is calendar time at the environment's ``bus_days_in_year``.

    Cut uniformly in calendar time instead, the 09-30 15:00 -> 10-08 15:00 interval before a snowball's 10-08
    observation (one trading day over 8 calendar days, 0.70 of its variance in 10-08's sessions) put 2-3 steps in
    those sessions and missed the route at S=105 by 3.9x the delta tolerance."""
    time_map = getattr(plan.env.vol_surface, "time_map", None)
    hidden = []
    for a, b in intervals:
        clock = time_map
        if clock is not None:
            u_a, u_b = float(clock.to_trading(a)), float(clock.to_trading(b))
            days = (u_b - u_a) * float(clock.profile.days_per_year)
            if not u_b > u_a:       # no trading time accrues: nothing for steps to resolve but the calendar carry
                clock = None
        if clock is None:
            u_a, u_b, days = a, b, (b - a) * float(plan.env.bus_days_in_year)
        pieces = int(ceil(mult * max(1.0, days)))
        us = u_a + (u_b - u_a) * np.arange(1, pieces, dtype=float) / pieces
        taus = us if clock is None else np.asarray(clock.to_calendar(us), dtype=float)
        hidden.extend(float(t) for t in taus if a < float(t) < b)
    return tuple(sorted(set(hidden)))


def _refine_pre_event_columns(plan, base: IntradaySurface, taus: Sequence[float], spots, *, vol_bump,
                              frozen_layout) -> IntradaySurface:
    """``base`` with the columns just before an event inside the solved columns re-solved on a finer time grid.

    The base solve inherits the time density the intraday route chose at the build instant for the build instant's
    first event, laid as one business day x steps per day across each daily column. A column one interval before a
    later event (a maturity or a discrete observation inside the horizon) then sees the event's payoff kink or
    barrier jump through 4-8 Crank-Nicolson steps, and misses the gate's reference (computed fresh, refined for that
    column) by up to 3 bp of notional and 13x the delta tolerance. More points do not help; more steps do.

    The fix is spliced rather than marched into the base solve: a second "tail" solve, from the first refined column
    on, marches hidden nodes cutting each refined interval per trading day (``_pre_event_hidden``), and only the refined
    columns are taken from it. Every other column -- column 0 above all, which must reproduce the desk route at the
    build instant -- is the base solve's, byte for byte; refining inside one backward march would move them.
    The tail's refined columns equal what that single refined march gives (no node after them differs). The tail
    runs on the base solve's spatial layout(s) and with the same vol bumps; pre, post, the arrears unit slabs and
    vega are all spliced, and ``solve_seconds`` is the sum of both. A plan already at ``PRE_EVENT_STEPS_PER_DAY``, or
    with no event inside the solved columns, is returned as solved.
    """
    from dataclasses import replace

    live_idx = np.flatnonzero(base.live)
    solved = base.node_taus[live_idx]
    mult = _pre_event_mult(plan)
    intervals = _pre_event_intervals(plan, solved) if mult > 1 else ()
    starts = {a for a, _ in intervals}
    cols = [int(j) for j in live_idx if float(base.node_taus[j]) in starts and j > 0]
    if not cols:
        return base
    hidden = _pre_event_hidden(plan, intervals, mult)
    j0 = cols[0]
    tail = _solve_surfaces(plan, list(taus)[j0:], spots, vol_bump=vol_bump,
                           frozen_layout=base.layouts if frozen_layout is None else frozen_layout, hidden=hidden)

    def splice(base_map, tail_map):
        if base_map is None:
            return None
        out = {}
        for name, array in base_map.items():
            spliced = array.copy()
            for j in cols:
                spliced[..., j, :] = tail_map[name][..., j - j0, :]
            out[name] = spliced
        return MappingProxyType(out)

    return replace(base, pre=splice(base.pre, tail.pre), post=splice(base.post, tail.post),
                   pre_unit=splice(base.pre_unit, tail.pre_unit), post_unit=splice(base.post_unit, tail.post_unit),
                   vega_pre=splice(base.vega_pre, tail.vega_pre), vega_post=splice(base.vega_post, tail.vega_post),
                   vega_pre_unit=splice(base.vega_pre_unit, tail.vega_pre_unit),
                   vega_post_unit=splice(base.vega_post_unit, tail.vega_post_unit),
                   solve_seconds=base.solve_seconds + tail.solve_seconds)


def solve_value_surfaces(plan: SurfacePlan, taus: Sequence[float], spots: Sequence[float], *,
                         vol_bump: Optional[float] = None, frozen_layout=None) -> IntradaySurface:
    """Solve the plan's value surface with ``taus`` as columns and read it onto ``spots`` (spec D1, D5, A4, A8-A10).

    One base solve on the plan's solver (a copy), on ``frozen_layout`` when given (from
    ``bind_shared_surface_layouts`` or a previous surface's ``layouts``), else on the layout the route binds with
    cells appended outward until every reporting spot is as far from the domain edge as the route at that spot puts
    it (``_reporting_layout``: every route node kept, so spot0 reads the route's own nodes). Column 0 then reproduces
    the route at each reporting spot, not only at spot0: on the route's own domain a snowball 7 weeks from maturity
    read 5.73 bp of notional and 27.5x the delta tolerance under the route at 0.9 x spot0, its edge 2.6 standard
    deviations away. With ``vol_bump`` two more, the inner
    trading-quoted vol shifted by +/- ``vol_bump`` (absolute vol), each on the base solve's frozen layout(s):
    ``vega = (V(+b) - V(-b)) / (2 b) x 0.01`` per state and column, on pv only. A clock with no trading time to
    expiry has exactly zero vega (the desk rule) and is not bumped.

    The ``PRE_EVENT_REFINED_INTERVALS`` columns before each event inside the solved columns are then re-solved on a
    finer time grid and spliced in (``_refine_pre_event_columns``): column 0, every other column and every position
    with no event among its columns stay the base solve's, byte for byte.

    Raises:
        ValidationError: an uncovered plan; invalid ``taus`` / ``spots`` / ``vol_bump``; a reporting spot outside the
            solver mesh without a hard bound there; a frozen layout of the wrong shape for the product.
        CapabilityError: the solver refuses the value surface.
        PricingError: the solve's state at valuation is not the plan's default state.
    """
    base = _solve_surfaces(plan, taus, spots, vol_bump=vol_bump, frozen_layout=frozen_layout)
    return _refine_pre_event_columns(plan, base, taus, spots, vol_bump=vol_bump, frozen_layout=frozen_layout)
