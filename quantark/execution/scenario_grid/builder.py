"""Scenario-grid builder (spec D1, D6-D11, A1, A2, A5, A6, A11, A12, A14).

Per underlying: resolve every position once at the build instant
(``intraday.prepare_surface``), put the union of the session-calendar instants
and the positions' event instants on the time axis, solve each covered
position's value surface with those instants as time nodes (on one shared
spatial mesh where the positions admit it, else on its own), read it onto the
reporting spot axis, gate it against the intraday PDE route, and keep the
per-contract arrays. Nothing is approximated to gain coverage: a position
without an exact 1D BSM PDE surface is listed uncovered with the reason.

The build is serial. A position never fails the build: whatever it raises is
its uncovered reason.
"""
from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from quantark.execution.scenario_grid.axis import base_instants, expand_columns, merge_event_instants, spot_axis
from quantark.execution.scenario_grid.contracts import (MEASURES, SCHEMA_VERSION, ColumnSide, GateRecord,
                                                        PositionGrid, ScenarioGridBook, ScenarioGridSpec,
                                                        UncoveredPosition, UnderlyingScenarioGrid)
from quantark.execution.scenario_grid.fingerprint import (is_provisional, spec_fingerprint, state_fingerprint,
                                                          terms_fingerprint)
from quantark.execution.scenario_grid.gate import run_gate
from quantark.util.exceptions import ValidationError

__all__ = ["build_scenario_grid", "pde_solver_type"]

_PV, _DELTA, _GAMMA, _THETA, _VEGA = (MEASURES.index(m) for m in MEASURES)


class _Uncovered(Exception):
    """A position the grid cannot carry; the message is the reported reason."""


class _ZeroQuantity(_Uncovered):
    """A placeholder the book holds at quantity 0 (spec A9): tried as added once it has a quantity."""


@dataclass(eq=False)
class _Candidate:
    position: Any
    engine: Any
    request: Any
    plan: Any
    unit_notional: float
    multiplier: float


def pde_solver_type(product) -> Optional[type]:
    """The 1D BSM PDE solver type of ``product`` (spec D11), or None when it has none."""
    from quantark.asset.equity.engine.pde import (AmericanPDESolver, BarrierPDESolver, EuropeanPDESolver,
                                                  KITerminationSnowballPDESolver, KOResetSnowballPDESolver,
                                                  OneTouchPDESolver, PhoenixPDESolver, SnowballPDESolver)
    from quantark.asset.equity.engine.pde.dcn_pde_solver import DCNPDEEngine
    from quantark.asset.equity.product.option import AmericanOption, EuropeanVanillaOption
    from quantark.asset.equity.product.option.barrier_option import BarrierOption
    from quantark.asset.equity.product.option.dcn_option import DCNOption
    from quantark.asset.equity.product.option.ki_termination_snowball_option import KnockInTerminationSnowballOption
    from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption
    from quantark.asset.equity.product.option.one_touch_option import OneTouchOption
    from quantark.asset.equity.product.option.phoenix_option import PhoenixOption
    from quantark.asset.equity.product.option.snowball_option import SnowballOption

    table = {KnockOutResetSnowballOption: KOResetSnowballPDESolver, PhoenixOption: PhoenixPDESolver,
             SnowballOption: SnowballPDESolver, BarrierOption: BarrierPDESolver, OneTouchOption: OneTouchPDESolver,
             EuropeanVanillaOption: EuropeanPDESolver, AmericanOption: AmericanPDESolver, DCNOption: DCNPDEEngine,
             # the knock-in terminates the note: its own solver, never the plain snowball's (spec 2026-12-10 N1)
             KnockInTerminationSnowballOption: KITerminationSnowballPDESolver}
    return table.get(type(product))


# Desk engines that price under Black-Scholes with term structure, by exact class name (spec D11, AC8). Only a
# position booked on one of these may be mapped with the BSM PDE solver of its product; every other engine (local
# vol, Heston, SLV, SABR, a subclass, a class added later) prices under a model the map does not carry.
_BSM_DESK_ENGINES = frozenset({
    "BlackScholesEngine", "AmericanOptionAnalyticalEngine", "BarrierAnalyticalEngine", "OneTouchAnalyticalEngine",
    "EuropeanMCEngine", "AmericanOptionMCEngine", "BarrierOptionMCEngine", "SnowballMCEngine", "PhoenixMCEngine",
    "DCNMCEngine",
    "EuropeanQuadEngine", "DiscreteQuadEngine", "SnowballQuadEngine", "PhoenixQuadEngine",
    "KOResetSnowballQuadEngine", "AutocallableQuadEngineV2", "SnowballQuadEngineV2", "PhoenixQuadEngineV2",
    "KOResetSnowballQuadEngineV2",
    "PDEEngine", "EuropeanPDESolver", "AmericanPDESolver", "BarrierPDESolver", "OneTouchPDESolver",
    "SnowballPDESolver", "PhoenixPDESolver", "KOResetSnowballPDESolver", "DCNPDEEngine",
    "KITerminationSnowballQuadEngine", "KITerminationSnowballQuadEngineV2", "KITerminationSnowballPDESolver",
    "DCNQuadEngineV2",
})


def _is_bsm_desk_engine(engine) -> bool:
    kind = type(engine)
    return kind.__name__ in _BSM_DESK_ENGINES and kind.__module__.startswith("quantark.asset.equity.engine.")


def _engine_for(position, spec: ScenarioGridSpec):
    """The solver the map is built with (spec D11): the position's own engine when it is exactly the 1D BSM PDE
    solver of its product type; that solver type with ``spec.pde_params`` when the position is booked on another
    Black-Scholes engine; uncovered when it is booked on any other model."""
    from quantark.asset.equity.param import PDEParams

    product = position.product
    solver_type = pde_solver_type(product)
    if solver_type is None:
        raise _Uncovered(f"no 1D BSM PDE solver for {type(product).__name__}")
    own = getattr(position, "engine", None)
    if type(own) is solver_type:
        engine = deepcopy(own)
    elif own is not None and not _is_bsm_desk_engine(own):
        raise _Uncovered(f"{type(own).__name__} is not a Black-Scholes engine the map can stand in for with "
                         f"{solver_type.__name__}; the map is BSM with term structure only")
    else:
        engine = solver_type(deepcopy(spec.pde_params) if spec.pde_params is not None else PDEParams())
    if spec.min_num_std is not None and float(engine.grid_binder.config.num_std) < float(spec.min_num_std):
        from quantark.asset.equity.engine.pde.grid import GridConfig

        grid = engine.params.grid if engine.params.grid is not None else GridConfig()
        engine.params.grid = replace(grid, num_std=float(spec.min_num_std))
        engine._grid_binder = None
    return engine


def _gate_notional(position, env) -> float:
    """The per-contract notional the gate's "1 bp" is measured against (spec D8, A12 as amended in the final
    review): a DCN's own ``notional``, a one-touch's payout, otherwise the position's unit notional
    (initial price x multiplier). Used by the gate only, never to scale a value."""
    from quantark.asset.equity.product.option.dcn_option import DCNOption
    from quantark.asset.equity.product.option.one_touch_option import OneTouchOption

    product = position.product
    if type(product) is DCNOption:
        notional = float(product.notional)
    elif type(product) is OneTouchOption:
        notional = float(product.rebate) * float(getattr(product, "contract_multiplier", 1.0))
    else:
        notional = float(position._get_unit_notional(env))
    if not (np.isfinite(notional) and notional > 0.0):
        raise _Uncovered(f"no positive notional to gate against (got {notional!r})")
    return notional


def _prepare(position, env, spec: ScenarioGridSpec) -> _Candidate:
    from quantark.intraday import IntradayValuationRequest, prepare_surface

    if not (hasattr(position, "product") and hasattr(position, "engine") and hasattr(position, "_get_unit_notional")):
        raise _Uncovered(f"{type(position).__name__} is not an option position priced by an engine")
    if not float(position.quantity) != 0.0:
        raise _ZeroQuantity("the position has zero quantity")
    engine = _engine_for(position, spec)
    request = IntradayValuationRequest(
        product=position.product, pricing_env=env, session_calendar=spec.session_calendar,
        variance_profile=spec.variance_profile, lifecycle_state=getattr(position, "lifecycle_state", None),
        fixings=tuple(spec.fixings.get(position.position_id, ())), event_phase=spec.event_phase)
    plan = prepare_surface(engine, request)
    if not plan.covered:
        raise _Uncovered(plan.reason)
    return _Candidate(position=position, engine=engine, request=request, plan=plan,
                      unit_notional=_gate_notional(position, env),
                      multiplier=float(getattr(position.product, "contract_multiplier", 1.0)))


def _plain(value):
    """A JSON-ready copy of provenance values (tuples to lists, datetimes to ISO strings, enums to their values)."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(v) for v in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _columns_of(per_instant: np.ndarray, post: np.ndarray, col_instant: np.ndarray, after: np.ndarray) -> np.ndarray:
    """``(..., n_instant, n_spot)`` before/after arrays laid out on the columns: ``after`` columns take ``post``."""
    out = per_instant[..., col_instant, :].copy()
    out[..., after, :] = post[..., col_instant[after], :]
    return out


def _theta(pv_cols: np.ndarray, pv_pre: np.ndarray, live: np.ndarray, event_instants, col_instant: np.ndarray):
    """Raw roll to the next later instant (spec A2): ``pre(next instant) - value``; NaN at the position's event
    instants, on its last live instant and on the axis's last instant; zero past maturity."""
    n_instant = pv_pre.shape[0]
    theta = np.zeros_like(pv_cols)
    for k, j in enumerate(col_instant):
        j = int(j)
        if not live[j]:
            continue
        if j in event_instants or j + 1 >= n_instant or not live[j + 1]:
            theta[k] = np.nan
        else:
            theta[k] = pv_pre[j + 1] - pv_cols[k]
    return theta


def _position_arrays(surface, plan, col_instant: np.ndarray, after: np.ndarray):
    """Per state: the ``(5, n_col, n_spot)`` claim at the build arrears, and the arrears unit slabs (or None)."""
    event_instants = set(surface.event_columns)
    values, units = {}, ({} if surface.pre_unit is not None else None)

    def assemble(pre, post, vega_pre, vega_post):
        cols = _columns_of(pre, post, col_instant, after)                       # (3, n_col, n_spot)
        theta = _theta(cols[0], pre[0], surface.live, event_instants, col_instant)
        vega = _columns_of(vega_pre, vega_post, col_instant, after)
        return np.concatenate([cols, theta[None], vega[None]], axis=0)

    for state in surface.states:
        pre, post = surface.pre[state], surface.post[state]
        vega_pre, vega_post = surface.vega_pre[state], surface.vega_post[state]
        if units is not None:
            a0 = float(surface.arrears0)
            unit_args = (surface.pre_unit[state], surface.post_unit[state], surface.vega_pre_unit[state],
                         surface.vega_post_unit[state])
            units[state] = assemble(*unit_args)
            if a0 != 0.0:
                pre, post = pre + a0 * unit_args[0], post + a0 * unit_args[1]
                vega_pre, vega_post = vega_pre + a0 * unit_args[2], vega_post + a0 * unit_args[3]
        values[state] = assemble(pre, post, vega_pre, vega_post)
    return values, units


def _solve_position(cand: _Candidate, layout, shared_failed: bool, *, instants, taus, col_instant, after, spots,
                    spec: ScenarioGridSpec) -> PositionGrid:
    from quantark.intraday import solve_value_surfaces

    plan = cand.plan
    surface = solve_value_surfaces(plan, taus, spots, vol_bump=spec.vol_bump, frozen_layout=layout)
    values, units = _position_arrays(surface, plan, col_instant, after)
    default = surface.default_state
    a0 = float(surface.arrears0) if units is not None else 0.0

    def before_side(measure):
        base = surface.pre[default][measure]
        return base + a0 * surface.pre_unit[default][measure] if units is not None and a0 != 0.0 else base

    record = run_gate(
        plan=plan, engine=cand.engine, request=cand.request, instants=instants, live=surface.live,
        event_instants=set(surface.event_columns), spots=spots, pv=before_side(_PV), delta=before_side(_DELTA),
        unit_pv=None if units is None else surface.pre_unit[default][_PV],
        unit_delta=None if units is None else surface.pre_unit[default][_DELTA],
        gate=spec.gate, unit_notional=cand.unit_notional, contract_multiplier=cand.multiplier,
        shared_mesh_failed=shared_failed)
    position = cand.position
    event_levels = {int(k): tuple(surface.event_columns[int(j)]) for k, j in enumerate(col_instant)
                    if int(j) in surface.event_columns}
    live = np.asarray(surface.live[col_instant], dtype=bool)
    for array in (live, *values.values(), *(units or {}).values()):
        array.setflags(write=False)             # a grid is read-only: lookups cache views of these arrays
    own = getattr(position, "engine", None)
    return PositionGrid(
        desk_engine="" if own is None else type(own).__name__, map_engine=type(cand.engine).__name__,
        position_id=str(position.position_id), product_type=type(position.product).__name__,
        quantity=float(position.quantity), unit_notional=cand.unit_notional, contract_multiplier=cand.multiplier,
        mesh="shared" if layout is not None else "own", gate=record, states=tuple(surface.states),
        default_state=default, values=values, live=live,
        event_levels=event_levels, legs_excluded=bool(getattr(position, "cash_legs", None)),
        pending_receivable_pv0=float(plan.pending_receivable_pv0), paid_cash0=float(plan.paid_cash0),
        arrears_unit=units, arrears0=a0, arrears_count0=int(plan.arrears_count0),
        arrears_period_cash=float(plan.arrears_period_cash),
        resolution=str(plan.resolution.get("resolution", "")), solve_seconds=float(surface.solve_seconds),
        continuous_levels=tuple(plan.continuous_levels), ki_levels=tuple(plan.ki_levels))


def _reason(exc: BaseException) -> str:
    return str(exc) if isinstance(exc, _Uncovered) else f"{type(exc).__name__}: {exc}"


def _stamps(position, env, spec: ScenarioGridSpec, built_at: datetime) -> dict:
    """The update's identity fields of a covered position (spec 2026-12-07 §Fingerprints, O6/A8)."""
    return {"terms_fingerprint": terms_fingerprint(position, env, spec),
            "state_fingerprint": state_fingerprint(position, spec, built_at),
            "provisional_terms": is_provisional(position.product, spec, built_at)}


def _uncovered(position, env, spec: ScenarioGridSpec, built_at: datetime, reason: str,
               zero_quantity: bool = False) -> UncoveredPosition:
    """An uncovered entry with the fingerprints that can be computed (empty strings for the others)."""
    try:
        terms = terms_fingerprint(position, env, spec)
    except Exception:                                                    # e.g. no map engine, no notional
        terms = ""
    try:
        state = state_fingerprint(position, spec, built_at)
    except Exception:                                                    # e.g. a checkpoint after the build
        state = ""
    return UncoveredPosition(str(position.position_id), type(getattr(position, "product", position)).__name__,
                             reason, terms_fingerprint=terms, state_fingerprint=state, zero_quantity=zero_quantity)


def _open_segments(grid: UnderlyingScenarioGrid, stamps: Mapping[str, dict]) -> UnderlyingScenarioGrid:
    """``grid`` with every position's fingerprints and its P&L segment opened at the build point (spec O4): the
    per-contract claim read exactly as ``pnl`` reads it. Arrays and gate records are kept as they are."""
    from quantark.execution.scenario_grid.query import position_claims

    claims = position_claims(grid, grid.spot0, grid.built_at)
    positions = tuple(replace(p, **stamps[p.position_id], opened_at=grid.built_at, opened_spot=grid.spot0,
                              opened_value=claims[p.position_id]) for p in grid.positions)
    return replace(grid, positions=positions)


def _build_underlying(underlying: str, env, positions: Sequence, spec: ScenarioGridSpec) -> UnderlyingScenarioGrid:
    from quantark import __version__
    from quantark.intraday.surface import bind_shared_surface_layouts
    from quantark.intraday.context import market_snapshot_id
    from quantark.intraday.timestamp import calendar_year_fraction, require_aware, seconds_between

    started = time.perf_counter()
    built_at = require_aware(env.valuation_date, f"pricing environment of {underlying!r}: valuation_date")
    spot0 = float(env.spot)
    spots = spot_axis(spot0, spec.spot_range, spec.spot_step)
    spots.setflags(write=False)

    candidates: List[_Candidate] = []
    failed = {}                                                          # id(position) -> UncoveredPosition
    stamps = {}                                                          # position_id -> fingerprints, provisional
    for position in positions:
        try:
            cand = _prepare(position, env, spec)
            stamps[str(position.position_id)] = _stamps(position, env, spec, built_at)
        except Exception as exc:                                         # one position never fails the build
            failed[id(position)] = _uncovered(position, env, spec, built_at, _reason(exc),
                                              zero_quantity=isinstance(exc, _ZeroQuantity))
            continue
        candidates.append(cand)

    instants = base_instants(spec.session_calendar, built_at, phase=spec.event_phase,
                             intraday_step_minutes=spec.intraday_step_minutes,
                             horizon_trading_days=spec.horizon_trading_days)
    instants = merge_event_instants(instants, (e.timestamp for c in candidates for e in c.plan.events))
    columns = expand_columns(instants, built_at)
    taus = tuple(float(calendar_year_fraction(built_at, i.timestamp)) for i in instants)
    col_instant = np.asarray([j for j, i in enumerate(instants) for _ in range(2 if i.paired else 1)], dtype=int)
    after = np.asarray([c.side is ColumnSide.AFTER for c in columns], dtype=bool)
    gaps = [seconds_between(a.timestamp, b.timestamp) for a, b in zip(instants, instants[1:])] + [float("nan")]
    theta_gap = np.asarray([gaps[j] for j in col_instant], dtype=float)

    shared = {"requested": bool(spec.shared_mesh), "members": [], "points": None, "note": ""}
    layouts = {}
    shareable = [c for c in candidates if not c.plan.composite and not c.plan.hard_bounded]
    if spec.shared_mesh and len(shareable) >= 2:
        try:
            bound = bind_shared_surface_layouts([c.plan for c in shareable], taus, spots,
                                                points=spec.shared_mesh_points)
            layouts = {id(c): layout for c, layout in zip(shareable, bound)}
            shared["members"] = [str(c.position.position_id) for c in shareable]
            shared["points"] = int(len(bound[0].spatial.x)) if hasattr(bound[0], "spatial") else None
        except Exception as exc:                                          # spec R5: every position on its own mesh
            shared["note"] = f"no shared mesh, every position on its own: {type(exc).__name__}: {exc}"
    elif spec.shared_mesh:
        shared["note"] = "fewer than two positions admit a shared mesh"

    common = dict(instants=instants, taus=taus, col_instant=col_instant, after=after, spots=spots, spec=spec)
    grids = {}
    for cand in candidates:
        layout = layouts.get(id(cand))
        grid, shared_failed, note = None, False, ""
        if layout is not None:
            try:
                grid = _solve_position(cand, layout, False, **common)
            except Exception as exc:                                      # the own mesh is tried next
                grid, note = None, f"shared-mesh solve raised {_reason(exc)}"
            if grid is not None and not grid.gate.passed:
                note = (f"shared mesh failed the gate: max |dPV| {grid.gate.max_pv_gap_bp:.4g} bp, "
                        f"max |dDelta| {grid.gate.max_delta_gap:.4g}, {len(grid.gate.samples)} samples")
                grid = None
            shared_failed = grid is None
        if grid is None:
            try:
                grid = _solve_position(cand, None, shared_failed, **common)
                if note:
                    grid = replace(grid, gate=replace(grid.gate, shared_mesh_note=note))
            except Exception as exc:                                      # one position never fails the build
                position = cand.position
                stamp = stamps[str(position.position_id)]
                failed[id(position)] = UncoveredPosition(
                    str(position.position_id), type(position.product).__name__,
                    f"the value surface could not be solved: {_reason(exc)}",
                    terms_fingerprint=stamp["terms_fingerprint"], state_fingerprint=stamp["state_fingerprint"])
                continue
        grids[id(cand.position)] = grid

    provenance = {
        "schema": SCHEMA_VERSION, "quantark_version": str(__version__), "underlying": underlying,
        "built_at": built_at, "spot0": spot0, "market_snapshot_id": market_snapshot_id(env),
        "variance_profile": spec.variance_profile.identity(), "session_calendar": spec.session_calendar.identity(),
        "event_phase": spec.event_phase, "vol_bump": float(spec.vol_bump),
        "intraday_step_minutes": int(spec.intraday_step_minutes), "horizon_trading_days": int(spec.horizon_trading_days),
        "spot_range": list(spec.spot_range), "spot_step": float(spec.spot_step),
        "gate": {"pv_bp": spec.gate.pv_bp, "delta_rel": spec.gate.delta_rel,
                 "delta_abs_floor": spec.gate.delta_abs_floor, "sample_spots": list(spec.gate.sample_spots),
                 "sample_pre_event_closes": bool(spec.gate.sample_pre_event_closes),
                 "reference": "intraday PDE route, point convention, contingent PV"},
        "min_num_std": spec.min_num_std, "shared_mesh": shared,
        "spec_fingerprint": spec_fingerprint(spec),
        "axis_instants": [(i.timestamp, i.kind, bool(i.paired)) for i in instants],
        "model": "Black-Scholes with rate, carry and vol term structure; 1D PDE",
        "units": {"pv": "claim value at the column instant, per contract; excludes build-instant pending "
                        "receivables and paid cash; an after column includes cash fixed at that instant",
                  "delta": "per unit spot", "gamma": "per unit spot squared",
                  "theta": "value change at the same spot to the next later instant, frozen market",
                  "vega": "central, per +1 vol point; not the desk one-sided vega",
                  "totals": "sum over covered positions of signed quantity x per-contract value; product claim only"},
    }
    grid = UnderlyingScenarioGrid(
        underlying=underlying, built_at=built_at, spot0=spot0, spots=spots, columns=columns,
        theta_gap_seconds=theta_gap,
        positions=tuple(grids[id(p)] for p in positions if id(p) in grids),
        uncovered=tuple(failed[id(p)] for p in positions if id(p) in failed),
        provenance=_plain(provenance), build_seconds=0.0)
    return replace(_open_segments(grid, stamps), build_seconds=time.perf_counter() - started)


def _axes_of(grid: UnderlyingScenarioGrid) -> dict:
    """The axes ``_solve_position`` takes, rebuilt from a built (or loaded) grid exactly as the builder made them
    (spec 2026-12-07 A5): instants from the columns, each with the kind recorded in provenance ``axis_instants``
    (the gate samples by kind); ``taus`` the columns' own year fractions (the builder's floats, bit for bit);
    ``col_instant``, ``after`` and ``spots`` as stored.

    Raises:
        ValidationError: the grid has no recorded axis kinds (saved before incremental updates existed), or a
            column's instant is not among them.
    """
    from quantark.execution.scenario_grid.axis import AxisInstant
    from quantark.intraday.timestamp import to_utc

    kinds = {}
    for timestamp, kind, _paired in grid.provenance.get("axis_instants") or ():
        stamp = timestamp if isinstance(timestamp, datetime) else datetime.fromisoformat(str(timestamp))
        kinds[to_utc(stamp)] = str(kind)
    if not kinds:
        raise ValidationError(f"{grid.underlying}: the grid records no axis kinds; rebuild once with this version")
    instants, taus, col_instant = [], [], []
    for column in grid.columns:
        if column.side is not ColumnSide.AFTER:
            key = to_utc(column.timestamp)
            if key not in kinds:
                raise ValidationError(f"{grid.underlying}: column {column.timestamp.isoformat()} is not a recorded "
                                      "axis instant; rebuild")
            instants.append(AxisInstant(column.timestamp, kinds[key], column.side is ColumnSide.BEFORE))
            taus.append(float(column.tau))
        col_instant.append(len(instants) - 1)
    after = np.asarray([c.side is ColumnSide.AFTER for c in grid.columns], dtype=bool)
    return dict(instants=tuple(instants), taus=tuple(taus), col_instant=np.asarray(col_instant, dtype=int),
                after=after, spots=grid.spots)


def build_scenario_grid(portfolio, spec: ScenarioGridSpec, *,
                        underlyings: Optional[Iterable[str]] = None) -> ScenarioGridBook:
    """Build the (S, t) exposure maps of ``portfolio``, one per underlying (in first-position order).

    ``portfolio.pricing_environments[underlying]`` is the build market: its ``valuation_date`` is the timezone-aware
    build instant and its ``vol_surface`` the inner trading-quoted surface (what ``value_intraday`` takes).

    Raises:
        ValidationError: ``spec`` is not a ``ScenarioGridSpec``; an unknown underlying; a build market that is not
            an intraday one (naive valuation instant); axes the spec cannot form. A position never raises: it is
            listed in its grid's ``uncovered`` with the reason.
    """
    if not isinstance(spec, ScenarioGridSpec):
        raise ValidationError(f"build_scenario_grid takes a ScenarioGridSpec, got {type(spec).__name__}")
    started = time.perf_counter()
    by_underlying = {}
    for position in portfolio.positions.values():
        by_underlying.setdefault(str(position.underlying), []).append(position)
    names = list(by_underlying)
    if underlyings is not None:
        wanted = [str(u) for u in underlyings]
        unknown = sorted(set(wanted) - set(names))
        if unknown:
            raise ValidationError(f"no positions on underlyings {unknown}; the portfolio has {names}")
        names = [n for n in names if n in wanted]
    grids = {}
    for name in names:
        if name not in portfolio.pricing_environments:
            raise ValidationError(f"no pricing environment for underlying {name!r}")
        grids[name] = _build_underlying(name, portfolio.pricing_environments[name], by_underlying[name], spec)
    from quantark import __version__

    return ScenarioGridBook(grids=grids, provenance=_plain({
        "schema": SCHEMA_VERSION, "quantark_version": str(__version__),
        "portfolio": str(getattr(portfolio, "portfolio_name", "")), "underlyings": names,
        "build_seconds": time.perf_counter() - started}))
