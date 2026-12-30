"""PDE routes (Snowball, Phoenix, KO-reset, Barrier, One-touch) with an explicit resolution status.

The PDE solvers take no lifecycle state: the twin carries the knocked-in flag
(``_otc_lifecycle_knocked_in``) and the service adds pending receivables. Near a
fixing the value function's diffusion layer shrinks below the grid, in space and
in time (see ``quantark.intraday.resolution``); the route then re-solves ONE
refined clone (points raised to cover the layer, capped at
``INTRADAY_PDE_MAX_POINTS``; steps per day doubled until the time floors hold on
that space grid, capped at ``INTRADAY_PDE_MAX_STEPS``, with ``max_steps`` lifted
so the fill is never scaled) and reports the final status verbatim — never a
status better than the grid delivered.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from quantark.intraday.engines.base import (TERMINATED_POINT_GREEKS, EnginePriceOutcome, IntradayEventStatistics,
                                            PointGreeks, decided_at_valuation, decided_point_greeks,
                                            decided_price_outcome, decides_at_valuation, engine_event_statistics,
                                            point_greeks_from_estimates)
from quantark.intraday.resolution import (COEFFICIENT_BYTES_PER_CELL, INTRADAY_PDE_MAX_GRID_BYTES, INTRADAY_PDE_MAX_POINTS,
                                          INTRADAY_PDE_MAX_STEPS, UNDER_RESOLVED, diffusion_layer, pde_resolution,
                                          time_resolved)

from quantark.util.numerical import Tolerance


def _solved_plan(solver, twin, env):
    """The plan of the problem ``solver`` marched for ``twin`` (spec 2 §4.7), as a dict; ``None`` when nothing
    was marched on its grid (a valuation-date outcome, or a composite whose only march is another solver's)."""
    plan = solver.explain(twin, env)
    if plan.parts:
        own = [part for part in plan.parts if part.route.get("solver") == type(solver).__name__]
        plan = own[0] if own else None
    if plan is None or not plan.layout_bound:
        return None
    return plan.to_dict()


def _layout_numbers(plan, spot: float):
    if plan is None:
        return None
    x = np.asarray(plan["space"]["x"], dtype=float)
    i = int(np.clip(np.searchsorted(x, np.log(spot)), 1, len(x) - 1))
    dx = float(x[i] - x[i - 1])
    time = plan["time"]
    return {"points": int(len(x)), "dx_at_spot": dx, "domain_log_width": float(x[-1] - x[0]),
            "requested_steps": int(time["requested_steps"]), "actual_steps": int(time["actual_steps"])}


def _barrier_placement(ctx, plan, solver) -> str:
    """Why a barrier-bearing twin's barrier is not where the contract puts it on the solved grid ("" when it is).

    A continuous knock-out barrier is a hard domain edge of the layout (exact). Otherwise the solver overwrites
    the nodes at and beyond the barrier, so the effective barrier is the first such node: first order in dx and
    alignment-dependent unless a node sits on the barrier itself. A discrete observation under the dual-cell
    projection is exact too: the barrier's level enters each dual cell (spec 3A §5.4).
    """
    from quantark.util.enum.engine_enums import EventProjectionMode
    from quantark.util.enum.option_enums import ObservationType
    from quantark.util.numerical import is_close

    from quantark.asset.equity.product.option.dcn_option import DCNOption

    twin = ctx.numerical.product
    if isinstance(twin, DCNOption):
        return _dcn_level_placement(ctx, plan, solver, twin)
    barrier = getattr(twin, "barrier", None)
    if barrier is None or getattr(twin, "observation_type", None) not in (ObservationType.CONTINUOUS, ObservationType.DISCRETE):
        return ""
    request, b = plan["time"]["request"], float(barrier)
    if b in (request.hard_upper, request.hard_lower):
        return ""
    if (getattr(twin, "observation_type", None) == ObservationType.DISCRETE
            and solver._base_family_projection() is EventProjectionMode.CELL_AVERAGE):
        return ""          # the observation is projected: the barrier's exact level enters each dual cell
    s = np.exp(np.asarray(plan["space"]["x"], dtype=float))
    beyond = np.nonzero(s >= b)[0] if twin.is_up_barrier else np.nonzero(s <= b)[0]
    if len(beyond) == 0:
        return ""
    node = float(s[beyond[0]] if twin.is_up_barrier else s[beyond[-1]])
    if is_close(node, b, rel_tol=1e-12, abs_tol=0.0):
        return ""
    layer = diffusion_layer(ctx)
    offset = abs(np.log(node / b))
    return (f"the barrier {b:g} enters the grid by node overwrite at S={node:.10g}, "
            f"{offset / layer if layer > 0.0 else float('inf'):.2e} layers beyond it (first order in dx)")


def _dcn_level_placement(ctx, plan, solver, twin) -> str:
    """A DCN's daily events enter by cell-average projection by default: each level (knock-in, coupon, knock-out)
    enters its dual cell exactly. Under the legacy nodal masks (``event_projection="nodal"``) a level acts at the first
    node beyond it, first order in dx, unless a node sits on it."""
    from quantark.util.enum.engine_enums import EventProjectionMode
    from quantark.util.numerical import is_close

    if solver._base_family_projection() is not EventProjectionMode.NODAL:
        return ""
    s = np.exp(np.asarray(plan["space"]["x"], dtype=float))
    layer = diffusion_layer(ctx)
    off = []
    for name, level in (("knock-in", twin.ki_barrier), ("coupon", twin.coupon_barrier), ("knock-out", twin.ko_barrier)):
        i = int(np.clip(np.searchsorted(s, float(level)), 0, len(s) - 1))
        if not is_close(float(s[i]), float(level), rel_tol=1e-12, abs_tol=0.0):
            offset = abs(np.log(float(s[i]) / float(level)))
            off.append(f"{name} {float(level):g} at S={float(s[i]):.10g} "
                       f"({offset / layer if layer > 0.0 else float('inf'):.2e} layers)")
    if not off:
        return ""
    return "nodal event masks place each level at the first node at or beyond it (first order in dx): " + "; ".join(off)


def bytes_per_grid_cell(solver, twin) -> int:
    """Bytes a solve of ``solver`` keeps per points x time-node cell: its stored value surfaces plus coefficients.

    A memory Phoenix keeps two memory states (state 0 and state 0 plus one unit of arrears) whatever its coupon
    count; with the termination pair that is 2(1+1)+2 surfaces.
    """
    from quantark.asset.equity.engine.pde import PhoenixPDESolver, SnowballPDESolver
    from quantark.asset.equity.engine.pde.dcn_pde_solver import DCNPDEEngine

    if isinstance(solver, PhoenixPDESolver):
        states = 1 if getattr(twin, "has_memory_coupon", False) else 0
        surfaces = 2 * (states + 1) + 2
    elif isinstance(solver, (SnowballPDESolver, DCNPDEEngine)):       # the DCN's alive and knocked-in surfaces
        surfaces = 2
    else:
        surfaces = 1
    return 8 * surfaces + COEFFICIENT_BYTES_PER_CELL


def _dx_min(plan) -> float:
    return float(np.min(np.diff(np.asarray(plan["space"]["x"], dtype=float))))


def _time_status(ctx, time_nodes, theta, numbers, dx_min):
    return pde_resolution(ctx, dx_at_spot=numbers["dx_at_spot"], domain_log_width=numbers["domain_log_width"],
                          time_nodes=time_nodes, theta=theta, dx_min=dx_min)


def _plan_status(ctx, plan, numbers, dx_min):
    return _time_status(ctx, plan["time"]["t"], plan["scheme"]["theta_by_step"], numbers, dx_min)


def _release_solution_grids(solver) -> None:
    """Drop the full value surfaces a two-surface solver keeps after a solve (its fresh state is None).

    The route reads only prices and the layout; a later solve on the same object rebuilds them. Without this the
    unrefined solve's surfaces coexist with the refined one, and the engine handed back carries them.
    """
    for name in ("_grid_v0", "_grid_v1"):
        if isinstance(getattr(solver, name, None), np.ndarray):
            setattr(solver, name, None)


def _with_time_factor(grid, factor: float, max_steps: int):
    """``grid`` with the time basis in force scaled by ``factor`` (spec §5.6): a budget stays a budget and a
    density stays a density, so a budget-configured request is never converted and never fails the one-basis rule."""
    if grid.time_steps is not None:
        scaled = grid.with_time_steps(int(round(grid.time_steps * factor)))
    else:
        scaled = grid.with_steps_per_day(float(grid.steps_per_day) * factor)
    return replace(scaled, max_steps=max_steps)


def _explicit_steps(grid) -> bool:
    return grid is not None and (grid.time_steps is not None or grid.steps_per_day is not None)


def _basis_label(grid, factor: float) -> str:
    if grid.time_steps is not None:
        return f"{int(round(grid.time_steps * factor))} time steps"
    return f"{float(grid.steps_per_day) * factor:g} steps per day"


def _time_fill_for(ctx, solver, twin, plan, grid, numbers, dx_min, max_steps):
    """(time factor, delivered steps) of the smallest power-of-two multiple of the current fill whose
    layout meets the time floors on the given space grid, or the last multiple within ``max_steps``.

    Delivered steps include half-step nodes (spec 3A §5.9). Each trial is counted with ``time_fill``
    first: a count over the budget ends the search with the last feasible trial; only a feasible
    trial is built, with its half nodes, so its schedule is the one the solve would march.
    """
    from quantark.asset.equity.engine.pde.grid.time import build_time, time_fill

    request = plan["time"]["request"]
    stepper = solver.adapter.stepper(solver.params, twin)          # the stepper the solve resolved
    factor = 1.0
    best = (factor, int(plan["time"]["actual_steps"]))
    while True:
        factor *= 2.0
        trial = _with_time_factor(grid, factor, max(max_steps, 1))
        delivered = time_fill(request, trial)
        if delivered > max_steps:
            return best
        candidate = build_time(request, replace(trial, max_steps=max(max_steps, delivered)))
        best = (factor, int(candidate.actual_steps))
        # the stepper's schedule reads the event times from the request the candidate was built from
        theta = stepper.schedule(SimpleNamespace(time=candidate, request=request))
        if time_resolved(_time_status(ctx, candidate.t, theta, numbers, dx_min)):
            return best


class PDERoute:
    def price(self, ctx, engine) -> EnginePriceOutcome:
        return self._price(ctx, engine)

    def _price(self, ctx, engine) -> EnginePriceOutcome:
        from quantark.asset.equity.engine.pde import AmericanPDESolver, EuropeanPDESolver
        from quantark.asset.equity.product.option import EuropeanVanillaOption

        num, env = ctx.numerical, ctx.pricing_env
        if num.terminated:
            return EnginePriceOutcome(0.0, "terminated", {"reason": "lifecycle state is not alive; only the ledger remains"}, {},
                                      exact=True)
        twin = num.product
        if decides_at_valuation(twin) and decided_at_valuation(ctx):
            # nothing is left to solve: the day-level solver's zero-maturity shortcut means "already processed"
            return decided_price_outcome(ctx)
        if isinstance(twin, EuropeanVanillaOption) and type(engine) is not EuropeanPDESolver:
            # a knocked-in barrier's vanilla twin, priced with the barrier engine's params and grid; a European request
            # on its own engine takes the common path below
            solver = EuropeanPDESolver(deepcopy(engine.params), near_expiry_grid=False)
            pv = float(solver.price(twin, env))
            return EnginePriceOutcome(pv, "pde_vanilla_after_ki",
                                      _layout_numbers(_solved_plan(solver, twin, env), ctx.spot) or {}, {},
                                      engine_used=solver)
        solver = deepcopy(engine)
        if type(solver) is EuropeanPDESolver:
            # this route refines time itself, by re-solving on an explicit number of steps, on which the day-level
            # near-expiry splits do not apply: counting them would end its search too early
            solver.near_expiry_grid = False
        pv = float(solver.price(twin, env))
        _release_solution_grids(solver)
        plan = _solved_plan(solver, twin, env)
        numbers = _layout_numbers(plan, ctx.spot)
        records = ()
        if numbers is None:          # an at-valuation event decided the price without a grid
            # decided on the known spot by an event at the valuation instant: no grid, nothing to discretise
            return EnginePriceOutcome(pv, self._method(solver, twin), {"resolution": "not_solved"}, {}, engine_used=solver,
                                      exact=True)
        grid = solver.grid_binder.config            # the resolved config the solve used (scheme knobs included)
        dx_min = _dx_min(plan)
        status = _plan_status(ctx, plan, numbers, dx_min)
        budget_bound = False
        if status.status == UNDER_RESOLVED:
            max_cells = INTRADAY_PDE_MAX_GRID_BYTES // bytes_per_grid_cell(solver, twin)
            # the delivered count, never the config's: a transport-sized grid (grid.space.TRANSPORT_THETA_STAR)
            # delivers more than grid.points, and an explicit grid.points would turn that sizing off
            points = max(int(grid.points), int(numbers["points"]))
            if status.required_points > numbers["points"]:
                points = max(points, min(status.required_points, INTRADAY_PDE_MAX_POINTS))
            steps_now = int(numbers["actual_steps"])
            if points * (steps_now + 1) > max_cells:
                points, budget_bound = max(int(numbers["points"]), max_cells // (steps_now + 1)), True
            # the time floors are judged on the refined space grid: its smallest cell shrinks with the point count
            dx_min *= numbers["points"] / max(points, numbers["points"])
            factor, requested = 1.0, steps_now
            space_resolvable = status.required_points <= max(points, numbers["points"])
            # a layer the point or memory cap cannot resolve stays under-resolved: more steps would buy cost, not accuracy
            if space_resolvable and not time_resolved(_plan_status(ctx, plan, numbers, dx_min)):
                max_steps = min(INTRADAY_PDE_MAX_STEPS, max_cells // points - 1)
                factor, requested = _time_fill_for(ctx, solver, twin, plan, grid, numbers, dx_min, max_steps)
                budget_bound = budget_bound or max_steps < INTRADAY_PDE_MAX_STEPS
            if points > numbers["points"] or factor > 1.0:
                refined = deepcopy(engine)
                refined.params.grid = replace(_with_time_factor(grid, factor, max(int(grid.max_steps), requested)),
                                              points=points, max_points=max(int(grid.max_points or 0), points))
                refined._grid_binder = None
                if type(refined) is AmericanPDESolver and not _explicit_steps(engine.params.grid):
                    # the search counted the last-day splits of the preset grid: the solve must march them too
                    refined.split_last_day = True
                pv = float(refined.price(twin, env))
                _release_solution_grids(refined)
                plan = _solved_plan(refined, twin, env)
                numbers = _layout_numbers(plan, ctx.spot)
                status = _plan_status(ctx, plan, numbers, _dx_min(plan))
                records = (f"grid refined to {numbers['points']} points and {_basis_label(grid, factor)} "
                           "for the diffusion layer",)
                solver, grid = refined, refined.grid_binder.config
            if status.status == UNDER_RESOLVED and budget_bound:
                status = replace(status, reason=f"{status.reason}; refinement capped by the grid memory budget "
                                                f"({INTRADAY_PDE_MAX_GRID_BYTES / 2**30:.2f} GiB = {max_cells:.2e} "
                                                "points x time nodes for this solver)")
        placement = _barrier_placement(ctx, plan, solver) if status.status == "resolved" else ""
        if placement:
            status = replace(status, status=UNDER_RESOLVED, reason=placement)
        numerical = dict(numbers, resolution=status.status, resolution_reason=status.reason,
                         cells_per_layer=status.cells_per_layer, layer_log_width=status.layer_log_width,
                         steps_per_layer=status.steps_per_layer, grid_mode_damping=status.grid_mode_damping,
                         steps_per_day=None if grid.steps_per_day is None else float(grid.steps_per_day))
        return EnginePriceOutcome(pv, self._method(solver, twin), numerical, {}, records, engine_used=solver)

    def point_greeks(self, ctx, engine, priced: "EnginePriceOutcome | None" = None) -> PointGreeks:
        """The solver's own stencil on the grid the route priced on.

        The mesh resolution is a diagnostic reported alongside the number: a resolved
        mesh covers the diffusion layer with enough cells and steps, which is necessary
        for a converged stencil and not sufficient; an under-resolved one says why in the
        reason. How close the stencil is to the true derivative is measured offline.

        ``priced`` is this route's ``price(ctx, engine)`` outcome when the caller already
        has it (``value_intraday``): the stencil is read on its solver instead of solving
        the default-then-refined pair again. The route is deterministic, so it is the same
        grid either way.
        """
        if ctx.numerical.terminated:
            return TERMINATED_POINT_GREEKS
        if decides_at_valuation(ctx.numerical.product) and decided_at_valuation(ctx):
            return decided_point_greeks(ctx)
        outcome = priced if priced is not None else self.price(ctx, engine)
        greeks = outcome.engine_used.calculate_greeks(ctx.numerical.product, ctx.pricing_env)
        delta, gamma = float(greeks["delta"]), float(greeks["gamma"])
        resolution = outcome.numerical.get("resolution")
        if resolution == "not_solved":
            # an event at the valuation instant decided the claim on the known spot: constant in a neighbourhood
            # (the query spot on that event's level is caught before the route is asked)
            if delta == 0.0 and gamma == 0.0:
                return PointGreeks(0.0, 0.0, "ok", "", "decided_at_valuation")
            return point_greeks_from_estimates(delta, gamma, "grid_stencil",
                                               note="decided at the valuation instant without a grid")
        note = "" if resolution == "resolved" else str(outcome.numerical.get("resolution_reason") or resolution)
        return point_greeks_from_estimates(delta, gamma, "grid_stencil", note=note)

    def event_statistics(self, ctx, engine, priced: "EnginePriceOutcome | None" = None) -> IntradayEventStatistics:
        """The solver's ``EventStatistics`` on the grid the route priced on (refined or not), and the next KO's row.

        A KO probability is as accurate as the price's grid: ``numerical["resolution"]`` says whether that grid
        covers the diffusion layer at the next fixing.
        """
        def solve():
            solver = deepcopy((priced if priced is not None else self.price(ctx, engine)).engine_used)
            return solver.calculate_event_stats(ctx.numerical.product, ctx.pricing_env)

        return engine_event_statistics(ctx, engine, solve, receivables_included=False, decided_tol=Tolerance.ZERO)

    @staticmethod
    def _method(solver, twin) -> str:
        params = solver.params
        if getattr(params, "stepper", None) is None:
            return "pde_cn_theta0.5"
        st = solver.adapter.stepper(params, twin)                   # the stepper the solve resolved
        rannacher = int(getattr(st, "terminal_damping_steps", 0) or 0) > 0
        return f"pde_{'rannacher' if rannacher else 'cn'}_theta{getattr(st, 'theta', 0.5)}"
