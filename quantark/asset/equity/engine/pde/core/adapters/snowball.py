"""The snowball family (``snowball_pde_solver.py``): two surfaces, alive and knocked-in.

Every hook is the legacy ``_solve`` / two-surface march body it
cites, in the same order. The two surfaces advance as one banded group (two
right-hand-side columns) whenever the interior system is non-trivial, else as
two sparse-LU groups -- exactly the two solve calls the legacy march made.
"""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np

from quantark.asset.equity.engine.pde.grid import EventSchedule, project_between, project_piecewise
from quantark.util.exceptions import PricingError, ValidationError
from quantark.util.numerical import is_close, same_instant

from ..components import validate_readout
from ..groups import VALUE, Backend, ColumnGroup
from ..samples import SampleKind
from ..prepare import Operation, TerminalOutcome
from .base import (FamilyAdapter, capture_value_surface_pre, continuous_knock_in, knock_in_interface,
                   refuse_value_surface,
                   surface_interior_times)

__all__ = ["SnowballAdapter", "LocalVolAdapterMixin", "LocalVolSnowballAdapter", "Heston2DSnowballAdapter"]


class SnowballAdapter(FamilyAdapter):

    supports_statistics_group = True

    def damping_key(self, product) -> str:
        # decision 12: the contract alone, alive or knocked in (spec 3A §5.3)
        return "core-continuous-ki" if continuous_knock_in(product) else "core"

    # --- prepare ------------------------------------------------------------------

    def validate(self, product, env, request, lifecycle_state) -> None:
        # _price_with_solution / calculate_greeks / solve_life_surface preamble.
        # The product-token memo is cleared on every operation (§5.9): the token
        # is a pure function of the product, so a clear only costs a rebuild.
        solver = self.solver
        solver._product_token_memo.clear()
        if request.fold is not None and (request.operation is not Operation.PRICE or request.event_stats):
            from quantark.execution.errors import CapabilityError

            # the statistics columns are the event route: folded cash in them would corrupt it
            raise CapabilityError("folded cash legs price a PRICE operation only (price_folded)")
        if request.operation is Operation.EVENT_STATS:
            return   # the facade checked the type and the environment; the product after tau
        solver._check_product_type(product)
        if env is None:
            raise ValidationError(
                f"PricingEnvironment is required for {solver._solver_name}"
            )
        solver._validate_product(product)

    def terminal_outcome(self, product, env, request, lifecycle_state):
        solver = self.solver
        op = request.operation
        spot = env.spot
        tau = product.get_maturity(env)
        if op is Operation.LIFE_SURFACE:
            # solve_life_surface's raises, in its order
            if tau <= 0:
                raise ValidationError("a life surface needs a product with time to maturity")
            if self._valuation_decision(product, env).knocked_out:
                raise ValidationError("a life surface needs a product that is alive at valuation")
            if any(t <= 0.0 or t >= tau for t in request.extra_times):
                raise ValidationError(f"extra_times must lie strictly inside (0, {tau})")
            return None
        if op is Operation.VALUE_SURFACE:
            # no grid: an expired product, one knocked out at valuation (scenario-grid spec, Contracts)
            if tau <= 0:
                refuse_value_surface(solver, "the product is expired at valuation")
            if self._valuation_decision(product, env).knocked_out:
                refuse_value_surface(solver, "the product is knocked out at valuation")
            return None
        if op is Operation.EVENT_STATS:
            # the statistics sweep's preamble: no statistics once expired, then the PDE compatibility
            # check; a knock-out the family's valuation-date decision fires is a terminal outcome under
            # every projection (spec 3B §5.5, decisions 7, 15)
            if tau <= 0:
                return TerminalOutcome("expired", None)
            solver._validate_product(product)
            if self.supports_statistics_group:
                decision = self._valuation_decision(product, env)
                if decision.knocked_out:
                    return TerminalOutcome("knocked_out_at_valuation",
                                           self._knocked_out_statistics(product, env, request, decision))
            return None
        if op is Operation.SESSION_OUTPUTS and not request.short_circuit:
            # the spot curve's surface: the solve alone, no valuation-date short-circuit
            return None
        if tau <= 0:
            if request.fold is not None:
                solver._refuse_expired_fold()
            # Expired: the pending observations decided on the spot; the value is piecewise affine in the spot, so
            # delta is its slope (a knocked-in put, a call rebate; 0 once knocked out) and gamma 0
            value = solver._calculate_terminal_value(product, spot, env)
            if op is Operation.GREEKS:
                return TerminalOutcome("expired", {"price": value,
                                                   "delta": solver._calculate_terminal_delta(product, spot, env),
                                                   "gamma": 0.0})
            return self._outcome("expired", op, value)
        # Knocked out at valuation by the contract's own decision (the payoff is fixed: delta, gamma 0)
        decision = self._valuation_decision(product, env)
        if decision.knocked_out:
            value = solver._knocked_out_value(product, env, decision)
            if request.fold is not None:
                # the deciding record's folded cash, discounted as the short-circuit discounts its payoff
                value = value + solver._folded_knock_out_cash(product, env, decision, request.fold)
            if op is Operation.SESSION_OUTPUTS and request.event_stats and self.supports_statistics_group:
                stats = self._knocked_out_statistics(product, env, request, decision, pv=value)
                return TerminalOutcome("knocked_out_at_valuation", self._session_outputs(value, None, stats))
            return self._outcome("knocked_out_at_valuation", op, value)
        return None

    def _valuation_decision(self, product, env):
        """The family's own decision at the valuation instant (spec 3B decision 15)."""
        return self.solver._valuation_decision(product, env)

    def _knocked_out_statistics(self, product, env, request, decision, pv=None):
        from ..statistics.terminal import knocked_out_event_statistics
        return knocked_out_event_statistics(self.solver, product, env, request, decision, pv=pv)

    def _outcome(self, reason, op, value):
        if op is Operation.GREEKS:
            return TerminalOutcome(reason, {"price": value, "delta": 0.0, "gamma": 0.0})
        if op is Operation.SESSION_OUTPUTS:
            return TerminalOutcome(reason, self._session_outputs(value, None))
        return TerminalOutcome(reason, value)

    def solve_state(self, product, env, request):
        # _solve's state preamble, then the environment grid_request resolves
        # date schedules against (_stash_grid_request_env)
        solver = self.solver
        knocked_in = solver._prepare_solve_state(product, env)
        # per solve: the bound overlay of a folded PRICE, None on every other operation
        solver._fold = solver._bind_fold(product, env, request.fold)
        solver._stash_grid_request_env(env)
        if solver._profile_enabled:
            solver._reset_profile_stats()
        return {"knocked_in": bool(knocked_in), "reverse": solver._is_reverse,
                "ki_continuous": solver._ki_continuous, "ki_barrier": solver._ki_barrier}

    def statistics_family(self, prepared, streams):
        from ..statistics.snowball import SnowballStatistics
        return SnowballStatistics.create(prepared, streams)

    def market_checks(self, product, env, tau) -> None:
        """The two-surface solve never collapsed a smile explicitly (no guard in its _solve)."""

    def grid_request(self, product, market, tau, request):
        extra = tuple(request.extra_times)
        if request.value_surface:
            # a value surface's readout nodes strictly inside the life (scenario-grid spec D1): 0 and maturity
            # are the end columns; prepare's continuous-KI node merge runs on the request as on price()
            extra = surface_interior_times(extra, tau)
        return self.solver.grid_request(product, market, tau, extra_times=extra)

    def prepare_events(self, product, env, layout, tau, request):
        # _solve built the interior event table right after the grids. A continuous knock-in is solved as the
        # march's implicit interface (value_groups): no FIRST_PASSAGE state on the 1D march
        schedule = self._event_schedule(product, env, layout)
        self.solver._ki_fp = None
        return schedule

    def groups(self, product, layout, request) -> tuple:
        return self.value_groups(product, layout)

    def value_groups(self, product, layout) -> tuple:
        # the legacy two-surface march: banded whenever the interior system is non-trivial; a continuous
        # knock-in is the group's interface (refused on a smaller mesh)
        interface = knock_in_interface(self, product, layout, (("alive", "ki"),),
                                       last_active=self.knock_in_last_active(product, layout))
        if (len(layout.spatial.x) - 2) > 2:
            return (ColumnGroup("value", ("alive", "ki"), Backend.BANDED, VALUE, interface=interface),)
        return (ColumnGroup("alive", ("alive",), Backend.SPARSE_LU, VALUE),
                ColumnGroup("ki", ("ki",), Backend.SPARSE_LU, VALUE))

    def _event_schedule(
        self,
        product,
        pricing_env,
        layout,
    ):
        """Interior + continuous stages for the two-surface solve.

        Terminal (t = tau) and valuation-date (t = 0) events keep their
        certified inline handling in ``_solve`` / the t0 readout; interior
        discrete events and the continuous KI coupling live here as pure
        transforms over ``{"alive": V0_col, "ki": V1_col}``.
        """
        # moved verbatim from SnowballPDESolver.event_schedule
        solver = self.solver
        spatial = layout.spatial
        tau = layout.request.tau
        is_reverse = bool(getattr(product, "is_reverse", False))
        nodal = not solver._use_cell_average_events()     # NODAL: the inline path's masks (spec 3A §5.4, flip d)
        treatment = "nodal" if nodal else "cell_average"
        interior: dict = {}
        ko_stages: dict = {}
        ko_rows, ki_rows = [], []

        def _chain(prev, fn):
            if prev is None:
                return fn
            return lambda states, breach=None: fn(prev(states, breach), breach)

        # KO: both surfaces projected against the discounted redemption
        # (breach_up = up-barrier XOR reverse — certified direction rule).
        ko_records = solver._get_cached_ko_records(pricing_env, product)
        # an env instant holding several records of a plain Snowball (0.16.0 D3): its first effective record stands
        # for the instant -- staged alone when the others are dominated (bitwise the product without them), else as
        # ONE piecewise stage for the whole group; every other record of the instant is not staged
        skipped, groups = set(), {}
        for records, effective in solver._shared_ko_instants(product, ko_records):
            keep = effective[0] if effective else None
            skipped.update(id(r) for r in records if r is not keep)
            if len(effective) >= 2:
                groups[id(keep)] = tuple(effective)
        for rec in ko_records:
            t_obs = rec.observation_time
            if (
                t_obs is None
                or is_close(t_obs, 0.0)
                or same_instant(t_obs, tau)
                or not (0.0 < t_obs < tau)
            ):
                continue
            if skipped and id(rec) in skipped:
                continue
            step = layout.time.step_at(t_obs)
            group = groups.get(id(rec)) if groups else None
            if group is not None:
                stage, row = self._ko_group_stage(product, pricing_env, layout, group, step, nodal, treatment)
                ko_stages[step] = _chain(ko_stages.get(step), stage)
                ko_rows.append(row)
                continue
            payoff = rec.payoff if rec.payoff is not None else 0.0
            if solver._fold is not None:
                payoff = float(payoff) + solver._fold_ko_cash(rec, ("alive", "ki"))
            cash = solver._cashflow_value_at_time(
                pricing_env=pricing_env,
                cashflow=payoff,
                current_time=t_obs,
                settlement_time=rec.settlement_time,
            )
            barrier = float(rec.barrier)
            breach_up = not is_reverse
            ko_hits_ki = solver._ko_survives_ki(product)

            def _ko(states, breach=None, _b=barrier, _c=cash, _up=breach_up, _hits_ki=ko_hits_ki, _rec=rec):
                # breach=None: the value's discounted redemption; a statistics block asks the breach
                # for its per-column target (spec 3B §5.1)
                tgt_alive = _c if breach is None else breach.ko(_rec, states["alive"], "alive")
                tgt_ki = _c if breach is None else breach.ko(_rec, states["ki"], "ki")
                if nodal:
                    # NODAL: the product's inclusive comparison at each node (spec 3A §5.4, flip d)
                    mask = solver._event_nodal_mask(spatial.s, _b, is_reverse, True)
                    alive = states["alive"].copy()
                    alive[mask] = tgt_alive if breach is None else tgt_alive[mask]
                    ki = states["ki"]
                    if _hits_ki:
                        ki = ki.copy()
                        ki[mask] = tgt_ki if breach is None else tgt_ki[mask]
                    return {"alive": alive, "ki": ki}
                if breach is None:
                    tgt_alive = tgt_ki = np.full_like(states["alive"], _c)
                return {
                    "alive": project_between(
                        spatial, _b, _up, tgt_alive, states["alive"]
                    ),
                    "ki": project_between(
                        spatial, _b, _up, tgt_ki, states["ki"]
                    )
                    if _hits_ki
                    else states["ki"],
                }

            ko_stages[step] = _chain(ko_stages.get(step), _ko)
            ko_rows.append(("ko", int(step), float(t_obs), barrier, float(cash), breach_up, bool(ko_hits_ki),
                            treatment))

        # The knock-out wins a tie with a knock-in observed at the same instant. With the knock-out
        # staged first (certified order) that holds while it survives a knock-in: "ki" carries it
        # too, so the copy below keeps it. Under disable_ko_after_ki "ki" does not, and the copy
        # would overwrite the knock-out wherever both levels are breached, so the knock-out is
        # staged last there (``_ko_jump_goes_last``; the two stages commute on disjoint nodes).
        ko_last = solver._ko_jump_goes_last(product)
        if not ko_last:
            interior.update(ko_stages)

        # Discrete KI: alive <- ki below the (possibly per-date) barrier.
        # Applied AFTER any coincident KO (certified order: KO first).
        if (
            product.has_ki_barrier
            and not solver._ki_continuous
            and solver._ki_nodes_in_grid(product)
        ):
            ki_profile = solver._get_cached_ki_profile(pricing_env, product)
            ki_times = ki_profile["observation_times"]
            ki_barriers = ki_profile.get("barriers") or []
            shared_ki, staged_ki = solver._ki_shared_steps, set()
            for obs_idx, t_obs in enumerate(ki_times):
                if t_obs is None or not (0.0 < t_obs < tau):
                    continue
                if is_close(t_obs, 0.0) or same_instant(t_obs, tau):
                    continue
                barrier = None
                if obs_idx < len(ki_barriers):
                    barrier = ki_barriers[obs_idx]
                if barrier is None:
                    barrier = solver._ki_barrier
                step = layout.time.step_at(t_obs)
                breach_up = is_reverse  # KI is a down barrier (up if reverse)
                levels = None
                if shared_ki and step in shared_ki:
                    # an env instant holding several knock-in records (0.16.0 zero-gap rule): ONE knock-in at the
                    # widest level (``_register_ki_instants``), staged once -- a duplicate is bitwise the product
                    # without it; two or more effective levels emit one ``ki_group`` row for the statistics' split
                    if step in staged_ki:
                        continue
                    staged_ki.add(step)
                    barrier = solver._ki_barrier_by_tidx[step]
                    levels = solver._ki_groups_at_step.get(step)

                def _ki(states, breach=None, _b=float(barrier), _up=breach_up):   # a knock-in copies every column
                    if nodal:
                        mask = solver._event_nodal_mask(spatial.s, _b, is_reverse, False)
                        alive = states["alive"].copy()
                        alive[mask] = states["ki"][mask]
                        return {"alive": alive, "ki": states["ki"]}
                    return {
                        "alive": project_between(
                            spatial, _b, _up, states["ki"], states["alive"]
                        ),
                        "ki": states["ki"],
                    }

                interior[step] = _chain(interior.get(step), _ki)
                if levels is not None:
                    ki_rows.append(("ki_group", int(step), float(t_obs), tuple(levels), breach_up, treatment))
                else:
                    ki_rows.append(("ki", int(step), float(t_obs), float(barrier), breach_up, treatment))

        if ko_last:
            for step, stage in ko_stages.items():
                interior[step] = _chain(interior.get(step), stage)

        # Continuous KI: nodal coupling per step.
        continuous = None
        if product.has_ki_barrier and solver._ki_continuous:
            kib = float(solver._ki_barrier)
            s = spatial.s
            # the breached nodes, once per schedule: on the ascending grid they are a prefix (a suffix on
            # a reverse product), so the copy is a slice -- the same elements, without per-step masking
            breached = np.flatnonzero((s >= kib) if is_reverse else (s <= kib))
            whole = slice(int(breached[0]), int(breached[-1]) + 1) if breached.size else slice(0, 0)
            contiguous = breached.size == whole.stop - whole.start

            def continuous(step, states, _b=kib, _rev=is_reverse):
                if contiguous and _b == kib and _rev == is_reverse:
                    sel = whole
                else:
                    sel = (s >= _b) if _rev else (s <= _b)
                alive = states["alive"].copy()
                alive[sel] = states["ki"][sel]
                # FIRST_PASSAGE correction: restore the intra-step crossing
                # mass the nodal jump cannot see (see _apply_ki_jump).
                fp = solver._ki_fp
                if fp is not None and step > 0:
                    d = states["ki"] - alive
                    alive += fp.step_correction(step, s, _b, d)
                return {"alive": alive, "ki": states["ki"]}

        rows = ki_rows + ko_rows if ko_last else ko_rows + ki_rows    # the staging order
        if continuous is not None:
            rows.append(("continuous_ki", kib, is_reverse))
        return EventSchedule(interior=interior, continuous=continuous, evidence=tuple(rows))

    def _ko_group_stage(self, product, pricing_env, layout, group, step, nodal, treatment):
        """``(stage, evidence row)`` of a same-instant knock-out group (0.16.0 D3, D5): ONE stage in which the first
        record (contract order) whose barrier is breached takes the node -- the nodal masks in reverse contract order,
        or one pass of the piecewise cell-average projection with breaks at the effective barriers and branches
        [continuation, c_n, ..., c_1] (mirrored on a reverse product). Sequential single-threshold projections are
        not this map (a cell-average projection is not idempotent, and two straddled adjacent cells differ). The
        evidence row ``("ko_group", step, t, barriers, cashes, breach_up, hits_ki, treatment)`` (contract order) is
        what the forward adjoint replays."""
        solver = self.solver
        spatial = layout.spatial
        is_reverse = bool(getattr(product, "is_reverse", False))
        t_obs = float(group[0].observation_time)
        cashes = []
        for rec in group:
            payoff = rec.payoff if rec.payoff is not None else 0.0
            if solver._fold is not None:   # pragma: no cover - _bind_fold refuses a folded group (D10)
                payoff = float(payoff) + solver._fold_ko_cash(rec, ("alive", "ki"))
            cashes.append(float(solver._cashflow_value_at_time(pricing_env=pricing_env, cashflow=payoff,
                                                               current_time=t_obs,
                                                               settlement_time=rec.settlement_time)))
        barriers = tuple(float(rec.barrier) for rec in group)
        breach_up = not is_reverse
        hits_ki = solver._ko_survives_ki(product)
        order, ascending = solver._ko_group_breaks(group, is_reverse)

        def _ko_group(states, breach=None, _group=group, _cashes=tuple(cashes), _hits_ki=hits_ki):
            surfaces = ("alive", "ki") if _hits_ki else ("alive",)
            out = dict(states)
            for surface in surfaces:
                block = states[surface]
                targets = [c if breach is None else breach.ko(rec, block, surface)
                           for rec, c in zip(_group, _cashes)]
                if nodal:
                    new = block.copy()
                    for rec, target in zip(reversed(_group), reversed(targets)):
                        mask = solver._event_nodal_mask(spatial.s, rec.barrier, is_reverse, True)
                        new[mask] = target if breach is None else target[mask]
                    out[surface] = new
                    continue
                ordered = [targets[k] for k in order]
                branches = ordered + [block] if is_reverse else [block] + ordered
                out[surface] = project_piecewise(spatial, ascending, branches)
            return {"alive": out["alive"], "ki": out["ki"]}

        row = ("ko_group", int(step), t_obs, barriers, tuple(cashes), breach_up, bool(hits_ki), treatment)
        return _ko_group, row

    # --- march --------------------------------------------------------------------

    def allocate(self, prepared) -> dict:
        layout = prepared.layout
        shape = (len(layout.spatial.x), len(layout.time.t))
        alive, ki = np.zeros(shape, order="F"), np.zeros(shape, order="F")
        solver = self.solver
        solver._grid_v0, solver._grid_v1 = alive, ki   # the v0 boundary and tests read them
        return {"alive": alive, "ki": ki}

    def terminal(self, prepared, states, captures) -> None:
        # _solve: the terminal conditions, then the terminal events
        solver, product, env = self.solver, prepared.product, prepared.env
        x_vec, s_vec = prepared.layout.spatial.x, prepared.layout.spatial.s
        grid_v0, grid_v1 = states["alive"], states["ki"]
        num_t = len(prepared.layout.time.t)
        solver._set_terminal_condition_v0(grid_v0, x_vec, s_vec, product, env)
        solver._set_terminal_condition_v1(grid_v1, x_vec, s_vec, product, env)

        is_terminal_ki = product.has_ki_barrier and (
            solver._ki_continuous
            or (num_t - 1) in solver._ki_observation_indices
        )
        terminal_ko = solver._has_terminal_ko and solver._ko_terminal_record is not None
        # the knock-out wins a tie with a knock-in observed with it (see _ko_jump_goes_last)
        ko_last = terminal_ko and is_terminal_ki and solver._ko_jump_goes_last(product)

        def knock_out():
            if solver._ko_terminal_group is not None:   # the maturity instant's group: one stage (0.16.0 D3)
                grids = (grid_v0, grid_v1) if solver._ko_survives_ki(product) else (grid_v0,)
                solver._terminal_ko_group_columns([g[:, -1] for g in grids], s_vec, solver._ko_terminal_group,
                                                  product, env, surfaces=("alive", "ki")[:len(grids)])
            else:
                solver._apply_terminal_ko(grid_v0, grid_v1, s_vec, product, env, solver._ko_terminal_record)

        if terminal_ko and not ko_last:
            knock_out()
        if is_terminal_ki:
            solver._apply_ki_jump(grid_v0, grid_v1, s_vec, num_t - 1, product)
        if ko_last:
            knock_out()

        if prepared.request.life_surface:
            # Branch columns for a life-surface readout: the terminal column
            # carries the payoff, which no event follows.
            branch_v0, branch_v1 = np.empty_like(grid_v0), np.empty_like(grid_v1)
            branch_v0[:, num_t - 1] = grid_v0[:, num_t - 1]
            branch_v1[:, num_t - 1] = grid_v1[:, num_t - 1]
            captures["branch"] = (branch_v0, branch_v1)

    def boundaries(self, prepared, group, states, j) -> None:
        solver, product, env = self.solver, prepared.product, prepared.env
        x_vec, s_vec = prepared.layout.spatial.x, prepared.layout.spatial.s
        tau_remaining = prepared.tau - prepared.layout.time.t[j]
        # The knocked-in rows first (spec 3A §5.2): under continuous KI the alive lower row is
        # documented to "transition to V1" and reads V1's row of this step. An alive-only group
        # (the split LU march) writes them too; the ki group rewrites the same values.
        if "ki" in group.surfaces or "alive" in group.surfaces:
            solver._set_boundary_conditions_v1(states["ki"], x_vec, s_vec, j, tau_remaining, product, env)
        if "alive" in group.surfaces:
            solver._set_boundary_conditions_v0(states["alive"], x_vec, s_vec, j, tau_remaining, product, env)

    def after_solve(self, prepared, group, states, j) -> None:
        pass

    after_solve.noop = True      # the march skips a hook marked no-op (an override is not marked)

    def step_events(self, prepared, states, captures, j) -> None:
        # the legacy two-surface march, after the solves. The valuation-date column is
        # captured BEFORE its events: t=0 events are deterministic at the known
        # spot, so the readout interpolates this smooth 0+ branch and applies
        # today's transitions pointwise instead of blending across the nodal jump.
        solver, product = self.solver, prepared.product
        grid_v0, grid_v1 = states["alive"], states["ki"]
        branch = captures.get("branch")
        if branch is not None:
            branch[0][:, j] = grid_v0[:, j]
            branch[1][:, j] = grid_v1[:, j]
        pre_is_post = self._value_surface_pre_before_events(prepared, captures, states, j)
        if j == 0 and solver._t0_has_events(product):
            captures["t0_pre_event"] = (grid_v0[:, 0].copy(), grid_v1[:, 0].copy())
        schedule = prepared.events
        if schedule is not None and j > 0:
            # pure stage transforms on the named blocks (j == 0 keeps the
            # certified valuation-date handling below)
            block = {"alive": grid_v0[:, j], "ki": grid_v1[:, j]}
            block = schedule.apply(j, block)
            block = schedule.continuous(j, block)
            grid_v0[:, j] = block["alive"]
            grid_v1[:, j] = block["ki"]
        else:
            sp = prepared.layout.spatial
            solver._apply_step_modifications_two_surface(
                grid_v0, grid_v1, sp.x, sp.s, j, prepared.tau - prepared.layout.time.t[j],
                product, prepared.env,
            )
        if pre_is_post:
            capture_value_surface_pre(captures, states, j)     # no discrete stage at j: pre is post

    # --- value surface (scenario-grid spec D2, D5, A2) --------------------------------------
    #
    # Events run in ``step_events``. Continuous knock-in monitoring (the every-step knock-in copy and its
    # FIRST_PASSAGE correction) is part of the STEP, not an event of the node: a node with no discrete stage has
    # pre == post (copied after the march's own stages); at a discrete observation the pre column is the
    # diffused column with the continuous stage applied to a COPY and the discrete stage not. The march's
    # surfaces and order of operations are untouched (and so is the life surface's branch capture).

    value_surface_in_step_events = True
    value_surface_states = {"alive": "alive", "ki": "ki"}

    def _value_surface_pre_before_events(self, prepared, captures, states, j) -> bool:
        """Column ``j`` of a value surface's pre slabs where the node has a discrete stage (the diffused column
        with the continuous stage, on copies); ``True`` where it has none: the caller copies the post column after
        the march's stages. ``False`` and nothing on a request that is not a value surface."""
        pre = captures.get("value_surface_pre")
        if pre is None:
            return False
        if not self._discrete_stage_at(prepared, j):
            return True
        for name, column in pre.items():
            column[:, j] = states[name][:, j]
        self._continuous_stage_on_pre(prepared, pre, j)
        return False

    def _discrete_stage_at(self, prepared, j) -> bool:
        """Whether the march stages a discrete event at step ``j``: the event table's interior steps, or (the
        valuation column, the inline path) a knock-out record or group, or a discretely observed knock-in."""
        schedule = prepared.events
        if schedule is not None and j > 0:
            return j in schedule.interior_steps
        solver, product = self.solver, prepared.product
        if j in solver._ko_observation_indices or j in (solver._ko_groups_at_step or {}):
            return True
        return bool(product.has_ki_barrier and not solver._ki_continuous and j in solver._ki_observation_indices)

    def _continuous_stage_on_pre(self, prepared, pre, j) -> None:
        """The march's continuous-KI stage at step ``j`` on the pre columns (copies of the diffused ones), in place:
        the event table's ``continuous`` stage, or on the inline path the knock-in columns."""
        solver, product = self.solver, prepared.product
        if not (product.has_ki_barrier and solver._ki_continuous):
            return
        alive, ki = pre["alive"], pre["ki"]
        schedule = prepared.events
        if schedule is not None and j > 0:
            block = schedule.continuous(j, {"alive": alive[:, j].copy(), "ki": ki[:, j].copy()})
            alive[:, j] = block["alive"]
            return
        solver._ki_columns(alive[:, j], ki[:, j], prepared.layout.spatial.s, j, len(prepared.layout.time.t), product)

    # --- segment march (adopt-numba spec D5, A2) ----------------------------------------------
    #
    # A plain step is one without a discrete stage (``_discrete_stage_at``): after the solve ``step_events`` runs
    # only the event table's ``continuous`` stage -- alive <- ki on the breached slice, then the FIRST_PASSAGE
    # correction -- which the plan states as ops. The rows are time-only (``boundaries``), so the driver writes
    # them ahead. Every other step stays the Python step.

    #: The solver methods a snowball plan relies on: the rows the driver writes ahead of the march
    _SEGMENT_STAGES = ("_set_boundary_conditions_v0", "_set_boundary_conditions_v1")

    def segment_boundaries(self, prepared, states):
        """Write both edges for all value states, including each Phoenix memory level."""
        layout = prepared.layout
        edges = self.solver._value_edges(prepared.product, prepared.env, layout.spatial.s, layout.time.t[:-1])
        if edges is None:
            return False
        for name, surface in states.items():
            if name in ("w0", "w1"):
                never = self.solver._term_df_maturity[:-1]
                always = self.solver._term_df_next_ko[:-1]
                lower, upper = (always, never) if self.solver._term_is_reverse else (never, always)
            elif name == "alive" or name.startswith("v0["):
                lower, upper = edges[0]
            elif name == "ki" or name.startswith("v1["):
                lower, upper = edges[1]
            else:
                return False
            surface[0, :-1], surface[-1, :-1] = lower, upper
        return True

    def segment_plan(self, prepared):
        from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
        return self._snowball_segment_plan(prepared, SnowballAdapter, SnowballPDESolver)

    def _snowball_segment_plan(self, prepared, adapter_cls, solver_cls):
        from ..segment.plan import SegmentPlan, Unsupported, exact_plan
        refused = exact_plan(self, adapter_cls, solver_cls, self._SEGMENT_STAGES)
        if refused is not None:
            return refused
        if type(prepared.events) is not EventSchedule:
            return Unsupported(f"{type(self).__name__}: no event table")
        continuous = bool(prepared.product.has_ki_barrier and self.solver._ki_continuous)
        if continuous and prepared.request.life_surface:
            return Unsupported("life surface with a continuous knock-in stage: its branch capture precedes the stage")
        return SegmentPlan(name=type(self).__name__, bind=self._bind_snowball_segments,
                           branch_surfaces=("alive", "ki"), value_surface=True)

    def _segment_events(self, prepared):
        solver = self.solver
        other = set(solver._ko_observation_indices) | set(solver._ko_groups_at_step)
        return prepared.events.interior_steps, other, None

    def _segment_pairs(self, states):
        return (("alive", "ki"),)

    def _bind_snowball_segments(self, prepared, states):
        """Share the KI stage across the family. Coincident events, seeds and pre-event captures stay in Python."""
        from ..segment.plan import BoundPlan, COPY_RANGE, DISCRETE_STAGE, OpTable, PROJECT_KI
        from quantark.util.numerical import safe_log

        solver, product = self.solver, prepared.product
        size = len(prepared.layout.time.dt)
        spatial = prepared.layout.spatial
        ops = OpTable(size, len(spatial.x))
        events, other, seed = self._segment_events(prepared)
        plain = np.ones(size, dtype=bool)
        plain[0] = False
        reasons = {step: DISCRETE_STAGE for step in events if 0 < step < size}
        plain[list(reasons)] = False
        if not product.has_ki_barrier:
            return BoundPlan(plain, ops, reasons)
        names = tuple(states)
        pairs = [(names.index(alive), names.index(partner)) for alive, partner in self._segment_pairs(states)]
        reverse = bool(product.is_reverse)
        barrier = float(solver._ki_barrier)
        if solver._ki_continuous:
            active = plain.copy()
            if seed is not None:
                active[seed + 1:] = False
        else:
            if prepared.request.life_surface or prepared.request.value_surface:
                return BoundPlan(plain, ops, reasons)
            active = np.zeros(size, dtype=bool)
            for step in (solver._ki_observation_indices & reasons.keys()) - other:
                if solver._resolve_ki_barrier_at_tidx(step) == barrier:
                    active[step] = plain[step] = True
                    del reasons[step]
            if solver._use_cell_average_events():
                if prepared.events is not None:
                    grid, level = spatial.x, safe_log(barrier)
                else:
                    grid, level = np.log(spatial.s), np.log(barrier) if barrier > 0 else -np.inf
                ops.repeat(active, pairs, PROJECT_KI, hi=int(reverse), row=ops.row(grid), value=level)
                return BoundPlan(plain, ops, reasons)
        start, stop = ((np.searchsorted(spatial.s, barrier), len(spatial.s)) if reverse else
                       (0, np.searchsorted(spatial.s, barrier, side="right")))
        ops.repeat(active, pairs, COPY_RANGE, lo=start, hi=stop)
        return BoundPlan(plain, ops, reasons)

    def value_surface_state_at_valuation(self, prepared) -> str:
        """``"ki"`` when the contract is knocked in at valuation (carried or decided today), else ``"alive"``."""
        return "ki" if prepared.solve_state["knocked_in"] else "alive"

    # --- read ---------------------------------------------------------------------

    def readout_mode(self, prepared) -> str:
        # the valuation-date column is captured before today's events (_t0_readout)
        return "t0 capture" if self.solver._t0_has_events(prepared.product) else "final column"

    def _value_surface(self, sel):
        """The state whose final column is read (0 = not knocked in, 1 = knocked in)."""
        return "ki" if sel else "alive"

    def _t0_readout(self, prepared, result, sel):
        """(readout_vec, readout_override) for the selected surface (_compose_t0_readout)."""
        pre = result.captures.get("t0_pre_event")
        return (None if pre is None else pre[sel]), None

    def _columns(self, prepared, result):
        """(solution_vec, readout_vec, readout_override) of the surface selected at valuation."""
        sel = 1 if prepared.solve_state["knocked_in"] else 0
        solution_vec = result.states[self._value_surface(sel)][:, 0]
        readout_vec, readout_override = self._t0_readout(prepared, result, sel)
        return solution_vec, readout_vec, readout_override

    @staticmethod
    def _price(prepared, columns) -> float:
        # price from the pointwise-exact readout (the priority _price_with_solution used)
        solution_vec, readout_vec, readout_override = columns
        column = readout_vec if readout_vec is not None else solution_vec
        readout = prepared.readout
        if readout_override is not None:
            price = float(readout_override)
        else:
            price = readout.price(column, prepared.env.spot, prepared.layout)
        validate_readout(price, readout)
        return price

    def read(self, prepared, result):
        op = prepared.request.operation
        if op is Operation.EVENT_STATS:
            return self._read_statistics(prepared, result)
        if op is Operation.VALUE_SURFACE:
            return self.read_value_surface(prepared, result)
        solver, layout = self.solver, prepared.layout
        spot = prepared.env.spot
        readout = prepared.readout
        columns = self._columns(prepared, result)
        solution_vec, readout_vec, readout_override = columns
        column = readout_vec if readout_vec is not None else solution_vec

        if op is Operation.LIFE_SURFACE:
            from quantark.asset.equity.engine.pde.base_pde_solver import LifeSurfaceSolution

            branch = result.captures.get("branch")
            if branch is None:
                raise PricingError("the life surface needs the march's branch columns")
            branch_v0, branch_v1 = branch
            return LifeSurfaceSolution(
                t=np.array(layout.time.t, dtype=float), x=np.array(layout.spatial.x, dtype=float),
                s=np.array(layout.spatial.s, dtype=float), v0=np.array(branch_v0, dtype=float),
                v1=np.array(branch_v1, dtype=float), step_of=dict(layout.time.step_of),
                t0_readout=None if readout_vec is None else np.array(readout_vec, dtype=float),
                knocked_in_at_valuation=bool(solver._knocked_in_at_valuation),
                requested_steps=int(layout.time.requested_steps),
                actual_steps=int(layout.time.actual_steps),
            )

        price = self._price(prepared, columns)
        if op is Operation.GREEKS:
            # delta/gamma from the smooth 0+ branch column (a cash transition at the
            # known spot is a constant shift with zero delta/gamma)
            delta, gamma = readout.delta_gamma(column, spot, layout)
            validate_readout((delta, gamma), readout)
            return {"price": price, "delta": delta, "gamma": gamma}
        if op is Operation.SESSION_OUTPUTS:
            from quantark.asset.equity.engine.pde.base_pde_solver import PDESolutionResult

            solution = PDESolutionResult(
                solution_vec=solution_vec, x_vec=layout.spatial.x, s_vec=layout.spatial.s,
                spot_log=np.log(spot), readout_vec=readout_vec, readout_override=readout_override,
            )
            stats = None if prepared.statistics is None else prepared.statistics.read_statistics(
                result.states, result.captures, price)
            return self._session_outputs(price, solution, stats)
        return price

    def _read_statistics(self, prepared, result):
        # the statistics sweep's pv: the caller's, else the value group's readout,
        # else (a product knocked out at valuation marches no value group) price()'s
        # immediate knock-out payoff
        if prepared.statistics is None:
            return None
        request = prepared.request
        if request.external_pv is not None:
            pv = request.external_pv
        elif request.price:
            pv = self._price(prepared, self._columns(prepared, result))
        else:   # the facade marches no value group for a product knocked out at valuation
            pv = self.solver._get_immediate_ko_payoff(prepared.product, prepared.env)
        return prepared.statistics.read_statistics(result.states, result.captures, pv)

    @staticmethod
    def _session_outputs(npv, solution, event_stats=None):
        from quantark.asset.equity.engine.pde.base_pde_solver import PDESessionOutputs
        return PDESessionOutputs(npv=float(npv), solution=solution, event_stats=event_stats,
                                 event_distribution=None)


class LocalVolAdapterMixin:
    """The local-vol routes: a local-vol row per step; the surface is the solve's."""

    sample_kind = SampleKind.NODAL
    statistics_model = "local_vol_1d"

    def scope(self, product, env):
        # The facades build the surface around the whole run (_with_surface); a
        # direct prepare builds its own for this environment.
        solver = self.solver
        if solver._active_lv_env is env and solver._active_lv_surface is not None:
            return nullcontext()
        return solver._surface_scope(env)

    def observation_maps(self, product, env, layout, tau) -> None:
        super().observation_maps(product, env, layout, tau)
        self.solver._active_s_vec = layout.spatial.s   # the S grid the local vol is sampled on

    def step_sets(self, product, env, layout, tau):
        self.solver._active_s_vec = layout.spatial.s   # a session builds them before any solve
        return super().step_sets(product, env, layout, tau)

    def samples(self, product, env, layout, tau):
        # a local-vol row per step on the solve's S grid (the route's _build_step_coefficients)
        from ..samples import sample_local_vol

        solver = self.solver
        return sample_local_vol(env, layout.time.t, layout.spatial.s, solver._active_lv_surface,
                                ref_strike=self._strike(product, env))

    def coefficient_key(self, product, env, layout, fps):
        # the surface the local vol is sampled from is a sampler input (decision 18):
        # no fingerprint for it, no key
        from ..identity import coefficient_key, component_fingerprint

        surface_fp = component_fingerprint(self.solver._active_lv_surface)
        if surface_fp is None:
            return None
        return coefficient_key(layout.fingerprint, fps, self._strike(product, env),
                               component_fingerprint(self.solver.params.operator), surface_fp)


class LocalVolSnowballAdapter(LocalVolAdapterMixin, SnowballAdapter):
    """``LocalVolSnowballPDESolver``."""

    def segment_plan(self, prepared):
        # the snowball's plan, opted into explicitly (inherited plans never apply, spec A2)
        from quantark.asset.equity.engine.pde.snowball_vol_pde_solvers import LocalVolSnowballPDESolver
        return self._snowball_segment_plan(prepared, LocalVolSnowballAdapter, LocalVolSnowballPDESolver)


class Heston2DSnowballAdapter(SnowballAdapter):
    """The 2D solver's inherited 1D statistics march: the "2D" damping row (spec 3A §5.3)."""

    #: the 2D route's applicability rules also guard its 1D statistics march (spec 3B §5.6)
    route = "2D"

    def damping_key(self, product) -> str:
        return "2D"
