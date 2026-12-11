"""KO-reset (``ko_reset_snowball_pde_solver.py``): V0 fires the pre-KI schedule, V1 the post-KI one.

It differs from the snowball adapter where its deleted ``_solve`` did: the
alive check, no interior event table (every step takes the inline path, whose
override dispatches the two schedules), the staged terminal of the
not-knocked-in surface, and a readout off the post-event column 0 (it never
returned a valuation-date capture).

A contract with a separate reset trigger (``product.has_reset_trigger``, spec 2026-12-10 N4) marches a third surface
``"trig"`` -- triggered, not knocked in, on schedule 2 (``KOResetSnowballPDESolver._three_surface_events``) -- staged
with the not-knocked-in one, and reads it when the note is triggered (carried, or decided at the valuation instant)
but not knocked in. Every hook gates on the trigger: without one the two-surface march is untouched.
"""
from __future__ import annotations

import numpy as np

from quantark.util.numerical import same_instant

from ..groups import VALUE, Backend, ColumnGroup
from ..prepare import Operation
from .snowball import SnowballAdapter

__all__ = ["KOResetAdapter"]


def _has_trigger(product) -> bool:
    return bool(getattr(product, "has_reset_trigger", False))


class KOResetAdapter(SnowballAdapter):

    supports_statistics_group = True   # spec 3B stage 2 (c): native, the QUAD delegation is gone

    def statistics_family(self, prepared, streams):
        from ..statistics.ko_reset import KOResetStatistics
        return KOResetStatistics.create(prepared, streams)

    def validate(self, product, env, request, lifecycle_state) -> None:
        if _has_trigger(product):
            if request.operation in (Operation.LIFE_SURFACE, Operation.VALUE_SURFACE):
                # TODO(owner): the triggered surface as a life-surface branch and a value-surface state slab (the
                # scenario grid's consumers read the alive / knocked-in slabs only).
                raise NotImplementedError(
                    "life and value surfaces of a KnockOutResetSnowballOption with a reset trigger are not "
                    "implemented on the PDE engine"
                )
            if request.fold is not None:
                # TODO(owner): cash-leg folding onto the triggered surface (see KOResetSnowballPDESolver.price_folded)
                raise NotImplementedError(
                    "cash-leg folding onto a KnockOutResetSnowballOption with a reset trigger is not implemented on "
                    "the PDE engine"
                )
        super().validate(product, env, request, lifecycle_state)

    def solve_state(self, product, env, request):
        # A contract past its first schedule and not knocked in has matured (rule 2 of
        # KnockOutResetSnowballOption). The knock-in that keeps it alive is one carried from an
        # earlier day: a level breached today is not tested once the first schedule has ended.
        # _solve ran it after the facade's expiry / KO-at-valuation short-circuits, so it stays here.
        product.require_alive(
            env, bool(getattr(product, "_otc_lifecycle_knocked_in", False))
        )
        state = super().solve_state(product, env, request)
        if _has_trigger(product):
            # the trigger state after the valuation instant: carried (a carried knock-in is one), or decided now on
            # the known spot by the trigger rules (D12)
            carried = bool(getattr(product, "_otc_lifecycle_knocked_in", False))
            decision = product.decide_observations_at_valuation(env.spot, env, knocked_in=carried)
            state["triggered"] = bool(state["knocked_in"] or decision.triggered)
        return state

    # --- the reset trigger's third surface ------------------------------------------------------

    def value_groups(self, product, layout) -> tuple:
        if not _has_trigger(product):
            return super().value_groups(product, layout)
        # discrete knock-in only (a trigger refuses continuous monitoring): no interface
        if (len(layout.spatial.x) - 2) > 2:
            return (ColumnGroup("value", ("alive", "ki", "trig"), Backend.BANDED, VALUE),)
        return (ColumnGroup("alive", ("alive",), Backend.SPARSE_LU, VALUE),
                ColumnGroup("ki", ("ki",), Backend.SPARSE_LU, VALUE),
                ColumnGroup("trig", ("trig",), Backend.SPARSE_LU, VALUE))

    def allocate(self, prepared) -> dict:
        states = super().allocate(prepared)
        if _has_trigger(prepared.product):
            states["trig"] = np.zeros_like(states["alive"])
        return states

    def boundaries(self, prepared, group, states, j) -> None:
        super().boundaries(prepared, group, states, j)
        if "trig" in group.surfaces:
            sp, t = prepared.layout.spatial, prepared.layout.time.t
            self.solver._set_boundary_conditions_vt(states["trig"], sp.x, sp.s, j, prepared.tau - t[j],
                                                    prepared.product, prepared.env)

    def step_events(self, prepared, states, captures, j) -> None:
        if not _has_trigger(prepared.product):
            return super().step_events(prepared, states, captures, j)
        # the inline path (no event table, no life or value surface with a trigger); the KO-reset reads the post-event
        # column 0, so no valuation-date capture
        solver, sp = self.solver, prepared.layout.spatial
        solver._three_surface_events(states["alive"][:, j], states["ki"][:, j], states["trig"][:, j], sp.s, j,
                                     len(prepared.layout.time.t), solver._total_tau - (prepared.tau
                                                                                       - prepared.layout.time.t[j]),
                                     prepared.product, prepared.env)

    def _columns(self, prepared, result):
        if not _has_trigger(prepared.product):
            return super()._columns(prepared, result)
        state = prepared.solve_state
        name = "ki" if state["knocked_in"] else ("trig" if state["triggered"] else "alive")
        return result.states[name][:, 0], None, None

    def prepare_events(self, product, env, layout, tau, request):
        # certified pre/post dispatch stays inline: no event table; a continuous knock-in is the march's interface
        self.solver._ki_fp = None
        return None

    def knock_in_last_active(self, product, layout):
        # the march couples the knock-in only while the first contract lives: up to the column V0 is seeded at
        # (staged by terminal(), so read at each step)
        solver = self.solver
        return lambda: solver._v0_seed_idx

    def terminal(self, prepared, states, captures) -> None:
        # _solve, verbatim: V1's terminal, then V0 staged at the pre-KI maturity
        # or seeded here, then the terminal events in the certified order
        solver, product, env = self.solver, prepared.product, prepared.env
        x_vec, s_vec = prepared.layout.spatial.x, prepared.layout.spatial.s
        grid_v0, grid_v1 = states["alive"], states["ki"]
        num_x, num_t = len(x_vec), len(prepared.layout.time.t)
        tau = prepared.tau
        if _has_trigger(product):
            return self._terminal_with_trigger(prepared, states)

        solver._set_terminal_condition_v1(grid_v1, x_vec, s_vec, product, env)

        # A not-yet-knocked-in contract matures on the PRE-KI schedule; only a
        # knocked-in one runs on to `tau`. Seeding V0 at the end of the grid
        # would march it back through a period it can never reach, so when the
        # two horizons differ V0 stays zero above the pre-KI maturity -- its
        # true value there -- and is seeded at that index during stepping.
        pre_maturity = float(product.get_pre_maturity_time(env))
        solver._v0_seed_idx = None
        solver._v0_seed_values = None
        staged_v0 = (
            solver._pre_ko_observation_indices
            and pre_maturity < tau
            and not same_instant(pre_maturity, tau)
        )
        if staged_v0:
            seed = np.zeros((num_x, 1))
            solver._set_terminal_condition_v0(seed, x_vec, s_vec, product, env)
            solver._v0_seed_values = seed[:, -1].copy()
            solver._v0_seed_idx = max(solver._pre_ko_observation_indices)
        else:
            solver._set_terminal_condition_v0(grid_v0, x_vec, s_vec, product, env)

        # The first-schedule knock-out wins a tie with a knock-in observed at the same instant
        # (``_pre_ko_goes_last``; disjoint nodes otherwise).
        pre_terminal_ko = solver._has_pre_terminal_ko and solver._pre_ko_terminal_record is not None
        pre_ko_last = pre_terminal_ko and solver._pre_ko_goes_last()
        if pre_terminal_ko and not pre_ko_last:
            solver._apply_terminal_ko_single(grid_v0, s_vec, product, env, solver._pre_ko_terminal_record,
                                            surface="alive")

        if (
            solver._has_post_terminal_ko
            and solver._post_ko_terminal_record is not None
            and not product.barrier_config.disable_ko_after_ki
        ):
            solver._apply_terminal_ko_single(grid_v1, s_vec, product, env, solver._post_ko_terminal_record,
                                            surface="ki")

        if product.has_ki_barrier and not staged_v0:
            is_terminal_ki = solver._ki_continuous
            if not is_terminal_ki:
                if (num_t - 1) in solver._ki_observation_indices:
                    is_terminal_ki = True
            if is_terminal_ki:
                solver._apply_ki_jump(grid_v0, grid_v1, s_vec, num_t - 1, product)

        if pre_ko_last:
            solver._apply_terminal_ko_single(grid_v0, s_vec, product, env, solver._pre_ko_terminal_record,
                                            surface="alive")

        if prepared.request.life_surface:
            branch_v0, branch_v1 = np.empty_like(grid_v0), np.empty_like(grid_v1)
            branch_v0[:, num_t - 1] = grid_v0[:, num_t - 1]
            branch_v1[:, num_t - 1] = grid_v1[:, num_t - 1]
            captures["branch"] = (branch_v0, branch_v1)

    def _terminal_with_trigger(self, prepared, states) -> None:
        """``terminal`` with the triggered surface: V1's terminal; V0 and VT staged together at schedule 1's
        maturity when the knocked-in note runs on past it (VT ends with schedule 1: schedule 2 ends there), else
        seeded here; then the terminal events (``_three_surface_terminal``)."""
        solver, product, env = self.solver, prepared.product, prepared.env
        x_vec, s_vec = prepared.layout.spatial.x, prepared.layout.spatial.s
        grid_v0, grid_v1, grid_vt = states["alive"], states["ki"], states["trig"]
        num_x, num_t = len(x_vec), len(prepared.layout.time.t)
        tau = prepared.tau
        solver._set_terminal_condition_v1(grid_v1, x_vec, s_vec, product, env)
        pre_maturity = float(product.get_pre_maturity_time(env))
        solver._v0_seed_idx = None
        solver._v0_seed_values = solver._vt_seed_values = None
        staged = bool(solver._pre_ko_observation_indices and pre_maturity < tau
                      and not same_instant(pre_maturity, tau))
        if staged:
            seed = np.zeros((num_x, 1))
            solver._set_terminal_condition_v0(seed, x_vec, s_vec, product, env)
            solver._v0_seed_values = seed[:, -1].copy()
            solver._set_terminal_condition_vt(seed, x_vec, s_vec, product, env)
            solver._vt_seed_values = seed[:, -1].copy()
            solver._v0_seed_idx = max(solver._pre_ko_observation_indices)
        else:
            solver._set_terminal_condition_v0(grid_v0, x_vec, s_vec, product, env)
            solver._set_terminal_condition_vt(grid_vt, x_vec, s_vec, product, env)
        solver._three_surface_terminal(grid_v0[:, -1], grid_v1[:, -1], grid_vt[:, -1], s_vec, num_t, product, env,
                                       staged)

    def readout_mode(self, prepared) -> str:
        return "final column"   # no t0 capture (see _t0_readout)

    def _discrete_stage_at(self, prepared, j) -> bool:
        """The inline path's discrete stages: the staged seed, either schedule's knock-out (record or group), a
        discretely observed knock-in while the not-knocked-in contract lives."""
        solver, product = self.solver, prepared.product
        if j == solver._v0_seed_idx:
            return True
        for stages in (solver._pre_ko_observation_indices, solver._pre_ko_groups or {},
                       solver._post_ko_observation_indices, solver._post_ko_groups or {}):
            if j in stages:
                return True
        live = solver._v0_seed_idx is None or j <= solver._v0_seed_idx
        return bool(product.has_ki_barrier and not solver._ki_continuous and live
                    and j in solver._ki_observation_indices)

    # --- segment march (adopt-numba spec D5, A2) ----------------------------------------------
    #
    # A plain step has no seed, knock-out or discrete knock-in (``_discrete_stage_at``): after the solve
    # ``_two_surface_events`` runs only the continuous knock-in (``_ki_columns``), while the first contract lives
    # (``j <= _v0_seed_idx``), which the plan states as ops.

    _SEGMENT_STAGES = ("_apply_step_modifications_two_surface", "_two_surface_events", "_ki_columns",
                       "_set_boundary_conditions_v0", "_set_boundary_conditions_v1")

    def segment_plan(self, prepared):
        from quantark.asset.equity.engine.pde.ko_reset_snowball_pde_solver import KOResetSnowballPDESolver
        return self._ko_reset_segment_plan(prepared, KOResetAdapter, KOResetSnowballPDESolver)

    def _ko_reset_segment_plan(self, prepared, adapter_cls, solver_cls):
        from ..segment.plan import SegmentPlan, Unsupported, exact_plan
        refused = exact_plan(self, adapter_cls, solver_cls, self._SEGMENT_STAGES)
        if refused is not None:
            return refused
        if _has_trigger(prepared.product):
            return Unsupported(f"{type(self).__name__}: the reset trigger's third surface has no segment op")
        if prepared.events is not None:
            return Unsupported(f"{type(self).__name__}: an event table (the plan covers the inline path)")
        if prepared.product.has_ki_barrier and self.solver._ki_continuous and prepared.request.life_surface:
            return Unsupported("life surface with a continuous knock-in stage: its branch capture precedes the stage")
        return SegmentPlan(name=type(self).__name__, bind=self._bind_ko_reset_segments,
                           branch_surfaces=("alive", "ki"), value_surface=True)

    def _bind_ko_reset_segments(self, prepared, states):
        from ..segment.plan import BoundPlan, index_runs, plain_steps
        from .snowball import continuous_ki_ops
        solver, product = self.solver, prepared.product
        plain, ops, reasons = plain_steps(prepared, lambda j: self._discrete_stage_at(prepared, j))
        if product.has_ki_barrier and solver._ki_continuous:
            seed = solver._v0_seed_idx            # set by terminal(): the march couples while the first contract lives
            active = [j for j in range(len(plain) - 1, 0, -1) if seed is None or j <= seed]
            names = tuple(states)
            s, reverse, runs = prepared.layout.spatial.s, bool(product.is_reverse), {}

            def runs_at(b):
                if b not in runs:
                    runs[b] = index_runs(np.flatnonzero(solver._event_nodal_mask(s, b, reverse, False)))
                return runs[b]

            continuous_ki_ops(prepared, plain, ops, reasons, ((names.index("alive"), names.index("ki")),), active,
                              solver._resolve_ki_barrier_at_tidx, runs_at)
        return BoundPlan(plain=plain, ops=ops, reasons=reasons)

    def _continuous_stage_on_pre(self, prepared, pre, j) -> None:
        seed = self.solver._v0_seed_idx
        if seed is not None and j > seed:
            return                       # the march couples the knock-in only while the first contract lives
        super()._continuous_stage_on_pre(prepared, pre, j)

    def read_value_surface(self, prepared, result):
        """The snowball's slabs, with one staged column: at the pre-KI maturity index the not-knocked-in contract
        ends, so its seed (written there by ``_two_surface_events``, after the pre capture) is that contract's
        terminal column. As at maturity (the life-surface convention), its pre column is its post column: the
        payoff after the instant's events. Above that index the alive slab is the march's zero continuation."""
        sol = super().read_value_surface(prepared, result)
        seed = self.solver._v0_seed_idx
        if seed is not None:
            sol.pre["alive"][:, seed] = sol.post["alive"][:, seed]
        return sol

    def _t0_readout(self, prepared, result, sel):
        # KO-reset's result carried no readout_vec / readout_override: price and
        # Greeks read the post-event column 0 (a characterized oddity, kept)
        return None, None
