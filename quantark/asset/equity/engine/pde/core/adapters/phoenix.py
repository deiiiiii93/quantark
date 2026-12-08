"""Phoenix (``phoenix_pde_solver.py``): a value surface per memory state, plus termination surfaces.

The surfaces are ``v0[k]`` (not knocked in) and ``v1[k]`` (knocked in) per memory state ``k``, then the
termination surfaces ``w0``, ``w1`` for EXPIRY coupons. Without memory there is one state (``k = 0``).
With memory there are two whatever the observation count (the arrears-linear fan, spec 2026-10-15 D3):
state 0 and state 0 plus one unit of arrears -- every stage is linear in the arrears, so the value of
any arrears is read off the pair (``PhoenixPDESolver._state_arrears``).

Without memory, and on the sparse-LU small-grid path, each column is its own one-column group, in the
legacy march's order ``v0[..]``, ``v1[..]``, ``w0``, ``w1`` -- each a one-column solve on the step's one
factorization. Memory on the banded backend marches every column as ONE multi-column group (D5).
θ = 1 on zero-diffusion steps, as every value group (spec 3A §5.7).
"""
from __future__ import annotations

import numpy as np

from ..groups import VALUE, Backend, ColumnGroup
from .base import capture_value_surface_pre, knock_in_interface
from .snowball import LocalVolAdapterMixin, SnowballAdapter

__all__ = ["PhoenixAdapter", "LocalVolPhoenixAdapter", "Heston2DPhoenixAdapter"]


class PhoenixAdapter(SnowballAdapter):

    def solve_state(self, product, env, request):
        state = super().solve_state(product, env, request)
        # per-solve valuation-date readout state (_solve reset it after the preamble)
        self.solver._reset_t0_readout_state()
        # W is per solve too: the terminal coupon stage runs before terminal() rebuilds it, and must
        # discount to the terminal payment, not read the previous solve's W (a shorter note priced
        # wrong, a longer one raised IndexError on a reused solver or PDEEngine)
        self.solver._term_w0 = self.solver._term_w1 = None
        return state

    def statistics_family(self, prepared, streams):
        from ..statistics.phoenix import PhoenixStatistics
        return PhoenixStatistics.create(prepared, streams)

    def prepare_events(self, product, env, layout, tau, request):
        # No event table: the vector surfaces take the inline path. The FIRST_PASSAGE
        # state and the termination surfaces are built in terminal(), after the
        # terminal events, where the legacy march built them. The termination tables
        # are built here too, so the statistics-only path has them (spec 3B decision 14).
        self.solver._termination_tables(product, env, layout.time.t)
        return None

    def _max_k(self, product) -> int:
        """The highest memory state: 1 with memory coupons (state 0 plus one unit of arrears), else 0."""
        return 1 if product.has_memory_coupon else 0

    def groups(self, product, layout, request) -> tuple:
        use_banded = (len(layout.spatial.x) - 2) > 2
        backend = Backend.BANDED if use_banded else Backend.SPARSE_LU
        names = [f"v0[{k}]" for k in range(self._max_k(product) + 1)]
        names += [f"v1[{k}]" for k in range(self._max_k(product) + 1)]
        pairs = [(f"v0[{k}]", f"v1[{k}]") for k in range(self._max_k(product) + 1)]
        if self.solver._termination_surface_active(product):
            names += ["w0", "w1"]
            pairs.append(("w0", "w1"))
        # a continuous knock-in: the interface on every (alive, knocked-in) pair, which then share one group
        interface = knock_in_interface(self, product, layout, tuple(pairs),
                                       last_active=self.knock_in_last_active(product, layout))
        if use_banded and (product.has_memory_coupon or interface is not None):
            # one multi-column banded solve per step (spec 2026-10-15 D5)
            return (ColumnGroup("value", tuple(names), backend, VALUE, interface=interface),)
        return tuple(ColumnGroup(n, (n,), backend, VALUE,
                                 one_dimensional_rhs=use_banded) for n in names)

    @staticmethod
    def _lists(states):
        k = 0
        v0, v1 = [], []
        while f"v0[{k}]" in states:
            v0.append(states[f"v0[{k}]"])
            v1.append(states[f"v1[{k}]"])
            k += 1
        return v0, v1

    def allocate(self, prepared) -> dict:
        # grid_v0_list[k] is the V0 surface of memory state k (k units of arrears more than state 0);
        # v1[k] is its knocked-in twin. solver._grid_v1 is exposed per V0 row in boundaries(), not here.
        layout = prepared.layout
        shape = (len(layout.spatial.x), len(layout.time.t))
        max_k = self._max_k(prepared.product)
        states = {f"v0[{k}]": np.zeros(shape) for k in range(max_k + 1)}
        states.update({f"v1[{k}]": np.zeros(shape) for k in range(max_k + 1)})
        return states

    def terminal(self, prepared, states, captures) -> None:
        # _solve: the terminal vector conditions, then the terminal coupon, KI for
        # each memory state, the terminal KO; then what the march prepared first
        solver, product, env = self.solver, prepared.product, prepared.env
        x_vec, s_vec = prepared.layout.spatial.x, prepared.layout.spatial.s
        t_vec, tau = prepared.layout.time.t, prepared.tau
        grid_v0_list, grid_v1_list = self._lists(states)
        solver._set_terminal_condition_vector(grid_v0_list, grid_v1_list, x_vec, s_vec, product, env)

        terminal_tidx = len(t_vec) - 1
        group = solver._phx_groups.get(terminal_tidx) if solver._phx_groups else None
        if group is not None:
            # several records on the maturity instant: the knock-in, then one zero-gap stage (0.16.0 D14)
            solver._apply_phoenix_group_step(grid_v0_list, grid_v1_list, s_vec, terminal_tidx, tau, product, env,
                                             group)
        else:
            self._terminal_events(prepared, grid_v0_list, grid_v1_list, s_vec, terminal_tidx)

        # the vector-surface march's preamble, in its order (a continuous knock-in is the march's interface: no
        # FIRST_PASSAGE state on the 1D march)
        solver._ki_fp = None
        term = solver._prepare_termination_surfaces(product, env, t_vec, len(x_vec))
        if term is not None:
            states["w0"], states["w1"] = term

    def _terminal_events(self, prepared, grid_v0_list, grid_v1_list, s_vec, terminal_tidx) -> None:
        """The terminal coupon, the knock-in on every memory state, the maturity knock-out."""
        solver, product, env, tau = self.solver, prepared.product, prepared.env, prepared.tau
        coupon_obs_idx = solver._coupon_observation_indices.get(terminal_tidx)
        if coupon_obs_idx is not None:
            solver._apply_coupon_jump_vector(
                grid_v0_list, grid_v1_list, s_vec, terminal_tidx, current_time=tau,
                product=product, pricing_env=env, obs_idx=coupon_obs_idx,
            )
        if product.has_ki_barrier:
            should_apply_ki = (
                solver._ki_continuous
                or terminal_tidx in solver._ki_observation_indices
            )
            if should_apply_ki:
                for k in range(len(grid_v0_list)):
                    solver._apply_ki_jump(grid_v0_list[k], grid_v1_list[k], s_vec, terminal_tidx, product)
        # Maturity KO (kept out of _ko_observation_indices), after the terminal coupon/KI jumps
        if solver._has_terminal_ko and solver._ko_terminal_record is not None:
            solver._apply_ko_jump_vector(
                grid_v0_list, grid_v1_list, s_vec, terminal_tidx, current_time=tau,
                product=product, pricing_env=env, ko_record=solver._ko_terminal_record,
            )

    def boundaries(self, prepared, group, states, j) -> None:
        if len(group.surfaces) > 1:
            self._group_boundaries(prepared, group, states, j)
            return
        solver, product, env = self.solver, prepared.product, prepared.env
        name = group.surfaces[0]
        grid = states[name]
        if name in ("w0", "w1"):
            solver._set_termination_boundary(grid, j)
            return
        x_vec, s_vec = prepared.layout.spatial.x, prepared.layout.spatial.s
        tau_remaining = prepared.tau - prepared.layout.time.t[j]
        if name.startswith("v1["):
            solver._set_boundary_conditions_v1(grid, x_vec, s_vec, j, tau_remaining, product, env)
        elif solver._ki_continuous and product.has_ki_barrier:
            # Continuous KI: the knock-in-side V0 row copies the knocked-in row of the step
            # (``_boundary_rows_v0``, ``v0_{edge}_copy_ki``). The groups march v0[0..K] before
            # v1[0..K], so V1's rows of this step are set first, as SnowballAdapter.boundaries
            # does (the v1 group rewrites the same values), and its grid is exposed as
            # ``_grid_v1`` for this row only.
            knocked_in = states["v1" + name[2:]]
            solver._set_boundary_conditions_v1(knocked_in, x_vec, s_vec, j, tau_remaining, product, env)
            saved, solver._grid_v1 = solver._grid_v1, knocked_in
            try:
                solver._set_boundary_conditions_v0(grid, x_vec, s_vec, j, tau_remaining, product, env)
            finally:
                solver._grid_v1 = saved
        else:
            solver._set_boundary_conditions_v0(grid, x_vec, s_vec, j, tau_remaining, product, env)

    def _group_boundaries(self, prepared, group, states, j) -> None:
        """The Dirichlet rows of every surface of the memory group at step ``j``.

        The rows do not depend on the memory state (the per-column march wrote the same values on each),
        so state 1 copies state 0's: a unit of arrears is worth nothing on the edges. The knocked-in rows
        go first, so that under continuous KI the knock-in-side V0 row copies V1's row of this step.
        """
        solver, product, env = self.solver, prepared.product, prepared.env
        x_vec, s_vec = prepared.layout.spatial.x, prepared.layout.spatial.s
        tau_remaining = prepared.tau - prepared.layout.time.t[j]
        v0, v1 = states["v0[0]"], states["v1[0]"]
        solver._set_boundary_conditions_v1(v1, x_vec, s_vec, j, tau_remaining, product, env)
        if solver._ki_continuous and product.has_ki_barrier:
            saved, solver._grid_v1 = solver._grid_v1, v1
            try:
                solver._set_boundary_conditions_v0(v0, x_vec, s_vec, j, tau_remaining, product, env)
            finally:
                solver._grid_v1 = saved
        else:
            solver._set_boundary_conditions_v0(v0, x_vec, s_vec, j, tau_remaining, product, env)
        for k in range(1, self._max_k(product) + 1):
            for base, state in ((v0, states[f"v0[{k}]"]), (v1, states[f"v1[{k}]"])):
                state[0, j] = base[0, j]
                state[-1, j] = base[-1, j]
        if "w0" in group.surfaces:
            solver._set_termination_boundary(states["w0"], j)
            solver._set_termination_boundary(states["w1"], j)

    def step_events(self, prepared, states, captures, j) -> None:
        # Apply modifications (Coupons, KO, KI). The valuation-date level-0 columns
        # are captured BEFORE their events.
        solver, product = self.solver, prepared.product
        grid_v0_list, grid_v1_list = self._lists(states)
        pre_is_post = self._value_surface_pre_before_events(prepared, captures, states, j)
        if j == 0 and solver._t0_has_events(product):
            solver._t0_pre_event_cols = (
                grid_v0_list[0][:, 0].copy(),
                grid_v1_list[0][:, 0].copy(),
            )
        sp = prepared.layout.spatial
        solver._apply_step_modifications_vector_surface(
            grid_v0_list, grid_v1_list, sp.x, sp.s, j, prepared.tau - prepared.layout.time.t[j],
            product, prepared.env,
        )
        if pre_is_post:
            capture_value_surface_pre(captures, states, j)     # no discrete stage at j: pre is post

    def _discrete_stage_at(self, prepared, j) -> bool:
        """The vector march's discrete stages: an instant's group, a coupon, a knock-out, a discrete knock-in."""
        solver, product = self.solver, prepared.product
        if (j in (solver._phx_groups or {}) or j in solver._coupon_observation_indices
                or j in solver._ko_observation_indices):
            return True
        return bool(product.has_ki_barrier and not solver._ki_continuous and j in solver._ki_observation_indices)

    def _continuous_stage_on_pre(self, prepared, pre, j) -> None:
        """The continuous knock-in on every memory state's pre columns (the march's ``_apply_ki_jump``); W is not
        a slab."""
        solver, product = self.solver, prepared.product
        if not (product.has_ki_barrier and solver._ki_continuous):
            return
        s, n_t = prepared.layout.spatial.s, len(prepared.layout.time.t)
        for k in range(self._max_k(product) + 1):
            solver._ki_columns(pre[f"v0[{k}]"][:, j], pre[f"v1[{k}]"][:, j], s, j, n_t, product)

    # --- segment march (adopt-numba spec D5, A2) ----------------------------------------------
    #
    # A plain step has no group, coupon, knock-out or discrete knock-in (``_discrete_stage_at``): after the solves
    # ``_apply_step_modifications_vector_surface`` runs only the continuous knock-in -- ``_ki_columns`` on every
    # memory state's (v0[k], v1[k]), then on W -- which the plan states as ops.

    _SEGMENT_STAGES = ("_apply_step_modifications_vector_surface", "_apply_ki_jump", "_ki_columns",
                       "_set_boundary_conditions_v0", "_set_boundary_conditions_v1", "_set_termination_boundary")

    def segment_plan(self, prepared):
        from quantark.asset.equity.engine.pde.phoenix_pde_solver import PhoenixPDESolver
        return self._phoenix_segment_plan(prepared, PhoenixAdapter, PhoenixPDESolver)

    def _phoenix_segment_plan(self, prepared, adapter_cls, solver_cls):
        from ..segment.plan import SegmentPlan, exact_plan
        refused = exact_plan(self, adapter_cls, solver_cls, self._SEGMENT_STAGES)
        if refused is not None:
            return refused
        return SegmentPlan(name=type(self).__name__, bind=self._bind_phoenix_segments, value_surface=True)

    def _bind_phoenix_segments(self, prepared, states):
        from ..segment.plan import BoundPlan, index_runs, plain_steps
        from .snowball import continuous_ki_ops
        solver, product = self.solver, prepared.product
        plain, ops, reasons = plain_steps(prepared, lambda j: self._discrete_stage_at(prepared, j))
        if product.has_ki_barrier and solver._ki_continuous:
            names = tuple(states)
            pairs = [(names.index(f"v0[{k}]"), names.index(f"v1[{k}]")) for k in range(self._max_k(product) + 1)]
            active = range(len(plain) - 1, 0, -1)
            if solver._term_w0 is not None:
                if states.get("w0") is not solver._term_w0 or states.get("w1") is not solver._term_w1:
                    for j in active:
                        if plain[j]:
                            plain[j] = False
                            reasons[j] = "continuous knock-in: the termination surfaces are not march states"
                else:
                    pairs.append((names.index("w0"), names.index("w1")))
            s, reverse, runs = prepared.layout.spatial.s, bool(product.is_reverse), {}

            def runs_at(b):
                if b not in runs:
                    runs[b] = index_runs(np.flatnonzero(solver._event_nodal_mask(s, b, reverse, False)))
                return runs[b]

            continuous_ki_ops(prepared, plain, ops, reasons, tuple(pairs), active,
                              solver._resolve_ki_barrier_at_tidx, runs_at)
        return BoundPlan(plain=plain, ops=ops, reasons=reasons)

    # --- value surface (scenario-grid spec D5) ---------------------------------------------------
    #
    # The march carries v0[k] / v1[k], k in {0} (no memory) or {0, 1} (memory), plus W (w0, w1) under EXPIRY.
    # State 0 in a column carries the arrears ``_state_arrears(m, 0)`` into the coupon observation ``m`` that column
    # is indexed by, state 1 one unit (1.0 of arrears cash) more; every stage is affine in the arrears (the solver's
    # own representation: a path owing A more than state 0 is v[0] + A x (v[1] - v[0]), the edges equal on both
    # states), so the slabs below are exact re-expressions of the march, not approximations:
    #
    # - ``alive`` / ``ki``: the claim at ZERO arrears, ``v[0] - carried x (v[1] - v[0])`` (``v[0]`` where state 0
    #   carries none: after the first coupon observation, and always without memory);
    # - ``alive_arrears_unit`` / ``ki_arrears_unit`` (memory only): ``v[1] - v[0]``, one more unit of arrears.
    #
    # A holder owing ``m`` is worth ``slab + m x unit``. A column is indexed by the arrears owed INTO the next coupon
    # observation at or after it -- except a pre column at an observation (not the terminal one): it is the
    # continuation past that observation's fan-in, indexed by the arrears into the NEXT one (its ``before`` side is
    # the ex-coupon value; ``post - pre`` is the coupon where it is paid). ``arrears_at_valuation`` is what state 0
    # carries in the valuation column (the contract's ``initial_coupon_arrears`` while its first observation is
    # ahead), on the POST side: ``value_surface_arrears_at_valuation``. The termination surfaces W are not slabs: an EXPIRY coupon earned in the march enters v at the fan-in
    # as ``earned x W`` (price() reads v alone); one earned before valuation is cash outside the claim (spec A1).

    def value_surface_names(self, prepared) -> tuple:
        levels = range(self._max_k(prepared.product) + 1)
        return tuple(f"v0[{k}]" for k in levels) + tuple(f"v1[{k}]" for k in levels)

    def _carried_arrears(self, prepared):
        """``(pre, post)``: per column the arrears state 0 carries (see the section comment)."""
        n_t = len(prepared.layout.time.t)
        pre, post = np.zeros(n_t), np.zeros(n_t)
        if not prepared.product.has_memory_coupon:
            return pre, post
        solver = self.solver
        observations = solver._coupon_observation_indices          # step -> obs index (a group: its first record)
        after = 0.0                                                 # what the next observation strictly after carries
        for j in range(n_t - 1, -1, -1):
            obs_idx = observations.get(j)
            if obs_idx is None:
                pre[j] = post[j] = after
                continue
            here = solver._state_arrears(obs_idx, 0)
            post[j] = here
            pre[j] = here if j == n_t - 1 else after             # the terminal column: pre is post
            after = here
        return pre, post

    def value_surface_slabs(self, prepared, result):
        captured = result.captures.get("value_surface_pre", {})
        carried_pre, carried_post = self._carried_arrears(prepared)
        memory = bool(prepared.product.has_memory_coupon)
        pre, post = {}, {}
        for out, arrays, carried in ((pre, captured, carried_pre), (post, result.states, carried_post)):
            for regime, state in (("v0", "alive"), ("v1", "ki")):
                level0 = np.array(arrays[f"{regime}[0]"], dtype=float)
                if not memory:
                    out[state] = level0
                    continue
                unit = np.array(arrays[f"{regime}[1]"], dtype=float) - level0
                owed = np.flatnonzero(carried)
                if owed.size:
                    level0[:, owed] = level0[:, owed] - carried[owed] * unit[:, owed]
                out[state], out[f"{state}_arrears_unit"] = level0, unit
        return pre, post

    def value_surface_arrears_at_valuation(self, prepared) -> float:
        """The POST-side carried arrears at column 0: the valuation claim is ``post[s] + m x post[s_arrears_unit]``."""
        return float(self._carried_arrears(prepared)[1][0])

    def _value_surface(self, sel):
        # Result is from state 0 (no accumulated memory at valuation)
        return "v1[0]" if sel else "v0[0]"

    def _t0_readout(self, prepared, result, sel):
        # the t=0 coupon capture set the solver's readout state during the events
        return self.solver._compose_t0_readout(sel)


class LocalVolPhoenixAdapter(LocalVolAdapterMixin, PhoenixAdapter):
    """``LocalVolPhoenixPDESolver``: a local-vol row per step, no flat-exact replacement."""

    def segment_plan(self, prepared):
        # the phoenix's plan, opted into explicitly (inherited plans never apply, spec A2)
        from quantark.asset.equity.engine.pde.phoenix_vol_pde_solvers import LocalVolPhoenixPDESolver
        return self._phoenix_segment_plan(prepared, LocalVolPhoenixAdapter, LocalVolPhoenixPDESolver)


class Heston2DPhoenixAdapter(PhoenixAdapter):
    """The 2D solver's inherited 1D statistics march: the "2D" damping row (spec 3A §5.3)."""

    #: the 2D route's applicability rules also guard its 1D statistics march (spec 3B §5.6)
    route = "2D"

    def damping_key(self, product) -> str:
        return "2D"
