"""The family seam (spec 2 §5.1): what a product family contributes to prepare, march and read.

Every default body reproduces the legacy ``BasePDESolver`` call its comment
names; a family adapter overrides only what its solver overrode.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace

import numpy as np

from ..backends import FactorizationCache
from ..coefficients import CoefficientsInForce
from ..components import CentralDifference, resolve_stepper, validate_coefficients, validate_readout
from ..groups import VALUE, Backend, ColumnGroup
from ..identity import coefficient_key, component_fingerprint
from ..prepare import Operation, TerminalOutcome
from ..samples import SampleKind, sample_bsm
from quantark.util.enum import ObservationType
from quantark.util.exceptions import PricingError, ValidationError
from quantark.util.numerical import same_instant

__all__ = ["FamilyAdapter", "allocate_value_surface_pre", "capture_value_surface_pre", "continuous_knock_in",
           "knock_in_interface", "refuse_value_surface", "surface_interior_times"]


def continuous_knock_in(product) -> bool:
    """Whether the contract monitors a knock-in barrier continuously (spec 3A decision 12).

    Contract terms only: never spot, the knocked-in state or a lifecycle flag, which a bump or
    an event can move. A bump therefore cannot change a solve's damping class.
    """
    if not getattr(product, "has_ki_barrier", False):
        return False
    bc = product.barrier_config
    return bool(bc.ki_continuous or bc.ki_observation_type == ObservationType.CONTINUOUS)


def knock_in_interface(adapter, product, layout, pairs, *, last_active=None):
    """The continuous knock-in interface of a 1D march (spec 2026-12-08 pde-1d-continuous-ki-interface), or ``None``
    when the contract's knock-in is not continuously monitored.

    Its rows are backed out of the built-in central (or zero-diffusion upwind) stencil: a custom operator's stencil
    form is unknown, so it is refused under continuous monitoring; so is a mesh too small for the banded solve.
    """
    solver = adapter.solver
    if not (getattr(product, "has_ki_barrier", False) and solver._ki_continuous):
        return None
    from ..components import CentralDifference
    from ..knock_in_interface import KnockInInterface
    if type(solver.params.operator) is not CentralDifference:
        raise PricingError("continuous knock-in monitoring solves its barrier interface from the built-in "
                           "central-difference stencil; a custom operator is not supported with it")
    if len(layout.spatial.x) - 2 <= 2:
        raise ValidationError(f"continuous knock-in monitoring needs at least 3 interior grid nodes, got "
                              f"{len(layout.spatial.x) - 2}")
    return KnockInInterface(x=layout.spatial.x, s=layout.spatial.s, barrier=float(solver._ki_barrier),
                            reverse=bool(product.is_reverse), pairs=pairs, last_active=last_active)


def refuse_value_surface(solver, reason: str):
    """Raise ``CapabilityError``: no grid exists for this value surface (scenario-grid spec, Contracts)."""
    from quantark.execution.errors import CapabilityError   # lazily: the execution package imports the engines

    raise CapabilityError(f"{type(solver).__name__} has no value surface for this product: {reason}")


def surface_interior_times(times, tau: float) -> tuple:
    """A value surface's requested node times strictly inside the life (the grid's extra nodes).

    ``0.0`` (valuation) and an instant ``same_instant`` as ``tau`` (maturity) are the end columns
    and need no node; any other time outside ``(0, tau)`` raises ``ValidationError``.
    """
    out = []
    for t in times:
        t = float(t)
        if same_instant(t, 0.0) or same_instant(t, tau):
            continue
        if not 0.0 < t < tau:
            raise ValidationError(f"value-surface nodes must lie in [0, {tau}], got {t}")
        out.append(t)
    return tuple(out)


def allocate_value_surface_pre(states, captures, names) -> dict:
    """``captures["value_surface_pre"]``: per surface in ``names`` an ``(n_x, n_t)`` array seeded with its terminal
    column (the payoff after the terminal events, which no later event follows: ``pre`` is ``post`` there)."""
    pre = {}
    for name in names:
        surface = states[name]
        pre[name] = column = np.empty_like(surface)
        column[:, -1] = surface[:, -1]
    captures["value_surface_pre"] = pre
    return pre


def capture_value_surface_pre(captures, states, j) -> None:
    """A step-event family's value-surface capture: column ``j`` of every captured surface after the node's
    diffusion, before its events. Nothing on a request that is not a value surface."""
    pre = captures.get("value_surface_pre")
    if pre is not None:
        for name, column in pre.items():
            column[:, j] = states[name][:, j]


class FamilyAdapter:
    """The base family: one value surface, sparse LU, Dirichlet rows from the solver."""

    #: The route a solver declares (``check_route_applicability``); None = every shared-grid field honoured.
    route = None
    #: Whether event statistics march as a column group of this family (§5.4).
    supports_statistics_group = False
    #: What the route samples per step (explain's route section).
    sample_kind = SampleKind.SCALAR
    #: The model the family's own statistics belong to (StatisticsProvenance.statistics_model)
    statistics_model = "flat_vol_1d"

    def statistics_family(self, prepared, streams):
        """The value-mode statistics group (spec 3B §5.1); per family, Tasks 12-15."""
        raise NotImplementedError(f"{type(self).__name__} has no value-mode statistics")

    def readout_mode(self, prepared) -> str:
        """How the price is read (explain's outputs section)."""
        return "final column"

    def __init__(self, solver):
        self.solver = solver

    # --- prepare ------------------------------------------------------------------

    def validate(self, product, env, request, lifecycle_state) -> None:
        """The facades' raising checks (none in the base)."""

    def composite(self, product, env, request, lifecycle_state):
        return None

    def replication(self, product, env):
        """The analytic legs that price ``product`` instead of a march (``expiry_replication``), or ``None``. A
        replicated product binds no grid: ``request_geometry`` returns ``None`` for it."""
        return None

    def bump_parts(self, product, env):
        """``{part: (solver, product)}`` a bump context freezes one layout for each (spec 3C decision 10);
        ``None``, a single layout for the product itself."""
        return None

    def scope(self, product, env):
        """A context held around preparation (the local-vol routes build their surface in it)."""
        return nullcontext()

    def factorizations(self, session) -> FactorizationCache:
        # retention: full, per prepared problem; a prepared session's packs are consulted first
        return FactorizationCache(
            enabled=self.solver._is_cache_enabled(),
            lu_seed=None if session is None else session.lu_pack,
            banded_seed=None if session is None else session.banded_pack)

    def solve_state(self, product, env, request):
        # _solve's state preamble (BasePDESolver._prepare_solve_state); the base has none
        self.solver._prepare_solve_state(product, env)
        return {}

    def terminal_outcome(self, product, env, request, lifecycle_state):
        # BasePDESolver._price_with_solution / calculate_greeks: tau <= 0 short-circuits
        tau = product.get_maturity(env)
        if tau > 0:
            return None
        if request.operation is Operation.VALUE_SURFACE:
            refuse_value_surface(self.solver, "the product is expired at valuation")
        spot = env.spot
        solver = self.solver
        if request.operation is Operation.GREEKS:
            return TerminalOutcome("expired", {
                "price": solver._calculate_intrinsic(product, spot),
                "delta": solver._intrinsic_delta(product, spot),
                "gamma": 0.0,
            })
        price = solver._calculate_intrinsic(product, spot)
        if request.operation is Operation.SESSION_OUTPUTS:
            return TerminalOutcome("expired", self._session_outputs(price, None))
        return TerminalOutcome("expired", price)

    def check_route(self, params) -> None:
        if self.route is not None:
            from quantark.asset.equity.engine.pde.route_applicability import check_route_applicability
            check_route_applicability(params, self.route)
        # the operator must assemble what this route samples (§5.8)
        if self.sample_kind not in params.operator.supports:
            from quantark.util.exceptions import PricingError, ValidationError
            raise ValidationError(
                f"PDEParams.operator {type(params.operator).__name__} does not support the "
                f"{self.sample_kind.value} samples of {type(self.solver).__name__}"
            )

    def market_checks(self, product, env, tau) -> None:
        # _solve: this solver diffuses with a single strike-selected constant vol;
        # a smile surface is collapsed (skew ignored). Make that explicit.
        from quantark.param.vol.collapse_guard import guard_constant_vol
        solver = self.solver
        guard_constant_vol(env.vol_surface, type(solver).__name__,
                           strict=getattr(solver.params, "strict_smile", False))

    def grid_request(self, product, market, tau, request):
        grid_request = self.solver.grid_request(product, market, tau)
        if request.value_surface:
            # a value surface's readout nodes (scenario-grid spec D1); no other request forwards them,
            # so every other request builds the identical grid request
            # the grid's own horizon: a family whose grid outlives the product's maturity (the DCN's final
            # observation date) takes its nodes on its own axis
            grid_request = replace(grid_request, extra_times=tuple(sorted(
                set(grid_request.extra_times)
                | set(surface_interior_times(request.extra_times, grid_request.tau)))))
        return grid_request

    def observation_maps(self, product, env, layout, tau) -> None:
        self.solver._populate_observation_maps(product, env, layout, tau)

    def prepare_events(self, product, env, layout, tau, request) -> tuple:
        return ()

    def _strike(self, product, env):
        return getattr(product, "strike", env.spot)

    def _scalars(self, product, env, tau):
        # _solve: r, q, sigma at maturity (the scalar stencil / flat-exact inputs)
        strike = self._strike(product, env)
        return env.get_rate(tau), env.get_div_yield(tau), env.get_vol(strike, tau)

    def samples(self, product, env, layout, tau):
        r, q, sigma = self._scalars(product, env, tau)
        return sample_bsm(env, layout.time.t, ref_strike=self._strike(product, env),
                          r_tau=r, q_tau=q, sigma_tau=sigma)

    def step_sets(self, product, env, layout, tau):
        """The per-step sets before the flat-exact replacement (the session's
        step-coefficient artefact): the solver's memoized builder for the
        built-in operator, else the operator's own assembly (no memo)."""
        operator = self.solver.params.operator
        if type(operator) is not CentralDifference:
            return operator.assemble(self.samples(product, env, layout, tau), layout)
        dx, num_x = layout.spatial.dx, len(layout.spatial.x)
        return self.solver._build_step_coefficients(env, self._strike(product, env), layout.time.t,
                                                    dx, num_x)

    def coefficients(self, product, env, layout, tau, samples, session):
        # _solve: the session's (pre-flat-exact) sets, else step_sets;
        # the flat-exact replacement; the scalar stencil when one set remains
        solver = self.solver
        dx, num_x = layout.spatial.dx, len(layout.spatial.x)
        r, q, sigma = self._scalars(product, env, tau)
        if session is not None and session.coefficients is not None:
            sc = session.coefficients
        else:
            sc = self.step_sets(product, env, layout, tau)
        operator = solver.params.operator
        if type(operator) is not CentralDifference:
            # a custom operator's sets are marched as assembled: never collapsed to the
            # built-in scalar stencil, never replaced by the built-in flat-exact sets
            validate_coefficients(sc, len(layout.time.dt), num_x, operator)
            return CoefficientsInForce(flat=sc.lcu_sets[0], sets=sc, num_x=num_x)
        # The solver's own stencil and flat-exact methods: a subclass override stays in force.
        flat = solver._calculate_coefficients(r, q, sigma, dx, num_x)
        sc = solver._flat_exact_step_coefficients(sc, r, q, sigma, dx, num_x)
        validate_coefficients(sc, len(layout.time.dt), num_x, CentralDifference())
        # nodal (local-vol) samples always keep their per-step sets: with one time step a nodal solve would
        # otherwise collapse to the flat-vol stencil (spec 3C decision 11)
        collapse = sc.n_unique == 1 and self.sample_kind is SampleKind.SCALAR
        return CoefficientsInForce(flat=flat, sets=None if collapse else sc, num_x=num_x)

    def knock_in_last_active(self, product, layout):
        """The last column whose step a continuous knock-in interface couples (``None``: every step)."""
        return None

    def damping_key(self, product) -> str:
        """The ``DAMPING_DEFAULTS`` row this product's solves resolve against (decision 12)."""
        return "core"

    def stepper(self, params, product):
        from quantark.asset.equity.engine.pde.grid.config import DAMPING_DEFAULTS
        return resolve_stepper(params, DAMPING_DEFAULTS[self.damping_key(product)])

    def coefficient_key(self, product, env, layout, fps):
        return coefficient_key(layout.fingerprint, fps, self._strike(product, env),
                               component_fingerprint(self.solver.params.operator))

    def groups(self, product, layout, request) -> tuple:
        return (ColumnGroup("value", ("value",), Backend.SPARSE_LU, VALUE),)

    # --- march --------------------------------------------------------------------

    def allocate(self, prepared) -> dict:
        layout = prepared.layout
        return {"value": np.zeros((len(layout.spatial.x), len(layout.time.t)))}

    def terminal(self, prepared, states, captures) -> None:
        sp = prepared.layout.spatial
        self.solver.set_terminal_condition(states["value"], sp.x, sp.s, prepared.product, prepared.env)

    def boundaries(self, prepared, group, states, j) -> None:
        sp, t = prepared.layout.spatial, prepared.layout.time.t
        self.solver.set_boundary_conditions(states["value"], sp.x, sp.s, j, prepared.tau - t[j],
                                            prepared.product, prepared.env)

    def after_solve(self, prepared, group, states, j) -> None:
        sp, t = prepared.layout.spatial, prepared.layout.time.t
        self.solver._apply_step_modifications(states["value"], sp.x, sp.s, j, prepared.tau - t[j],
                                              prepared.product, prepared.env)

    def step_events(self, prepared, states, captures, j) -> None:
        pass

    def segment_plan(self, prepared):
        """The segment march's plan for this family's plain steps (adopt-numba spec D5, A2): a
        ``core.segment.plan.SegmentPlan``, or ``Unsupported(reason)`` -- the march then runs in Python.

        Plans are an exact allowlist: a family that has one checks its EXACT adapter type and the identity of
        every solver method the plan stands in for, so a subclass never inherits a plan implicitly. The base has
        none."""
        from ..segment.plan import Unsupported   # lazily: the default march never loads core.segment
        return Unsupported(f"{type(self).__name__}: no segment plan")

    #: Whether ``after_solve`` applies the node's EVENTS (a barrier observation): the value surface
    #: then captures each column before it. False where it applies an obstacle the value never
    #: falls below (American exercise, scenario-grid spec A10): ``pre`` is ``post``.
    after_solve_is_event = True

    #: Whether the family applies its events in ``step_events`` (the autocallables, the DCN): the value surface
    #: then captures each column there, before them (``capture_value_surface_pre``), not around ``after_solve``.
    value_surface_in_step_events = False

    def value_surface_names(self, prepared) -> tuple:
        """The march surfaces a value surface captures (step-event families): ``value_surface_states``' keys."""
        return tuple(self.value_surface_states)

    def value_surface_hook(self, prepared, states, captures, after_solve):
        """The ``after_solve`` a value-surface march runs (scenario-grid spec D2).

        Allocates ``captures["value_surface_pre"]`` -- per surface, the column after each node's
        diffusion and BEFORE its after-solve events -- seeded with the terminal column (the payoff,
        which no event follows: the life-surface convention), and returns ``after_solve`` wrapped to
        copy column ``j`` of the group's surfaces before it runs. ``after_solve`` itself (None for an
        adapter with none) when no event sits between the solve and the carried column. A family whose
        events run in ``step_events`` gets the allocation and ``after_solve`` unchanged: its
        ``step_events`` captures (``capture_value_surface_pre``).
        """
        if self.value_surface_in_step_events:
            allocate_value_surface_pre(states, captures, self.value_surface_names(prepared))
            return after_solve
        if after_solve is None or not self.after_solve_is_event:
            return after_solve
        pre = allocate_value_surface_pre(states, captures, tuple(states))

        def capture_then_events(prepared, group, states, j):
            for name in group.surfaces:
                pre[name][:, j] = states[name][:, j]
            after_solve(prepared, group, states, j)

        return capture_then_events

    def value_surface_composite(self, product, env, request, frozen):
        """A value surface composed of several solves (``CompositeProblem``), or ``None``: the product marches
        alone (scenario-grid spec A9). ``frozen`` is ``solve_value_surface``'s ``frozen_layout``."""
        return None

    # --- read ---------------------------------------------------------------------

    #: The value surface's state key per march surface (scenario-grid spec D5): the base family's one
    #: surface is the alive claim.
    value_surface_states = {"value": "alive"}

    def value_surface_state_at_valuation(self, prepared) -> str:
        """The state slab in force at valuation (scenario-grid spec D5)."""
        return "alive"

    def read_value_surface(self, prepared, result):
        """``ValueSurfaceSolution`` of a value-surface march: per state, the pre- and post-event
        columns on every node; ``pre`` is ``post`` where no event follows the solve."""
        from quantark.asset.equity.engine.pde.base_pde_solver import ValueSurfaceSolution

        layout = prepared.layout
        pre, post = self.value_surface_slabs(prepared, result)
        t = np.array(layout.time.t, dtype=float)
        step_of = dict(layout.time.step_of)
        tau = float(t[-1])
        for node in prepared.request.extra_times:
            node = float(node)
            if same_instant(node, 0.0):
                step_of[node] = 0
            elif same_instant(node, tau):
                step_of[node] = len(t) - 1
            else:
                step_of[node] = int(layout.time.step_at(node))
        return ValueSurfaceSolution(
            t=t, x=np.array(layout.spatial.x, dtype=float), s=np.array(layout.spatial.s, dtype=float),
            pre=pre, post=post, step_of=step_of, requested_steps=int(layout.time.requested_steps),
            actual_steps=int(layout.time.actual_steps),
            state_at_valuation=self.value_surface_state_at_valuation(prepared), layout=layout,
            arrears_at_valuation=float(self.value_surface_arrears_at_valuation(prepared)))

    def value_surface_slabs(self, prepared, result):
        """``(pre, post)``: per state the captured pre-event columns and the carried ones, as new arrays."""
        captured = result.captures.get("value_surface_pre", {})
        pre, post = {}, {}
        for surface, state in self.value_surface_states.items():
            carried = result.states[surface]
            post[state] = np.array(carried, dtype=float)
            pre[state] = np.array(captured.get(surface, carried), dtype=float)
        return pre, post

    def value_surface_arrears_at_valuation(self, prepared) -> float:
        """The memory arrears owed at the valuation column (the Phoenix's ``arrears_unit`` slabs); none here."""
        return 0.0

    def read(self, prepared, result):
        if prepared.request.operation is Operation.VALUE_SURFACE:
            return self.read_value_surface(prepared, result)
        column = result.states["value"][:, 0]
        spot = prepared.env.spot
        readout, layout = prepared.readout, prepared.layout
        price = readout.price(column, spot, layout)
        validate_readout(price, readout)
        op = prepared.request.operation
        if op is Operation.GREEKS:
            delta, gamma = readout.delta_gamma(column, spot, layout)
            validate_readout((delta, gamma), readout)
            return {"price": price, "delta": delta, "gamma": gamma}
        if op is Operation.SESSION_OUTPUTS:
            solution = None
            if prepared.request.grid:
                from quantark.asset.equity.engine.pde.base_pde_solver import PDESolutionResult
                solution = PDESolutionResult(solution_vec=column, x_vec=layout.spatial.x,
                                             s_vec=layout.spatial.s, spot_log=np.log(spot))
            return self._session_outputs(price, solution)
        return price

    @staticmethod
    def _session_outputs(npv, solution):
        # BasePDESolver._session_outputs: one value solve serving PV (+ grid projection);
        # event fields are autocallable-only and None here
        from quantark.asset.equity.engine.pde.base_pde_solver import PDESessionOutputs
        return PDESessionOutputs(npv=float(npv), solution=solution, event_stats=None,
                                 event_distribution=None)
