"""The one backward loop (spec 2 §5.3).

The march knows no product: the adapter allocates and seeds the surfaces,
writes the Dirichlet rows, and applies what a product does after a solve and
at an event; the march advances each column group with the stepper. The
statistics group (§5.4, Level 1) rides along as a rolling group: its states
hold one column set, carried from step to step with their boundary rows.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .backends import FactorizationCache, banded_advance, factor, sparse_lu_advance
from .components import CentralDifference, CrankNicolson, validate_advanced
from .groups import Backend, GroupState
from .march_backend import ENV_VAR, numba_available
from .samples import SampleKind
from quantark.util.enum.engine_enums import PDEMarchBackend
from quantark.util.exceptions import PricingError

__all__ = ["MarchResult", "march", "warm_factorizations"]

_BUILTIN_STEP = CrankNicolson.step
_NUMBA = PDEMarchBackend.NUMBA
_BATCH_MIN_STEPS = 2000


@dataclass(eq=False)
class MarchResult:
    states: dict
    captures: dict


def march(prepared) -> MarchResult:
    """Batch built-in solves only when the selected backend's arithmetic can be preserved."""
    native = getattr(prepared, "march_backend", None) is _NUMBA
    if native or _can_batch(prepared):
        from .segment.driver import march_segmented
        return march_segmented(prepared, match_python=not native)
    return _march_python(prepared)


def _can_batch(prepared):
    """Only implicit defaults and large built-in banded autocall solves can amortize the optional kernel."""
    if (not hasattr(prepared.adapter, "segment_boundaries") or len(prepared.layout.time.dt) < _BATCH_MIN_STEPS
            or prepared.request.event_stats or prepared.request.life_surface or prepared.request.value_surface
            or len(prepared.groups) != 1 or prepared.groups[0].backend is not Backend.BANDED
            or not prepared.factorizations.enabled or prepared.factorizations.has_seed(Backend.BANDED)
            or prepared.adapter.sample_kind is not SampleKind.SCALAR
            or type(prepared.solver.params.operator) is not CentralDifference
            or type(prepared.stepper) is not CrankNicolson or CrankNicolson.step is not _BUILTIN_STEP
            or prepared.solver.params.march_backend is not None or os.environ.get("NUMBA_DISABLE_JIT") == "1"):
        return False
    return not os.environ.get(ENV_VAR) and numba_available()


def _march_python(prepared) -> MarchResult:
    """Reference march, also used for custom components and rolling statistics."""
    states, captures, after_solve = _seed(prepared)
    advance = _python_step(prepared, states, captures, after_solve, rows_ready=_rows_ahead(prepared, states))
    for step in range(len(prepared.layout.time.dt) - 1, -1, -1):
        advance(step)
    return MarchResult(states=states, captures=captures)


def _rows_ahead(prepared, states) -> bool:
    """Write every step's Dirichlet rows before the march where they depend on time only, and say so.

    The rows are the scalar ones bit for bit, with each curve time looked up once. Only for a planned family's own
    stages (``segment_plan``: exact adapter, no overridden row method) and a value march without the statistics group,
    whose rows are built from the scalar row records of the same step. Otherwise the march writes them step by step."""
    adapter = prepared.adapter
    bulk = getattr(adapter, "segment_boundaries", None)
    if bulk is None or not prepared.request.price or prepared.statistics is not None:
        return False
    from .segment.plan import Unsupported
    if isinstance(adapter.segment_plan(prepared), Unsupported) or not bulk(prepared, states):
        return False
    # the valuation column's rows once more through the scalar path: the same values, and the solver's t = 0 row
    # records that diagnostics read
    for group in prepared.groups:
        adapter.boundaries(prepared, group, states, 0)
    return True


def _seed(prepared):
    adapter, stats = prepared.adapter, prepared.statistics
    prepared.factorizations.clear()
    value = prepared.request.price           # False only for a statistics-only request (2D, external pv)
    states, captures = (adapter.allocate(prepared) if value else {}), {}
    # captures["value_surface_pre"] (a value-surface request): {surface: (n_x, n_t) pre-event columns}
    if stats is not None:
        stats.allocate(states)
    if value:
        adapter.terminal(prepared, states, captures)
    if stats is not None:
        stats.terminal(states)
    after_solve = None if getattr(type(adapter).after_solve, "noop", False) else adapter.after_solve
    if value and prepared.request.value_surface:
        after_solve = adapter.value_surface_hook(prepared, states, captures, after_solve)
    return states, captures, after_solve


def _python_step(prepared, states, captures, after_solve, *, rows_ready=False):
    """Bind the same group solves, validation and event hooks for either march driver."""
    adapter, layout, stats = prepared.adapter, prepared.layout, prepared.statistics
    cache, value = prepared.factorizations, prepared.request.price
    coeffs, schedule, stepper = prepared.coefficients, prepared.theta_schedule, prepared.stepper
    n_int = len(layout.spatial.x) - 2
    dt_vec = layout.time.dt
    # Loop invariants, hoisted: the per-step work below is bookkeeping around one
    # solve, and on a 1,000-step march it is most of the wall time (timing gate §9.5).
    thetas = [float(x) for x in schedule]
    set_of = [coeffs.set_at(j) for j in range(len(dt_vec))]
    step_sets = {}                                              # k -> StepSet (immutable per march)
    # the built-in stepper's step is its backend's advance (CrankNicolson.step): called directly
    # (only while CrankNicolson.step is still that dispatch: a patched step is honoured)
    builtin = type(stepper) is CrankNicolson and CrankNicolson.step is _BUILTIN_STEP
    advance = {Backend.BANDED: banded_advance, Backend.SPARSE_LU: sparse_lu_advance}
    plan = [(g, bool(g.policy.zero_diffusion_theta_one), tuple(g.surfaces),
             None if g.rolling else (n_int, 1 if g.one_dimensional_rhs else len(g.surfaces)),
             advance[g.backend] if builtin else stepper.step)
            for g in prepared.groups]

    def advance_step(j):
        dt = dt_vec[j]
        k = set_of[j]
        s = step_sets.get(k)
        if s is None:
            s = step_sets[k] = coeffs.step_set(k, cache)
        for group, zd_theta_one, surfaces, shape, step in plan:
            theta = thetas[j]
            if zd_theta_one and coeffs.is_zero_diffusion(k):
                theta = 1.0  # upwind advection is monotone only fully implicit
            if group.rolling:                                   # the statistics group: it supplies its rows
                v_next = np.hstack([states[n] for n in surfaces])
                lower, upper = stats.rows(j, v_next)
                n_cols = v_next.shape[1]
            else:
                if not rows_ready:
                    adapter.boundaries(prepared, group, states, j)
                if len(surfaces) == 1:
                    # a view of column j+1: the same values column_stack would copy
                    surface = states[surfaces[0]]
                    v_next = surface[:, j + 1:j + 2]
                    lower, upper = surface[0:1, j].copy(), surface[-1:, j].copy()
                else:
                    # column_stack's values, without its per-call list handling
                    arrays = [states[n] for n in surfaces]
                    v_next = np.empty((arrays[0].shape[0], len(arrays)))
                    lower, upper = np.empty(len(arrays)), np.empty(len(arrays))
                    for c, a in enumerate(arrays):
                        v_next[:, c] = a[:, j + 1]
                        lower[c], upper[c] = a[0, j], a[-1, j]
                n_cols = None
            interface = None
            if not builtin:
                v_next.setflags(write=False)   # a component gets a read-only view (§5.8); the built-in never writes
                interface = group.interface
                if interface is not None and interface.active(j):
                    interface.solved_step = None
                else:
                    interface = None
            out = step(GroupState(group, v_next, j), s, dt, theta, (lower, upper))
            if interface is not None and interface.solved_step != j:
                # a step with its own solve would monitor the barrier at grid times only: never a silent price
                raise PricingError(
                    f"continuous knock-in solves its barrier as a knock-in interface of the built-in step: the custom "
                    f"stepper {type(stepper).__name__} must advance through CrankNicolson.step (core.backends."
                    f"banded_advance), or the product must monitor its knock-in discretely")
            # the validator's two checks inline; it runs (and raises, naming the
            # stepper) only when one of them fails, or for a rolling group
            if shape is None or type(out) is not np.ndarray or out.shape != shape \
                    or not np.isfinite(out).all():
                validate_advanced(out, group, n_int, stepper, n_cols=n_cols)
            if group.rolling:
                stats.store(states, out, lower, upper)
            else:
                if len(surfaces) == 1:
                    surface[1:-1, j] = out[:, 0]
                else:
                    for i, name in enumerate(surfaces):
                        states[name][1:-1, j] = out[:, i]
                if after_solve is not None:
                    after_solve(prepared, group, states, j)
        if value:
            adapter.step_events(prepared, states, captures, j)
        if stats is not None:
            stats.step_events(states, captures, j)
    return advance_step


def warm_factorizations(prepared, max_entries=None) -> dict:
    """The factorizations ``march(prepared)`` would build, built ahead (spec 2 §5.10).

    Walks the march's own order -- steps last to first, the groups in order, the
    same θ (with the zero-diffusion override) and the same ``dt`` flavour -- into
    a fresh cache, and stops once ``max_entries`` entries exist; later keys fall
    through to the march, which builds them identically. Each entry is built at
    its first march-order occurrence from the march's inputs, so it is the
    march's entry bitwise. Returns ``{backend: read-only mapping}``.
    """
    cache = FactorizationCache(enabled=True)
    coeffs, schedule, layout = prepared.coefficients, prepared.theta_schedule, prepared.layout
    dt_vec = layout.time.dt
    for j in range(len(layout.time.t) - 2, -1, -1):
        if max_entries is not None and sum(len(cache.store(b)) for b in Backend) >= max_entries:
            break
        dt = dt_vec[j]
        k = coeffs.set_at(j)
        for group in prepared.groups:
            theta = float(schedule[j])
            if group.policy.zero_diffusion_theta_one and coeffs.is_zero_diffusion(k):
                theta = 1.0
            factor(group.backend, coeffs.step_set(k, cache), dt, theta)
    return {b: MappingProxyType(dict(cache.store(b))) for b in Backend}
