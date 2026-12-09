"""The segment march driver (adopt-numba spec D2, D3, D7, D9, D10, A5-A8, A10, A11).

``march_segmented(prepared)`` is what ``core.march.march`` calls for a problem whose march backend resolved NUMBA.
It decides support BEFORE building anything: an unsupported request (D9, A8) or an adapter without a plan (D5, A2)
runs ``core.march._march_python`` for the whole march. A supported one allocates and seeds the surfaces as the
march does, writes every step's Dirichlet rows in the march's order (D7: the planned routes' rows are time-only),
then walks the steps last to first: each run of plain steps goes to the segment kernel in one call, every other
step runs the march's own Python step. Every reason a step (or the march) ran in Python is recorded in
``solver.last_march_info`` (D10, A11).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from scipy.linalg import LinAlgError

from quantark.util.enum.engine_enums import PDEMarchBackend
from quantark.util.exceptions import NumericalError, ValidationError

from .. import march_backend as _backend
from ..backends import banded_advance, sparse_lu_advance
from ..components import CrankNicolson, validate_advanced
from ..groups import Backend, GroupState
from .plan import SPARSE_LU_SINGULAR, Unsupported, build_inputs

__all__ = ["MarchInfo", "march_segmented", "request_unsupported"]

_BUILTIN_STEP = CrankNicolson.step
_ADVANCE = {Backend.BANDED: banded_advance, Backend.SPARSE_LU: sparse_lu_advance}
#: The captures a planned march knows how to fill on a plain step (any other: every step runs in Python)
_KNOWN_CAPTURES = frozenset({"branch", "value_surface_pre", "t0_pre_event"})
VALUATION_COLUMN = "valuation column (j = 0): its events stay in Python"


@dataclass(frozen=True)
class MarchInfo:
    """How the LAST march of a solver ran (spec D10, A11). Set by the segment driver on every march it receives
    (fallbacks included); a march that resolved PYTHON never sets or clears it.

    Attributes:
        backend: the resolved backend (NUMBA).
        native_steps: steps the kernel advanced.
        python_steps: steps the Python step (or the whole Python march) advanced.
        native_step_share: ``native_steps / (native_steps + python_steps)`` (0.0 for an empty march).
        python_reasons: why steps (or the whole march) ran in Python, in the order first met.
    """

    backend: PDEMarchBackend
    native_steps: int
    python_steps: int
    native_step_share: float
    python_reasons: Tuple[str, ...]


def _record(prepared, native: int, python: int, reasons) -> None:
    total = native + python
    prepared.solver.last_march_info = MarchInfo(
        backend=PDEMarchBackend.NUMBA, native_steps=int(native), python_steps=int(python),
        native_step_share=(native / total) if total else 0.0, python_reasons=tuple(reasons))


def request_unsupported(prepared) -> Optional[str]:
    """Why ``prepared`` marches in Python as a whole, whatever its adapter (spec D9, A8), or ``None``."""
    request = prepared.request
    if not request.price:
        return "statistics-only request: no value groups"
    if request.event_stats:
        return "event statistics: the adjoint reconciles against the Python march"
    if prepared.statistics is not None:
        return "statistics group: its rolling rows rebind arrays every step"
    stepper = prepared.stepper
    if not (type(stepper) is CrankNicolson and CrankNicolson.step is _BUILTIN_STEP):
        return f"custom stepper {type(stepper).__name__}"
    n_int = len(prepared.layout.spatial.x) - 2
    if n_int <= 2:
        return f"tiny grid: {n_int} interior nodes"
    for group in prepared.groups:
        if group.rolling:
            return f"group {group.name!r} is rolling"
        if group.interface is not None and (group.backend is not Backend.BANDED or group.one_dimensional_rhs):
            # the kernels solve an interface on a banded group of (alive, ki) columns; the Python step raises here
            return f"group {group.name!r}: a continuous knock-in interface off a banded (alive, ki) group"
    return None


def march_segmented(prepared, *, kernel: Optional[Callable] = None):
    """March ``prepared`` with runs of plain steps in one kernel call each.

    Args:
        prepared: a ``PreparedProblem`` whose ``march_backend`` resolved NUMBA.
        kernel: the segment kernel ``kernel(inputs, j_hi, j_lo) -> code`` (``segment.plan``'s return-code
            contract); ``None`` is the backend's kernel, ``numba_kernel.march_segment_numba`` (numba required, spec
            A7; imported and compiled on the first NUMBA march). Tests pass ``march_segment_reference`` here (A6).
    """
    if kernel is None:
        _backend.require_numba()          # unpickled params skip PDEParams.__post_init__ (spec A7)
        kernel = _numba_kernel()
    from ..march import MarchResult, _march_python

    n_steps = len(prepared.layout.time.t) - 1
    reason = request_unsupported(prepared)
    plan = None
    if reason is None:
        plan = prepared.adapter.segment_plan(prepared)
        if isinstance(plan, Unsupported):
            reason = plan.reason
    if reason is None and prepared.request.value_surface and not plan.value_surface:
        reason = f"value surface: {plan.name} captures pre-event columns outside step_events"
    if reason is not None:
        result = _march_python(prepared)
        _record(prepared, 0, n_steps, (reason,))
        return result

    adapter, layout = prepared.adapter, prepared.layout
    prepared.factorizations.clear()
    states, captures = adapter.allocate(prepared), {}
    adapter.terminal(prepared, states, captures)
    after_solve = None if getattr(type(adapter).after_solve, "noop", False) else adapter.after_solve
    if prepared.request.value_surface:
        after_solve = adapter.value_surface_hook(prepared, states, captures, after_solve)
    # D7: every step's rows, in the march's order (the planned routes' rows are time-only)
    for j in range(n_steps - 1, -1, -1):
        for group in prepared.groups:
            adapter.boundaries(prepared, group, states, j)

    bound = plan.bind(prepared, states)
    plain = np.array(bound.plain, dtype=bool)
    branch = captures.get("branch")
    # what the bound plan cannot see: then every step is the Python step (the rows are written either way)
    shape = (len(layout.spatial.x), len(layout.time.t))
    march_reason = None
    if not set(captures) <= _KNOWN_CAPTURES:
        march_reason = f"captures {sorted(set(captures) - _KNOWN_CAPTURES)}: filled by the Python step"
    elif branch is not None and plan.branch_surfaces is None:
        march_reason = "life surface: the plan has no branch capture"
    elif not all(a.flags.c_contiguous and a.dtype == np.float64 and a.shape == shape for a in states.values()):
        march_reason = "states are not C-contiguous (n_x, n_t) float64 arrays"
    if march_reason is not None:
        plain[:] = False
    inp = build_inputs(prepared, states, bound.ops)
    pre = captures.get("value_surface_pre")
    ctx = _PythonStep(prepared, states, captures, inp, after_solve)

    native = python = 0
    met = []

    def note(text):
        if text not in met:
            met.append(text)

    j = n_steps - 1
    while j >= 0:
        if j > 0 and plain[j]:
            j_lo = j
            while j_lo - 1 >= 1 and plain[j_lo - 1]:
                j_lo -= 1
            code = kernel(inp, j, j_lo)
            if code != 0:
                _raise_kernel_code(inp, int(code))
            native += j - j_lo + 1
            # a plain step has no event: the step_events captures are the post-step columns
            if branch is not None:
                alive, ki = plan.branch_surfaces
                branch[0][:, j_lo:j + 1] = states[alive][:, j_lo:j + 1]
                branch[1][:, j_lo:j + 1] = states[ki][:, j_lo:j + 1]
            if pre is not None:
                for name, slab in pre.items():
                    slab[:, j_lo:j + 1] = states[name][:, j_lo:j + 1]
            j = j_lo - 1
            continue
        if j == 0:
            note(VALUATION_COLUMN)
        else:
            note(march_reason or bound.reasons.get(j, "not a plain step"))
        ctx.step(j)
        python += 1
        j -= 1
    if native:
        # the march's per-solve finiteness check, once per march over every state's interior rows (study ruling,
        # D8): a non-finite value still raises before any readout sees it
        for a in inp.surfaces:
            if not np.isfinite(a[1:-1]).all():
                raise NumericalError("segment march: advanced columns are not finite")
    _record(prepared, native, python, met)
    return MarchResult(states=states, captures=captures)


def _numba_kernel():
    """The compiled segment kernel, imported (and compiled) on first use. numba found but not importable (e.g. a
    numpy / numba version mismatch) raises the install error of spec D12, naming the import failure."""
    try:
        from . import numba_kernel
    except ImportError as exc:
        raise ValidationError(
            f'march_backend=NUMBA needs a working numba (pip install "quantark[accel]"); importing it failed: {exc}'
        ) from exc
    return numba_kernel.march_segment_numba


def _raise_kernel_code(inp, code: int) -> None:
    """The error a nonzero kernel return code stands for (``segment.plan``'s contract, spec A9)."""
    if -len(inp.group_lu) <= code < 0:
        if inp.group_lu[-code - 1]:
            raise NumericalError(SPARSE_LU_SINGULAR)
        raise LinAlgError("singular matrix")
    raise NumericalError(f"segment march: the kernel failed with code {code} (refine the grid)")


class _PythonStep:
    """``core.march._march_python``'s body for one step ``j``, its rows already written: each group's solve with
    the march's own advance and per-solve check, the after-solve hook, then the adapter's ``step_events``."""

    def __init__(self, prepared, states, captures, inp, after_solve):
        self.prepared, self.states, self.captures, self.inp = prepared, states, captures, inp
        self.after_solve = after_solve
        n_int = inp.n_x - 2
        self.plan = [(g, tuple(g.surfaces), (n_int, 1 if g.one_dimensional_rhs else len(g.surfaces)),
                      _ADVANCE[g.backend]) for g in inp.groups]

    def step(self, j: int) -> None:
        prepared, states, inp = self.prepared, self.states, self.inp
        s, dt = inp.step_sets[j], prepared.layout.time.dt[j]
        n_int = inp.n_x - 2
        for g, (group, surfaces, shape, advance) in enumerate(self.plan):
            if len(surfaces) == 1:
                surface = states[surfaces[0]]
                v_next = surface[:, j + 1:j + 2]
                lower, upper = surface[0:1, j].copy(), surface[-1:, j].copy()
            else:
                arrays = [states[n] for n in surfaces]
                v_next = np.empty((arrays[0].shape[0], len(arrays)))
                lower, upper = np.empty(len(arrays)), np.empty(len(arrays))
                for c, a in enumerate(arrays):
                    v_next[:, c] = a[:, j + 1]
                    lower[c], upper[c] = a[0, j], a[-1, j]
            out = advance(GroupState(group, v_next, j), s, dt, float(inp.theta[g, j]), (lower, upper))
            if type(out) is not np.ndarray or out.shape != shape or not np.isfinite(out).all():
                validate_advanced(out, group, n_int, prepared.stepper)
            if len(surfaces) == 1:
                surface[1:-1, j] = out[:, 0]
            else:
                for i, name in enumerate(surfaces):
                    states[name][1:-1, j] = out[:, i]
            if self.after_solve is not None:
                self.after_solve(prepared, group, states, j)
        prepared.adapter.step_events(prepared, states, self.captures, j)
