"""The segment march driver (adopt-numba spec D2, D3, D7, D9, D10, A5-A8, A10, A11).

Unsupported requests use the reference march. Planned runs share its terminal conditions, Dirichlet rows
and event hooks. Explicit NUMBA keeps the Python solve at event nodes and records ``last_march_info``.
The default's LAPACK-compatible batches solve through each event node, then call its Python event hook.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from scipy.linalg import LinAlgError

from quantark.util.enum.engine_enums import PDEMarchBackend
from quantark.util.exceptions import NumericalError, ValidationError

from .. import march_backend as _backend
from ..components import CrankNicolson
from ..groups import Backend
from ..march import MarchResult, _BUILTIN_STEP, _march_python, _python_step, _seed
from .plan import SPARSE_LU_SINGULAR, STATUS_LCP_FAILED, STATUS_NONFINITE, Unsupported, build_inputs

__all__ = ["MarchInfo", "march_segmented", "request_unsupported"]

#: The captures a planned march knows how to fill on a plain step (any other: every step runs in Python)
_LOG = logging.getLogger(__name__)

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


def march_segmented(prepared, *, kernel: Optional[Callable] = None, match_python=False):
    """March ``prepared`` with runs of plain steps in one kernel call each.

    Args:
        prepared: a ``PreparedProblem``.
        match_python: preserve the Python backend's rounded factor keys and require a matching LAPACK.
        kernel: the segment kernel ``kernel(inputs, j_hi, j_lo) -> code`` (``segment.plan``'s return-code
            contract); ``None`` is the backend's kernel, ``numba_kernel.march_segment_numba`` (numba required, spec
            A7; imported and compiled on the first NUMBA march). Tests pass ``march_segment_reference`` here (A6).
    """
    if kernel is None and not match_python:
        _backend.require_numba()          # unpickled params skip PDEParams.__post_init__ (spec A7)
        kernel = _numba_kernel()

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
        if match_python:
            return _march_python(prepared)
        result = _march_python(prepared)
        _record(prepared, 0, n_steps, (reason,))
        return result

    if match_python:
        # an optional accelerator of the default march: any failure to load, compile or probe it (not only a
        # missing numba) leaves the reference march, which this path reproduces bit for bit anyway
        try:
            from .numba_kernel import lapack_matches, march_segment_numba
            if not lapack_matches():
                return _march_python(prepared)
        except Exception as exc:  # noqa: BLE001 -- numba / LLVM / cache-locator errors are not ImportError
            _warn_batch_unavailable(exc)
            return _march_python(prepared)
        kernel = march_segment_numba
    adapter, layout = prepared.adapter, prepared.layout
    states, captures, after_solve = _seed(prepared)
    # D7: every step's rows, in the march's order (the planned routes' rows are time-only)
    bulk = getattr(adapter, "segment_boundaries", None)
    if bulk is None or not bulk(prepared, states):
        for j in range(n_steps - 1, -1, -1):
            for group in prepared.groups:
                adapter.boundaries(prepared, group, states, j)
    elif match_python:
        # the valuation column's rows once more through the scalar path: the same time-only values, and the
        # solver's t = 0 row records (``_rows_v0_stash``, the ``_boundary_rows_v*`` calls) that diagnostics read
        for group in prepared.groups:
            adapter.boundaries(prepared, group, states, 0)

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
    elif not (all(arr.dtype == np.float64 and arr.shape == shape for arr in states.values())
              and (all(arr.flags.c_contiguous for arr in states.values())
                   or all(arr.flags.f_contiguous for arr in states.values()))):
        march_reason = "states are not uniformly contiguous (n_x, n_t) float64 arrays"
    if march_reason is not None:
        plain[:] = False
    inp = build_inputs(prepared, states, bound.ops)
    if match_python:
        if march_reason is not None or captures or after_solve is not None:
            return _march_python(prepared)
        inp.factor_dt = prepared.factorizations.banded_intervals(inp.set_idx, inp.dt, inp.theta[0])
    else:
        advance = _python_step(prepared, states, captures, after_solve, rows_ready=True)

    pre = captures.get("value_surface_pre")
    reasons = {}
    high = n_steps - 1
    events = np.flatnonzero(~plain)
    for event in reversed(events.tolist()):
        low = event if match_python else event + 1
        if low <= high:
            if match_python:
                try:
                    code = kernel(inp, high, low)
                except Exception as exc:  # noqa: BLE001 -- e.g. the first call's compile; return codes still raise
                    _warn_batch_unavailable(exc)
                    return _march_python(prepared)
            else:
                code = kernel(inp, high, low)
            if code:
                _raise_kernel_code(inp, int(code))
            block = slice(low, high + 1)
            if branch is not None:
                for slab, name in zip(branch, plan.branch_surfaces):
                    slab[:, block] = states[name][:, block]
            if pre is not None:
                for name, slab in pre.items():
                    slab[:, block] = states[name][:, block]
        if match_python:
            adapter.step_events(prepared, states, captures, event)
        else:
            reason = VALUATION_COLUMN if event == 0 else march_reason or bound.reasons.get(event, "not a plain step")
            reasons[reason] = None
            advance(event)
        high = event - 1
    if not match_python:
        if len(events) < n_steps:
            _check_finite(inp)
        _record(prepared, n_steps - len(events), len(events), reasons)
    return MarchResult(states=states, captures=captures)


_WARNED = False


def _warn_batch_unavailable(exc: BaseException) -> None:
    """Log once per process that the default march's batch is off, and why."""
    global _WARNED
    if not _WARNED:
        _WARNED = True
        _LOG.warning("PDE batch march unavailable (%s: %s); using the reference march", type(exc).__name__, exc)


def _check_finite(inp):
    for surface in inp.surfaces:
        if not np.isfinite(surface[1:-1]).all():
            raise NumericalError("segment march: advanced columns are not finite")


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
    if code == STATUS_NONFINITE:
        raise NumericalError("segment march: advanced columns are not finite")
    if code == STATUS_LCP_FAILED:
        raise NumericalError("American exercise LCP policy iteration failed. Refine the grid.")
    raise NumericalError(f"segment march: the kernel failed with code {code} (refine the grid)")
