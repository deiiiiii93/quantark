"""The segment march driver (adopt-numba spec D2, D3, D9, D10, A6, A7, A10, A11).

``march_segmented(prepared)`` is what ``core.march.march`` calls for a problem whose march backend resolved NUMBA.
It decides support before building anything; an unsupported request runs ``core.march._march_python`` for the whole
march, and the reason is recorded in ``solver.last_march_info``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from quantark.util.enum.engine_enums import PDEMarchBackend

from .. import march_backend as _backend

__all__ = ["MarchInfo", "march_segmented"]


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


def march_segmented(prepared, *, kernel: Optional[Callable] = None):
    """March ``prepared`` with runs of plain steps in one kernel call each.

    Args:
        prepared: a ``PreparedProblem`` whose ``march_backend`` resolved NUMBA.
        kernel: the segment kernel; ``None`` is the numba kernel (numba required, spec A7). Tests pass the NumPy
            reference kernel here.
    """
    if kernel is None:
        _backend.require_numba()          # unpickled params skip PDEParams.__post_init__ (spec A7)
    from ..march import _march_python

    result = _march_python(prepared)
    n_steps = len(prepared.layout.time.t) - 1 if prepared.layout is not None else 0
    _record(prepared, 0, n_steps, ("segment march not yet ported",))
    return result
