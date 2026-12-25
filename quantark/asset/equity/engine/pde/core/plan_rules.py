"""Which marches a family's own stages describe (adopt-numba spec A2): the answer of an adapter's ``segment_plan``.

Outside ``core.segment``: the Python march asks it too, before it writes an autocall's rows ahead, and never loads the
compiled route's package.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

__all__ = ["Unsupported", "SegmentPlan", "exact_plan"]

_LIBRARY_SOLVERS = "quantark.asset.equity.engine.pde."


@dataclass(frozen=True)
class Unsupported:
    """Why a march (or a step) cannot run in the segment kernel; the march runs in Python and records it."""
    reason: str


@dataclass(frozen=True)
class SegmentPlan:
    """What an adapter's ``segment_plan`` returns when its plain steps can be handed to a kernel.

    Attributes:
        name: the plan, for provenance.
        bind: ``bind(prepared, states) -> BoundPlan``, called after ``allocate`` and ``terminal``.
        branch_surfaces: the (alive, ki) states a life surface's ``branch`` capture copies on a plain step (the
            plan guarantees nothing runs between the solve and the capture there), or ``None``: no capture.
        value_surface: whether a value-surface request's pre-event columns equal the post columns on a plain step
            (the family captures in ``step_events`` and a plain step has no event).
    """
    name: str
    bind: Callable
    branch_surfaces: Optional[Tuple[str, str]] = None
    value_surface: bool = False


def exact_plan(adapter, adapter_cls, solver_cls, methods: Sequence[str] = ()) -> Optional[Unsupported]:
    """``None`` when ``adapter`` is exactly ``adapter_cls``, its solver is ``solver_cls`` or one of the library's own
    PDE solver subclasses of it, and every solver method in ``methods`` is ``solver_cls``'s own (spec A2), else the
    ``Unsupported`` naming what differs.

    A solver class defined outside ``quantark.asset.equity.engine.pde`` is never planned: it may override a hook the
    stage methods delegate to (``_boundary_rows_v0``, ``_termination_rows``, ``_certain_knock_out_row`` ...), which no
    identity check here sees. The library's own subclasses (the local-vol solvers) are covered by the parity matrix."""
    if type(adapter) is not adapter_cls:
        return Unsupported(f"{type(adapter).__name__}: no segment plan")
    solver_type = type(adapter.solver)
    if not issubclass(solver_type, solver_cls):
        return Unsupported(f"{solver_type.__name__}: not a {solver_cls.__name__}")
    for name in methods:
        if getattr(solver_type, name, None) is not getattr(solver_cls, name):
            return Unsupported(f"{solver_type.__name__}: stage overridden ({name})")
    if solver_type is not solver_cls and not solver_type.__module__.startswith(_LIBRARY_SOLVERS):
        return Unsupported(f"{solver_type.__name__}: a solver subclass outside the library")
    return None
