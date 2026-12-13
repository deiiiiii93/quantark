"""The NumPy reference segment kernel (adopt-numba spec D13, A5): the test oracle of every plan and of the native
kernel. Internal, not a public backend.

It advances each group with the march's own ``banded_advance`` -- the march's ``FactorizationCache`` (``factor()``,
key ``round(dt, 12)``, first build wins) and the step's own ``dt`` -- then applies the step's post-solve ops in
order. On a route whose groups are banded it is therefore bitwise the Python march (spec AC4). A SPARSE_LU group
is solved on the same banded system (D8), so a sparse-LU route is D5-close to the Python march, not bitwise; a
singular system there raises the ``NumericalError`` the group's own backend raises (A9).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import LinAlgError

from quantark.util.exceptions import NumericalError

from ..backends import banded_advance
from ..groups import GroupState
from .plan import (ADD_ZERO, COPY_RANGE, EXERCISE_LCP, FP_CORRECT, MAX_COLUMN, PROJECT_KI, SET_RANGE, SPARSE_LU_SINGULAR,
                   SegmentInputs)

__all__ = ["march_segment_reference"]


def march_segment_reference(inp: SegmentInputs, j_hi: int, j_lo: int) -> int:
    """Advance steps ``j_hi, j_hi - 1, ..., j_lo`` (descending, each a plain step) in place. Returns 0.

    The Dirichlet rows of every column are already written; column ``j_hi + 1`` holds the known values."""
    surf, off, mem = inp.surfaces, inp.group_offsets, inp.group_members
    n_x = inp.n_x
    for j in range(j_hi, j_lo - 1, -1):
        s, dt = inp.step_sets[j], inp.dt[j]
        for g, group in enumerate(inp.groups):
            members = mem[off[g]:off[g + 1]]
            if len(members) == 1:
                a = surf[members[0]]
                v_next = a[:, j + 1:j + 2]
                lower, upper = a[0:1, j].copy(), a[-1:, j].copy()
            else:
                v_next = np.empty((n_x, len(members)))
                lower, upper = np.empty(len(members)), np.empty(len(members))
                for c, i in enumerate(members):
                    a = surf[i]
                    v_next[:, c] = a[:, j + 1]
                    lower[c], upper[c] = a[0, j], a[-1, j]
            try:
                out = banded_advance(GroupState(group, v_next, j), s, dt, float(inp.theta[g, j]), (lower, upper))
            except LinAlgError:
                if inp.group_lu[g]:
                    raise NumericalError(SPARSE_LU_SINGULAR) from None
                raise
            for c, i in enumerate(members):
                surf[i][1:-1, j] = out[:, c]
        for q in range(inp.op_offsets[j], inp.op_offsets[j + 1]):
            kind, a = inp.op_kind[q], surf[inp.op_dst[q]]
            if kind == COPY_RANGE:
                lo, hi = inp.op_lo[q], inp.op_hi[q]
                a[lo:hi, j] = surf[inp.op_src[q]][lo:hi, j]
            elif kind == PROJECT_KI:
                from ...grid.events import project_event_values
                a[:, j] = project_event_values(inp.ops_rows[inp.op_row[q]], inp.op_val[q], a[:, j],
                                               surf[inp.op_src[q]][:, j], bool(inp.op_hi[q]))
            elif kind == FP_CORRECT:
                k = inp.op_lo[q]
                lam = (surf[inp.op_src[q]][k, j] - a[k, j]) / inp.op_val[q]
                a[:, j] += inp.ops_rows[inp.op_row[q]] * lam
            elif kind == ADD_ZERO:
                a[:, j] += 0.0
            elif kind in (EXERCISE_LCP, MAX_COLUMN):
                obstacle = inp.ops_rows[inp.op_row[q]]
                if kind == EXERCISE_LCP and (a[1:-1, j] < obstacle[1:-1] - inp.op_val[q]).any():
                    from ..adapters.american import AmericanAdapter, _StepMatrix

                    matrix = _StepMatrix(s.l, s.c, s.u, dt, inp.theta[0, j], reverse=False, brennan_start=False)
                    AmericanAdapter.solve_obstacle(matrix, a[1:-1, j], obstacle[1:-1], inp.op_val[q], False, j)
                a[:, j] = np.maximum(a[:, j], obstacle)
            elif kind == SET_RANGE:
                a[inp.op_lo[q]:inp.op_hi[q], j] = inp.op_val[q]
            else:
                raise ValueError(f"unknown segment op kind {kind}")
    return 0
