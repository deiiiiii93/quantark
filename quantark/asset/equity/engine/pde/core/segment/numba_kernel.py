"""The shared optional banded kernel. It reads the ``SegmentInputs`` array contract (``segment.plan``).

Imported lazily by ``driver.march_segmented``. The functions compile on their first call (``@njit(cache=True, fastmath=False)`` as
``grid.mesh_kernels``; the on-disk cache sits in this package's ``__pycache__``, or numba's user-wide cache directory
where the package is read-only).

Per step ``j`` and group ``g`` the kernel solves the Crank-Nicolson system ``core.backends.banded_factor`` builds for
stencil ``set_idx[j]``, ``dt[j]``, ``theta[g, j]`` -- for a SPARSE_LU group too (D8: the same system, solved on its
banded form) -- with the right-hand side ``banded_advance`` builds (the explicit half ``main1 v + lower1 v[i-1] +
upper1 v[i+1]`` in that operand order, then ``_inject`` on the first and last interior rows), then -- where the
group carries an active continuous knock-in interface -- solves its alive columns as ``KnockInInterface.solve``
does (the same right-hand side, interface row and breached rows, each scalar the product it stands for, on the alive
system ``KnockInInterface.system`` builds, eliminated by the same ``dgtsv`` port and kept in its own exact-key slots),
then applies the step's post-solve ops (D6) in order. As ``banded_advance``, the step's own solve then skips the
alive columns.

The solve is a port of reference LAPACK ``dgtsv`` (Gaussian elimination with partial pivoting by row interchange,
its exact order of operations), split into the elimination of the matrix (cached) and its replay on the right-hand
sides; the arithmetic per column is ``dgtsv``'s, so the split moves no bit. Platform LAPACKs compile ``dgtsv`` with
or without fused multiply-adds (Accelerate fuses every ``c - a * b``; a plain reference build fuses none):
``lapack_variant()`` probes the LAPACK scipy links (``core.backends``' own ``gtsv``) once on fixed systems and the
kernel uses the matching arithmetic, so where both factor the same system the kernel is bitwise the default march's
solve. Should neither variant match (``"unmatched"``), the kernel keeps reference ``dgtsv`` arithmetic and is
D5-close to the default march instead of bitwise.

Factorizations live in ``FACTOR_SLOTS`` least-recently-used slots per ``SegmentInputs`` (kept across the kernel calls
of one march), keyed EXACTLY on ``(set_key, dt, theta)`` (spec A5 (i)): where the march cache's ``round(dt, 12)`` key
merges two intervals a ULP apart, explicit NUMBA factors each exactly. The default path passes the first interval
of each rounded key as ``factor_dt`` for the matrix only. Boundary injection and interface rows use the true dt.

Return codes (``segment.plan``): ``0`` success; ``-(g + 1)`` a zero pivot in group ``g`` (``dgtsv``'s ``INFO > 0``;
the driver raises the group backend's error, A9); ``STATUS_UNKNOWN_OP`` an op kind the kernel does not know;
``STATUS_BAD_INPUTS`` inputs that break the array contract (checked once per ``SegmentInputs``, before any write).
"""
from __future__ import annotations

import weakref

import numpy as np
from numba import carray, njit, types
from numba.extending import intrinsic

from ..backends import _GTSV
from . import plan as _plan

__all__ = ["FACTOR_SLOTS", "STATUS_BAD_INPUTS", "STATUS_UNKNOWN_OP", "gtsv_solve", "lapack_matches",
           "lapack_variant", "march_segment_numba"]

#: factorizations kept per march (exact key, LRU): within a daily-KI run dt alternates at the ULP level, so one slot
#: would rebuild every step; four build each distinct factor once (native-PDE study, T4)
FACTOR_SLOTS = 4
#: the kernel's generic failure codes (any nonzero code other than ``-(g + 1)``: ``NumericalError``)
STATUS_UNKNOWN_OP = 1
STATUS_BAD_INPUTS = 2
STATUS_NONFINITE = _plan.STATUS_NONFINITE
STATUS_LCP_FAILED = _plan.STATUS_LCP_FAILED

# op kinds as this module's own constants: a compiled kernel freezes globals, and its on-disk cache is keyed on this
# file alone -- the import-time check below keeps them equal to the plan's
_COPY_RANGE, _FP_CORRECT, _ADD_ZERO, _MAX_COLUMN, _SET_RANGE, _PROJECT_KI, _EXERCISE_LCP = range(7)
if (_COPY_RANGE, _FP_CORRECT, _ADD_ZERO, _MAX_COLUMN, _SET_RANGE, _PROJECT_KI, _EXERCISE_LCP) != (
        _plan.COPY_RANGE, _plan.FP_CORRECT, _plan.ADD_ZERO, _plan.MAX_COLUMN, _plan.SET_RANGE, _plan.PROJECT_KI,
        _plan.EXERCISE_LCP):
    raise ImportError("numba_kernel op codes differ from segment.plan's")    # pragma: no cover


# --- primitives --------------------------------------------------------------------------------------------------------

@intrinsic
def _fma(typingctx, a, b, c):
    """``a * b + c`` rounded once (``llvm.fma.f64``)."""
    sig = types.float64(types.float64, types.float64, types.float64)

    def codegen(context, builder, signature, args):
        return builder.fma(args[0], args[1], args[2])
    return sig, codegen


@njit(cache=True, fastmath=False, inline="always")
def _msub(a, b, c, fused):
    """``c - a * b``: two roundings, or one where the platform's ``dgtsv`` fuses it."""
    if fused:
        return _fma(-a, b, c)
    return c - a * b


@intrinsic
def _f64_ptr(typingctx, addr):
    """uint64 address -> float64* (a surface viewed with ``carray`` from ``SegmentInputs.surf_ptrs``)."""
    sig = types.CPointer(types.float64)(types.uint64)

    def codegen(context, builder, signature, args):
        return builder.inttoptr(args[0], context.get_value_type(types.CPointer(types.float64)))
    return sig, codegen


@njit(cache=True, fastmath=False, inline="always")
def _column(pointers, member, nx, nt, step, fortran):
    if fortran:
        return carray(_f64_ptr(pointers[member]), (nt, nx))[step]
    return carray(_f64_ptr(pointers[member]), (nx, nt))[:, step]


@njit(cache=True, fastmath=False, inline="always")
def _maximum(x, y):
    """``np.maximum``'s scalar rule: a NaN operand gives NaN; a -0.0 / +0.0 tie gives +0.0 (IEEE maximum)."""
    if x != x:
        return x
    if y != y:
        return y
    if x > y:
        return x
    if y > x:
        return y
    if x == 0.0:
        return x + y                       # -0 + +0 = +0, -0 + -0 = -0
    return x


# --- dgtsv ---------------------------------------------------------------------------------------------------------------

@njit(cache=True, fastmath=False)
def _gtsv_factor(dl, d, du, fact, piv, n, fused):
    """Reference ``dgtsv``'s elimination of the matrix alone, in place on ``dl``, ``d``, ``du`` (``dl[i]`` ends as
    the second superdiagonal where rows ``i``, ``i + 1`` were interchanged, else 0); ``fact`` and ``piv`` record what
    the right-hand sides replay. Returns ``dgtsv``'s ``INFO``: 0, or the 1-based row of a zero pivot."""
    for i in range(n - 1):
        if abs(d[i]) >= abs(dl[i]):
            if d[i] != 0.0:                # no row interchange
                f = dl[i] / d[i]
                fact[i] = f
                piv[i] = 0.0
                d[i + 1] = _msub(f, du[i], d[i + 1], fused)
            else:
                return i + 1
            if i < n - 2:
                dl[i] = 0.0
        else:                              # interchange rows i and i + 1
            f = d[i] / dl[i]
            fact[i] = f
            piv[i] = 1.0
            d[i] = dl[i]
            temp = d[i + 1]
            d[i + 1] = _msub(f, temp, du[i], fused)
            if i < n - 2:
                dl[i] = du[i + 1]
                du[i + 1] = -f * dl[i]
            du[i] = temp
    if d[n - 1] == 0.0:
        return n
    return 0


@njit(cache=True, fastmath=False, inline="always")
def _eliminate(factor, pivot, rhs, row, previous, fused):
    current = rhs[row + 1]
    if pivot != 0.0:
        previous, current = current, previous
        rhs[row] = previous
    result = _msub(factor, previous, current, fused)
    rhs[row + 1] = result
    return result


@njit(cache=True, fastmath=False, inline="always")
def _substitute(upper, second, diagonal, rhs, row, near, far, fused):
    value = _msub(upper, near, rhs[row], fused)
    result = _msub(second, far, value, fused) / diagonal
    rhs[row] = result
    return result


@njit(cache=True, fastmath=False)
def _gtsv_apply(fact, piv, diagonal, upper, second, rhs, other, fused):
    """Interleave up to two independent RHS to hide division latency without reciprocal rounding."""
    size = len(rhs)
    previous = rhs[0]
    if other is not None:
        partner = other[0]
    for row in range(size - 1):
        previous = _eliminate(fact[row], piv[row], rhs, row, previous, fused)
        if other is not None:
            partner = _eliminate(fact[row], piv[row], other, row, partner, fused)
    last = previous / diagonal[size - 1]
    rhs[-1] = last
    if other is not None:
        far = partner / diagonal[size - 1]
        other[-1] = far
    if size < 2:
        return
    near = _msub(upper[size - 2], last, rhs[-2], fused) / diagonal[size - 2]
    rhs[-2] = near
    if other is not None:
        close = _msub(upper[size - 2], far, other[-2], fused) / diagonal[size - 2]
        other[-2] = close
    for row in range(size - 3, -1, -1):
        last, near = near, _substitute(upper[row], second[row], diagonal[row], rhs, row, near, last, fused)
        if other is not None:
            far, close = close, _substitute(upper[row], second[row], diagonal[row], other, row, close, far, fused)


@njit(cache=True, fastmath=False)
def _solve_block(fact, piv, diagonal, upper, second, rhs, width, fused):
    for index in range(0, width - 1, 2):
        _gtsv_apply(fact, piv, diagonal, upper, second, rhs[index], rhs[index + 1], fused)
    if width % 2:
        _gtsv_apply(fact, piv, diagonal, upper, second, rhs[width - 1], None, fused)


@njit(cache=True, fastmath=False)
def _gtsv(dl, d, du, x, n, m, fused):
    fact = np.empty(n)
    piv = np.empty(n)
    info = _gtsv_factor(dl, d, du, fact, piv, n, fused)
    if info != 0:
        return info
    _solve_block(fact, piv, d, du, dl, x.reshape(n, m).T, m, fused)
    return 0


def gtsv_solve(dl, d, du, b, *, fused=None):
    """Solve the tridiagonal system (subdiagonal ``dl``, diagonal ``d``, superdiagonal ``du``) for every column of
    ``b`` with the kernel's ``dgtsv`` port; the operands are not overwritten.

    Returns ``(x, info)`` as LAPACK ``gtsv`` (``x`` shaped like ``b``; ``info > 0``: the 1-based row of a zero pivot,
    ``x`` then undefined). ``fused`` defaults to the platform's variant (``lapack_variant``)."""
    d = np.array(d, dtype=np.float64)
    dl = np.array(dl, dtype=np.float64)
    du = np.array(du, dtype=np.float64)
    out = np.array(b, dtype=np.float64, order="C")
    n = d.shape[0]
    if n == 0:
        return out, 0
    m = out.size // n
    if fused is None:
        fused = lapack_variant() == "fused"
    info = _gtsv(dl, d, du, out.reshape(-1), n, m, bool(fused))
    return out, int(info)


# --- the LAPACK the default march links ----------------------------------------------------------------------------------

_VARIANT = None


def _probe_systems():
    rng = np.random.default_rng(20261208)
    for k in range(24):
        n = 3 + 7 * k
        scale = 10.0 if k % 2 == 0 else 0.5            # odd systems interchange rows
        yield (rng.normal(size=n - 1), rng.normal(size=n) * scale, rng.normal(size=n - 1),
               rng.normal(size=(n, 1 + k % 3)))


def _matches(fused) -> bool:
    for dl, d, du, b in _probe_systems():
        want = _GTSV(dl, d, du, b.copy(), False, False, False, True)
        got, info = gtsv_solve(dl, d, du, b, fused=fused)
        if want[4] != 0 or info != 0 or not np.array_equal(got.view(np.uint64), want[3].view(np.uint64)):
            return False
    return True


def lapack_variant() -> str:
    """Which ``dgtsv`` arithmetic reproduces the LAPACK scipy links bit for bit: ``"reference"`` (no fused
    multiply-add), ``"fused"`` (every ``c - a * b`` fused, e.g. Apple Accelerate) or ``"unmatched"`` (the kernel then
    keeps the reference arithmetic). Probed once per process on fixed systems."""
    global _VARIANT
    if _VARIANT is None:
        _VARIANT = ("reference" if _matches(False) else "fused" if _matches(True) else "unmatched")
    return _VARIANT


def lapack_matches() -> bool:
    """Whether the kernel's solve is bitwise the default march's on this platform (``lapack_variant`` matched)."""
    return lapack_variant() != "unmatched"


# --- the segment kernel ------------------------------------------------------------------------------------------------

@njit(cache=True, fastmath=False)
def _factor_slot(scratch, face, key, interval, base_dt, theta, lower, center, upper, stencil, size,
                 nodes, reverse, rows, fused):
    """One pivoted factor cache for both systems. Each slot has a five-value header followed by
    the elimination and, for the ordinary system, the explicit stencil. A negative face is ordinary.
    The actual interval is part of an interface key because only its unmodified rows use base_dt.
    """
    width = 8 if face < 0 else 5
    stride = 5 + width * size
    slots = scratch[1:].reshape(-1, stride)
    scratch[0] += 1.0
    oldest = 0
    for index in range(len(slots)):
        if (slots[index, 0] and slots[index, 1] == face and slots[index, 2] == key
                and slots[index, 3] == interval and slots[index, 4] == theta):
            slots[index, 0] = scratch[0]
            return index
        if slots[index, 0] < slots[oldest, 0]:
            oldest = index
    slot = slots[oldest]
    slot[0] = 0.0
    matrix = slot[5:].reshape(width, size)
    diagonal, above, below = matrix[2], matrix[3], matrix[4]
    implicit = theta * base_dt
    for index in range(size):
        diagonal[index] = 1.0 - implicit * center[stencil, index + 1]
    for index in range(size - 1):
        below[index] = -implicit * lower[stencil, index + 2]
        above[index] = -implicit * upper[stencil, index + 1]
    if face < 0:
        explicit = (1.0 - theta) * base_dt
        for index in range(size):
            matrix[6, index] = 1.0 + explicit * center[stencil, index + 1]
        for index in range(size - 1):
            matrix[5, index] = explicit * lower[stencil, index + 2]
            matrix[7, index] = explicit * upper[stencil, index + 1]
    else:
        live = nodes[face] - 1
        implicit = theta * interval
        diagonal[live] = 1.0 - implicit * rows[face, stencil, 1]
        if reverse[face]:
            if live > 0:
                below[live - 1] = -implicit * rows[face, stencil, 0]
            diagonal[live + 1:] = 1.0
            above[live:] = 0.0
            below[live:] = 0.0
        else:
            if live + 1 < size:
                above[live] = -implicit * rows[face, stencil, 2]
            diagonal[:live] = 1.0
            above[:live] = 0.0
            below[:live] = 0.0
    if _gtsv_factor(below, diagonal, above, matrix[0], matrix[1], size, fused):
        return -1
    slot[1], slot[2], slot[3], slot[4] = face, key, interval, theta
    slot[0] = scratch[0]
    return oldest


@njit(cache=True, fastmath=False)
def _build_rhs(lower, main, upper, old, new, left, right, dt, theta, rhs):
    """Build one explicit half and inject the two Dirichlet rows, in banded_advance order."""
    size = len(rhs)
    rhs[0] = main[0] * old[1]
    for row in range(1, size):
        rhs[row] = main[row] * old[row + 1] + lower[row - 1] * old[row]
    for row in range(size - 1):
        rhs[row] += upper[row] * old[row + 2]
    weight = 1.0 - theta
    rhs[0] += dt * (weight * left * old[0] + theta * left * new[0])
    rhs[-1] += dt * (weight * right * old[-1] + theta * right * new[-1])


@njit(cache=True, fastmath=False)
def _interface_rhs(rhs, old, new, partner_old, partner, node, bracket, weight, reverse, stencil, dt, theta):
    """Overwrite the first live row and the breached identity rows; the other rows are unchanged."""
    lower, center, upper = stencil
    next_node = bracket + 1
    before = (1.0 - weight) * partner_old[bracket] + weight * partner_old[next_node]
    after = (1.0 - weight) * partner[bracket] + weight * partner[next_node]
    barrier = (1.0 - theta) * before + theta * after
    far, close = (lower, upper) if reverse else (upper, lower)
    neighbour = node - 1 if reverse else node + 1
    explicit = (1.0 - theta) * dt
    value = (1.0 + explicit * center) * old[node] + (explicit * far) * old[neighbour] + (dt * close) * barrier
    if neighbour == 0 or neighbour == len(old) - 1:
        value += (theta * dt * far) * new[neighbour]
    rhs[node - 1] = value
    start, stop = (node, len(rhs)) if reverse else (0, node - 1)
    for row in range(start, stop):
        rhs[row] = partner[row + 1]


@njit(cache=True, fastmath=False)
def _solve_columns(matrix, rhs, members, width, pointers, nx, nt, step, fortran, fused):
    _solve_block(matrix[0], matrix[1], matrix[2], matrix[3], matrix[4], rhs, width, fused)
    finite = True
    for index in range(width):
        column = _column(pointers, members[index], nx, nt, step, fortran)
        for row in range(nx - 2):
            column[row + 1] = rhs[index, row]
            finite &= np.isfinite(rhs[index, row])
    return finite


@njit(cache=True, fastmath=False)
def _interpolate(grid, column, point):
    index = min(max(np.searchsorted(grid, point, side="right") - 1, 0), len(grid) - 2)
    gap = grid[index + 1] - grid[index]
    weight = 0.0 if gap == 0.0 else (point - grid[index]) / gap
    return (1.0 - weight) * column[index] + weight * column[index + 1]


@njit(cache=True, fastmath=False)
def _integral(grid, column, start, end, center):
    """The only possible interior knot of a dual cell is its center (grid.events._pl_integral)."""
    left = _interpolate(grid, column, start)
    right = _interpolate(grid, column, end)
    if start < center < end:
        middle = _interpolate(grid, column, center)
        return 0.0 + 0.5 * (center - start) * (left + middle) + 0.5 * (end - center) * (middle + right)
    return 0.0 + 0.5 * (end - start) * (left + right)


@njit(cache=True, fastmath=False)
def _project_ki(grid, barrier, alive, knocked_in, reverse):
    """grid.events.project_event_values, evaluating the straddle before modifying either neighbour."""
    size = len(grid)
    partial = -1
    value = 0.0
    index = np.searchsorted(grid, barrier)
    for node in range(max(0, index - 1), min(size, index + 1)):
        left = grid[0] if node == 0 else 0.5 * (grid[node - 1] + grid[node])
        right = grid[-1] if node == size - 1 else 0.5 * (grid[node] + grid[node + 1])
        if left < barrier < right:
            partial = node
            low, high = (alive, knocked_in) if reverse else (knocked_in, alive)
            value = (_integral(grid, low, left, barrier, grid[node])
                     + _integral(grid, high, barrier, right, grid[node])) / (right - left)
            break
    for node in range(size):
        left = grid[0] if node == 0 else 0.5 * (grid[node - 1] + grid[node])
        fraction = 1.0 if (left >= barrier) == reverse else 0.0
        alive[node] += (knocked_in[node] - alive[node]) * fraction
    if partial >= 0:
        alive[partial] = value


@njit(cache=True, fastmath=False)
def _implicit_row(lower, center, upper, values, index, weight):
    result = (1.0 - weight * center[index + 1]) * values[index]
    if index > 0:
        result -= weight * lower[index + 1] * values[index - 1]
    if index + 1 < values.size:
        result -= weight * upper[index + 1] * values[index + 1]
    return result


@njit(cache=True, fastmath=False)
def _exercise_lcp(values, obstacle, lower, center, upper, weight, tie, fused):
    """Solve min(M V - rhs, V - obstacle) = 0 on the interior by policy iteration.

    Recover rhs from the unconstrained column, including the boundary
    contributions. Each policy imposes identity rows on the exercise set.
    """
    size = values.size
    if not np.any(values < obstacle - tie):
        return 0
    active = values < obstacle
    rhs = np.empty(size)
    for index in range(size):
        rhs[index] = _implicit_row(lower, center, upper, values, index, weight)
    below, diagonal, above = np.empty((3, size))
    solution = np.empty(size)
    for iteration in range(size + 2):
        for index in range(size):
            implicit = 0.0 if active[index] else weight
            diagonal[index] = 1.0 - implicit * center[index + 1]
            if index:
                below[index - 1] = -implicit * lower[index + 1]
            above[index] = -implicit * upper[index + 1]
            solution[index] = obstacle[index] if active[index] else rhs[index]
        if _gtsv(below, diagonal, above, solution, size, 1, fused):
            return STATUS_LCP_FAILED
        for index in range(size):
            values[index] = obstacle[index] if active[index] else solution[index]
        changed = False
        for index in range(size):
            residual = _implicit_row(lower, center, upper, values, index, weight) - rhs[index]
            gap = residual - (values[index] - obstacle[index])
            if not np.isfinite(gap):
                return STATUS_NONFINITE
            if abs(gap) > tie and (gap > 0.0) != active[index]:
                active[index] = gap > 0.0
                changed = True
        if not changed:
            return 0
    return STATUS_LCP_FAILED


@njit(cache=True, fastmath=False)
def _march(surf_ptrs, nx, nt, group_offsets, group_members, coef_l, coef_c, coef_u, set_idx, set_key, dt, theta,
           op_offsets, op_kind, op_dst, op_src, op_lo, op_hi, op_row, op_val, ops_rows, ki_group, ki_mode, ki_g,
           ki_bracket, ki_w, ki_reverse, ki_row, ki_active, ki_pair_offsets, ki_alive, ki_ki, fortran, factor_dt,
           scratch, iscratch, fused, j_hi, j_lo):
    """Advance independent states together, then their alive partners, reusing one scratch block."""
    size = nx - 2
    rhs = np.empty((len(group_members), size))
    members = np.empty_like(group_members)
    stride = 5 + 8 * size
    slots = scratch[1:]
    for j in range(j_hi, j_lo - 1, -1):
        stencil = set_idx[j]
        interval = dt[j]
        base_dt = factor_dt[j]
        left, right = coef_l[stencil, 1], coef_u[stencil, nx - 2]
        for group in range(len(group_offsets) - 1):
            start, end = group_offsets[group], group_offsets[group + 1]
            if start == end:
                continue
            weight = theta[group, j]
            key = set_key[stencil]
            slot = _factor_slot(scratch, -1, key, base_dt, base_dt, weight, coef_l, coef_c, coef_u,
                                stencil, size, ki_g, ki_reverse, ki_row, fused)
            if slot < 0:
                return -(group + 1)
            matrix = slots[slot * stride + 5:(slot + 1) * stride].reshape(8, size)
            face = ki_group[group]
            first = last = 0
            if face >= 0 and ki_active[face, j]:
                first, last = ki_pair_offsets[face], ki_pair_offsets[face + 1]
            width = 0
            for index in range(start, end):
                paired = False
                for pair in range(first, last):
                    if ki_alive[pair] == index - start:
                        paired = True
                        break
                if paired:
                    continue
                member = group_members[index]
                old = _column(surf_ptrs, member, nx, nt, j + 1, fortran)
                new = _column(surf_ptrs, member, nx, nt, j, fortran)
                _build_rhs(matrix[5], matrix[6], matrix[7], old, new, left, right, interval, weight, rhs[width])
                members[width] = member
                width += 1
            if not _solve_columns(matrix, rhs, members, width, surf_ptrs, nx, nt, j, fortran, fused):
                return STATUS_NONFINITE
            if first == last:
                continue
            if ki_mode[face] == 1:
                row = ki_row[face, stencil]
                slot = _factor_slot(iscratch, face, key, interval, base_dt, weight, coef_l, coef_c, coef_u,
                                    stencil, size, ki_g, ki_reverse, ki_row, fused)
                if slot < 0:
                    return -(group + 1)
                offset = 6 + slot * (5 + 5 * size)
                alive_matrix = iscratch[offset:offset + 5 * size].reshape(5, size)
            for pair in range(first, last):
                member = group_members[start + ki_alive[pair]]
                other = group_members[start + ki_ki[pair]]
                new = _column(surf_ptrs, member, nx, nt, j, fortran)
                partner = _column(surf_ptrs, other, nx, nt, j, fortran)
                if ki_mode[face] == 2:
                    for index in range(1, nx - 1):
                        new[index] = partner[index]
                    continue
                old = _column(surf_ptrs, member, nx, nt, j + 1, fortran)
                partner_old = _column(surf_ptrs, other, nx, nt, j + 1, fortran)
                members[pair - first] = member
                work = rhs[pair - first]
                _build_rhs(matrix[5], matrix[6], matrix[7], old, new, left, right, interval, weight, work)
                _interface_rhs(work, old, new, partner_old, partner, ki_g[face], ki_bracket[face], ki_w[face],
                               ki_reverse[face] != 0, row, interval, weight)
            if ki_mode[face] == 1:
                if not _solve_columns(alive_matrix, rhs, members, last - first, surf_ptrs, nx, nt, j, fortran, fused):
                    return STATUS_NONFINITE
        for q in range(op_offsets[j], op_offsets[j + 1]):
            kind = op_kind[q]
            target = _column(surf_ptrs, op_dst[q], nx, nt, j, fortran)
            if kind == _COPY_RANGE:
                source = _column(surf_ptrs, op_src[q], nx, nt, j, fortran)
                for r in range(max(op_lo[q], 0), min(op_hi[q], nx)):
                    target[r] = source[r]
            elif kind == _PROJECT_KI:
                source = _column(surf_ptrs, op_src[q], nx, nt, j, fortran)
                _project_ki(ops_rows[op_row[q]], op_val[q], target, source, op_hi[q] != 0)
            elif kind == _FP_CORRECT:
                source = _column(surf_ptrs, op_src[q], nx, nt, j, fortran)
                ks = op_lo[q]
                lam = (source[ks] - target[ks]) / op_val[q]
                for r in range(nx):
                    target[r] = target[r] + ops_rows[op_row[q], r] * lam
            elif kind == _ADD_ZERO:
                for r in range(nx):
                    target[r] = target[r] + 0.0
            elif kind == _EXERCISE_LCP or kind == _MAX_COLUMN:
                if kind == _EXERCISE_LCP:
                    status = _exercise_lcp(target[1:-1], ops_rows[op_row[q], 1:-1], coef_l[stencil],
                                           coef_c[stencil], coef_u[stencil], interval * theta[0, j], op_val[q], fused)
                    if status:
                        return status
                for r in range(nx):
                    target[r] = _maximum(target[r], ops_rows[op_row[q], r])
            elif kind == _SET_RANGE:
                val = op_val[q]
                for r in range(max(op_lo[q], 0), min(op_hi[q], nx)):
                    target[r] = val
            else:
                return STATUS_UNKNOWN_OP
    return 0


# --- the Python entry ------------------------------------------------------------------------------------------------

#: per ``SegmentInputs`` (one march): its kernel arguments and the factorization slots, kept across its kernel calls
_SCRATCH: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _valid(inp) -> bool:
    """The array contract the compiled kernel relies on (it does no bounds checks): checked once per inputs."""
    nx, nt = int(inp.n_x), int(inp.n_t)
    T = nt - 1
    S = len(inp.surfaces)
    if nx < 3 or T < 1 or inp.surf_ptrs.shape != (S,):
        return False
    if inp.factor_dt is not None and inp.factor_dt.shape != (T,):
        return False
    if not (all(arr.flags.f_contiguous for arr in inp.surfaces) or all(arr.flags.c_contiguous for arr in inp.surfaces)):
        return False
    for s, a in enumerate(inp.surfaces):
        if not (isinstance(a, np.ndarray) and a.dtype == np.float64 and a.flags.writeable and a.shape == (nx, nt)
                and a.ctypes.data == int(inp.surf_ptrs[s])):
            return False
    G = len(inp.group_offsets) - 1
    K = inp.coef_l.shape[0]
    R = inp.ops_rows.shape[0]
    members, kinds = inp.group_members, inp.op_kind
    ok = (G >= 0 and inp.group_offsets[0] == 0 and np.all(np.diff(inp.group_offsets) >= 0)
          and inp.group_offsets[-1] == members.size and (members.size == 0 or (members.min() >= 0 and members.max() < S))
          and inp.coef_l.shape == inp.coef_c.shape == inp.coef_u.shape == (K, nx) and inp.set_key.shape == (K,)
          and inp.set_idx.shape == (T,) and inp.dt.shape == (T,) and inp.theta.shape == (G, T)
          and (G == 0 or (inp.set_idx.min() >= 0 and inp.set_idx.max() < K))
          and inp.op_offsets.shape == (T + 1,) and inp.op_offsets[0] == 0 and np.all(np.diff(inp.op_offsets) >= 0)
          and inp.op_offsets[-1] == kinds.size and inp.ops_rows.shape == (R, nx))
    if not ok:
        return False
    if kinds.size:
        dst, src = inp.op_dst, inp.op_src
        if dst.min() < 0 or dst.max() >= S:
            return False
        reads = (kinds == _COPY_RANGE) | (kinds == _FP_CORRECT) | (kinds == _PROJECT_KI)
        if reads.any() and (src[reads].min() < 0 or src[reads].max() >= S):
            return False
        exercise = kinds == _EXERCISE_LCP
        if exercise.any() and (G != 1 or members.size != 1 or np.any(dst[exercise] != members[0])):
            return False
        rows = (kinds == _FP_CORRECT) | (kinds == _MAX_COLUMN) | (kinds == _PROJECT_KI) | exercise
        if rows.any() and (inp.op_row[rows].min() < 0 or inp.op_row[rows].max() >= R):
            return False
        fp = kinds == _FP_CORRECT
        if fp.any() and (inp.op_lo[fp].min() < 0 or inp.op_lo[fp].max() >= nx):
            return False
    return _valid_interfaces(inp, _interface_inputs(inp), G, K, T)


def _valid_interfaces(inp, ki, G, K, T) -> bool:
    """The ``ki_*`` part of the array contract: one interface per group, on a banded multi-column group (Python
    raises otherwise), its pair columns inside the group and all distinct (the kernel re-solves the pairs in place,
    one after another), an interface node and bracket inside the mesh."""
    for name, dtype in _KI_DTYPES.items():
        a = ki[name]
        if not (isinstance(a, np.ndarray) and a.dtype == dtype and a.flags.c_contiguous):
            return False
    mode = ki["ki_mode"]
    Q = mode.shape[0]
    group, offsets = ki["ki_group"], ki["ki_pair_offsets"]
    if not (group.shape == (G,) and np.all((group >= -1) & (group < Q))
            and all(ki[n].shape == (Q,) for n in ("ki_g", "ki_bracket", "ki_w", "ki_reverse"))
            and ki["ki_row"].shape == (Q, K, 3) and ki["ki_active"].shape == (Q, T) and offsets.shape == (Q + 1,)
            and offsets[0] == 0 and np.all(np.diff(offsets) >= 0) and offsets[-1] == ki["ki_alive"].size
            and ki["ki_ki"].shape == ki["ki_alive"].shape):
        return False
    owner = np.full(Q, -1, dtype=np.int64)
    for g in range(G):
        if group[g] >= 0:
            if owner[group[g]] >= 0:
                return False
            owner[group[g]] = g
    nx = int(inp.n_x)
    for q in range(Q):
        g = owner[q]
        if g < 0 or mode[q] not in (1, 2) or inp.group_lu[g] or inp.group_one_d[g]:
            return False
        width = inp.group_offsets[g + 1] - inp.group_offsets[g]
        cols = np.concatenate((ki["ki_alive"][offsets[q]:offsets[q + 1]], ki["ki_ki"][offsets[q]:offsets[q + 1]]))
        if cols.size and (cols.min() < 0 or cols.max() >= width or np.unique(cols).size != cols.size):
            return False
        if mode[q] == 1 and not (1 <= ki["ki_g"][q] <= nx - 2 and 0 <= ki["ki_bracket"][q] <= nx - 2):
            return False
    return True


def march_segment_numba(inp, j_hi: int, j_lo: int) -> int:
    """Advance steps ``j_hi, j_hi - 1, ..., j_lo`` (descending, each a plain step) in place; the return code of the
    module docstring. The Dirichlet rows of every column are already written; column ``j_hi + 1`` holds the known
    values."""
    if j_hi < j_lo:
        return 0
    args = _SCRATCH.get(inp)
    if args is None:
        if not _valid(inp):
            return STATUS_BAD_INPUTS
        # read-only views of every input array: one compiled signature whichever arrays a march hands over (the
        # layout's dt is read-only), and the kernel never writes them (the surfaces are reached through surf_ptrs)
        ki = _interface_inputs(inp)
        Q = ki["ki_mode"].shape[0]
        args = (tuple(_readonly(getattr(inp, name)) for name in _ARRAYS)
                + tuple(_readonly(ki[name]) for name in _KI_ARRAYS)
                + (all(arr.flags.f_contiguous for arr in inp.surfaces),
                   _readonly(inp.dt if inp.factor_dt is None else inp.factor_dt),
                   np.zeros(1 + FACTOR_SLOTS * (5 + 8 * (inp.n_x - 2))),
                   np.zeros(1 + FACTOR_SLOTS * max(Q, 1) * (5 + 5 * (inp.n_x - 2))), lapack_variant() == "fused"))
        _SCRATCH[inp] = args
    if not (0 <= j_lo <= j_hi < inp.n_t - 1):
        return STATUS_BAD_INPUTS
    return int(_march(args[0], inp.n_x, inp.n_t, *args[1:], j_hi, j_lo))


_KI_ARRAYS = ("ki_group", "ki_mode", "ki_g", "ki_bracket", "ki_w", "ki_reverse", "ki_row", "ki_active",
              "ki_pair_offsets", "ki_alive", "ki_ki")
_KI_DTYPES = dict(ki_group=np.int64, ki_mode=np.int64, ki_g=np.int64, ki_bracket=np.int64, ki_w=np.float64,
                  ki_reverse=np.uint8, ki_row=np.float64, ki_active=np.uint8, ki_pair_offsets=np.int64,
                  ki_alive=np.int64, ki_ki=np.int64)


def _interface_inputs(inp) -> dict:
    """The ``ki_*`` arrays of ``inp`` (``segment.plan.interface_arrays``), or the empty set where it has none."""
    if inp.ki_group is not None:
        return {name: getattr(inp, name) for name in _KI_ARRAYS}
    G, K, T = len(inp.group_offsets) - 1, inp.coef_l.shape[0], inp.n_t - 1
    empty = {name: np.zeros(0, dtype=dtype) for name, dtype in _KI_DTYPES.items()}
    empty.update(ki_group=np.full(G, -1, dtype=np.int64), ki_row=np.zeros((0, K, 3)),
                 ki_active=np.zeros((0, T), dtype=np.uint8), ki_pair_offsets=np.zeros(1, dtype=np.int64))
    return empty


_ARRAYS = ("surf_ptrs", "group_offsets", "group_members", "coef_l", "coef_c", "coef_u", "set_idx", "set_key", "dt",
           "theta", "op_offsets", "op_kind", "op_dst", "op_src", "op_lo", "op_hi", "op_row", "op_val", "ops_rows")


def _readonly(a):
    view = a.view()
    view.flags.writeable = False
    return view
