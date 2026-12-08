"""The numba segment kernel (adopt-numba spec D8, D12, A5 (i), A9): what ``march_segmented`` runs on a march whose
backend resolved ``PDEMarchBackend.NUMBA``. It reads the ``SegmentInputs`` array contract (``segment.plan``'s module
docstring) and nothing else.

Imported only by a NUMBA march (``driver.march_segmented`` imports it lazily): neither the PYTHON march nor the
package import loads numba. The functions compile on their first call (``@njit(cache=True, fastmath=False)`` as
``grid.mesh_kernels``; the on-disk cache sits in this package's ``__pycache__``, or numba's user-wide cache directory
where the package is read-only).

Per step ``j`` and group ``g`` the kernel solves the Crank-Nicolson system ``core.backends.banded_factor`` builds for
stencil ``set_idx[j]``, ``dt[j]``, ``theta[g, j]`` -- for a SPARSE_LU group too (D8: the same system, solved on its
banded form) -- with the right-hand side ``banded_advance`` builds (the explicit half ``main1 v + lower1 v[i-1] +
upper1 v[i+1]`` in that operand order, then ``_inject`` on the first and last interior rows), then applies the step's
post-solve ops (D6) in order.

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
merges two intervals a ULP apart, the kernel factors each exactly, so the march is D5-close there, not bitwise.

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

# op kinds as this module's own constants: a compiled kernel freezes globals, and its on-disk cache is keyed on this
# file alone -- the import-time check below keeps them equal to the plan's
_COPY_RANGE, _FP_CORRECT, _ADD_ZERO, _MAX_COLUMN, _SET_RANGE = 0, 1, 2, 3, 4
if (_COPY_RANGE, _FP_CORRECT, _ADD_ZERO, _MAX_COLUMN, _SET_RANGE) != (
        _plan.COPY_RANGE, _plan.FP_CORRECT, _plan.ADD_ZERO, _plan.MAX_COLUMN, _plan.SET_RANGE):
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
def _surface(surf_ptrs, s, nx, nt):
    return carray(_f64_ptr(surf_ptrs[s]), (nx, nt))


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


@njit(cache=True, fastmath=False)
def _gtsv_apply(fact, piv, d, du, dl, x, n, m, fused):
    """``dgtsv``'s elimination and back substitution of the ``m`` right-hand sides in row-major ``x[n m]``, from the
    factored ``d``, ``du``, ``dl`` and the ``fact`` / ``piv`` record of ``_gtsv_factor``."""
    for i in range(n - 1):
        f = fact[i]
        o = i * m
        if piv[i] == 0.0:
            for k in range(m):
                x[o + m + k] = _msub(f, x[o + k], x[o + m + k], fused)
        else:
            for k in range(m):
                temp = x[o + k]
                x[o + k] = x[o + m + k]
                x[o + m + k] = _msub(f, x[o + m + k], temp, fused)
    o = (n - 1) * m
    dn = d[n - 1]
    for k in range(m):
        x[o + k] = x[o + k] / dn
    if n > 1:
        o = (n - 2) * m
        du2 = du[n - 2]
        d2 = d[n - 2]
        for k in range(m):
            x[o + k] = _msub(du2, x[o + m + k], x[o + k], fused) / d2
    for i in range(n - 3, -1, -1):
        o = i * m
        dui = du[i]
        dli = dl[i]
        di = d[i]
        for k in range(m):
            x[o + k] = _msub(dli, x[o + 2 * m + k], _msub(dui, x[o + m + k], x[o + k], fused), fused) / di


@njit(cache=True, fastmath=False)
def _gtsv(dl, d, du, x, n, m, fused):
    fact = np.empty(n)
    piv = np.empty(n)
    info = _gtsv_factor(dl, d, du, fact, piv, n, fused)
    if info != 0:
        return info
    _gtsv_apply(fact, piv, d, du, dl, x, n, m, fused)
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
def _factor_slot(slots, clock, key, dtj, th, coef_l, coef_c, coef_u, st, n, fused):
    """The slot holding the factorization of ``(key, dtj, th)`` (exact), built into an empty or the least recently
    used slot on a miss; -1 on a zero pivot. Slot: ``[stamp, key, dt, theta, fact, piv, d, du, dl, lower1, main1,
    upper1]`` (each array ``n`` long)."""
    ln = 4 + 8 * n
    fkey = float(key)
    for r in range(FACTOR_SLOTS):
        o = r * ln
        if slots[o] > 0.0 and slots[o + 1] == fkey and slots[o + 2] == dtj and slots[o + 3] == th:
            clock[0] += 1.0
            slots[o] = clock[0]
            return r
    q = 0
    for r in range(1, FACTOR_SLOTS):
        if slots[r * ln] < slots[q * ln]:
            q = r
    o = q * ln
    slots[o] = 0.0                         # empty until the elimination succeeds
    b = o + 4
    fact = slots[b:b + n]
    piv = slots[b + n:b + 2 * n]
    d = slots[b + 2 * n:b + 3 * n]
    du = slots[b + 3 * n:b + 4 * n]
    dl = slots[b + 4 * n:b + 5 * n]
    lw1 = slots[b + 5 * n:b + 6 * n]
    mn1 = slots[b + 6 * n:b + 7 * n]
    up1 = slots[b + 7 * n:b + 8 * n]
    # banded_factor: lower = -theta*dt*l[2:-1]; main = 1 - theta*dt*c[1:-1]; upper = -theta*dt*u[1:-2]; the
    # explicit half lower1 = (1-theta)*dt*l[2:-1]; main1 = 1 + (1-theta)*dt*c[1:-1]; upper1 = (1-theta)*dt*u[1:-2]
    ntd = -th * dtj
    td = th * dtj
    wd = (1.0 - th) * dtj
    for i in range(n):
        d[i] = 1.0 - td * coef_c[st, i + 1]
        mn1[i] = 1.0 + wd * coef_c[st, i + 1]
    for i in range(n - 1):
        dl[i] = ntd * coef_l[st, i + 2]
        du[i] = ntd * coef_u[st, i + 1]
        lw1[i] = wd * coef_l[st, i + 2]
        up1[i] = wd * coef_u[st, i + 1]
    if _gtsv_factor(dl, d, du, fact, piv, n, fused) != 0:
        return -1
    slots[o + 1] = fkey
    slots[o + 2] = dtj
    slots[o + 3] = th
    clock[0] += 1.0
    slots[o] = clock[0]
    return q


@njit(cache=True, fastmath=False)
def _build_rhs(lw1, mn1, up1, v, lo, up, l1, u2, dt, theta, r, n, m):
    """``banded_advance``'s right-hand side on row-major ``v[(n + 2) m]`` -> ``r[n m]``: ``main1 v[i] + lower1
    v[i - 1] + upper1 v[i + 1]`` (that order), then ``_inject`` on the first and last interior rows."""
    for i in range(n):
        o = i * m
        vo = (i + 1) * m
        mi = mn1[i]
        for k in range(m):
            r[o + k] = mi * v[vo + k]
        if i >= 1:
            li = lw1[i - 1]
            for k in range(m):
                r[o + k] += li * v[vo - m + k]
        if i <= n - 2:
            ui = up1[i]
            for k in range(m):
                r[o + k] += ui * v[vo + m + k]
    w1 = 1.0 - theta
    hi = (n + 1) * m
    last = (n - 1) * m
    for k in range(m):
        r[k] += dt * (w1 * l1 * v[k] + theta * l1 * lo[k])
        r[last + k] += dt * (w1 * u2 * v[hi + k] + theta * u2 * up[k])


@njit(cache=True, fastmath=False)
def _march(surf_ptrs, nx, nt, group_offsets, group_members, coef_l, coef_c, coef_u, set_idx, set_key, dt, theta,
           op_offsets, op_kind, op_dst, op_src, op_lo, op_hi, op_row, op_val, ops_rows, scratch, fused, j_hi, j_lo):
    """Steps ``j_hi, j_hi - 1, ..., j_lo`` in place: per step every group's solve, then the step's ops."""
    n = nx - 2
    n_groups = group_offsets.shape[0] - 1
    mmax = 1
    for g in range(n_groups):
        mmax = max(mmax, group_offsets[g + 1] - group_offsets[g])
    ln = 4 + 8 * n
    clock = scratch[0:1]                   # LRU clock: a slot's stamp is the clock at its last use (0 = empty)
    slots = scratch[1:1 + FACTOR_SLOTS * ln]
    vbuf = np.empty(nx * mmax)
    xbuf = np.empty(n * mmax)
    lo = np.empty(mmax)
    up = np.empty(mmax)
    for j in range(j_hi, j_lo - 1, -1):
        st = set_idx[j]
        dtj = dt[j]
        for g in range(n_groups):
            k0 = group_offsets[g]
            m = group_offsets[g + 1] - k0
            if m == 0:
                continue
            th = theta[g, j]
            q = _factor_slot(slots, clock, set_key[st], dtj, th, coef_l, coef_c, coef_u, st, n, fused)
            if q < 0:
                return -(g + 1)
            f = q * ln + 4
            for k in range(m):
                v = _surface(surf_ptrs, group_members[k0 + k], nx, nt)
                for r in range(nx):
                    vbuf[r * m + k] = v[r, j + 1]
                lo[k] = v[0, j]
                up[k] = v[nx - 1, j]
            _build_rhs(slots[f + 5 * n:f + 6 * n], slots[f + 6 * n:f + 7 * n], slots[f + 7 * n:f + 8 * n], vbuf,
                       lo, up, coef_l[st, 1], coef_u[st, nx - 2], dtj, th, xbuf, n, m)
            _gtsv_apply(slots[f:f + n], slots[f + n:f + 2 * n], slots[f + 2 * n:f + 3 * n],
                        slots[f + 3 * n:f + 4 * n], slots[f + 4 * n:f + 5 * n], xbuf, n, m, fused)
            for k in range(m):
                v = _surface(surf_ptrs, group_members[k0 + k], nx, nt)
                for i in range(n):
                    v[i + 1, j] = xbuf[i * m + k]
        for q in range(op_offsets[j], op_offsets[j + 1]):
            kind = op_kind[q]
            a = _surface(surf_ptrs, op_dst[q], nx, nt)
            if kind == _COPY_RANGE:
                b = _surface(surf_ptrs, op_src[q], nx, nt)
                for r in range(max(op_lo[q], 0), min(op_hi[q], nx)):
                    a[r, j] = b[r, j]
            elif kind == _FP_CORRECT:
                b = _surface(surf_ptrs, op_src[q], nx, nt)
                ks = op_lo[q]
                lam = (b[ks, j] - a[ks, j]) / op_val[q]        # once, before any row
                row = op_row[q]
                for r in range(nx):
                    a[r, j] = a[r, j] + ops_rows[row, r] * lam
            elif kind == _ADD_ZERO:
                for r in range(nx):
                    a[r, j] = a[r, j] + 0.0
            elif kind == _MAX_COLUMN:
                row = op_row[q]
                for r in range(nx):
                    a[r, j] = _maximum(a[r, j], ops_rows[row, r])
            elif kind == _SET_RANGE:
                val = op_val[q]
                for r in range(max(op_lo[q], 0), min(op_hi[q], nx)):
                    a[r, j] = val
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
    for s, a in enumerate(inp.surfaces):
        if not (isinstance(a, np.ndarray) and a.dtype == np.float64 and a.flags.c_contiguous and a.shape == (nx, nt)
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
        reads = (kinds == _COPY_RANGE) | (kinds == _FP_CORRECT)
        if reads.any() and (src[reads].min() < 0 or src[reads].max() >= S):
            return False
        rows = (kinds == _FP_CORRECT) | (kinds == _MAX_COLUMN)
        if rows.any() and (inp.op_row[rows].min() < 0 or inp.op_row[rows].max() >= R):
            return False
        fp = kinds == _FP_CORRECT
        if fp.any() and (inp.op_lo[fp].min() < 0 or inp.op_lo[fp].max() >= nx):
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
        args = tuple(_readonly(getattr(inp, name)) for name in _ARRAYS) + (
            np.zeros(1 + FACTOR_SLOTS * (4 + 8 * (inp.n_x - 2))), lapack_variant() == "fused")
        _SCRATCH[inp] = args
    if not (0 <= j_lo <= j_hi < inp.n_t - 1):
        return STATUS_BAD_INPUTS
    (surf_ptrs, group_offsets, group_members, coef_l, coef_c, coef_u, set_idx, set_key, dt, theta, op_offsets,
     op_kind, op_dst, op_src, op_lo, op_hi, op_row, op_val, ops_rows, scratch, fused) = args
    return int(_march(surf_ptrs, inp.n_x, inp.n_t, group_offsets, group_members, coef_l, coef_c, coef_u, set_idx,
                      set_key, dt, theta, op_offsets, op_kind, op_dst, op_src, op_lo, op_hi, op_row, op_val,
                      ops_rows, scratch, fused, j_hi, j_lo))


_ARRAYS = ("surf_ptrs", "group_offsets", "group_members", "coef_l", "coef_c", "coef_u", "set_idx", "set_key", "dt",
           "theta", "op_offsets", "op_kind", "op_dst", "op_src", "op_lo", "op_hi", "op_row", "op_val", "ops_rows")


def _readonly(a):
    view = a.view()
    view.flags.writeable = False
    return view
