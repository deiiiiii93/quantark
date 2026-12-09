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
def _interface_slot(islots, clock, qi, key, dtj, th, coef_l, coef_c, coef_u, st, n, i, reverse, l2, c2, u2, fused):
    """The slot holding the elimination of interface ``qi``'s alive system at ``(key, dtj, th)`` (exact), built on
    a miss into an empty or the least recently used slot; -1 on a zero pivot. Slot: ``[stamp, qi, key, dt, theta,
    fact, piv, d, du, dl]``.

    The system is ``KnockInInterface.system``'s: the step's own banded entries (``_factor_slot``'s products), the
    interface row ``i`` (``1 - (theta dt) c2``; ``(-theta dt) u2`` on its far side, reverse ``(-theta dt) l2``; no
    coupling across the barrier) and identity rows on the breached side with their couplings zeroed."""
    ln = 5 + 5 * n
    count = islots.shape[0] // ln
    fq = float(qi)
    fkey = float(key)
    for r in range(count):
        o = r * ln
        if (islots[o] > 0.0 and islots[o + 1] == fq and islots[o + 2] == fkey and islots[o + 3] == dtj
                and islots[o + 4] == th):
            clock[0] += 1.0
            islots[o] = clock[0]
            return r
    q = 0
    for r in range(1, count):
        if islots[r * ln] < islots[q * ln]:
            q = r
    o = q * ln
    islots[o] = 0.0
    b = o + 5
    fact = islots[b:b + n]
    piv = islots[b + n:b + 2 * n]
    d = islots[b + 2 * n:b + 3 * n]
    du = islots[b + 3 * n:b + 4 * n]
    dl = islots[b + 4 * n:b + 5 * n]
    ntd = -th * dtj
    td = th * dtj
    for r in range(n):
        d[r] = 1.0 - td * coef_c[st, r + 1]
    for r in range(n - 1):
        dl[r] = ntd * coef_l[st, r + 2]
        du[r] = ntd * coef_u[st, r + 1]
    d[i] = 1.0 - td * c2
    if reverse:
        if i >= 1:
            dl[i - 1] = ntd * l2
        for r in range(i, n - 1):          # the interface row's coupling across the barrier, the breached rows'
            du[r] = 0.0
            dl[r] = 0.0
        for r in range(i + 1, n):
            d[r] = 1.0
    else:
        if i + 1 < n:
            du[i] = ntd * u2
        for r in range(0, i):
            du[r] = 0.0
            dl[r] = 0.0
            d[r] = 1.0
    if _gtsv_factor(dl, d, du, fact, piv, n, fused) != 0:
        return -1
    islots[o + 1] = fq
    islots[o + 2] = fkey
    islots[o + 3] = dtj
    islots[o + 4] = th
    clock[0] += 1.0
    islots[o] = clock[0]
    return q


@njit(cache=True, fastmath=False)
def _interface_column(a, kc, j, nx, n, gnode, k0, w, reverse, l2, c2, u2, lw1, mn1, up1, l1, ub, dtj, th, f, islots,
                      vcol, lo1, up1b, r, fused):
    """``KnockInInterface.solve`` for one (alive ``a``, knocked-in ``kc``) pair at step ``j`` (interface mode):
    the alive column's right-hand side as the step's own (``_build_rhs``), the interface row and the breached rows
    overwritten, then the alive system's solve from slot offset ``f``. ``kc``'s column ``j`` holds its new values
    (boundary rows included): ``V1``'s new level."""
    for row in range(nx):
        vcol[row] = a[row, j + 1]
    lo1[0] = a[0, j]
    up1b[0] = a[nx - 1, j]
    _build_rhs(lw1, mn1, up1, vcol, lo1, up1b, l1, ub, dtj, th, r, n, 1)
    td = th * dtj
    wd = (1.0 - th) * dtj
    omt = 1.0 - th
    omw = 1.0 - w
    k1 = k0 + 1
    v1_old = omw * kc[k0, j + 1] + w * kc[k1, j + 1]
    vb = omt * v1_old + th * (omw * kc[k0, j] + w * kc[k1, j])
    own = 1.0 + wd * c2
    i = gnode - 1
    if reverse:
        row = own * a[gnode, j + 1] + (wd * l2) * a[gnode - 1, j + 1] + (dtj * u2) * vb
        if gnode - 1 == 0:
            row = row + (td * l2) * a[0, j]
        r[i] = row
        for rr in range(i + 1, n):
            r[rr] = kc[rr + 1, j]
    else:
        row = own * a[gnode, j + 1] + (wd * u2) * a[gnode + 1, j + 1] + (dtj * l2) * vb
        if gnode + 1 == nx - 1:
            row = row + (td * u2) * a[nx - 1, j]
        r[i] = row
        for rr in range(0, i):
            r[rr] = kc[rr + 1, j]
    _gtsv_apply(islots[f:f + n], islots[f + n:f + 2 * n], islots[f + 2 * n:f + 3 * n], islots[f + 3 * n:f + 4 * n],
                islots[f + 4 * n:f + 5 * n], r, n, 1, fused)
    for rr in range(n):
        a[rr + 1, j] = r[rr]


@njit(cache=True, fastmath=False)
def _march(surf_ptrs, nx, nt, group_offsets, group_members, coef_l, coef_c, coef_u, set_idx, set_key, dt, theta,
           op_offsets, op_kind, op_dst, op_src, op_lo, op_hi, op_row, op_val, ops_rows, ki_group, ki_mode, ki_g,
           ki_bracket, ki_w, ki_reverse, ki_row, ki_active, ki_pair_offsets, ki_alive, ki_ki, scratch, iscratch, fused,
           j_hi, j_lo):
    """Steps ``j_hi, j_hi - 1, ..., j_lo`` in place: per step every group's solve (and its knock-in interface),
    then the step's ops."""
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
    cols = np.empty(mmax, dtype=np.int64)  # the group columns the step's own solve advances
    vcol = np.empty(nx)                    # the interface step's alive column, rhs and boundary rows
    rcol = np.empty(n)
    lo1 = np.empty(1)
    up1b = np.empty(1)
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
            # an active interface re-solves its alive columns below (every interior row): the step's own solve
            # advances the others only, as banded_advance does (each column's arithmetic is its own, so the bits of a
            # column do not depend on which others share the solve)
            qi = ki_group[g]
            face = qi >= 0 and ki_active[qi, j] != 0
            mm = 0
            for k in range(m):
                alive = False
                if face:
                    for p in range(ki_pair_offsets[qi], ki_pair_offsets[qi + 1]):
                        if ki_alive[p] == k:
                            alive = True
                if not alive:
                    cols[mm] = k
                    mm += 1
            for c in range(mm):
                v = _surface(surf_ptrs, group_members[k0 + cols[c]], nx, nt)
                for r in range(nx):
                    vbuf[r * mm + c] = v[r, j + 1]
                lo[c] = v[0, j]
                up[c] = v[nx - 1, j]
            _build_rhs(slots[f + 5 * n:f + 6 * n], slots[f + 6 * n:f + 7 * n], slots[f + 7 * n:f + 8 * n], vbuf,
                       lo, up, coef_l[st, 1], coef_u[st, nx - 2], dtj, th, xbuf, n, mm)
            _gtsv_apply(slots[f:f + n], slots[f + n:f + 2 * n], slots[f + 2 * n:f + 3 * n],
                        slots[f + 3 * n:f + 4 * n], slots[f + 4 * n:f + 5 * n], xbuf, n, mm, fused)
            for c in range(mm):
                v = _surface(surf_ptrs, group_members[k0 + cols[c]], nx, nt)
                for i in range(n):
                    v[i + 1, j] = xbuf[i * mm + c]
            if not face:
                continue
            # the knock-in interface (core.knock_in_interface): the knocked-in columns above are the step's own solve;
            # the alive columns are solved on the live side (breached: they are their partners)
            mode = ki_mode[qi]
            fi = 0
            if mode == 1:
                p = _interface_slot(iscratch[1:], iscratch[0:1], qi, set_key[st], dtj, th, coef_l, coef_c, coef_u,
                                    st, n, ki_g[qi] - 1, ki_reverse[qi] != 0, ki_row[qi, st, 0], ki_row[qi, st, 1],
                                    ki_row[qi, st, 2], fused)
                if p < 0:
                    return -(g + 1)
                fi = p * (5 + 5 * n) + 5
            for p in range(ki_pair_offsets[qi], ki_pair_offsets[qi + 1]):
                a = _surface(surf_ptrs, group_members[k0 + ki_alive[p]], nx, nt)
                kc = _surface(surf_ptrs, group_members[k0 + ki_ki[p]], nx, nt)
                if mode == 2:
                    for i in range(1, nx - 1):
                        a[i, j] = kc[i, j]
                    continue
                _interface_column(a, kc, j, nx, n, ki_g[qi], ki_bracket[qi], ki_w[qi], ki_reverse[qi] != 0,
                                  ki_row[qi, st, 0], ki_row[qi, st, 1], ki_row[qi, st, 2],
                                  slots[f + 5 * n:f + 6 * n], slots[f + 6 * n:f + 7 * n], slots[f + 7 * n:f + 8 * n],
                                  coef_l[st, 1], coef_u[st, nx - 2], dtj, th, fi, iscratch[1:], vcol, lo1, up1b,
                                  rcol, fused)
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
                + (np.zeros(1 + FACTOR_SLOTS * (4 + 8 * (inp.n_x - 2))),
                   np.zeros(1 + FACTOR_SLOTS * max(Q, 1) * (5 + 5 * (inp.n_x - 2))), lapack_variant() == "fused"))
        _SCRATCH[inp] = args
    if not (0 <= j_lo <= j_hi < inp.n_t - 1):
        return STATUS_BAD_INPUTS
    (surf_ptrs, group_offsets, group_members, coef_l, coef_c, coef_u, set_idx, set_key, dt, theta, op_offsets,
     op_kind, op_dst, op_src, op_lo, op_hi, op_row, op_val, ops_rows, ki_group, ki_mode, ki_g, ki_bracket, ki_w,
     ki_reverse, ki_row, ki_active, ki_pair_offsets, ki_alive, ki_ki, scratch, iscratch, fused) = args
    return int(_march(surf_ptrs, inp.n_x, inp.n_t, group_offsets, group_members, coef_l, coef_c, coef_u, set_idx,
                      set_key, dt, theta, op_offsets, op_kind, op_dst, op_src, op_lo, op_hi, op_row, op_val,
                      ops_rows, ki_group, ki_mode, ki_g, ki_bracket, ki_w, ki_reverse, ki_row, ki_active,
                      ki_pair_offsets, ki_alive, ki_ki, scratch, iscratch, fused, j_hi, j_lo))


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
