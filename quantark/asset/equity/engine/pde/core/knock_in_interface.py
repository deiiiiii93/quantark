"""A continuous knock-in barrier as an implicit interface of the 1D march (spec 2026-12-08
pde-1d-continuous-ki-interface).

The alive surface ``V0`` is solved on the live side of the barrier ``b`` (log spot) in the same implicit step as
its knocked-in partner ``V1``:

- breached interior nodes (``s <= B``; reverse ``s >= B``, the nodal mask of the event stage): identity rows,
  ``V0 = V1`` at the new level;
- the first live node ``g``: the Shortley-Weller row, the node's own three-point stencil with its barrier-side
  neighbour replaced by the barrier at log distance ``a = |x_g - b|``, carrying ``V1(b)`` at both levels (linear in
  log spot between V1's bracketing nodes);
- every other row the step's own.

The row's drift, diffusion and discount are backed out of the node's own stencil: for a central three-point stencil
``r = -(l + c + u)``, ``mu = u h_p - l h_m`` and ``2D = l h_m (h_m + h_p) + mu h_p`` exactly; a zero-diffusion set
(first-order upwind rows) has ``D = 0`` and keeps its upwind form with the barrier as the barrier-side neighbour.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import numpy as np

from .backends import BANDED_CACHE_MAX_ENTRIES

__all__ = ["KnockInInterface"]


class KnockInInterface:
    """The interface of one march: its geometry, and the alive systems per step set (built on first use).

    ``pairs`` name (alive, knocked-in) surfaces of the group; a group whose right-hand side stacks ``w`` columns per
    surface (the statistics group) pairs column ``i`` of the alive surface with column ``i`` of its partner.
    ``last_active``: the interface applies to a step producing column ``j`` only when ``j <= last_active`` (the
    KO-reset coupling, which starts at its seed column); ``None``: every step; a callable: read at each step (the
    KO-reset seed is staged by the terminal conditions, after the groups are built).
    """

    def __init__(self, *, x, s, barrier: float, reverse: bool, pairs, last_active: Optional[int] = None):
        x = np.asarray(x, dtype=float)
        s = np.asarray(s, dtype=float)
        n = len(x)
        self.reverse = bool(reverse)
        self.pairs = tuple((str(a), str(k)) for a, k in pairs)
        self.last_active = last_active if (last_active is None or callable(last_active)) else int(last_active)
        self.n = n
        self.b = float(np.log(barrier))
        breached = (s >= barrier) if self.reverse else (s <= barrier)
        # a node on the barrier in log space (a = 0 after rounding) is knocked in: it joins the breached side
        if self.reverse:
            g = n - 1 - int(np.count_nonzero(breached))
            while 0 < g and not self.b - x[g] > 0.0:
                g -= 1
        else:
            g = int(np.count_nonzero(breached))
            while g < n - 1 and not x[g] - self.b > 0.0:
                g += 1
        if self.reverse:
            self.mode = "inert" if g >= n - 1 else ("breached" if g <= 0 else "interface")
        else:
            self.mode = "inert" if g <= 0 else ("breached" if g >= n - 1 else "interface")
        self.g = g
        # alive systems per (set, dt, theta), as many as the factorization cache keeps: an entry is valid only for
        # the very ``banded`` it was built on, and an evicted factorization comes back as a new array
        self._systems = OrderedDict()
        self._columns = {}
        self.solved_step = None     # the last step ``banded_advance`` solved through this interface
        if self.mode != "interface":
            return
        h_m, h_p = x[g] - x[g - 1], x[g + 1] - x[g]
        self.h = (h_m, h_p)
        self.a = (self.b - x[g]) if self.reverse else (x[g] - self.b)
        # V1(b): linear in log spot between the nodes bracketing b (full-mesh indices lo, lo + 1)
        lo = g if self.reverse else g - 1
        self.bracket = lo
        self.w = (self.b - x[lo]) / (x[lo + 1] - x[lo])

    def active(self, j: int) -> bool:
        if self.mode == "inert":
            return False
        last = self.last_active() if callable(self.last_active) else self.last_active
        return last is None or j <= last

    def columns(self, group, n_cols: int):
        """The (alive, knocked-in) columns of the group's right-hand side, pair by pair: a slice when they are one
        contiguous run (a single pair), else an index array. Cached per (surfaces, width)."""
        key = (tuple(group.surfaces), n_cols)
        hit = self._columns.get(key)
        if hit is None:
            names = key[0]
            width = n_cols // len(names)
            alive, ki = [], []
            for a, k in self.pairs:
                ia, ik = names.index(a), names.index(k)
                alive.extend(range(ia * width, (ia + 1) * width))
                ki.extend(range(ik * width, (ik + 1) * width))
            hit = self._columns[key] = (_as_slice(alive), _as_slice(ki))
        return hit

    def row(self, s):
        """The interface row's (l2, c2, u2) for step set ``s``: its barrier-side neighbour is the barrier."""
        g = self.g
        h_m, h_p = self.h
        l, c, u = float(s.l[g]), float(s.c[g]), float(s.u[g])
        r = -(l + c + u)
        mu = u * h_p - l * h_m
        hm, hp = (h_m, self.a) if self.reverse else (self.a, h_p)
        if s.zero_diffusion:
            if mu >= 0.0:
                return 0.0, -mu / hp - r, mu / hp
            return -mu / hm, mu / hm - r, 0.0
        two_d = l * h_m * (h_m + h_p) + mu * h_p
        hs = hm + hp
        return ((two_d - mu * hp) / (hm * hs),
                -two_d / (hm * hp) + mu * (hp - hm) / (hm * hp) - r,
                (two_d + mu * hm) / (hp * hs))

    def system(self, s, banded, dt, theta):
        """The alive surface's banded matrix: ``banded`` (the step's own) with the identity rows and the interface
        row. Cached per step set and (dt, theta), for this exact ``banded``."""
        hit = self._system_entry(s, banded, dt, theta)
        return hit[1], hit[2]

    def _system_entry(self, s, banded, dt, theta):
        """``(banded, ab, (l2, c2, u2), coefficients)``: the cached system and the interface row's scalar factors
        in the form ``solve`` multiplies them (each one the same left-to-right product it replaces)."""
        key = (s.index, dt, theta)
        hit = self._systems.get(key)
        if hit is not None and hit[0] is banded:
            self._systems.move_to_end(key)
            return hit
        lcu = self.row(s)
        l2, c2, u2 = lcu
        ab = banded.copy()
        m = ab.shape[1]
        i = self.g - 1                                  # interior row of node g
        ab[1, i] = 1.0 - theta * dt * c2
        if self.reverse:
            if i >= 1:
                ab[2, i - 1] = -theta * dt * l2
            breached = np.arange(i + 1, m)
        else:
            if i + 1 < m:
                ab[0, i + 1] = -theta * dt * u2
            breached = np.arange(0, i)
        # the interface row has no coupling across the barrier, and the breached rows are identities
        if self.reverse:
            if i + 1 < m:
                ab[0, i + 1] = 0.0
        elif i >= 1:
            ab[2, i - 1] = 0.0
        ab[1, breached] = 1.0
        upper = breached + 1
        ab[0, upper[upper < m]] = 0.0
        lower = breached - 1
        ab[2, lower[lower >= 0]] = 0.0
        # the interface row: own-node factor, far-side neighbour, barrier value, and (when the far neighbour is the
        # mesh edge) the edge row's new-level term
        if self.reverse:
            far, bar, edge = (1.0 - theta) * dt * l2, dt * u2, theta * dt * l2
        else:
            far, bar, edge = (1.0 - theta) * dt * u2, dt * l2, theta * dt * u2
        coefficients = (1.0 + (1.0 - theta) * dt * c2, far, bar, edge, 1.0 - theta, 1.0 - self.w)
        hit = self._systems[key] = (banded, ab, lcu, coefficients)
        self._systems.move_to_end(key)
        while len(self._systems) > BANDED_CACHE_MAX_ENTRIES:
            self._systems.popitem(last=False)
        return hit

    def solve(self, out, group, v, s, dt, theta, lo, up, factorization, tridiagonal_solve, inject):
        """Overwrite ``out``'s alive columns (interior rows) with the interface solve; ``out``'s knocked-in columns
        are the step's own solve. ``factorization`` is the step's (banded, lower1, main1, upper1)."""
        ia, ik = self.columns(group, v.shape[1])
        if self.mode == "breached":
            out[:, ia] = out[:, ik]
            return out
        banded, lower1, main1, upper1 = factorization
        _, ab, _, (own, far, bar, edge, one_minus_theta, one_minus_w) = self._system_entry(s, banded, dt, theta)
        n = self.n
        g = self.g
        i = g - 1
        lo, up = _float_array(lo), _float_array(up)
        # the plain rows, as the step's own right-hand side
        vn = v[1:-1, ia]
        rhs = np.multiply(main1[:, None], vn)
        rhs[1:, :] += lower1[:, None] * vn[:-1, :]
        rhs[:-1, :] += upper1[:, None] * vn[1:, :]
        inject(rhs, s.l[1], s.u[-2], v[0, ia], v[-1, ia], lo[ia], up[ia], dt, theta)
        # V1 at the barrier, old and new levels (a bracketing node on the mesh edge reads the new boundary row)
        k0, w = self.bracket, self.w
        k1 = k0 + 1
        v1_old = one_minus_w * v[k0, ik] + w * v[k1, ik]
        new0 = lo[ik] if k0 == 0 else (up[ik] if k0 == n - 1 else out[k0 - 1, ik])
        new1 = lo[ik] if k1 == 0 else (up[ik] if k1 == n - 1 else out[k1 - 1, ik])
        vb = one_minus_theta * v1_old + theta * (one_minus_w * new0 + w * new1)
        if self.reverse:
            row = own * v[g, ia] + far * v[g - 1, ia] + bar * vb
            if g - 1 == 0:
                row += edge * lo[ia]
            rhs[i] = row
            rhs[i + 1:] = out[i + 1:, ik]
        else:
            row = own * v[g, ia] + far * v[g + 1, ia] + bar * vb
            if g + 1 == n - 1:
                row += edge * up[ia]
            rhs[i] = row
            rhs[:i] = out[:i, ik]
        out[:, ia] = tridiagonal_solve(ab, rhs)
        return out


def _as_slice(indices):
    """``slice(a, b)`` for the contiguous run ``a, a + 1, ..., b - 1``, else the indices as an array: a slice reads
    a view where an index array copies, and both give the same values."""
    if indices and indices == list(range(indices[0], indices[0] + len(indices))):
        return slice(indices[0], indices[0] + len(indices))
    return np.asarray(indices, dtype=np.intp)


def _float_array(a):
    return a if isinstance(a, np.ndarray) and a.dtype == np.float64 else np.asarray(a, dtype=float)
