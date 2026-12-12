"""Cached plans for the QUAD V1 lattice event projections (0.18.1, bitwise speedups; the piecewise event is the jump
quadrature since the jump-quadrature fix, CHANGELOG [Unreleased]).

The shared PDE helpers ``pde.grid.events._pl_integral`` and ``project_piecewise_event`` rebuild, at every call, the
same lattice geometry: the cell and linear weights of every piecewise-linear (PL) point and the regions, straddled
cells and cuts of the breaks. On a QUAD V1 solve the lattice and the event levels are fixed, so V1 keeps that geometry
as a *plan* and replays it. A replay forms every product and sum of the original, in its order, from the same floats
(``(1.0 - w) * v[k] + w * v[k + 1]``, ``integral + 0.5 * (q - p) * (vp + vq)``), so every result is bitwise the
shared helper's. The shared helpers themselves are untouched (PDE and V2 keep calling them).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from quantark.asset.equity.engine.pde.grid.events import project_piecewise_event as _dual_cell_piecewise_event
from quantark.asset.equity.engine.quad.v1.bridge_endpoint import breach_quadrature_weights

#: one PL point: ``(k, 1.0 - w, w)``, ``_interp_columns``' cell and weights
PLPoint = Tuple[int, float, float]
#: one PL segment: ``(0.5 * (q - p), point p, point q)``
PLSegment = Tuple[float, PLPoint, PLPoint]


def _pl_point(x_vec: np.ndarray, point: float) -> PLPoint:
    """``_interp_columns``' cell ``k`` and weights ``(1.0 - w, w)`` for ``point``, formed exactly as it forms them."""
    k = int(np.searchsorted(x_vec, point, side="right")) - 1
    k = min(max(k, 0), x_vec.shape[0] - 2)
    x0, x1 = x_vec[k], x_vec[k + 1]
    w = 0.0 if x1 == x0 else (point - x0) / (x1 - x0)
    return k, 1.0 - w, w


def pl_plan(x_vec: np.ndarray, a: float, b: float) -> Optional[List[PLSegment]]:
    """The segments ``_pl_integral(x_vec, ., a, b)`` integrates over, with their PL points; ``None`` when
    ``b <= a`` (the integral is the zero array)."""
    if b <= a:
        return None
    lo = int(np.searchsorted(x_vec, a, side="right"))
    hi = int(np.searchsorted(x_vec, b, side="left"))
    points = [a] + [float(t) for t in x_vec[lo:hi]] + [b]
    pts = [_pl_point(x_vec, p) for p in points]
    return [(0.5 * (q - p), pp, pq) for p, q, pp, pq in zip(points[:-1], points[1:], pts[:-1], pts[1:])]


def pl_eval(plan: Optional[List[PLSegment]], values: np.ndarray) -> np.ndarray:
    """``_pl_integral`` replayed from its ``plan``: the same products and sums in the same order, so bitwise."""
    integral = np.zeros(values.shape[1:] if values.ndim > 1 else (), dtype=float)
    if plan is None:
        return integral
    for half, (kp, cp, wp), (kq, cq, wq) in plan:
        vp = cp * values[kp] + wp * values[kp + 1]
        vq = cq * values[kq] + wq * values[kq + 1]
        integral = integral + half * (vp + vq)
    return integral


def _piecewise_plan(x_vec: np.ndarray, breaks: List[float], integration_rule: str):
    """``(region of every node, [(model nodes, q - indicator) per break]``: the jump quadrature of each break
    (``bridge_endpoint.breach_quadrature_weights``) less the region indicator the selection already applies."""
    region = np.searchsorted(breaks, x_vec, side="right")
    region.setflags(write=False)
    corrections = []
    for k, b in enumerate(breaks):
        delta = breach_quadrature_weights(x_vec, b, True, integration_rule) - (region > k)
        nodes = np.flatnonzero(delta)
        corrections.append((nodes, delta[nodes]))
    return region, corrections


#: clear-all bound of one lattice's piecewise plans
_PIECEWISE_PLAN_MAX_ENTRIES = 64
#: ``(lattice, {(breaks, rule): plan})`` of the lattice last projected on, swapped whole (one reference write) when a
#: new lattice arrives, so a previous solve's plans are never kept alive and a concurrent reader holds a coherent pair
_piecewise_plans: Tuple[Optional[np.ndarray], dict] = (None, {})

#: ``np.choose`` takes at most this many choices on every supported NumPy: before NumPy 2 NPY_MAXARGS is 32 and the
#: selector counts toward it (32 choices raise on NumPy 1.26)
_CHOOSE_MAX_BRANCHES = 31


def project_piecewise_event(x_vec, breaks: Sequence[float], branches, *, integration_rule: Optional[str]) -> np.ndarray:
    """A piecewise event with ``K`` thresholds on the lattice, as the next backward step's quadrature of it.

    Region ``j`` (0-based) is ``{b_j <= x < b_(j+1)}`` (``b_0 = -inf``, ``b_(K+1) = +inf``), ``branches[j]`` active on
    it. The composite is ``branches[0] + sum_k (branches[k+1] - branches[k]) 1_{x >= b_k}``, every jump smooth across
    its break, so each indicator becomes the break's jump quadrature (``bridge_endpoint.breach_quadrature_weights``,
    exact for ``K`` times the jump a cubic about the break): each node takes its region's branch, and the few model
    nodes about a break add the jump times the weights' departure from the indicator. A node away from every break is
    its branch's value bit for bit. ``x_vec``: the solve's uniform lattice array (matched by identity: the plan of the
    breaks and the rule is cached on it). ``integration_rule``: the engine's lattice rule (trapezoid / simpson);
    ``None`` is the dual-cell projection (``pde.grid.events.project_piecewise_event``), the engine's
    ``_JUMP_QUADRATURE`` test seam."""
    global _piecewise_plans
    if integration_rule is None:
        return _dual_cell_piecewise_event(x_vec, breaks, branches)
    x_vec = np.asarray(x_vec, dtype=float)
    n = x_vec.shape[0]
    breaks = [float(b) for b in breaks]
    if any(b2 < b1 for b1, b2 in zip(breaks, breaks[1:])):
        raise ValueError("breaks must be sorted ascending")
    if len(branches) != len(breaks) + 1:
        raise ValueError("need exactly len(breaks) + 1 branches")
    arrs = [np.asarray(v, dtype=float) for v in branches]
    if all(a.ndim == 0 for a in arrs):
        arrs = [np.full(n, float(a)) for a in arrs]
    else:
        arrs = list(np.broadcast_arrays(*arrs))  # read only below: no copies needed

    lattice, plans = _piecewise_plans
    if lattice is not x_vec:
        lattice, plans = x_vec, {}
        _piecewise_plans = (lattice, plans)
    key = (tuple(breaks), str(integration_rule).lower())
    plan = plans.get(key)
    if plan is None:
        if len(plans) >= _PIECEWISE_PLAN_MAX_ENTRIES:
            plans.clear()
        plan = plans[key] = _piecewise_plan(x_vec, breaks, key[1])
    region, corrections = plan

    if len(arrs) <= _CHOOSE_MAX_BRANCHES:
        selector = region if arrs[0].ndim == 1 else region.reshape((n,) + (1,) * (arrs[0].ndim - 1))
        out = np.choose(selector, arrs)  # a selection: each node's value of its region's branch
    else:
        out = np.array(np.stack(arrs)[region, np.arange(n)], dtype=float)
    for k, (nodes, delta) in enumerate(corrections):
        if nodes.size:
            jump = arrs[k + 1][nodes] - arrs[k][nodes]
            weights = delta if jump.ndim == 1 else delta.reshape((-1,) + (1,) * (jump.ndim - 1))
            out[nodes] = out[nodes] + jump * weights
    return out
