"""The exact endpoint correction of the Brownian-bridge quadrature at a continuous knock-in barrier.

Under continuous knock-in one backward step integrates, from a target ``x`` on the alive side,

    V_out(x) = INT K(x, y) V_in(y) dy + INT_{u > 0} K(x, y) (1 - exp(-lambda u)) D(y) dy,

``u`` the distance from the barrier into the alive side, ``lambda = 2 d0 / (vol^2 dt)`` (``d0`` the target's own
distance), ``D = V_out - V_in``. The node-sampled stack (``V1KernelMixin._bridge_kernels``) integrates the second term
with the lattice rule. Its integrand rises from 0 at the barrier over ``1 / lambda``; ``lambda h = 2 d0 h / (vol^2 dt)``
is ``2 |mu| h / vol^2`` for the targets whose drift carries them onto the barrier -- 6.4 at vol 2 % / carry 30 % on the
default lattice: a layer a fifth of a cell wide, which the nodes cannot see. The error is ``h f(b+) Q(lambda h)`` with
``Q -> 1/2 - 1/(lambda h)`` -- O(h^2) only once ``lambda h`` is small, with a constant ``~ lambda``.

The correction is exact for ``f = K D`` a polynomial of degree ``d`` near the barrier (the polynomial through the
first ``d + 1`` alive nodes; ``d = 3``). In cell units ``v = u / h``, nodes at ``v = r + m`` (``r`` in ``(0, 1]``),
``t = lambda h``, for ``L(v) = sum_k a_k v^k`` the trapezoid's error on ``L(v) (1 - e^{-tv})`` over the half line is
``h sum_k a_k Q_k(t)``,

    Q_k(t) = P_k(0) - P_k(t),   P_k(s) = INT_0^inf v^k e^{-sv} dv - sum_{m>=0} (r+m)^k e^{-s(r+m)}

(the regularised difference: ``P_k`` is analytic at ``s = 0``, its ``s^{-k-1}`` poles cancel, and ``P_k(0)`` is the
Euler-Maclaurin endpoint term of the ``1`` part). From the Bernoulli generating function
``e^{s(1-r)} / (e^s - 1) = sum_n b_n(1-r) s^{n-1}``, ``b_n = B_n / n!``:

    Q_k(t) = (-1)^k sum_{n >= k+2} b_n(1-r) (n-1)! / (n-1-k)! t^{n-1-k}                 (t < 1: the series)
           = -(-1)^k k! b_{k+1}(1-r) - k! / t^{k+1} + sum_{m>=0} (r+m)^k e^{-t(r+m)}      (t >= 1: the sum)

The composite Simpson rule's alive weights ``1 + a (-1)^m`` (``a = +-1/3`` by the first alive node's parity) add the
alternating sum, whose integral is zero: its cut-side value is removed with the Euler generating function
``e^{s(1-r)} / (e^s + 1) = (1/2) sum_n e_n(1-r) s^n``, ``e_n = E_n / n!``:

    S_k(t) = A_k(0) - A_k(t),   A_k(s) = sum_{m>=0} (-1)^m (r+m)^k e^{-s(r+m)}
           = -(1/2) (-1)^k sum_{n >= k+1} e_n(1-r) n! / (n-k)! t^{n-k}                     (t < 1)
           = (1/2) (-1)^k k! e_k(1-r) - sum_{m>=0} (-1)^m (r+m)^k e^{-t(r+m)}             (t >= 1)

so the error is ``h sum_k a_k [Q_k(t) - a S_k(t)]``. Per node, ``W[m] = sum_k (V^{-1})_{k m} [Q_k - a S_k]`` with
``V[m, k] = (r + m)^k``; the stack's entry ``(x, node m)`` gains ``-h K W[m]`` (it multiplies ``V_in - V_out``).

Series and sums meet at ``t = 1``: the Bernoulli series' radius is ``2 pi``, the Euler series' ``pi``; 48 terms leave
``(1/pi)^48 ~ 1e-24`` there. At ``t >= 1`` the sums' terms past 64 are below ``64^3 e^{-64} ~ 3e-23``.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.special import bernoulli, euler

from quantark.util.numerical import is_zero

#: degree of the local polynomial model of ``K D`` at the barrier (through the first ``ENDPOINT_DEGREE + 1`` alive
#: nodes): 1 leaves -1.06 bp of notional on the vol 2 % / carry 30 % annual cell at default params, 2 -0.10, 3 +0.026
ENDPOINT_DEGREE = 3

#: ``t = lambda h`` below which the generating-function series is summed, at and above which the direct sums are
_SERIES_BELOW = 1.0
_SERIES_TERMS = 48
_SUM_TERMS = 64

_FACTORIAL = np.array([math.factorial(n) for n in range(_SERIES_TERMS + 2)], dtype=float)
_BERNOULLI_OVER_FACTORIAL = bernoulli(_SERIES_TERMS + 1) / _FACTORIAL
# E_k / (2^k k!): the coefficients of e_n(x) = E_n(x) / n! in powers of (x - 1/2)
_EULER_OVER_FACTORIAL = euler(_SERIES_TERMS + 1) / (2.0 ** np.arange(_SERIES_TERMS + 2) * _FACTORIAL)


def _bernoulli_polynomials(x: float) -> np.ndarray:
    """``B_n(x) / n!`` for ``n = 0.._SERIES_TERMS + 1``: ``sum_k (B_k / k!) x^{n-k} / (n-k)!`` (a Cauchy product)."""
    return np.convolve(_BERNOULLI_OVER_FACTORIAL, x ** np.arange(_FACTORIAL.size) / _FACTORIAL)[:_FACTORIAL.size]


def _euler_polynomials(x: float) -> np.ndarray:
    """``E_n(x) / n!`` for ``n = 0.._SERIES_TERMS + 1``: ``sum_k (E_k / (2^k k!)) (x - 1/2)^{n-k} / (n-k)!``."""
    return np.convolve(_EULER_OVER_FACTORIAL, (x - 0.5) ** np.arange(_FACTORIAL.size) / _FACTORIAL)[:_FACTORIAL.size]


@lru_cache(maxsize=256)
def _series_coefficients(r: float, degree: int) -> tuple:
    """Per ``k <= degree``: the coefficients of ``Q_k`` and ``S_k`` for ``np.polyval`` (``t^1, t^2, ...``, highest
    first, a zero constant) and the constants ``P_k(0)``, ``A_k(0)`` (``r`` is a float of the solve: an exact key)."""
    b = _bernoulli_polynomials(1.0 - r)
    e = _euler_polynomials(1.0 - r)
    rows = []
    for k in range(degree + 1):
        sign = (-1.0) ** k
        n = np.arange(k + 2, _SERIES_TERMS + 1)
        q = sign * b[n] * _FACTORIAL[n - 1] / _FACTORIAL[n - 1 - k]           # t^{n-1-k}: t^1 upward
        n = np.arange(k + 1, _SERIES_TERMS + 1)
        a = -0.5 * sign * e[n] * _FACTORIAL[n] / _FACTORIAL[n - k]            # t^{n-k}: t^1 upward
        rows.append((np.r_[q[::-1], 0.0], np.r_[a[::-1], 0.0],
                     -sign * _FACTORIAL[k] * b[k + 1], 0.5 * sign * _FACTORIAL[k] * e[k]))
    return tuple(rows)


def _layer_moments(t: np.ndarray, r: float, degree: int, alternation: float) -> np.ndarray:
    """``Q_k(t) - alternation * S_k(t)`` for ``k = 0..degree`` (rows) at every ``t > 0``."""
    out = np.empty((degree + 1, t.size), dtype=float)
    small = t < _SERIES_BELOW
    t_small, t_large = t[small], t[~small]
    m = np.arange(_SUM_TERMS, dtype=float)
    with np.errstate(under="ignore"):
        decay = np.exp(-np.outer(t_large, r + m))                           # e^{-t (r + m)}
    alternating = decay * (-1.0) ** m
    for k, (q_poly, s_poly, p0, a0) in enumerate(_series_coefficients(r, degree)):
        powers = (r + m) ** k
        q_large = p0 - _FACTORIAL[k] / t_large ** (k + 1) + decay @ powers
        out[k, small] = np.polyval(q_poly, t_small)
        out[k, ~small] = q_large
        if alternation:
            out[k, small] -= alternation * np.polyval(s_poly, t_small)
            out[k, ~small] -= alternation * (a0 - alternating @ powers)
    return out


def bridge_endpoint_weights(t: np.ndarray, r: float, degree: int, alternation: float = 0.0) -> np.ndarray:
    """``W[m, i]``: the bridge quadrature's error at the barrier is ``h sum_m W[m, i] f_m`` for target ``i``
    (``t[i] = lambda_i h > 0``), ``f_m = K D`` at the ``m``-th alive node (``v = r + m``), exact for ``f`` a polynomial
    of degree ``degree`` in ``v``. ``alternation``: the rule's alive weights are ``1 + alternation (-1)^m`` (0 for the
    trapezoid, +-1/3 for Simpson)."""
    t = np.asarray(t, dtype=float)
    moments = _layer_moments(t, float(r), degree, float(alternation))
    vandermonde = (float(r) + np.arange(degree + 1, dtype=float))[:, None] ** np.arange(degree + 1, dtype=float)
    return np.linalg.solve(vandermonde.T, moments)


# ---------------------------------------------------------------------------------------------------------------------
# The jump of a discrete event (``lambda -> inf``: the layer is a step)
# ---------------------------------------------------------------------------------------------------------------------
#
# At a knock-out (or discrete knock-in) date the next backward step integrates ``K (V_s + D 1_breach)``, ``D = V_b -
# V_s`` smooth across the barrier. The rule's error on the half line of ``K D`` past the barrier is the ``t -> inf``
# limit of the layer's with the opposite sign (the step is the ``1`` part): the lattice sum of ``f = K D`` over the
# breach nodes plus ``h sum_m W[m] f_m`` is the integral, exact for ``f`` a polynomial of degree ``d``. Unlike the
# bridge's layer, ``D`` is smooth ACROSS the barrier, so the model interpolates: the cubic through the two nodes on
# each side (an extrapolation from the breach side alone carries weights up to 2.6 on the aligned barrier, the
# centred one at most 0.07). ``W`` does not depend on the target, so the event carries it on its own nodes: node ``m``
# holds ``V_s + D (1_breach + W[m] / w_m)``, ``w_m`` the rule's node weight.

#: the jump model's nodes, in cells from the first breach node (negative: the survive side)
_JUMP_MODEL_OFFSETS = (-2, -1, 0, 1)


def jump_endpoint_weights(r: float, offsets, alternation: float = 0.0) -> np.ndarray:
    """``W[i]``: the integral of ``f`` over the half line from the barrier is ``h sum_{m>=0} (1 + alternation (-1)^m)
    f(r + m) + h sum_i W[i] f(r + offsets[i])`` (``v`` in cells past the barrier, the first breach node at ``v = r``,
    ``r`` in ``(0, 1]``), exact for ``f`` a polynomial of degree ``len(offsets) - 1`` in ``v``. ``alternation``: as in
    :func:`bridge_endpoint_weights`."""
    degree = len(offsets) - 1
    rows = _series_coefficients(float(r), degree)
    moments = np.array([p0 - alternation * a0 for _, _, p0, a0 in rows], dtype=float)
    nodes = float(r) + np.asarray(offsets, dtype=float)
    return np.linalg.solve((nodes[:, None] ** np.arange(degree + 1, dtype=float)).T, moments)


def breach_quadrature_weights(grid: np.ndarray, b_x: float, breach_up: bool, integration_rule: str) -> np.ndarray:
    """Per lattice node, the weight ``q`` of the jump in the projected event ``V_s + (V_b - V_s) q``: the breach
    indicator plus ``W[i] / w_i`` (:func:`jump_endpoint_weights`) on the four model nodes about the barrier -- so the
    next step's lattice rule integrates ``K (V_b - V_s)`` over the breach side exactly for a cubic model.

    ``grid``: the uniform log-spot lattice. A node on the barrier to round-off (``is_zero`` in cells) is not a breach
    node, so the weights do not jump with the side of the barrier a few ulps leave it on. A lattice with no cut, or
    fewer than four nodes, keeps the indicator (there is no interior jump to correct)."""
    x = np.asarray(grid, dtype=float)
    n = x.size
    h = (float(x[-1]) - float(x[0])) / (n - 1)
    cells = ((x - b_x) if breach_up else (b_x - x)) / h
    breach = cells > 0.0
    breach_nodes = np.flatnonzero(breach)
    away = 1 if breach_up else -1
    if breach_nodes.size:
        first = int(breach_nodes[0] if breach_up else breach_nodes[-1])
        if is_zero(float(cells[first])):
            breach[first] = False
    weights = breach.astype(float)
    breach_nodes = np.flatnonzero(breach)
    if breach_nodes.size == 0 or breach_nodes.size == n or n < len(_JUMP_MODEL_OFFSETS):
        return weights
    first = int(breach_nodes[0] if breach_up else breach_nodes[-1])
    # the window of model nodes, shifted inward where the lattice ends first
    offsets = np.asarray(_JUMP_MODEL_OFFSETS)
    positions = first + away * offsets
    offsets = offsets + away * (max(0, -int(positions.min())) - max(0, int(positions.max()) - (n - 1)))
    alternation = 0.0
    if str(integration_rule).lower() != "trapezoid":
        # composite Simpson: interior weights 4/3 on odd nodes, 2/3 on even ones = 1 + alternation (-1)^m
        alternation = 1.0 / 3.0 if first % 2 else -1.0 / 3.0
    correction = jump_endpoint_weights(float(cells[first]), tuple(int(m) for m in offsets), alternation)
    for m, c in zip(offsets, correction):
        weights[first + away * int(m)] += c / (1.0 + alternation * (-1.0) ** int(m))
    return weights
