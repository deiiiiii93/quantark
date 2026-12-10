"""Continuous barriers under piecewise-constant forward rate and carry (spec 2026-12-09 analytical barrier term carry).

A barrier is path dependent: under a term carry the hit probability depends on WHERE in time the forward drift
sits, so the closed forms read at ``r(T)``, ``q(T)`` misprice it. With piecewise-constant forward ``r`` and ``q``
(and a flat volatility) the price is exact up to a refinable integration:

* inside one constant segment the killed transition density, the survival and the first-passage (pay-at-hit)
  value are closed form -- reflection with drift for one barrier, the image series for two;
* across the knots ``0 < t_1 < ... < t_m < T`` the value is carried backwards on a log-spot grid per knot:
  ``V_{j-1}(x) = D_j [int K_j(x, y) (V_j(y) - c) dy + c S_j(x)] + H_j(x)``, ``K_j`` the segment's killed density,
  ``c`` the leg's value on the barrier, ``S_j`` the segment survival, ``H_j`` the segment's own hit value and
  ``D_j = exp(-r_j dt_j)`` for a discounted leg. The last segment is the engines' own closed form.

The trapezoid rule on the killed kernel is the trapezoid rule of its image (odd) extension, spectrally accurate but
for one term: a drift change at the knot (and the discounting of a hit leg) leaves the extended integrand a jump in
its third derivative at the barrier, an ``h^4`` error. That term is subtracted exactly (Euler-Maclaurin, the
second derivative on the barrier from the next segment's PDE): the residual is ``O(h^6)``.

``carry_segments`` decides from what the params DECLARE (``quantark.param.capabilities``) whether a curve is
piecewise-constant forward, and where; ``None`` means no coefficient change inside ``(0, T)``: the engines then run
their closed form exactly as before.

DISCRETE monitoring (the Broadie-Glasserman-Kou shift, which reads ``sigma sqrt(dt)`` only) runs the same scheme on
the shifted level; through the first observation ``t1`` the engines take the Gaussian step on the zero rates at
``t1`` (``forward_carry``) and carry the continuation over the knots of ``(t1, T)`` (``carry_segments(start=t1)``),
``segment_values`` taking the whole array of spots at ``t1`` at once.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple, Union

import numpy as np

from quantark.param.capabilities import dividend_knots, dividend_law, log_discount_law, rate_knots
from quantark.util.exceptions import NumericalError, PricingError
from quantark.util.numerical import is_zero

from .double_no_touch import double_no_touch

__all__ = [
    "CarrySegments",
    "SegmentLeg",
    "carry_segments",
    "double_hit_value",
    "forward_carry",
    "segment_values",
]

#: grid points per standard deviation of the narrowest kernel a knot's grid integrates against (measured: max error
#: 0.017 bp, median 4e-4 bp of notional over sigma 12-40 %, stress / futures-like / harsh curves; spec "Defaults")
KAPPA = 3.0
#: grid half-width, in total standard deviations of the log-spot at the knot (the density beyond is below 1e-22)
NSD = 10.0
#: a knot's grid may not exceed this many points (a segment of minutes next to a long one); refused beyond
MAX_GRID_POINTS = 50_000
#: Gauss-Legendre order of the double-barrier pay-at-hit time integral (in sqrt(time))
DOUBLE_HIT_ORDER = 48
#: the grid's reach in log-spot either side of the drifted spot: exp(+/-300) stays finite, and beyond it lie more
#: than 8 standard deviations for any total volatility sigma sqrt(T) up to 37 (the engines' bound is 5 sqrt(50))
_LOG_REACH = 300.0

_SQRT_2PI = math.sqrt(2.0 * math.pi)
_NUMERICAL_ENGINES = "BarrierPDESolver / OneTouchPDESolver / DoubleBarrierPDESolver, the QUAD or the MC engines"

Closed = Callable[[np.ndarray, float, float, float], np.ndarray]


@dataclass(frozen=True)
class CarrySegments:
    """Knots ``0 = t_0 < t_1 < ... < t_m < t_{m+1} = T`` and the constant forward rate and dividend yield on each
    segment; ``exact``: the curves DECLARE a piecewise-constant forward law (else the ``piecewise_constant`` model
    of ``EngineParams.continuous_term_structure``)."""

    times: Tuple[float, ...]
    rates: Tuple[float, ...]
    divs: Tuple[float, ...]
    exact: bool

    @property
    def dts(self) -> np.ndarray:
        return np.diff(np.asarray(self.times, dtype=float))


def _piecewise_constant(law) -> bool:
    return law is not None and law.degree <= 1


def carry_segments(pricing_env, maturity: float, params=None, start: float = 0.0) -> Optional[CarrySegments]:
    """The constant-forward segments of the environment's rate and carry on ``(start, maturity)``, times counted
    from ``start`` (a forward-start view: the remaining life after a first observation); ``None`` when the forwards
    do not change inside it (no knot inside, or equal forwards on both sides of every knot).

    Exact iff the rate's ``-ln DF`` and the dividend's ``q(T) T`` each DECLARE a law of degree at most one; the
    segment boundaries are then the union of the declared knots. Otherwise ``params.continuous_term_structure``
    decides, as on the continuous-KI PDE / QUAD routes: ``"exact"`` refuses; ``"piecewise_constant"`` holds each
    forward at its interval average between the curves' knots, each interval cut into
    ``params.continuous_steps_per_year`` pieces per year. Knots within ``Tolerance.ZERO`` years of 0 or the maturity
    bound no segment; likewise of ``start``.
    """
    maturity, start = float(maturity), float(start)
    rate, div = pricing_env.rate_curve, pricing_env.div_yield
    rate_law, div_law = log_discount_law(rate), dividend_law(div, rate)
    exact = _piecewise_constant(rate_law) and _piecewise_constant(div_law)
    steps = 0
    if exact:
        knots = {float(t) for t in rate_law.knots} | {float(t) for t in div_law.knots}
    else:
        mode = getattr(params, "continuous_term_structure", "piecewise_constant")
        if mode == "exact":
            raise PricingError(
                f"barrier on a term structure without a declared piecewise-constant forward law "
                f"({type(rate).__name__} rate, {type(div).__name__} dividend): the analytical engines are exact only "
                f"for piecewise-constant forward rate and carry. Use {_NUMERICAL_ENGINES}, or "
                f"continuous_term_structure='piecewise_constant' (forwards held constant between the curves' knots)")
        knots = {float(t) for t in rate_knots(rate)} | {float(t) for t in dividend_knots(div, rate)}
        steps = int(getattr(params, "continuous_steps_per_year", 0) or 0)
    inner = sorted(t - start for t in knots
                   if not is_zero(t - start) and t > start and not is_zero(maturity - t) and t < maturity)
    span = maturity - start
    if steps:
        edges = [0.0] + inner + [span]
        refined = []
        for left, right in zip(edges[:-1], edges[1:]):
            count = max(1, int(math.ceil((right - left) * steps)))
            refined.extend(left + (right - left) * i / count for i in range(1, count))
            refined.append(right)
        inner = refined[:-1]                              # the last edge is the maturity
    if not inner:
        return None
    times = [0.0] + inner + [span]
    if start == 0.0:
        cum_r = [0.0] + [float(pricing_env.get_rate(t)) * t for t in times[1:]]
        cum_q = [0.0] + [float(pricing_env.get_div_yield(t)) * t for t in times[1:]]
    else:
        r0, q0 = float(pricing_env.get_rate(start)) * start, float(pricing_env.get_div_yield(start)) * start
        cum_r = [0.0] + [float(pricing_env.get_rate(start + t)) * (start + t) - r0 for t in times[1:]]
        cum_q = [0.0] + [float(pricing_env.get_div_yield(start + t)) * (start + t) - q0 for t in times[1:]]
    # merge the knots across which neither forward changes (a knot of the law where the curve happens to be smooth)
    keep = [0]
    for j in range(1, len(times) - 1):
        a, b, c = keep[-1], j, j + 1
        r_left = (cum_r[b] - cum_r[a]) / (times[b] - times[a])
        r_right = (cum_r[c] - cum_r[b]) / (times[c] - times[b])
        q_left = (cum_q[b] - cum_q[a]) / (times[b] - times[a])
        q_right = (cum_q[c] - cum_q[b]) / (times[c] - times[b])
        if not (is_zero(r_left - r_right) and is_zero(q_left - q_right)):
            keep.append(j)
    keep.append(len(times) - 1)
    if len(keep) == 2:
        return None
    t = [times[i] for i in keep]
    rates = tuple((cum_r[j] - cum_r[i]) / (times[j] - times[i]) for i, j in zip(keep[:-1], keep[1:]))
    divs = tuple((cum_q[j] - cum_q[i]) / (times[j] - times[i]) for i, j in zip(keep[:-1], keep[1:]))
    return CarrySegments(times=tuple(t), rates=rates, divs=divs, exact=exact)


def forward_carry(pricing_env, start: float, end: float) -> Tuple[float, float]:
    """The average forward rate and dividend yield over ``(start, end)`` from the curves' zero rates -- what a
    Gaussian transition over that window needs, exactly, on any curve. ``start`` zero, or no time between: the
    zero rates at ``end``."""
    if start == 0.0 or is_zero(end - start):
        return float(pricing_env.get_rate(end)), float(pricing_env.get_div_yield(end))
    span = end - start
    rate = (float(pricing_env.get_rate(end)) * end - float(pricing_env.get_rate(start)) * start) / span
    div = (float(pricing_env.get_div_yield(end)) * end - float(pricing_env.get_div_yield(start)) * start) / span
    return rate, div


@dataclass(frozen=True)
class SegmentLeg:
    """One value carried backwards through the segments.

    ``terminal(spots, r, q, dt)``: its closed form over the LAST segment (length ``dt``, forwards ``r``, ``q``) at
    the last knot; ``edge``: its value on the barrier (0 for a payoff or a survival, 1 for a hit-paid touch), or one
    value per inner knot ``t_1 .. t_m`` (a value on the barrier that changes in time only at observation dates);
    ``hit(spots, r, q, dt)``: the value of a hit inside one segment, seen from the segment's start (None: no hit
    cash), or one such function per segment before the last; ``discounted``: discount at each segment's forward
    rate (False for a probability, or for a leg carrying absolute discount factors).
    """

    terminal: Closed
    edge: Union[float, Sequence[float]] = 0.0
    hit: Union[None, Closed, Sequence[Closed]] = None
    discounted: bool = True


def segment_values(
    spot: Union[float, np.ndarray],
    segments: CarrySegments,
    vol: float,
    lower: Optional[float],
    upper: Optional[float],
    legs: Sequence[SegmentLeg],
    survival: Closed,
) -> np.ndarray:
    """Each leg's value at time 0 and ``spot`` (inside the corridor), by backward induction over the knots: a
    ``(legs,)`` array, or ``(spots, legs)`` for a 1-D array of spots (each knot's grid then covers them all).

    ``lower`` / ``upper``: the barrier levels (None: absent); ``survival(spots, r, q, dt)``: the closed-form
    probability of no hit within one segment.
    """
    lo = math.log(lower) if lower is not None else None
    hi = math.log(upper) if upper is not None else None
    times = np.asarray(segments.times, dtype=float)
    dt = segments.dts
    r = np.asarray(segments.rates, dtype=float)
    q = np.asarray(segments.divs, dtype=float)
    nu = r - q - 0.5 * vol * vol
    width = vol * np.sqrt(dt)
    m = len(times) - 2                                    # knots inside (0, T)
    many = np.ndim(spot) > 0
    x0 = np.log(np.asarray(spot, dtype=float)).reshape(-1) if many else np.array([math.log(spot)])
    low, high = float(x0.min()), float(x0.max())

    grids = [None]
    drift_low, drift_high = low, high
    for j in range(1, m + 1):
        drift_low += nu[j - 1] * dt[j - 1]
        drift_high += nu[j - 1] * dt[j - 1]
        step = min(width[j - 1], width[j]) / KAPPA
        grids.append(_knot_grid(lo, hi, drift_low, drift_high, NSD * vol * math.sqrt(times[j]), step))

    # each leg's value on the barrier at each inner knot (row j: knot t_j; row 0 unused)
    edges = np.zeros((m + 1, len(legs)))
    for i, leg in enumerate(legs):
        edges[1:, i] = leg.edge if np.ndim(leg.edge) == 0 else np.asarray(leg.edge, dtype=float)[:m]
    discounted = np.array([leg.discounted for leg in legs], dtype=bool)
    nodes, _, lo_anchor, hi_anchor = grids[m]
    spots = np.exp(nodes)
    values = np.stack([np.asarray(leg.terminal(spots, r[m], q[m], dt[m]), dtype=float) for leg in legs], axis=1)
    _pin_edges(values, edges[m], lo_anchor, hi_anchor)
    for j in range(m, 0, -1):                             # segment j: [t_{j-1}, t_j], 0-based index j - 1
        seg = j - 1
        edge = edges[j]
        nodes, weights, lo_anchor, hi_anchor = grids[j]
        start = x0 if j == 1 else grids[j - 1][0]
        excess = values - edge[None, :]
        carried = _kernel(start, nodes, nu[seg], vol, dt[seg], lo, hi) @ (weights[:, None] * excess)
        carried += _barrier_correction(start, nodes, excess, lo_anchor, hi_anchor, nu[seg], nu[seg + 1],
                                       r[seg + 1], edge, discounted, vol, dt[seg], lo, hi)
        start_spots = np.exp(start)
        if np.any(edge != 0.0):
            carried += np.asarray(survival(start_spots, r[seg], q[seg], dt[seg]), dtype=float)[:, None] * edge[None, :]
        carried *= np.where(discounted, math.exp(-r[seg] * dt[seg]), 1.0)[None, :]
        for i, leg in enumerate(legs):
            hit = leg.hit if (leg.hit is None or callable(leg.hit)) else leg.hit[seg]
            if hit is not None:
                carried[:, i] += np.asarray(hit(start_spots, r[seg], q[seg], dt[seg]), dtype=float)
        if j > 1:
            _pin_edges(carried, edges[j - 1], grids[j - 1][2], grids[j - 1][3])
        values = carried
    return values if many else values[0]


def _pin_edges(values: np.ndarray, edge: np.ndarray, lo_anchor: bool, hi_anchor: bool) -> None:
    if lo_anchor:
        values[0] = edge
    if hi_anchor:
        values[-1] = edge


def _knot_grid(lo: Optional[float], hi: Optional[float], centre_low: float, centre_high: float, half: float,
               step: float):
    """``(nodes, trapezoid weights, starts on the lower barrier, ends on the upper barrier)``: a uniform log-spot
    grid on the live part of ``centre_low - half .. centre_high + half``, a barrier inside that window a node."""
    half = min(half, _LOG_REACH)
    a, b = centre_low - half, centre_high + half
    lo_anchor = lo is not None and lo >= a
    hi_anchor = hi is not None and hi <= b
    if lo is not None:
        a = max(a, lo)
    if hi is not None:
        b = min(b, hi)
    # a grid hung from one barrier must not run past the other: then it spans the corridor
    if lo_anchor and not hi_anchor and hi is not None and a + step * math.ceil((b - a) / step) >= hi:
        b, hi_anchor = hi, True
    if hi_anchor and not lo_anchor and lo is not None and b - step * math.ceil((b - a) / step) <= lo:
        a, lo_anchor = lo, True
    count = max(8, int(math.ceil((b - a) / step)))
    if count + 1 > MAX_GRID_POINTS:
        raise NumericalError(
            f"continuous barrier on a term curve: a knot's grid needs {count + 1} points (a segment far shorter than "
            f"its neighbour), above {MAX_GRID_POINTS}; use {_NUMERICAL_ENGINES}")
    if hi_anchor and not lo_anchor:
        nodes = b - step * np.arange(count, -1, -1)
    elif lo_anchor and not hi_anchor:
        nodes = a + step * np.arange(count + 1)
    else:
        nodes = np.linspace(a, b, count + 1)
    h = nodes[1] - nodes[0]
    weights = np.full(nodes.size, h)
    weights[0] = weights[-1] = 0.5 * h
    return nodes, weights, lo_anchor, hi_anchor


def _images(x: np.ndarray, sigma_t: float, lo: Optional[float], hi: Optional[float]):
    """``(source, sign)`` pairs of the method of images for absorbing barriers at ``lo`` / ``hi``."""
    if lo is not None and hi is not None:
        span = hi - lo
        count = int(math.ceil((12.0 * sigma_t + span) / (2.0 * span)))
        out = []
        for k in range(-count, count + 1):
            out.append((x + 2.0 * k * span, 1.0))
            out.append((2.0 * lo - x + 2.0 * k * span, -1.0))
        return out
    barrier = lo if lo is not None else hi
    if barrier is None:
        return [(x, 1.0)]
    return [(x, 1.0), (2.0 * barrier - x, -1.0)]


def _kernel(x: np.ndarray, y: np.ndarray, nu: float, vol: float, dt: float, lo, hi) -> np.ndarray:
    """Killed transition density from log-spot ``x`` (rows) to ``y`` (columns) over ``dt`` with drift ``nu``:
    sum over images ``z`` of ``sign exp(nu (z - x) / vol^2) N(y; z + nu dt, vol^2 dt)``, one exponent each."""
    sigma_t = vol * math.sqrt(dt)
    var = sigma_t * sigma_t
    out = np.zeros((x.size, y.size))
    for source, sign in _images(x[:, None], sigma_t, lo, hi):
        gap = y[None, :] - source - nu * dt
        out += sign * np.exp(nu * (source - x[:, None]) / (vol * vol) - gap * gap / (2.0 * var))
    return out / (sigma_t * _SQRT_2PI)


def _kernel_slope_at(x: np.ndarray, y: float, nu: float, vol: float, dt: float, lo, hi) -> np.ndarray:
    """``d/dy`` of the killed density at the barrier ``y``, for each ``x``."""
    sigma_t = vol * math.sqrt(dt)
    var = sigma_t * sigma_t
    out = np.zeros(x.size)
    for source, sign in _images(x, sigma_t, lo, hi):
        gap = y - source - nu * dt
        out += sign * np.exp(nu * (source - x) / (vol * vol) - gap * gap / (2.0 * var)) * (-gap / var)
    return out / (sigma_t * _SQRT_2PI)


def _barrier_correction(start, nodes, excess, lo_anchor, hi_anchor, nu_here, nu_next, rate_next, edge, discounted,
                        vol, dt, lo, hi) -> np.ndarray:
    """The ``h^4`` Euler-Maclaurin term of the trapezoid rule at each barrier node.

    On ``[b, oo)`` with ``f = K U`` (``U = V - c`` vanishing on the barrier, the killed density too) the rule's error
    starts at ``-(h^4 / 720) f'''(b)``; ``f'''(b) = 3 K_y(b) [U''(b) + 2 nu U'(b) / vol^2]`` since ``K_yy = 2 nu K_y
    / vol^2`` there (forward equation, absorbing barrier). ``U''(b)`` comes from the next segment's backward equation
    on the barrier (``U`` constant in time there): ``vol^2 U'' / 2 + nu' U' - rho (U + c) = 0``, ``rho`` the next
    forward rate for a discounted leg; ``U'(b)`` a 5-point one-sided difference. An upper barrier mirrors the sign.
    """
    out = np.zeros((start.size, excess.shape[1]))
    if nodes.size < 5:
        return out
    h = nodes[1] - nodes[0]
    var = vol * vol
    source = np.where(discounted, rate_next, 0.0) * edge
    for anchored, index, sign in ((lo_anchor, 0, -1.0), (hi_anchor, -1, 1.0)):
        if not anchored:
            continue
        if index == 0:
            slope = (-25.0 * excess[0] + 48.0 * excess[1] - 36.0 * excess[2] + 16.0 * excess[3] - 3.0 * excess[4]) / (
                12.0 * h)
        else:
            slope = (25.0 * excess[-1] - 48.0 * excess[-2] + 36.0 * excess[-3] - 16.0 * excess[-4]
                     + 3.0 * excess[-5]) / (12.0 * h)
        curvature = (2.0 / var) * (source - nu_next * slope)
        bracket = curvature + 2.0 * nu_here * slope / var
        k_y = _kernel_slope_at(start, nodes[index], nu_here, vol, dt, lo, hi)
        out += sign * (h ** 4 / 720.0) * 3.0 * k_y[:, None] * bracket[None, :]
    return out


def double_hit_value(spots: np.ndarray, rate: float, div: float, vol: float, dt: float, lower: float,
                     upper: float) -> np.ndarray:
    """``E[exp(-r tau) 1{tau <= dt}]`` for the first exit of ``(lower, upper)``, flat coefficients:
    ``1 - exp(-r dt) P(dt) - r int_0^dt exp(-r s) P(s) ds`` (``P`` the double no-touch), the integral by
    Gauss-Legendre in ``u = sqrt(s)``, where ``P`` is smooth from ``u = 0`` on."""
    spots = np.asarray(spots, dtype=float)
    end = double_no_touch(spots, dt, rate, div, vol, lower, upper)
    if is_zero(rate):
        return 1.0 - end
    nodes, weights = np.polynomial.legendre.leggauss(DOUBLE_HIT_ORDER)
    root = math.sqrt(dt)
    u = 0.5 * root * (nodes + 1.0)
    du = 0.5 * root * weights
    s = u * u
    inside = double_no_touch(spots[:, None], s[None, :], rate, div, vol, lower, upper)
    integral = inside @ (np.exp(-rate * s) * 2.0 * u * du)
    return 1.0 - math.exp(-rate * dt) * end - rate * integral
