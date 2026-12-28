"""Raw-SVI slice fit (spec WP4.2).

w(y) = a + b * (rho * (y - m) + sqrt((y - m)^2 + sigma^2)) in forward
log-moneyness y, per expiry. Constraints: b >= 0, |rho| < 1, sigma > 0,
a + b*sigma*sqrt(1 - rho^2) >= 0 (slice positivity), the Lee wing bound
b * (1 + |rho|) <= 2 (the base constraints alone do not imply it) and no
butterfly arbitrage, the Gatheral g(y) >= 0 on a dense grid; policy: one
constrained refit when the free fit breaks one of them, then fail loudly.

For a given (m, sigma) the model is linear in (a, b*rho*sigma, b*sigma), so
the starts come from an exact linear solve on a small (m, sigma) grid that
follows the quotes. Each start is then polished with exact derivatives: for
the free fit by Levenberg-Marquardt, first on (m, ln sigma) with the linear
parameters solved, then on all five within their bounds, which are met
exactly; for the refit by sequential quadratic programming on the exact
constraints. The answer is therefore a property of the quotes, not of where a
line search on finite-difference gradients stops.

Deterministic: fixed start grid, no RNG.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from quantark.util.exceptions import NumericalError, ValidationError
from quantark.util.numerical import Tolerance

LEE_WING_BOUND = 2.0          # max total-variance wing slope (Lee moment bound)
BUTTERFLY_TOL = -1e-8         # min allowed g(y) on the dense grid (spec WP4.2)
DENSE_Y = np.arange(-1.5, 1.5 + 1e-12, 0.01)
# round-off allowed in the slice minimum a + b*sigma*sqrt(1 - rho^2) of a fit that sits on positivity
_POSITIVITY_TOL = 1e-14
_RHO_MAX = 0.999
_SIGMA_MIN, _SIGMA_MAX = 1e-4, 5.0
_A_MIN = -1.0
#: free-fit starts polished, and arbitrage-free starts of the refit (local minima of the start grid, best first; the
#: refit adds the best node of each skew family)
_FREE_STARTS = 5
_REFIT_STARTS = 4
#: wing shrinkage tried per (m, sigma) node for an arbitrage-free start, and fixed skews beside the fitted one
_WING_SCALES = (1.0, 0.85, 0.7, 0.5, 0.3, 0.15, 0.05)
_REFIT_SKEWS = (-_RHO_MAX, -0.95, -0.6, 0.0, 0.6, 0.95, _RHO_MAX)
#: a polish stops after three steps in a row that lower the objective by less than this fraction
_LM_DECREASE = 1e-12
_LM_MAX_STEPS = 400
#: the scaled objective of an exact fit (squared relative round-off)
_EXACT_FIT = 1e-30


@dataclass(frozen=True)
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def total_variance(self, y):
        y = np.asarray(y, dtype=float)
        d = y - self.m
        return self.a + self.b * (
            self.rho * d + np.sqrt(d * d + self.sigma * self.sigma)
        )

    def _w_derivatives(self, y):
        y = np.asarray(y, dtype=float)
        d = y - self.m
        root = np.sqrt(d * d + self.sigma * self.sigma)
        w = self.a + self.b * (self.rho * d + root)
        w1 = self.b * (self.rho + d / root)
        w2 = self.b * self.sigma * self.sigma / (root ** 3)
        return w, w1, w2

    def g(self, y):
        """Gatheral butterfly function; g(y) >= 0 <=> no butterfly arb."""
        w, w1, w2 = self._w_derivatives(y)
        y = np.asarray(y, dtype=float)
        term = 1.0 - y * w1 / (2.0 * w)
        return term * term - (w1 * w1 / 4.0) * (1.0 / w + 0.25) + w2 / 2.0

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass(frozen=True)
class SVISliceFit:
    params: SVIParams
    expiry_t: float
    rmse: float
    n_quotes: int
    refit_applied: bool
    calendar_refit: bool = False    # refitted against a neighbouring expiry (svi_calendar)

    def to_dict(self) -> dict:
        out = {
            "params": self.params.to_dict(),
            "expiry_t": self.expiry_t,
            "rmse": self.rmse,
            "n_quotes": self.n_quotes,
            "refit_applied": self.refit_applied,
        }
        if self.calendar_refit:
            out["calendar_refit"] = True
        return out


def _model_and_jacobian(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``w(y)`` and its derivatives in ``(a, b, rho, m, sigma)``."""
    _, b, rho, m, sigma = x
    d = y - m
    root = np.sqrt(d * d + sigma * sigma)
    wing = rho * d + root
    jac = np.stack(
        [np.ones_like(d), wing, b * d, -b * (rho + d / root), b * sigma / root], axis=1
    )
    return x[0] + b * wing, jac


def _butterfly_and_jacobian(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Gatheral's ``g(y)`` (:meth:`SVIParams.g`) and its derivatives in the parameters."""
    _, b, rho, m, sigma = x
    d = y - m
    root = np.sqrt(d * d + sigma * sigma)
    cube, fifth = root ** 3, root ** 5
    zero = np.zeros_like(d)
    w, dw = _model_and_jacobian(x, y)
    w1 = b * (rho + d / root)
    w2 = b * sigma * sigma / cube
    dw1 = np.stack(
        [zero, rho + d / root, b + zero, -b * sigma * sigma / cube, -b * d * sigma / cube], axis=1
    )
    dw2 = np.stack(
        [zero, sigma * sigma / cube, zero, 3.0 * b * sigma * sigma * d / fifth,
         b * (2.0 * sigma / cube - 3.0 * sigma ** 3 / fifth)], axis=1
    )
    term = 1.0 - y * w1 / (2.0 * w)
    g = term * term - (w1 * w1 / 4.0) * (1.0 / w + 0.25) + w2 / 2.0
    by_w = term * y * w1 / (w * w) + w1 * w1 / (4.0 * w * w)
    by_w1 = -term * y / w - (w1 / 2.0) * (1.0 / w + 0.25)
    return g, by_w[:, None] * dw + by_w1[:, None] * dw1 + 0.5 * dw2


@dataclass(frozen=True)
class _Slice:
    """One slice's quotes in the units of its own variance (short expiries have ``w ~ 1e-3``)."""

    y: np.ndarray
    w: np.ndarray
    weights: np.ndarray       # sum to 1
    root_weights: np.ndarray  # sqrt(weights) / mean(w): the residuals' scale
    level: float              # mean total variance
    span: float
    lower: np.ndarray
    upper: np.ndarray

    @classmethod
    def of(cls, y: np.ndarray, w: np.ndarray, weights: np.ndarray) -> "_Slice":
        level = float(np.mean(w))
        return cls(
            y=y, w=w, weights=weights, root_weights=np.sqrt(weights) / level, level=level,
            span=max(float(np.ptp(y)), 1e-3),
            lower=np.array([_A_MIN, 0.0, -_RHO_MAX, float(y.min()) - 1.0, _SIGMA_MIN]),
            upper=np.array([4.0 * float(w.max()), LEE_WING_BOUND, _RHO_MAX, float(y.max()) + 1.0, _SIGMA_MAX]),
        )

    def residuals(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        model, jac = _model_and_jacobian(x, self.y)
        return self.root_weights * (model - self.w), self.root_weights[:, None] * jac

    def objective(self, x: np.ndarray) -> float:
        r, _ = self.residuals(x)
        return float(r @ r)


def _admissible(x: np.ndarray) -> bool:
    """Positive, within the Lee bound and free of butterfly arbitrage on the dense grid."""
    a, b, rho, _, sigma = x
    if a + b * sigma * np.sqrt(1.0 - rho * rho) < -_POSITIVITY_TOL or b * (1.0 + abs(rho)) > LEE_WING_BOUND + 1e-9:
        return False
    with np.errstate(all="ignore"):
        g = SVIParams(*x).g(DENSE_Y)
    return bool(np.all(np.isfinite(g)) and np.min(g) >= BUTTERFLY_TOL)


# ----------------------------------------------------------------------------------------------- starts


def _grid(ms: np.ndarray, sigmas: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    m, sigma = np.meshgrid(ms, sigmas, indexing="ij")
    return m.ravel(), sigma.ravel()


def _grid_minima(value: np.ndarray, points: np.ndarray, shape: Tuple[int, int], count: int) -> List[np.ndarray]:
    """``points`` at the finite local minima of ``value`` on the grid (8 neighbours), best first."""
    grid = value.reshape(shape)
    padded = np.pad(grid, 1, constant_values=np.inf)
    lowest = np.isfinite(grid)
    for i in (0, 1, 2):
        for j in (0, 1, 2):
            if (i, j) != (1, 1):
                lowest &= grid <= padded[i:i + shape[0], j:j + shape[1]]
    index = np.flatnonzero(lowest)
    return [points[k] for k in index[np.argsort(value[index], kind="stable")][:count]]


def _free_starts(s: _Slice) -> List[np.ndarray]:
    """Best ``(a, b, rho)`` per ``(m, sigma)`` node: the linear least squares, or its best on ``|rho| = 0.999``.

    ``m`` runs over the quotes, their midpoints and a margin, ``sigma`` from its floor up: with noisy quotes the
    objective has a separate minimum per kink between two quotes, which a coarser grid steps over."""
    quotes = np.unique(s.y)
    margin = s.span * np.array([0.2, 0.5, 1.0])
    ms = np.unique(np.concatenate(
        [quotes[0] - margin, quotes, 0.5 * (quotes[1:] + quotes[:-1]), quotes[-1] + margin]))
    ms = ms[(ms > s.lower[3]) & (ms < s.upper[3])]
    sigmas = np.concatenate([[_SIGMA_MIN], np.geomspace(0.01 * s.span, min(4.0 * s.span, _SIGMA_MAX), 12)])
    m, sigma = _grid(ms, sigmas)
    z = (s.y[None, :] - m[:, None]) / sigma[:, None]
    q = np.sqrt(z * z + 1.0)
    one = np.ones_like(z)
    best = np.full(m.size, np.inf)
    points = np.zeros((m.size, 5))

    def solve(columns: Sequence[np.ndarray]) -> np.ndarray:
        # normal equations on columns of unit norm, with a round-off ridge for nodes whose columns are parallel
        norms = [np.sqrt((c * c) @ s.weights) for c in columns]
        unit = [c / k[:, None] for c, k in zip(columns, norms)]
        n = len(columns)
        gram, rhs = np.empty((m.size, n, n)), np.empty((m.size, n, 1))
        for i in range(n):
            rhs[:, i, 0] = (unit[i] * s.w) @ s.weights
            for j in range(i, n):
                gram[:, i, j] = gram[:, j, i] = (unit[i] * unit[j]) @ s.weights
        return np.linalg.solve(gram + 1e-13 * np.eye(n), rhs)[..., 0] / np.stack(norms, axis=1)

    def keep(a: np.ndarray, tilt: np.ndarray, wing: np.ndarray) -> None:
        nonlocal best
        ok = (
            (wing > 0.0) & (np.abs(tilt) <= _RHO_MAX * wing * (1.0 + 1e-12))
            & (wing + np.abs(tilt) <= LEE_WING_BOUND * sigma) & (a >= _A_MIN)
            & (a + np.sqrt(np.maximum(wing * wing - tilt * tilt, 0.0)) >= 0.0)
        )
        miss = a[:, None] + tilt[:, None] * z + wing[:, None] * q - s.w
        value = (miss * miss) @ s.weights
        take = ok & (value < best)
        best = np.where(take, value, best)
        rho = np.clip(tilt[take] / wing[take], -_RHO_MAX, _RHO_MAX)
        points[take] = np.stack([a[take], wing[take] / sigma[take], rho, m[take], sigma[take]], axis=1)

    full = solve([one, z, q])
    keep(full[:, 0], full[:, 1], full[:, 2])
    for rho in (-_RHO_MAX, _RHO_MAX):
        edge = solve([one, q + rho * z])
        keep(edge[:, 0], rho * edge[:, 1], edge[:, 1])
    level = float(s.weights @ s.w)
    flat = np.array([level, 0.0, 0.0, float(s.weights @ s.y), min(s.span, _SIGMA_MAX)])
    return _grid_minima(best, points, (ms.size, sigmas.size), _FREE_STARTS) + [flat]


def _refit_starts(s: _Slice) -> List[np.ndarray]:
    """Arbitrage-free starts: per ``(m, sigma)`` node the best fit whose wings are the least-squares wings, or those
    of a fixed skew, shrunk until ``g >= 0``, with the level that refits the quotes' weighted mean. Local minima of the
    best over the skews, then each skew's own best node (few noisy quotes can have separate optima per skew)."""
    y0, y1 = float(s.y.min()), float(s.y.max())
    margin = s.span * np.array([0.2, 0.5, 1.0, 2.0])
    ms = np.unique(np.concatenate([y0 - margin, np.linspace(y0, y1, 9), y1 + margin]))
    ms = ms[(ms > s.lower[3]) & (ms < s.upper[3])]
    sigmas = np.geomspace(0.02 * s.span, min(8.0 * s.span, _SIGMA_MAX), 12)
    m, sigma = _grid(ms, sigmas)
    z = (s.y[None, :] - m[:, None]) / sigma[:, None]
    q = np.sqrt(z * z + 1.0)
    level = float(s.weights @ s.w)
    z_mean, q_mean = z @ s.weights, q @ s.weights
    zc, qc, wc = z - z_mean[:, None], q - q_mean[:, None], s.w - level
    zz, zq, qq = (zc * zc) @ s.weights, (zc * qc) @ s.weights, (qc * qc) @ s.weights
    zw, qw = (zc * wc) @ s.weights, (qc * wc) @ s.weights
    det = zz * qq - zq * zq + 1e-13 * zz * qq
    wing = np.maximum((zz * qw - zq * zw) / det, 0.0)
    families = [(wing, np.clip((qq * zw - zq * qw) / det, -_RHO_MAX * wing, _RHO_MAX * wing))]
    for rho in _REFIT_SKEWS:
        k = qc + rho * zc
        wing = np.maximum(((k * wc) @ s.weights) / ((k * k) @ s.weights), 0.0)
        families.append((wing, rho * wing))

    dense = DENSE_Y[::6]
    e = (dense[None, :] - m[:, None]) / sigma[:, None]
    root = np.sqrt(e * e + 1.0)
    best = np.full(m.size, np.inf)
    points = np.zeros((m.size, 5))
    own_best = []
    for full_wing, full_tilt in families:
        lowest, node = np.inf, None
        for scale in _WING_SCALES:
            wing, tilt = scale * full_wing, scale * full_tilt
            a = level - tilt * z_mean - wing * q_mean
            w = a[:, None] + tilt[:, None] * e + wing[:, None] * root
            w1 = (tilt[:, None] + wing[:, None] * e / root) / sigma[:, None]
            w2 = wing[:, None] / root ** 3 / sigma[:, None] ** 2
            with np.errstate(all="ignore"):
                g = (1.0 - dense * w1 / (2.0 * w)) ** 2 - w1 * w1 / 4.0 * (1.0 / w + 0.25) + w2 / 2.0
            ok = (
                (wing > 0.0) & (np.min(w, axis=1) > 0.0) & (np.min(np.nan_to_num(g, nan=-1.0), axis=1) >= 0.0)
                & (wing + np.abs(tilt) <= LEE_WING_BOUND * sigma)
                & (a + np.sqrt(np.maximum(wing * wing - tilt * tilt, 0.0)) >= 0.0)
            )
            miss = a[:, None] + tilt[:, None] * z + wing[:, None] * q - s.w
            value = (miss * miss) @ s.weights
            take = ok & (value < best)
            best = np.where(take, value, best)
            points[take] = np.stack(
                [a[take], wing[take] / sigma[take], tilt[take] / wing[take], m[take], sigma[take]], axis=1)
            k = int(np.argmin(np.where(ok, value, np.inf)))
            if ok[k] and value[k] < lowest:
                lowest = float(value[k])
                node = np.array([a[k], wing[k] / sigma[k], tilt[k] / wing[k], m[k], sigma[k]])
        if node is not None:
            own_best.append(node)
    starts = _grid_minima(best, points, (ms.size, sigmas.size), _REFIT_STARTS)
    return starts + [node for node in own_best if not any(np.array_equal(node, start) for start in starts)]


# ----------------------------------------------------------------------------------------------- polish


def _gauss_newton_step(r, jac, free, x, lower, upper, damping) -> np.ndarray:
    """The damped Gauss-Newton step on the ``free`` parameters; one that sits on a bound and would cross it is held."""
    scale = np.sqrt(np.maximum(np.einsum("ij,ij->j", jac, jac), 1e-300))
    free = free.copy()
    step = np.zeros(x.size)
    while free.any():
        n = int(free.sum())
        system = np.vstack([jac[:, free] / scale[free], np.sqrt(damping) * np.eye(n)])
        step[:] = 0.0
        step[free] = np.linalg.lstsq(system, np.concatenate([-r, np.zeros(n)]), rcond=None)[0] / scale[free]
        crossing = free & (((x <= lower) & (step < 0.0)) | ((x >= upper) & (step > 0.0)))
        if not crossing.any():
            break
        free &= ~crossing
        step[crossing] = 0.0
    return step


def _polish(
    residuals: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    start: np.ndarray, lower: np.ndarray, upper: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Levenberg-Marquardt within bounds: ``(parameters, sum of squared residuals)``."""
    x = np.clip(start, lower, upper)
    r, jac = residuals(x)
    value = float(r @ r)
    damping, growth, small = 1e-3, 2.0, 0
    for _ in range(_LM_MAX_STEPS):
        gradient = jac.T @ r
        free = ~(((x <= lower) & (gradient > 0.0)) | ((x >= upper) & (gradient < 0.0)))
        if value < _EXACT_FIT or not free.any():
            break
        accepted = None
        while accepted is None and damping < 1e12:
            trial = np.clip(x + _gauss_newton_step(r, jac, free, x, lower, upper, damping), lower, upper)
            r_trial, jac_trial = residuals(trial)
            trial_value = float(r_trial @ r_trial)
            if trial_value < value:
                accepted = trial_value
            else:
                damping, growth = max(damping, 1e-12) * growth, 2.0 * growth
        if accepted is None:
            break
        small = small + 1 if value - accepted < _LM_DECREASE * value else 0
        x, r, jac, value = trial, r_trial, jac_trial, accepted
        damping, growth = max(damping / 5.0, 1e-14), 2.0
        if small == 3:
            break
    return x, value


def _reduced(s: _Slice, m: float, log_sigma: float):
    """The best ``(a, b, rho)`` for a given vertex: ``(parameters, residuals, their derivatives in (m, ln sigma))``,
    the linear part projected out (Golub-Pereyra's variable projection, Kaufman's form)."""
    sigma = float(np.exp(log_sigma))
    z = (s.y - m) / sigma
    q = np.sqrt(z * z + 1.0)
    basis = s.root_weights[:, None] * np.stack([np.ones_like(z), z, q], axis=1)
    target = s.root_weights * s.w
    orthonormal, triangle = np.linalg.qr(basis)
    if np.min(np.abs(np.diag(triangle))) <= Tolerance.ZERO * np.max(np.abs(np.diag(triangle))):
        return None
    level, tilt, wing = np.linalg.solve(triangle, orthonormal.T @ target)
    if wing <= 0.0:
        return None
    slope = s.root_weights * (tilt + wing * z / q)
    jac = np.stack([-slope / sigma, -slope * z], axis=1)
    jac -= orthonormal @ (orthonormal.T @ jac)
    return (np.array([level, wing / sigma, tilt / wing, m, sigma]), basis @ np.array([level, tilt, wing]) - target, jac)


def _slide(s: _Slice, start: np.ndarray) -> np.ndarray:
    """Levenberg-Marquardt on the vertex ``(m, ln sigma)`` alone, inside the parameter bounds.

    With the vertex outside the quotes the five parameters trade off along a curved, nearly flat valley, where a
    step in all five covers little ground; with the linear ones solved exactly the valley is short. A step that
    leaves the bounds is refused: :func:`_polish` finishes on them."""
    point = np.array([start[3], np.log(start[4])])
    current = _reduced(s, *point)
    if current is None or np.any(current[0] < s.lower) or np.any(current[0] > s.upper):
        return start
    x, r, jac = current
    value, damping = float(r @ r), 1e-3
    for _ in range(_LM_MAX_STEPS):
        if value < _EXACT_FIT or damping > 1e12:
            break
        scale = np.sqrt(np.maximum(np.einsum("ij,ij->j", jac, jac), 1e-300))
        system = np.vstack([jac / scale, np.sqrt(damping) * np.eye(2)])
        step = np.linalg.lstsq(system, np.concatenate([-r, np.zeros(2)]), rcond=None)[0] / scale
        # at most one unit of ln sigma and one span of m a step: the exponential must not run away
        step = np.clip(step, [-s.span, -1.0], [s.span, 1.0])
        trial = _reduced(s, *(point + step))
        if trial is None or np.any(trial[0] < s.lower) or np.any(trial[0] > s.upper):
            damping *= 4.0
            continue
        trial_value = float(trial[1] @ trial[1])
        if trial_value >= value:
            damping *= 4.0
            continue
        done = value - trial_value < _LM_DECREASE * value
        point = point + step
        x, r, jac = trial
        value, damping = trial_value, max(damping / 5.0, 1e-14)
        if done:
            break
    return x


def _constrained_polish(
    s: _Slice, start: np.ndarray, neighbour: Optional[Tuple[float, np.ndarray]] = None, tolerance: float = 0.0,
) -> Optional[Tuple[np.ndarray, float]]:
    """Least squares under the exact constraints, ``None`` when no admissible point is reached.

    ``g >= 0`` is imposed on every tenth point of the dense grid, then also at the grid points where the solution
    still breaks it, until it holds on the whole grid. ``neighbour = (side, w)`` imposes ``side * (model - w) >= 0``
    the same way (``side`` +1: stay above the total variances ``w`` on ``DENSE_Y``, -1: below), met to ``tolerance``."""
    units = np.array([s.level, s.level / s.span, 1.0, s.span, s.span])
    lower, upper = s.lower / units, s.upper / units
    x = np.clip(start, s.lower, s.upper)
    points = DENSE_Y[::10]
    touching = np.arange(0, DENSE_Y.size, 10) if neighbour is not None else None
    # SLSQP's stopping test is absolute: the objective in units of its starting value, or a flat valley stops it early
    unit = max(s.objective(x), _EXACT_FIT)

    def objective(u):
        r, jac = s.residuals(u * units)
        return float(r @ r) / unit, 2.0 * (r @ jac) * units / unit

    def constraints(u):
        a, b, rho, _, sigma = u * units
        g, _ = _butterfly_and_jacobian(u * units, points)
        floor = (a + b * sigma * np.sqrt(1.0 - rho * rho)) / s.level
        own = np.concatenate([g, [floor, LEE_WING_BOUND - b * (1.0 + rho), LEE_WING_BOUND - b * (1.0 - rho)]])
        if neighbour is None:
            return own
        side, level = neighbour
        model, _ = _model_and_jacobian(u * units, DENSE_Y[touching])
        return np.concatenate([own, side * (model - level[touching]) / s.level])

    def constraints_jacobian(u):
        _, b, rho, _, sigma = u * units
        _, by_g = _butterfly_and_jacobian(u * units, points)
        k = np.sqrt(1.0 - rho * rho)
        by_floor = np.array([1.0, sigma * k, -b * sigma * rho / k, 0.0, b * k]) / s.level
        own = np.vstack([by_g, by_floor, [0.0, -(1.0 + rho), -b, 0.0, 0.0],
                         [0.0, -(1.0 - rho), b, 0.0, 0.0]]) * units
        if neighbour is None:
            return own
        _, by_model = _model_and_jacobian(u * units, DENSE_Y[touching])
        return np.vstack([own, neighbour[0] * by_model / s.level * units])

    for _ in range(12):
        with np.errstate(all="ignore"):
            result = minimize(
                objective, x / units, jac=True, method="SLSQP", bounds=list(zip(lower, upper)),
                constraints=[{"type": "ineq", "fun": constraints, "jac": constraints_jacobian}],
                options={"maxiter": 200, "ftol": 1e-14},
            )
            x = np.clip(result.x * units, s.lower, s.upper)
            if not np.all(np.isfinite(x)):
                return None
            g = SVIParams(*x).g(DENSE_Y)
        if not np.all(np.isfinite(g)):
            return None
        gap = None if neighbour is None else neighbour[0] * (SVIParams(*x).total_variance(DENSE_Y) - neighbour[1])
        if _admissible(x) and (gap is None or float(gap.min()) >= -tolerance):
            return x, s.objective(x)
        points = np.union1d(points, DENSE_Y[_negative_minima(g)])
        if gap is not None:
            touching = np.union1d(touching, np.flatnonzero(_negative_minima(gap)))
    return None


def _negative_minima(values: np.ndarray) -> np.ndarray:
    """Where ``values`` has a local minimum below zero."""
    padded = np.pad(values, 1, constant_values=np.inf)
    return (values < 0.0) & (values <= padded[:-2]) & (values <= padded[2:])


def fit_svi_slice(y, w, weights, expiry_t: float) -> SVISliceFit:
    """Weighted least-squares raw-SVI fit of one total-variance slice.

    ``y``: forward log-moneyness, ``w``: total variances, ``weights``: per quote (``None``: equal). A free fit that
    breaks positivity, the Lee bound or ``g >= 0`` is refitted once under them (``refit_applied``).

    Raises:
        ValidationError: fewer than 5 quotes, unequal lengths, a value that is not finite, a total variance that is
            not positive, a negative weight or no positive one.
        NumericalError: the refit found no arbitrage-free slice.
    """
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    if y.size != w.size or y.size < 5:
        raise ValidationError("need >= 5 (y, w) points of equal length")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(w))):
        raise ValidationError("log-moneyness and total variances must be finite")
    if np.any(w <= 0.0):
        raise ValidationError("total variances must be positive")
    weights = np.ones_like(w) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != w.shape:
        raise ValidationError("need one weight per quote")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0) or not float(weights.sum()) > 0.0:
        raise ValidationError("weights must be finite and non-negative, with a positive sum")
    s = _Slice.of(y, w, weights / float(weights.sum()))

    free = sorted((_polish(s.residuals, _slide(s, start), s.lower, s.upper) for start in _free_starts(s)), key=_value)
    x = free[0][0]
    refit_applied = not _admissible(x)
    if refit_applied:
        # an admissible local optimum of the free fit competes as it is
        found = [fit for fit in free if _admissible(fit[0])]
        for start in _refit_starts(s) + [fit[0] for fit in free[:2]]:
            found.append(_constrained_polish(s, start))
        found = [fit for fit in found if fit is not None]
        if not found:
            raise NumericalError(
                f"SVI slice at T={expiry_t:g} violates butterfly no-arb after constrained refit: no arbitrage-free "
                "slice within the Lee wing bound was reached"
            )
        best = min(found, key=_value)
        for _ in range(4):
            again = _constrained_polish(s, best[0])
            if again is None or again[1] >= best[1] * (1.0 - Tolerance.RELATIVE):
                break
            best = again
        x = best[0]
    params = SVIParams(*[float(v) for v in x])
    resid = params.total_variance(y) - w
    return SVISliceFit(
        params=params,
        expiry_t=float(expiry_t),
        rmse=float(np.sqrt(np.mean(resid * resid))),
        n_quotes=int(y.size),
        refit_applied=refit_applied,
    )


def _value(fit: Tuple[np.ndarray, float]) -> float:
    return fit[1]
