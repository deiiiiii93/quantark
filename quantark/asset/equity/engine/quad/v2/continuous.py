"""Constant-coefficient continuous KI with full survival-kernel derivatives.

On the safe side of the log barrier ``B`` the not-knocked-in value adds the survival integral of
``diff = alive - hit``:

    ∫ diff(y) N(y; x + mean, v) (1 - e^{-2 (x - B)(y - B) / v}) dy  =  F(x) - w(x) F(2B - x),

with ``F`` the Gaussian readout of ``diff`` and the reflection weight ``w = e^{c (x - B)}``, ``c = -2 mean / v``.
Reflection forms ``w`` times an image that is known only approximately, so every safe query takes one of three exact
regimes, each accurate to ``REFLECTION_TOLERANCE`` of the scale ``S`` of ``diff``:

1. reflection, where the image's error times ``w`` stays within the tolerance;
2. the forward term alone, where the whole image term, ``|w F(2B - x)| <= S e^{lw} Phi_c(z*)``, does (``z*`` the
   barrier's distance, in SDs, from the mirrored start);
3. the survival integral itself (``survival_points`` / ``survival_kernel``), which never forms ``w``.

The two readouts know their image differently. The barrier-aligned grid readout (``reflection_regimes``) takes it
from the mirrored node of a native convolution, whose round-off is absolute, ``eps S``: reflection needs
``eps e^{|lw|}`` within the tolerance (``|lw| <= ~13``). The pointwise readout (``pointwise_regimes``, value and two
derivatives) reads it to relative precision but only within ``tail_sd`` SDs of the mirrored start: reflection needs
the weighted mass beyond that window within the tolerance, which fails on long intervals (``|mean| / sd >~ 5``) whose
barrier lies outside the window while the image term is still O(1).
"""
import numpy as np
from scipy.special import log_ndtr
from .basis import gauss
from .contract import Function, Piece, Source
from .gaussian import readout


# All native engines use the same coefficient-model classification and knots.
from quantark.asset.equity.engine.continuous_ki_support import continuous_time_grid

#: Accuracy of every readout regime, relative to the scale of ``alive - hit`` the image reaches.
REFLECTION_TOLERANCE = 1e-10
#: The largest ``|log weight|`` whose grid reflection keeps the amplified round-off ``eps e^{|lw|}`` within
#: ``REFLECTION_TOLERANCE`` (``ln(1e-10 / 2.2e-16) ~ 13.0``).
REFLECTION_LOG_WEIGHT = float(np.log(REFLECTION_TOLERANCE / np.finfo(float).eps))
_LOG_TOLERANCE = float(np.log(REFLECTION_TOLERANCE))
_LOG_SQRT_2PI = 0.5 * float(np.log(2 * np.pi))
#: Overflow guard of the pointwise reflection: ``e^{500}`` times an O(1) image stays finite.
_MAX_LOG_WEIGHT = 500.0


def _image_side(x, mean, variance, barrier, reverse):
    """``(log weight, z*)``: ``z*`` the barrier's distance, in SDs, from the mirrored start ``2B - x + mean`` (the
    image integrates the safe side beyond it, at most ``S Phi_c(z*)``)."""
    x = np.asarray(x, dtype=float)
    log_weight = -2 * mean / variance * (x - barrier)
    z = ((barrier - x + mean) if reverse else (x - barrier - mean)) / np.sqrt(variance)
    return log_weight, z


def _log_image_tail(z, mean, variance):
    """Log bound, relative to ``S``, on the image's mass beyond ``z`` SDs and on its first two ``x`` derivatives with
    the weight's factors: ``2 (1 + |c| + 1/sd)^2 (Phi_c(z) + phi(z)(1 + |z|))``."""
    c, sd = 2 * abs(mean) / variance, np.sqrt(variance)
    density = -0.5 * z * z - _LOG_SQRT_2PI + np.log1p(np.abs(z))
    return np.logaddexp(log_ndtr(-z), density) + np.log(2.0) + 2 * np.log1p(c + 1 / sd)


def reflection_regimes(x, mean, variance, barrier, reverse):
    """``(reflect, forward_only, survival)`` masks over safe-side log spots ``x`` of the grid readout (module
    docstring): its image is a native convolution node, exact to the absolute round-off ``eps S``."""
    log_weight, z = _image_side(x, mean, variance, barrier, reverse)
    reflect = np.abs(log_weight) <= REFLECTION_LOG_WEIGHT
    forward_only = ~reflect & (log_weight + log_ndtr(-z) <= _LOG_TOLERANCE)
    return reflect, forward_only, ~reflect & ~forward_only


def pointwise_regimes(x, mean, variance, barrier, reverse, params):
    """``(reflect, forward_only, survival)`` masks over safe-side log spots ``x`` of the pointwise readout (value and
    two derivatives): its image is read to relative precision but only within ``params.tail_sd`` SDs of the mirrored
    start, so reflection needs the weighted mass beyond ``max(z*, tail_sd)`` below the tolerance (and a finite
    weight)."""
    log_weight, z = _image_side(x, mean, variance, barrier, reverse)
    reflect = (log_weight < _MAX_LOG_WEIGHT) & (
        log_weight + _log_image_tail(np.maximum(z, params.tail_sd), mean, variance) <= _LOG_TOLERANCE)
    forward_only = ~reflect & (log_weight + _log_image_tail(z, mean, variance) <= _LOG_TOLERANCE)
    return reflect, forward_only, ~reflect & ~forward_only


def survival_points(breaks, edges, x, mean, variance, barrier, reverse, params):
    """Gauss-Legendre nodes ``y`` and weights of the survival integral for the safe-side log spots ``x``.

    One panel set serves every ``x``: the safe side of ``[min x + mean - tail, max x + mean + tail]`` cut at the value
    breaks, the source mesh ``edges`` and every half SD, ``params.readout_order`` nodes per panel.
    """
    sd = np.sqrt(variance)
    tail = params.tail_sd * sd
    lo, hi = float(np.min(x)) + mean - tail, float(np.max(x)) + mean + tail
    lo, hi = (lo, min(hi, barrier)) if reverse else (max(lo, barrier), hi)
    if lo >= hi:
        return np.zeros(0), np.zeros(0)
    breaks = np.asarray(breaks, dtype=float)
    edges = np.asarray(edges, dtype=float)
    cuts = np.unique(np.r_[lo, hi, breaks[(breaks > lo) & (breaks < hi)], edges[(edges > lo) & (edges < hi)],
                           np.arange(lo, hi, 0.5 * sd)[1:]])
    gx, gw = gauss(params.readout_order)
    half, mid = (cuts[1:] - cuts[:-1]) / 2, (cuts[1:] + cuts[:-1]) / 2
    return (mid[:, None] + half[:, None] * gx).ravel(), (half[:, None] * gw).ravel()


def survival_kernel(x, y, weights, mean, variance, barrier, params, derivatives=False):
    """Quadrature kernels ``K[d][i, j]`` of the survival integral and (``derivatives``) its first two ``x``
    derivatives: ``Σ_j K[d][i, j] diff(y_j)`` is the ``d``-th at ``x[i]``."""
    x = np.asarray(x, dtype=float)[:, None]
    sd = np.sqrt(variance)
    z = (y[None, :] - x - mean) / sd
    density = weights[None, :] * np.exp(-0.5 * z * z) / (sd * np.sqrt(2 * np.pi)) * (np.abs(z) <= params.tail_sd)
    exponent = -2 * (x - barrier) * (y[None, :] - barrier) / variance
    survive = -np.expm1(exponent)
    if not derivatives:
        return (density * survive,)
    hit = np.exp(exponent)
    ax = -2 * (y[None, :] - barrier) / variance
    score = z / sd
    return (
        density * survive,
        density * (score * survive - hit * ax),
        density * ((score * score - 1 / variance) * survive - 2 * score * hit * ax - hit * ax * ax),
    )


def survival_rows(n_points, n_queries, params, kernels=1):
    """Queries per kernel block within the workspace budget: ``survival_kernel`` holds about six block-sized arrays
    for the value and twelve with the derivatives."""
    return max(1, min(n_queries, params.max_work_bytes // (8 * max(1, n_points) * (6 if kernels == 1 else 12))))


def source_edges(function):
    """The cell edges, in log spot, of every grid source ``function`` reads (where its values have kinks)."""
    return [e for p in function.pieces for s in p.sources for e in (s.grid.mesh.edges - s.shift)]


def _survival_quadrature(diff, x, mean, variance, barrier, reverse, params, edges, derivatives=False):
    """``(1 + 2 derivatives, channels, len(x))``: the survival integral of ``diff`` at the safe-side ``x``, panels cut
    at ``edges``; one product per channel so that a channel's arithmetic does not depend on how many channels the
    recursion carries (spec D23)."""
    rows = 3 if derivatives else 1
    out = np.zeros((rows, diff.channels, len(x)))
    breaks = [b for p in diff.pieces for b in (p.lo, p.hi) if np.isfinite(b)]
    y, weights = survival_points(breaks, edges, x, mean, variance, barrier, reverse, params)
    if not len(y):
        return out
    values = np.zeros((diff.channels, len(y)))
    for p in diff.pieces:
        inside = (y >= p.lo) & (y < p.hi)
        if inside.any():
            values[:, inside] = p.value(y[inside])
    block = survival_rows(len(y), len(x), params, rows)
    for i0 in range(0, len(x), block):
        kernels = survival_kernel(x[i0:i0 + block], y, weights, mean, variance, barrier, params, derivatives)
        for d, kernel in enumerate(kernels):
            for c in range(diff.channels):
                out[d, c, i0:i0 + block] = kernel @ values[c]
    return out


def _difference(alive, hit, barrier, reverse):
    cuts = sorted({-np.inf, np.inf, barrier, *alive.breaks, *hit.breaks})
    pieces = []
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        if (reverse and lo >= barrier) or (not reverse and hi <= barrier):
            continue
        a = next(p for p in alive.pieces if p.lo <= lo and p.hi >= hi)
        b = next(p for p in hit.pieces if p.lo <= lo and p.hi >= hi)
        pieces.append(
            Piece(
                lo,
                hi,
                a.cash - b.cash,
                a.asset - b.asset,
                a.sources
                + tuple(Source(s.grid, -s.weight, s.shift) for s in b.sources),
            )
        )
    return Function(tuple(pieces))


def continuous_readout(
    alive, hit, x, mean, variance, discount, barrier, reverse, params
):
    """D E[B + 1(no hit)*(A-B)], including derivatives of the hit factor.

    Each safe query takes the regime ``pointwise_regimes`` gives it: reflection, the forward readout alone, or the
    survival integral. No barrier shift or discrete-monitoring approximation is used.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    if variance == 0:
        shifted = (alive.shifted(mean, discount), hit.shifted(mean, discount))
        mapped = deterministic_continuous(shifted, ((0, 1),), barrier, reverse, mean)[0]
        return readout(mapped, x, 0.0, 0.0, 1.0, params)
    result = readout(hit, x, mean, variance, discount, params)
    safe = x < barrier if reverse else x > barrier
    at = np.abs(x - barrier) <= 8 * np.spacing(max(1.0, abs(barrier)))
    result[1:, :, at] = np.nan
    if not np.any(safe):
        return result
    diff = _difference(alive, hit, barrier, reverse)
    xx = x[safe]
    c = -2 * mean / variance
    log_weight = c * (xx - barrier)
    ordinary, forward_only, survival = pointwise_regimes(xx, mean, variance, barrier, reverse, params)
    addition = np.zeros((3, alive.channels, len(xx)))
    plain = ordinary | forward_only
    if np.any(plain):
        forward = readout(diff, xx[plain], mean, variance, 1.0, params)
        addition[:, :, plain] = forward
        if np.any(ordinary):
            image = readout(diff, 2 * barrier - xx[ordinary], mean, variance, 1.0, params)
            w = np.exp(log_weight[ordinary])
            reflected = forward[:, :, ordinary[plain]]
            addition[0, :, ordinary] = (reflected[0] - w * image[0]).T
            addition[1, :, ordinary] = (reflected[1] - w * (c * image[0] - image[1])).T
            addition[2, :, ordinary] = (
                reflected[2] - w * (c * c * image[0] - 2 * c * image[1] + image[2])
            ).T
    if np.any(survival):
        addition[:, :, survival] = _survival_quadrature(
            diff, xx[survival], mean, variance, barrier, reverse, params, source_edges(diff), derivatives=True
        )
    result[:, :, safe] += discount * addition
    result[1:, :, at] = np.nan
    return result


def deterministic_continuous(states, pairs, barrier, reverse, mean):
    result = list(states)
    # Deterministic log paths are straight lines for constant coefficients;
    # hitting is determined by the two interval endpoints.
    boundary = min(barrier, barrier - mean) if reverse else max(barrier, barrier - mean)
    for alive, hit in pairs:
        pieces = []
        for source, lo, hi in (
            ((states[alive], -np.inf, boundary), (states[hit], boundary, np.inf))
            if reverse
            else ((states[hit], -np.inf, boundary), (states[alive], boundary, np.inf))
        ):
            for p in source.pieces:
                a, b = max(lo, p.lo), min(hi, p.hi)
                if a < b:
                    pieces.append(Piece(a, b, p.cash, p.asset, p.sources))
        p = next(p for p in states[hit].pieces if p.lo <= boundary < p.hi)
        result[alive] = Function(tuple(pieces), ((boundary, p),))
    return tuple(result)


def continuous_grid_readout(alive, hit, mean, variance, discount, barrier, reverse, op, rolled_hit=None):
    """Value-only reflection on the barrier-aligned Gaussian grid.

    Reflection permutes Gaussian nodes exactly. Plain native convolutions can
    therefore supply both terms; mirrored queries outside the mesh take the
    pointwise readout. Nodes outside the reflection regime take the forward
    convolution alone or the survival integral (``reflection_regimes``).
    """
    mesh, params = op.mesh, op.params
    x = op.nodes.ravel()
    coordinate = (2*barrier - 2*mesh.lo) / mesh.h
    aligned = abs(coordinate - round(coordinate)) <= 1e-9
    shifted = any(s.shift != 0 or s.grid.mesh != mesh for f in (alive, hit) for p in f.pieces for s in p.sources)
    if params.continuous_grid_backend == 'pointwise' or not aligned or shifted:
        return continuous_readout(alive, hit, x, mean, variance, discount, barrier, reverse, params)[0].reshape(alive.channels, mesh.cells, mesh.order)
    base = op.integrate(hit, mean, variance, discount) if rolled_hit is None else rolled_hit
    result = base.reshape(alive.channels, -1).copy()
    safe = x < barrier if reverse else x > barrier
    indices = np.flatnonzero(safe)
    if not len(indices):
        return result.reshape(alive.channels, mesh.cells, mesh.order)
    diff = _difference(alive, hit, barrier, reverse)
    forward = op.integrate(diff, mean, variance, 1.0)
    cells = indices // mesh.order
    nodes = indices % mesh.order
    mirror_cells = int(round(coordinate)) - cells - 1
    mirror_nodes = mesh.order - nodes - 1
    inside = (mirror_cells >= 0) & (mirror_cells < mesh.cells)
    ordinary, forward_only, survival = reflection_regimes(x[indices], mean, variance, barrier, reverse)
    image = np.zeros((alive.channels, len(indices)))
    if inside.any():
        image[:, inside] = forward[:, mirror_cells[inside], mirror_nodes[inside]]
    outside = ordinary & ~inside
    if outside.any():
        mirrors = 2 * barrier - x[indices[outside]]
        if image_reaches_barrier(mirrors, mean, variance, barrier, reverse, params):
            image[:, outside] = readout(diff, mirrors, mean, variance, 1.0, params)[0]
    log_weight = -2*mean/variance * (x[indices]-barrier)
    flat = forward.reshape(alive.channels, -1)
    result[:, indices[ordinary]] += discount * (
        flat[:, indices[ordinary]] - np.exp(log_weight[ordinary])*image[:, ordinary]
    )
    result[:, indices[forward_only]] += discount * flat[:, indices[forward_only]]
    if survival.any():
        result[:, indices[survival]] += discount * _survival_quadrature(
            diff, x[indices[survival]], mean, variance, barrier, reverse, params, mesh.edges,
        )[0]
    op.backends_used.add('continuous_reflection_grid')
    return result.reshape(alive.channels, mesh.cells, mesh.order)


def image_reaches_barrier(mirrors, mean, variance, barrier, reverse, params):
    """Beyond the source window and 40 SD from both tilted means, all image values round to zero."""
    sd = np.sqrt(variance)
    distance = (mirrors.min() + mean - barrier) if reverse else (barrier - mirrors.max() - mean)
    return distance <= max(params.tail_sd, 40 + sd) * sd
