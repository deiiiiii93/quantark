"""Reusable transition kernels and explicit corrections for partial cells."""
from collections import OrderedDict
from functools import lru_cache
import numpy as np
from scipy.linalg import qr

from quantark.asset.equity.engine.quad.tiles import convolve_tiles, tile_matrix
from quantark.util.exceptions import NumericalError
from .basis import gauss, lagrange
from .gaussian import affine_moments, readout
from .direct import apply_direct
from .fft import apply_fft


class ByteCache:
    def __init__(self, limit):
        self.limit, self.bytes = limit, 0
        self.entries = OrderedDict()

    def get(self, key):
        value = self.entries.get(key)
        if value is not None:
            self.entries.move_to_end(key)
        return value

    def put(self, key, value):
        if value.nbytes > self.limit:
            return
        old = self.entries.pop(key, None)
        if old is not None:
            self.bytes -= old.nbytes
        while self.bytes + value.nbytes > self.limit:
            _, old = self.entries.popitem(last=False)
            self.bytes -= old.nbytes
        self.entries[key] = value
        self.bytes += value.nbytes


#: Gauss-Legendre points per standard-normal panel of the local kernel, and the panel width (sd): a cell polynomial
#: times the density over 2 sd is integrated to round-off (S2's "Eq" form, robust at every s/h; the tests check it
#: against adaptive quadrature to 1e-12 for s/h from 1e-4 to 1.9)
_LOCAL_POINTS = 16
_LOCAL_PANEL_SD = 2.0
_TILE_WIDTH = 12
_TILE_HALO = 2 * _TILE_WIDTH
_TILE_RANK = 32


@lru_cache(maxsize=64)
def _cell_rule(order, lo, hi):
    """Cell coordinates and weighted Lagrange basis, independent of the step moments."""
    points, weights = gauss(2 * order + 8)
    coords = (hi - lo) * points / 2 + (hi + lo) / 2
    basis = lagrange((gauss(order)[0] + 1) / 2, coords)
    return coords, basis * ((hi - lo) * weights / 2)


def _basis(blocks):
    """Orthonormal span of the dominant tile directions; every use is residual-checked."""
    samples = blocks.reshape(-1, blocks.shape[-1])
    orthogonal, _, _ = qr(samples.T, pivoting=True, mode='economic')
    return orthogonal[:, :_TILE_RANK].copy()


def _partial_rows(kernel, cell, cells):
    """Target interval and weights for the contribution from a cut source cell."""
    band = len(kernel) // 2
    first, last = max(0, cell - band), min(cells, cell + band + 1)
    return first, last, kernel[cell + band - last + 1:cell + band - first + 1][::-1]


class Operator:
    def __init__(self, mesh, params, local_variance=0.0):
        """``local_variance``: intervals of smaller variance are integrated by the exact local kernel (``kernel``);
        0 (every context the mesh sizing fits) keeps today's kernels for every interval."""
        self.mesh, self.params = mesh, params
        self.local_variance = float(local_variance)
        self.cache = ByteCache(params.max_cache_bytes)
        self.backends_used = set()
        self.nodes = mesh.nodes
        self.bases = None

    def kernel(self, mean, variance, lo=0.0, hi=1.0):
        # Exact moment keys: distinct intervals are never silently rounded.
        key = (float(mean), float(variance), float(lo), float(hi))
        cached = self.cache.get(key)
        if cached is not None:
            return cached, key
        if variance < self.local_variance:
            kernel = self._local_kernel(float(mean), float(variance), float(lo), float(hi))
            self.cache.put(key, kernel)
            return kernel, key
        mesh = self.mesh
        band = max(
            1,
            int(np.ceil((abs(mean) + self.params.tail_sd * np.sqrt(variance)) / mesh.h))
            + 1,
        )
        n_sub = 2 * mesh.order + 8
        required = (2 * band + 1) * n_sub * mesh.order * 8 * 4
        if required > self.params.max_work_bytes:
            raise NumericalError(f"QUAD V2 kernel workspace requires {required} bytes")
        t, basis = _cell_rule(mesh.order, lo, hi)
        offsets = np.arange(-band, band + 1)[:, None, None] + t - mesh.theta[:, None]
        distance = offsets.reshape(-1, n_sub) * mesh.h - mean
        density = np.exp(-distance * distance / (2 * variance)) / np.sqrt(2 * np.pi * variance)
        kernel = (mesh.h * (density @ basis.T)).reshape(-1, mesh.order, mesh.order).transpose(0, 2, 1)
        self.cache.put(key, kernel)
        return kernel, key

    def _local_kernel(self, mean, variance, lo, hi):
        """The cell kernel of an interval the cells do not resolve (sub-resolution run S4).

        ``kernel[band + d, q, r]`` is the integral of source cell ``j``'s Lagrange polynomial ``L_q`` over its local
        coordinates ``[lo, hi]`` against the Gaussian density of the move from target node ``r`` of cell ``j - d``:
        in standard normal coordinates ``z``, ``t = theta_r - d + (mean + sd z) / h`` (offset ``d = j - i``), so the
        integral is ``int L_q(t(z)) phi(z) dz`` between the exact limits of ``[lo, hi]``, truncated at ``tail_sd`` as
        today's band. The limits cut fixed 2-sd panels, each integrated by 16-point Gauss-Legendre: exact to
        round-off for the degree-``order`` polynomial times the density at any s/h, where today's kernel samples the
        density on a cell grid that a step narrower than a cell aliases. The closed-form truncated moments (S2's
        "EaA") drift (4.6e-8 at s/h = 2) from the monomial expansion; this form does not.
        """
        mesh, params = self.mesh, self.params
        sd, h, theta = np.sqrt(variance), mesh.h, mesh.theta
        tail = float(params.tail_sd)
        band = max(1, int(np.ceil((abs(mean) + tail * sd) / h)) + 1)
        edges = np.r_[np.arange(-tail, tail, _LOCAL_PANEL_SD), tail]
        d = np.arange(-band, band + 1)[:, None]
        za = np.clip(((d + lo - theta) * h - mean) / sd, -tail, tail)              # (D, R)
        zb = np.clip(((d + hi - theta) * h - mean) / sd, -tail, tail)
        a = np.maximum(za[..., None], edges[:-1])                                   # (D, R, P)
        b = np.maximum(a, np.minimum(zb[..., None], edges[1:]))
        live = np.flatnonzero((b > a).any(axis=(1, 2)))
        kernel = np.zeros((2 * band + 1, mesh.order, mesh.order))
        if not len(live):
            return kernel
        a, b = a[live], b[live]
        required = a.size * _LOCAL_POINTS * (mesh.order + 3) * 8
        if required > params.max_work_bytes:
            raise NumericalError(f"QUAD V2 local kernel workspace requires {required} bytes")
        gx, gw = gauss(_LOCAL_POINTS)
        half, mid = (b - a) / 2, (b + a) / 2
        z = mid[..., None] + half[..., None] * gx                                  # (L, R, P, G)
        weights = half[..., None] * gw * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
        t = theta[None, :, None, None] - d[live][..., None, None] + (mean + sd * z) / h
        kernel[live] = np.einsum("qlrpg,lrpg->lqr", lagrange(mesh.theta, t), weights, optimize=True)
        return kernel

    def _tile_kernel(self, kernel, key):
        """Twelve cells per tile, two tiles of halo. Project the *operator*, never the event data.

        Nearby Gaussian rows are nearly dependent. Reuse one pair of bases only
        while reconstruction passes the induced infinity-norm check for each
        exact moment key. A miss retains the complete cell matrix.
        """
        cached = self.cache.get(('tiles', key))
        if cached is not None:
            return cached
        matrix = tile_matrix(kernel, _TILE_WIDTH, halo=_TILE_HALO)
        if self.mesh.order == 8 and self.mesh.cells >= 512:
            blocks = matrix.reshape(-1, matrix.shape[1], matrix.shape[1])
            if self.bases is None:
                self.bases = _basis(blocks.transpose(0, 2, 1)), _basis(blocks)
                self.cache.bytes += sum(basis.nbytes for basis in self.bases)
            source, target = self.bases
            reduced = source.T @ blocks @ target
            residual = np.abs(source @ reduced @ target.T - blocks).sum(axis=(0, 1))
            if residual.max() <= 64 * np.finfo(float).eps:
                matrix = reduced.reshape(-1, reduced.shape[-1])
        self.cache.put(('tiles', key), matrix)
        return matrix

    def _convolve(self, values, kernel, key):
        params = self.params
        backend = params.backend
        if backend == 'auto':
            cells, order = self.mesh.cells, self.mesh.order
            block_bytes = 5 * (cells + _TILE_WIDTH) * order * 8
            if (len(kernel) // 2 <= _TILE_HALO and order <= 8 and params.max_cache_bytes >= 1024**2
                    and max(2 * 1024**2, block_bytes) <= params.max_work_bytes):
                self.backends_used.add('direct')
                matrix = self._tile_kernel(kernel, key)
                bases = self.bases if matrix.shape[1] == _TILE_RANK else None
                if len(values) == 1:
                    return convolve_tiles(values, matrix, edge=True, bases=bases)
                return np.concatenate([convolve_tiles(row[None], matrix, edge=True, bases=bases) for row in values])
            backend = 'fft' if len(kernel) * cells > 10_000 else 'direct'
        self.backends_used.add(backend)
        if backend == 'fft':
            return apply_fft(kernel, values, params.max_work_bytes, self.cache, key)
        return apply_direct(kernel, values, params.max_work_bytes)

    def switch(self, states, pairs, reverse, barrier, mean, variance, discount):
        """One convolution for the hit state and the safe part of alive minus hit.

        Pack the hit state with its edge halo next to the safe spread with a zero
        halo. The latter vanishes past one kernel radius on the breach side.
        Integrate the cut cell separately, as in the general piecewise operator.
        """
        position = (barrier - self.mesh.lo) / self.mesh.h
        cells = self.mesh.cells
        if not 1 <= position < cells - 1:
            return None
        cell = int(position)
        kernel, key = self.kernel(mean, variance)
        band = len(kernel) // 2
        if band > _TILE_HALO or (2 * cells + 3 * band) * self.mesh.order * 8 * 5 > self.params.max_work_bytes:
            return None
        fraction = position - cell
        limits = (0.0, fraction) if reverse else (fraction, 1.0)
        partial, _ = self.kernel(mean, variance, *limits)
        first, last, section = _partial_rows(partial, cell, cells)
        active = slice(None, last) if reverse else slice(first, None)
        safe = slice(None, cell) if reverse else slice(cell + 1, None)
        extent = last if reverse else cells - first
        split = extent + 2 * band if reverse else 0
        hit_range = slice(split, split + cells)
        halo = slice(split - band, split) if reverse else slice(cells, cells + band)
        delta_range = slice(0, extent) if reverse else slice(-extent, None)
        safe_size = cell if reverse else cells - cell - 1
        source = slice(0, safe_size) if reverse else slice(-safe_size, None)
        packed = np.zeros((states[0].shape[0], cells + 2 * band + extent, self.mesh.order))
        rolled = [None] * len(states)
        for alive, hit in pairs:
            packed[:, hit_range] = states[hit]
            packed[:, halo] = states[hit][:, :1] if reverse else states[hit][:, -1:]
            np.subtract(states[alive][:, safe], states[hit][:, safe], out=packed[:, source])
            values = self._convolve(packed, kernel, key)
            base = values[:, hit_range]
            result = base.copy()
            result[:, active] += values[:, delta_range]
            spread = states[alive][:, cell] - states[hit][:, cell]
            result[:, first:last] += np.einsum('cq,nqr->cnr', spread, section)
            result *= discount
            base *= discount
            rolled[alive], rolled[hit] = result, base
        return rolled

    def _moment(self, mean, variance, lo, hi, power):
        """Only the zeroth derivative is needed on the backward grid."""
        key = ('moment', mean, variance, lo, hi, power)
        value = self.cache.get(key)
        if value is None:
            value = affine_moments(self.nodes, mean, variance, lo, hi, power, derivatives=False)
            self.cache.put(key, value)
        return value

    def integrate(self, function, mean, variance, discount):
        mesh = self.mesh
        # Deterministic compositions may shift a source mesh. Use the same
        # cell-wise Gaussian readout, without nodal projection of its jumps.
        if any(
            s.shift != 0 or s.grid.mesh != mesh
            for p in function.pieces
            for s in p.sources
        ):
            result = readout(
                function, mesh.nodes.ravel(), mean, variance, discount, self.params
            )
            return result[0].reshape(function.channels, mesh.cells, mesh.order)
        out = np.zeros((function.channels, mesh.cells, mesh.order))
        merged = np.zeros_like(out)
        has_sources = False
        for p in function.pieces:
            if np.any(p.cash):
                cash = self._moment(mean, variance, p.lo, p.hi, 0)
                out += p.cash[:, None, None] * cash
            if np.any(p.asset):
                asset = self._moment(mean, variance, p.lo, p.hi, 1)
                out += p.asset[:, None, None] * asset
            if not p.sources:
                continue
            has_sources = True
            ua = max(0.0, (p.lo - mesh.lo) / mesh.h)
            ub = min(float(mesh.cells), (p.hi - mesh.lo) / mesh.h)
            if ua >= ub:
                continue
            start, stop = int(np.ceil(ua)), int(np.floor(ub))
            for src in p.sources:
                merged[:, start:stop] += src.weight * src.grid.values[:, start:stop]
            partial = []
            if int(np.floor(ua)) == int(np.floor(ub)):
                partial.append((int(np.floor(ua)), ua % 1, ub % 1))
            else:
                if ua < start:
                    partial.append((int(np.floor(ua)), ua % 1, 1.0))
                if stop < ub:
                    partial.append((stop, 0.0, ub - stop))
            for cell, a, b in partial:
                if b <= a or cell >= mesh.cells:
                    continue
                kernel, _ = self.kernel(mean, variance, a, b)
                i0, i1, section = _partial_rows(kernel, cell, mesh.cells)
                for src in p.sources:
                    out[:, i0:i1] += src.weight * np.einsum(
                        "cq,nqr->cnr", src.grid.values[:, cell], section
                    )
        if has_sources:
            out += self._convolve(merged, *self.kernel(mean, variance))
        return discount * out
