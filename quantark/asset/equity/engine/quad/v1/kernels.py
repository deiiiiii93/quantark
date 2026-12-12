"""The QUAD V1 diffusion kernels shared by the five autocallable backward marches.

One step of every march rolls the value surfaces back by the Gaussian transition of log-spot: the sampled kernel
``omega`` and its prefactor (``_step_kernel``), the FFT convolution plus the boundary tail term (``_diffuse_fft``), the
Brownian-bridge correction under continuous knock-in (``_diffuse_with_bridge``), the local stencil for a step the
lattice cannot resolve (``_local_step``), and the transition evaluated at the spot (``_readout_at_spot``).

``V1KernelMixin`` is a base of ``SnowballQuadEngine``, so every method stays an engine attribute: the marches call
them through ``self``, tests patch them on the engine class or instance, and ``v1/adjoint.py`` transposes them through
the engine (``engine._local_step`` / ``_bridge_band`` / ``_bridge_kernels``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import erfc

from quantark.asset.equity.engine.quad.v1.bridge_endpoint import ENDPOINT_DEGREE, bridge_endpoint_weights
from quantark.asset.equity.engine.quad.tiles import convolve_tiles, tile_matrix
from quantark.asset.equity.engine.quad.v1.local_step import (
    local_bridge_hit,
    local_step_apply,
    local_step_weights,
)
from quantark.asset.equity.engine.quad.v1.quad_math import QuadratureMath, lattice_mass_factor
from quantark.util.numerical import is_zero


@dataclass(frozen=True)
class StepKernel:
    """One backward step's diffusion inputs: the step's variance ``tau = vol^2 dt / 2``, drift ``alpha`` and discount
    ``beta`` coefficients, its vol and ``dt`` (the bridge's ``vol^2 dt``), the kernel prefactor (with the exact lattice
    mass, ``_step_prefactor``) and the sampled kernel ``omega`` on the convolution's offsets."""

    tau: float
    alpha: float
    beta: float
    vol: float
    dt: float
    prefactor: float
    omega: np.ndarray


def _full_span(math_utils: QuadratureMath) -> tuple:
    """The Simpson index span of the whole lattice, ``(p_lr, p_ur, p0)``: every march integrates over every node."""
    n = len(math_utils.grid)
    return 0, n - 1, (n - 1) % 2


#: Entries of a solve's ``QuadratureMath.step_cache`` before it is cleared.
_STEP_CACHE_MAX = 128


def _step_cached(math_utils: QuadratureMath, key: tuple, build):
    """``build()`` kept on the solve's lattice (``step_cache``) under ``key``: exact step scalars, so a hit is the very
    array a rebuild would produce. Bounded (clear-all); nothing outlives the solve's ``QuadratureMath``."""
    cache = math_utils.step_cache
    hit = cache.get(key)
    if hit is None:
        if len(cache) >= _STEP_CACHE_MAX:
            cache.clear()
        hit = cache[key] = build()
    return hit


def _step_omega(math_utils: QuadratureMath, tau: float, alpha: float, reverse: bool = False) -> np.ndarray:
    """The step kernel ``exp(-z^2 / (4 tau) - alpha z)`` on the convolution's offsets (``reverse``: the adjoint's
    reversed kernel), cached per solve and registered so ``_kernel_fft`` finds its transform by identity."""
    def build():
        z = math_utils.z_grid
        omega = np.exp(-(z**2) / (4.0 * tau) - alpha * z)
        omega = np.ascontiguousarray(omega[::-1]) if reverse else omega
        omega.setflags(write=False)  # shared by every later hit of this solve: never written in place
        math_utils.step_cache[("fft", id(omega))] = [omega, None]
        return omega
    return _step_cached(math_utils, ("omega", tau, alpha, reverse), build)


def _kernel_fft(math_utils: QuadratureMath, omega: np.ndarray):
    """The transform of a kernel ``_step_omega`` built (found by identity, no bytes hash), else ``None``."""
    hit = math_utils.step_cache.get(("fft", id(omega)))
    if hit is None or hit[0] is not omega:
        return None
    if hit[1] is None:
        hit[1] = math_utils._get_omega_fft(omega, *math_utils.fft_length(omega.size))
    return hit[1]


def _tail_erfc(math_utils: QuadratureMath, alpha: float, tau: float) -> tuple:
    """``(erfc(u_left), erfc(-u_right))`` of the boundary tail term on the lattice, cached per solve."""
    def build():
        grid = math_utils.grid
        sqrt_tau = math.sqrt(tau)
        u_left = (grid - grid[0] + 2.0 * tau * alpha) / (2.0 * sqrt_tau)
        u_right = (grid - grid[-1] + 2.0 * tau * alpha) / (2.0 * sqrt_tau)
        pair = erfc(u_left), erfc(-u_right)
        for vector in pair:
            vector.setflags(write=False)  # shared by every later hit of this solve: never written in place
        return pair
    return _step_cached(math_utils, ("tail", float(tau), float(alpha)), build)


def _short_kernel(math_utils, omega, alpha, beta, tau, prefactor):
    """Use a spatial stencil only when the *filtered* convolution fits to roundoff.

    The discarded absolute row sum bounds the error for any input of unit sup norm.
    Check it on the original FFT period, not on the unfiltered Gaussian: filters can
    have long oscillatory tails. The boundary erfc terms are independent of this cut.
    """
    if math_utils.grid_x < 512 or math_utils.integration_rule != 'trapezoid':
        return None
    if tau > 32 * math_utils.h ** 2:
        return None

    def build():
        length, real = math_utils.fft_length(len(omega))
        if not real:
            return ()
        centre = math_utils.grid_x - 1
        band = max(24, math.ceil(9 * math.sqrt(2 * tau) / math_utils.h))
        response = math_utils.apply_fft_filter(omega, length, real)[:len(omega)] * (prefactor * math_utils.h)
        start, stop = centre - band, centre + band + 1
        discarded = np.abs(response[:start]).sum() + np.abs(response[stop:]).sum()
        if not discarded <= 64 * np.finfo(float).eps * np.abs(response).sum():
            return ()
        kernel = response[start:stop][::-1, None, None]
        scale = 0.5 * math.exp(tau * (alpha * alpha - beta))
        left, right = _tail_erfc(math_utils, alpha, tau)
        extent = min(centre + 1, 6 * band)
        if left[extent:].any() or right[:-extent].any():
            return ()
        left = scale * left[:extent]
        right = scale * right[-extent:]
        left[:band + 1] -= 0.5 * response[centre:stop]
        right[-band - 1:] -= 0.5 * response[start:centre + 1]
        return tile_matrix(kernel, 64), left, right

    if math_utils.step_cache.get(('omega', tau, alpha, False)) is omega:
        return _step_cached(math_utils, ('short', tau, alpha, beta, prefactor), build)
    return build()


def _bridge_block(kernels, region, size):
    """The bridge stack's ``(target, source)`` entries inside ``region`` as one dense matrix.

    Used when the two states already agree on the breached side. The entries are read from the engine's kernel
    stack (``_bridge_kernels``), so the block carries the exact endpoint correction at the barrier as built. An
    omitted pair either has zero source difference or both endpoints at least 20 step deviations from the
    barrier, where the hit factor is at most exp(-800). The caller keeps every corrected entry inside the region.
    """
    lo, hi, _ = region.indices(size)
    block = np.zeros((hi - lo, hi - lo))
    for source, target, kernel in kernels:
        start = max(lo, source.start, lo - (target.start - source.start))
        stop = min(hi, source.stop, hi - (target.start - source.start))
        if start < stop:
            columns = np.arange(start - lo, stop - lo)
            rows = columns + (target.start - source.start)
            block[rows, columns] = kernel[start - source.start:stop - source.start]
    return block


class V1KernelMixin:
    """The diffusion kernels of the QUAD V1 autocallable engines (a base of ``SnowballQuadEngine``)."""

    # Every lattice-sampled step kernel is divided by its trapezoid lattice sum over its exact integral
    # (``lattice_mass_factor``), so each step carries the exact transition mass: the sampled kernel's alias mass
    # 2 exp(-2 pi^2 (s/h)^2) cos(2 pi phi) multiplies the value on every step and compounds (0.12.1; daily knock-out
    # with sparse knock-in at default params, 2y vol 10%: +2.1e-3 of notional before). Off reproduces 0.12.0; set it
    # on the CLASS for comparisons (spawned workers and auto_converge rungs copy the class / this instance's value).
    _exact_lattice_mass = True

    # Clear-all bound for _bridge_kernel_cache; each entry holds ~(2*band+1)
    # grid-length arrays (~1 MB at grid 1001 / band ~63).
    _BRIDGE_KERNEL_CACHE_MAX_ENTRIES = 64

    # Test seam: the continuous bridge's dense block on the barrier's region (``_bridge_block``). Off runs the
    # per-offset kernel loop everywhere; both apply the same corrected stack (``_bridge_kernels``).
    _BRIDGE_BLOCK = True

    def _step_kernel(self, march, step_index: int) -> StepKernel:
        """Step ``step_index``'s kernel on ``march`` (a ``MarchGrid``): its coefficients, prefactor and ``omega``."""
        tau_step = float(march.tau[step_index])
        alpha = float(march.alpha_vec[step_index])
        beta = float(march.beta_vec[step_index])
        vol = float(march.vol_vec[step_index])
        dt = float(march.dt[step_index])
        cache = march.math_utils.step_cache
        key = ('step', tau_step, alpha, beta, vol, dt, self._exact_lattice_mass)
        step = cache.get(key)
        if step is not None:
            return step
        prefactor = self._step_prefactor(
            math.exp(-beta * tau_step) / math.sqrt(math.pi * tau_step) / 2.0, tau_step, alpha, march.math_utils.h)
        omega_array = _step_omega(march.math_utils, tau_step, alpha)
        step = StepKernel(tau_step, alpha, beta, vol, dt, prefactor, omega_array)
        if len(cache) < _STEP_CACHE_MAX:
            cache[key] = step
        return step

    @staticmethod
    def _kernel_mass_error_bound(s_over_h: float, integration_rule: str = "trapezoid") -> float:
        """Relative mass the sampled Gaussian kernel of one step loses to aliasing, for a kernel of standard
        deviation ``s`` (log-spot) sampled on cells of width ``h``.

        Trapezoid weights alias at the grid frequency: ``2 exp(-2 pi^2 (s/h)^2)`` (measured on this engine's operator:
        s/h 1.047 -> 8.0e-10, 0.722 -> 6.7e-5, 0.574 -> 3.0e-3, 0.331 -> 0.23). Simpson's alternating 4/2 weights also
        alias at half that frequency: ``+ (2/3) exp(-pi^2 (s/h)^2 / 2)`` (s/h 0.85 -> 1.9e-2, CP2 measurement).
        """
        bound = 2.0 * math.exp(-2.0 * math.pi * math.pi * s_over_h * s_over_h)
        if integration_rule == "simpson":
            bound += (2.0 / 3.0) * math.exp(-0.5 * math.pi * math.pi * s_over_h * s_over_h)
        return bound

    def _step_prefactor(self, prefactor: float, tau_step: float, alpha: float, h: float) -> float:
        """The step's kernel prefactor with the exact lattice mass: ``prefactor / Theta``.

        The sampled kernel ``exp(-z^2 / (4 tau) - alpha z)`` is centred at ``-2 alpha tau`` on lattice offsets that
        are whole multiples of ``h`` (the convolution's ``z_grid``, the bridge offsets); a transposed kernel
        (``+alpha``) is centred at ``+2 alpha tau``, which gives the same Theta (it is even in the phase). The factor is
        one scalar per step, applied wherever the step's prefactor is applied (base convolution, bridge correction, the
        logged adjoint), so every transpose stays exact and cached kernels stay factor-free.

        Unchanged (the same float) when the switch is off, under Simpson (its full-frequency term is exactly 1 on
        every step the routing samples; its parity alias is filter-dependent and out of scope), for local steps (the
        stencil never samples the kernel), and wherever Theta rounds to exactly 1.0 (s/h >~ 1.38): bit-identical.
        """
        if (
            not self._exact_lattice_mass
            or str(self.params.integration_rule).lower() != "trapezoid"
            or not tau_step > 0.0
            or self._local_step(tau_step, h)
        ):
            return prefactor
        theta = lattice_mass_factor(tau_step, h, -2.0 * float(alpha) * float(tau_step) / float(h))
        return prefactor if theta == 1.0 else prefactor / theta

    def _local_step(self, tau_step: float, h: float) -> bool:
        """True when this diffusion step is priced by the local stencil (``local_step``): its sampled kernel's mass
        error exceeds the accuracy target -- exactly the steps ``_require_resolved_kernels`` admits as local."""
        if not tau_step > 0.0:
            return False
        bound = self._kernel_mass_error_bound(
            math.sqrt(2.0 * float(tau_step)) / float(h),
            str(self.params.integration_rule).lower(),
        )
        return bound > float(self.params.convergence_rel_tol)

    def _diffuse_fft(
        self,
        values: np.ndarray,
        math_utils: QuadratureMath,
        omega_array: np.ndarray,
        prefactor: float,
        alpha: float,
        beta: float,
        tau_step: float,
    ) -> np.ndarray:
        if self._local_step(tau_step, math_utils.h):
            return local_step_apply(values, local_step_weights(float(math_utils.h), alpha, beta, tau_step))
        short = _short_kernel(math_utils, omega_array, alpha, beta, tau_step, prefactor)
        if short:
            matrix, left, right = short
            rows = values if values.ndim == 2 else values[None, :]
            result = convolve_tiles(rows[..., None], matrix, edge=False)[..., 0]
            result[:, :left.size] += rows[:, :1] * left
            result[:, -right.size:] += rows[:, -1:] * right
            return result if values.ndim == 2 else result[0]
        if values.ndim == 1:
            u_array = math_utils.simpson_weights(values, *_full_span(math_utils))
            conv = math_utils.convolution_fft(omega_array, u_array, _kernel_fft(math_utils, omega_array))
            base = prefactor * conv
            return base + self._tail_correction(values, math_utils, alpha, beta, tau_step)

        # Stacked indicator rows are identically zero until the backward sweep
        # crosses their own observation date; diffusion and the tail correction
        # are linear, so those rows stay exactly zero — skip them. Bit-identical
        # because pocketfft transforms rows independently and 0 * erfc = +0.0.
        active = np.any(values != 0.0, axis=1)
        if not bool(active.all()):
            out = np.zeros_like(values, dtype=float)
            if bool(active.any()):
                out[active] = self._diffuse_fft(
                    values[active], math_utils, omega_array, prefactor, alpha, beta, tau_step,
                )
            return out

        u_array = math_utils.simpson_weights_many(values, *_full_span(math_utils))
        conv = math_utils.convolution_fft_many(omega_array, u_array, _kernel_fft(math_utils, omega_array))
        base = prefactor * conv
        return base + self._tail_correction(values, math_utils, alpha, beta, tau_step)

    def _diffuse_with_bridge(
        self,
        v_out: np.ndarray,
        v_in: np.ndarray,
        math_utils: QuadratureMath,
        omega_array: np.ndarray,
        prefactor: float,
        log_barrier: float,
        alpha: float,
        beta: float,
        vol: float,
        dt: float,
        tau_step: float,
        is_reverse: bool,
    ) -> np.ndarray:
        """Roll ``v_out`` back one step under CONTINUOUS knock-in monitoring.

        Between two observation dates a path may touch the KI barrier and
        recover, so the not-yet-knocked-in surface must be blended with the
        knocked-in one using the Brownian-bridge touch probability::

            V_out(x, t_km1) = INT K(x,y) [ (1 - p_hit) V_out(y, t_k)
                                           + p_hit     V_in (y, t_k) ] dy

        which is evaluated here as ``base + INT K p_hit (v_in - v_out)``.

        Contract, and the reason this method takes ``v_in`` as an argument
        rather than reading a rolled surface: **both ``v_out`` and ``v_in``
        must be the slices at ``t_k``**, i.e. neither may have been diffused
        yet. Passing a ``v_in`` that the caller has already rolled back to
        ``t_km1`` subtracts surfaces from two different times, and in the
        ``p_hit -> 1`` limit returns ``K(K(v_in))`` instead of ``K(v_in)``.
        That defect biased PV low in proportion to ``p_hit`` -- worst just
        above the barrier -- and was invisible to grid refinement.
        """
        grid = math_utils.grid
        base = self._diffuse_fft(v_out, math_utils, omega_array, prefactor, alpha, beta, tau_step)

        delta = v_in - v_out
        if self._local_step(tau_step, math_utils.h):
            weights = local_step_weights(float(math_utils.h), alpha, beta, tau_step)
            hit = local_bridge_hit(grid, log_barrier, vol * vol * dt, is_reverse)
            return base + local_step_apply(delta, weights, hit)

        band = self._bridge_band(tau_step, math_utils.h, grid.size)
        denom = vol * vol * dt
        if self._BRIDGE_BLOCK and delta.ndim == 1 and grid.size >= 512:
            centre = self._bridge_centre(tau_step, alpha, math_utils.h)
            reach = abs(centre) + band
            width = reach + math.ceil(20 * math.sqrt(denom) / math_utils.h)
            split = int(np.searchsorted(grid, log_barrier))
            unsafe = delta[split:] if is_reverse else delta[:split]
            # the endpoint correction moves entries of the first ENDPOINT_DEGREE + 2 alive sources (one more when
            # a node sits on the barrier) onto targets within ``reach`` of them: the region must hold all of them
            if width <= 192 and width - reach > ENDPOINT_DEGREE + 2 and not unsafe.any():
                region = (slice(max(0, split - width), split + reach) if is_reverse
                          else slice(max(0, split - reach), split + width))
                key = ('bridge', tau_step, alpha, denom, band, log_barrier, is_reverse, bool(self._JUMP_QUADRATURE))
                matrix = _step_cached(math_utils, key, lambda: _bridge_block(self._bridge_kernels(
                    math_utils, band, tau_step, alpha, denom, log_barrier, is_reverse), region, grid.size))
                base[region] += prefactor * (matrix @ delta[region])
                return base

        # Indicator rows whose delta is identically zero contribute an exactly
        # zero correction (the kernel is finite and non-negative); reduce the
        # accumulation to the active rows and scatter back.
        active = None
        work = delta
        if delta.ndim == 2:
            row_active = np.any(delta != 0.0, axis=1)
            if not bool(row_active.all()):
                active = row_active
                work = delta[row_active]

        kernels = self._bridge_kernels(
            math_utils, band, tau_step, alpha, denom, log_barrier, is_reverse
        )

        correction_work = np.zeros_like(work, dtype=float)
        if work.size:
            for source, target, kernel in kernels:
                correction_work[..., target] += prefactor * kernel * work[..., source]

        if active is not None:
            correction = np.zeros_like(delta, dtype=float)
            if work.size:
                correction[active] = correction_work
        else:
            correction = correction_work
        return base + correction

    def _bridge_kernels(
        self,
        math_utils: QuadratureMath,
        band: int,
        tau_step: float,
        alpha: float,
        denom: float,
        log_barrier: float,
        is_reverse: bool,
    ) -> list:
        """Per-offset ``(source, target, omega * w * p_hit)`` kernel stack for
        ``_diffuse_with_bridge``, cached on the engine (see ``SnowballQuadEngine.__init__``),
        with the exact endpoint correction at the barrier (``_bridge_endpoint_correction``).

        The cache key carries every input the kernel depends on, so a hit is
        bit-identical to a rebuild.
        """
        grid = math_utils.grid
        key = (
            grid.size,
            float(math_utils.h),
            float(grid[0]),
            band,
            float(tau_step),
            float(alpha),
            float(denom),
            float(log_barrier),
            bool(is_reverse),
            bool(self._JUMP_QUADRATURE),
        )
        cached = self._bridge_kernel_cache.get(key)
        if cached is not None:
            return cached

        weights = math_utils.simpson_weight_vector()
        kernels = []
        centre = self._bridge_centre(tau_step, alpha, float(math_utils.h))
        for offset in range(max(centre - band, -(grid.size - 1)), min(centre + band, grid.size - 1) + 1):
            if offset >= 0:
                source = slice(0, grid.size - offset)
                target = slice(offset, grid.size)
            else:
                source = slice(-offset, grid.size)
                target = slice(0, grid.size + offset)

            source_grid = grid[source]
            target_grid = grid[target]
            z = float(offset) * math_utils.h
            omega = math.exp(-(z**2) / (4.0 * tau_step) - alpha * z)
            w = weights[source]

            if is_reverse:
                d0 = log_barrier - target_grid
                d1 = log_barrier - source_grid
            else:
                d0 = target_grid - log_barrier
                d1 = source_grid - log_barrier

            safe = (d0 > 0.0) & (d1 > 0.0)
            exponent = np.where(safe, -2.0 * d0 * d1 / denom, 0.0)
            exponent = np.clip(exponent, -745.0, 0.0)
            p_hit = np.where(safe, np.exp(exponent), 1.0)
            kernels.append((source, target, omega * w * p_hit))

        if self._JUMP_QUADRATURE:  # the engine's test seam (``SnowballQuadEngine._JUMP_QUADRATURE``)
            self._bridge_endpoint_correction(kernels, math_utils, tau_step, alpha, denom, log_barrier, is_reverse)
        if len(self._bridge_kernel_cache) >= self._BRIDGE_KERNEL_CACHE_MAX_ENTRIES:
            self._bridge_kernel_cache.clear()
        self._bridge_kernel_cache[key] = kernels
        return kernels

    @staticmethod
    def _bridge_endpoint_correction(
        kernels: list,
        math_utils: QuadratureMath,
        tau_step: float,
        alpha: float,
        denom: float,
        log_barrier: float,
        is_reverse: bool,
    ) -> None:
        """Add, in place, the lattice rule's exact error at the barrier to the entries of the first alive nodes.

        The stack integrates ``K (1 - p) (V_out - V_in)`` over the alive side by the rule's node weights, and the
        survival weight ``1 - p = 1 - exp(-lambda u)`` rises over ``1 / lambda`` past the barrier, ``lambda h =
        2 d0 h / (vol^2 dt)``: on the default lattice at vol 2 % / carry 30 % a fifth of a cell, which the nodes
        cannot see (-26.85 bp of notional on the annual cell). ``bridge_endpoint`` gives the rule's error on that
        layer in closed form, exact for ``K (V_out - V_in)`` a cubic through the first four alive nodes; each alive
        target's entries on those nodes absorb it. Knocked targets (``p = 1``) and every other entry are unchanged.
        A barrier off the lattice (no knocked node inside it on the barrier's side) has no cut to correct."""
        grid = math_utils.grid
        n = grid.size
        h = float(math_utils.h)
        distance = (log_barrier - grid) if is_reverse else (grid - log_barrier)
        alive = distance > 0.0
        alive_nodes = np.flatnonzero(alive)
        if alive_nodes.size == 0:
            return
        away = -1 if is_reverse else 1
        first = int(alive_nodes[-1] if is_reverse else alive_nodes[0])
        if not 0 <= first - away < n:
            return
        n_model = alive_nodes.size
        if is_zero(float(distance[first]) / h):
            # a node on the barrier to round-off (an aligned barrier that a snapped cell or another alignment target
            # leaves a few ulps inside) is the barrier's node: its p is 1 to round-off, so its old weight is the
            # knocked one, and the spot-space mask may or may not have reset it -- the model starts at the next node
            first += away
            n_model -= 1
            if n_model == 0:
                return
        degree = min(ENDPOINT_DEGREE, n_model - 1)
        nodes = [first + away * m for m in range(degree + 1)]
        alternation = 0.0
        if math_utils.integration_rule != "trapezoid":
            # composite Simpson: interior weights 4/3 on odd nodes, 2/3 on even ones = 1 + alternation (-1)^m
            alternation = 1.0 / 3.0 if first % 2 else -1.0 / 3.0
        # only the targets the band couples to those nodes carry an entry on them
        offsets = np.array([target.start - source.start for source, target, _ in kernels])
        reached = np.unique(np.add.outer(np.array(nodes), offsets))
        reached = reached[(reached >= 0) & (reached < n)]
        reached = reached[alive[reached]]
        weights = np.zeros((degree + 1, n))
        weights[:, reached] = bridge_endpoint_weights(
            2.0 * distance[reached] * h / denom, float(distance[first]) / h, degree, alternation)
        for source, target, kernel in kernels:
            offset = target.start - source.start
            z = float(offset) * h
            omega = math.exp(-(z**2) / (4.0 * tau_step) - alpha * z)
            for m, node in enumerate(nodes):
                position = node - source.start
                if 0 <= position < kernel.size and alive[node + offset]:
                    kernel[position] -= h * omega * weights[m, node + offset]

    @staticmethod
    def _bridge_centre(tau_step: float, alpha: float, h: float) -> int:
        """The lattice offset nearest the bridge kernel's peak: ``exp(-z^2 / (4 tau) - alpha z)`` peaks at
        ``z = -2 alpha tau`` (the step's drift), so the band of offsets ``_bridge_kernels`` sums is centred there.

        A band centred on zero missed the peak once the drift outgrew ``num_std_devs`` step deviations (vol 2 %,
        carry 30 %, annual steps: peak 61 cells out, band 44): the bridge kept ~4e-6 of its mass and the knock-in
        it should have carried was decided by the step-end mask instead, dated at the step end. ``0`` wherever the
        drift is under half a cell, so those kernel stacks are the historical ones, bit for bit."""
        return int(round(-2.0 * float(alpha) * float(tau_step) / float(h)))

    def _bridge_band(self, tau_step: float, h: float, n: int) -> int:
        """Half-width, in cells, of the bridge kernel's band of offsets about its peak (``_bridge_centre``)."""
        std = math.sqrt(2.0 * tau_step)
        band = int(math.ceil(self.params.num_std_devs * std / h))
        return max(1, min(band, n - 1))

    def _readout_at_spot(
        self,
        values: np.ndarray,
        math_utils: QuadratureMath,
        prefactor: float,
        alpha: float,
        beta: float,
        tau_step: float,
    ) -> np.ndarray:
        """Evaluate the final backward transition AT the spot, x = 0.

        ``values`` is the surface BEFORE that transition. The transition is
        an explicit smooth function of the readout coordinate, so the price
        needs no interpolation between nodes: this is one off-grid row of the
        operator the sweep already applies, exactly as
        ``QuadratureCore._calculate_final_value`` evaluates it for the
        product-agnostic path. Returns a scalar for a single surface and one
        value per row for the stacked indicator surfaces.
        """
        grid = math_utils.grid
        h = float(math_utils.h)
        scale = h if math_utils.integration_rule == "trapezoid" else h / 3.0
        if values.ndim == 1:
            weighted = math_utils.simpson_weights(values, *_full_span(math_utils))
        else:
            weighted = math_utils.simpson_weights_many(values, *_full_span(math_utils))

        # The convolution multiplies omega, u and the spectral filter in
        # frequency, so the filter can be carried by EITHER factor. Moving it
        # onto the weighted values leaves an analytic kernel that can be
        # evaluated off-lattice, which is the whole point of this readout.
        weighted = math_utils.filtered_weights(weighted)

        # omega(x - x_j) at x = 0, over the extended lattice the convolution
        # implies: entry j pairs with the node at grid[0] + j*h.
        offsets = grid[0] + np.arange(weighted.shape[-1], dtype=float) * h
        omega = np.exp(-(offsets * offsets) / (4.0 * tau_step) + alpha * offsets)
        if values.ndim == 1:
            main = prefactor * scale * float(np.dot(weighted, omega))
        else:
            main = prefactor * scale * (weighted @ omega)
        return main + self._tail_at_spot(values, math_utils, alpha, beta, tau_step)

    def _tail_at_spot(
        self,
        values: np.ndarray,
        math_utils: QuadratureMath,
        alpha: float,
        beta: float,
        tau_step: float,
    ) -> np.ndarray:
        """``_tail_correction`` evaluated at x = 0 rather than on the grid."""
        grid = math_utils.grid
        sqrt_tau = math.sqrt(tau_step)
        u_left = (-grid[0] + 2.0 * tau_step * alpha) / (2.0 * sqrt_tau)
        u_right = (-grid[-1] + 2.0 * tau_step * alpha) / (2.0 * sqrt_tau)
        tail_scale = 0.5 * math.exp(tau_step * (alpha * alpha - beta))
        left = values[0] if values.ndim == 1 else values[:, 0]
        right = values[-1] if values.ndim == 1 else values[:, -1]
        return left * tail_scale * erfc(u_left) + right * tail_scale * erfc(-u_right)

    def _tail_correction(
        self,
        values: np.ndarray,
        math_utils: QuadratureMath,
        alpha: float,
        beta: float,
        tau_step: float,
    ) -> np.ndarray:
        erfc_left, erfc_right = _tail_erfc(math_utils, alpha, tau_step)
        tail_scale = 0.5 * math.exp(tau_step * (alpha * alpha - beta))
        if values.ndim == 1:
            return values[0] * tail_scale * erfc_left + values[-1] * tail_scale * erfc_right
        left = values[:, 0].reshape(-1, 1)
        right = values[:, -1].reshape(-1, 1)
        return left * tail_scale * erfc_left + right * tail_scale * erfc_right
