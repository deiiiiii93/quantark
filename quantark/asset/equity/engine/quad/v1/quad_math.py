"""
Shared quadrature math utilities for grid setup and convolution.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional, Sequence, Tuple

import numpy as np

from quantark.util.exceptions import NumericalError, ValidationError


@lru_cache(maxsize=None)
def _even_5_smooth_at_least(length: int) -> int:
    """The smallest even ``2^a 3^b 5^c`` (``a >= 1``) that is ``>= length``: a length pocketfft transforms by its
    radix-2/3/4/5 passes (an arbitrary length holding a large prime factor runs Bluestein, several times slower)."""
    length = max(int(length), 2)
    best = None
    p5 = 1
    while p5 < 2 * length:
        p35 = p5
        while p35 < 2 * length:
            candidate = 2 * p35
            while candidate < length:
                candidate *= 2
            if best is None or candidate < best:
                best = candidate
            p35 *= 3
        p5 *= 5
    return best


def snap_cell_width(
    h_base: float,
    barrier_logs: Sequence[float],
    max_stretch: float,
) -> float:
    """Widen the cell so that barrier separations are whole numbers of cells.

    A uniform lattice can pin exactly one level; every other barrier then
    falls wherever the spacing puts it. But if each separation is an integer
    number of cells, EVERY barrier sits on a node at once, and which one the
    caller chooses to pin stops mattering -- the lattice is the same set of
    points either way.

    Only widening is considered, and ``grid_x`` is never changed, so the
    grid can never grow: the domain half-width ``(grid_x - 1) * h / 2``
    widens by the same fraction as the cell, which makes the truncation
    bound safer rather than weaker. ``max_stretch`` is therefore both the
    resolution the caller is willing to give up and the amount the domain
    is allowed to grow.

    Exact for two distinct levels. Three or more cannot generally be placed
    on one lattice, so the choice minimises the WORST off-node distance and
    the caller should read back how much it achieved.

    Returns ``h_base`` unchanged when nothing improves on it.
    """
    if not (h_base > 0.0) or not math.isfinite(h_base):
        return h_base
    if not (max_stretch > 0.0) or not math.isfinite(max_stretch):
        return h_base

    separations = _distinct_separations(barrier_logs, h_base)
    if not separations:
        return h_base

    h_limit = h_base * (1.0 + max_stretch)
    candidates = [h_base]
    for gap in separations:
        cells = int(math.floor(gap / h_base))
        while cells >= 1:
            # h = gap / cells is >= h_base for the largest such cells, and
            # grows as cells falls, so stop at the first one over budget.
            candidate = gap / cells
            if candidate > h_limit:
                break
            candidates.append(candidate)
            cells -= 1

    def worst_offset(h: float) -> float:
        return max(abs(gap / h - round(gap / h)) * h for gap in separations)

    best = min(candidates, key=lambda h: (worst_offset(h), h))
    return float(best) if best > h_base else float(h_base)


def _distinct_separations(
    barrier_logs: Sequence[float], h_base: float
) -> list[float]:
    """Pairwise gaps between distinct barrier levels, in log space.

    Gaps rather than levels: the lattice is translation-invariant, so only
    the distances between barriers constrain the spacing. That also makes
    the result independent of spot, since log(A/S) - log(B/S) = log(A/B).
    """
    levels = sorted(
        {
            float(value)
            for value in barrier_logs or ()
            if value is not None and math.isfinite(float(value))
        }
    )
    if len(levels) < 2:
        return []
    floor = h_base * 1e-9
    gaps = {
        round(levels[j] - levels[i], 12)
        for i in range(len(levels))
        for j in range(i + 1, len(levels))
    }
    return sorted(gap for gap in gaps if gap > floor)


#: Theta's series stops once a term cannot change ``1 + 2 * sum`` in double precision.
_THETA_TERM_FLOOR = 0.25 * float(np.finfo(float).eps)

#: Below this many cells per kernel standard deviation the sampled kernel is not a quadrature of the transition at all
#: (its lattice sum depends on where the centre falls between nodes and tends to zero off-node); V1 prices such steps
#: with the local stencil and never builds their sampled kernel.
_THETA_MIN_CELLS = 0.25


def lattice_mass_factor(tau: float, h: float, centre_cells: float) -> float:
    """Ratio of the sampled Gaussian kernel's trapezoid lattice sum to its exact integral.

    A diffusion step's kernel ``exp(-z^2 / (4 tau) - alpha z)`` is a Gaussian of standard deviation
    ``s = sqrt(2 tau)`` centred at ``mu``. Sampled at offsets ``z_0 + k h`` and summed with weights ``h``, Poisson
    summation gives the exact integral times

        Theta(r, phi) = 1 + 2 sum_{n >= 1} exp(-2 pi^2 n^2 r^2) cos(2 pi n phi),   r = s / h,

    with ``phi = (mu - z_0) / h`` the centre's offset from the lattice in cells (``centre_cells``; only its fractional
    part matters). The alias terms are the mass the sampled kernel gains or loses; because that error multiplies the
    value on every step, it compounds over a schedule. Dividing the step by Theta makes its mass exact.

    Exactly ``1.0`` when the alias is below double-precision rounding (r >~ 1.38): callers skip the division then, so
    every resolved step is bit-identical to the uncorrected operator.

    Raises:
        NumericalError: ``r`` below ``_THETA_MIN_CELLS``, where the sampled kernel is not a quadrature of the step.
    """
    r = math.sqrt(2.0 * float(tau)) / float(h)
    if not r >= _THETA_MIN_CELLS:
        raise NumericalError(
            f"lattice_mass_factor: the kernel spans {r:.3g} cells (< {_THETA_MIN_CELLS}); a step this narrow is not "
            "sampled by the lattice kernel (V1 prices it with the local stencil)."
        )
    phase = 2.0 * math.pi * (float(centre_cells) - math.floor(float(centre_cells)))
    total, n = 0.0, 1
    while True:
        term = math.exp(-2.0 * math.pi * math.pi * n * n * r * r)
        if term < _THETA_TERM_FLOOR:
            break
        total += term * math.cos(n * phase)
        n += 1
    return 1.0 + 2.0 * total


class QuadratureMath:
    """Reusable quadrature math utilities for log-price grids."""

    def __init__(
        self,
        grid_x: int,
        spot: float,
        maturity: float,
        vol_max: float,
        num_std_devs: float = 10.0,
        *,
        align_log: Optional[float] = None,
        barrier_logs: Optional[Sequence[float]] = None,
        cell_stretch: Optional[float] = None,
        cell_width: Optional[float] = None,
        integration_rule: str = "simpson",
        fft_padding_factor: int = 1,
        fft_filter_alpha: float = 0.0,
        fft_filter_power: int = 8,
        margin: float = 0.0,
    ) -> None:
        self.grid_x = int(grid_x)
        self.spot = float(spot)
        self.maturity = float(maturity)
        self.vol_max = float(vol_max)
        self.num_std_devs = float(num_std_devs)
        self.align_log = float(align_log) if align_log is not None else None
        self.barrier_logs = tuple(
            float(value) for value in (barrier_logs or ())
        )
        self.cell_stretch = (
            float(cell_stretch) if cell_stretch is not None else None
        )
        # A frozen lattice's cell (a V1 bump context, 0.16.0 D2): the base solve's final h, which replaces the snap
        # so a bumped leg keeps the base cell (and its stretch) whatever its own barriers would choose.
        self.cell_width = float(cell_width) if cell_width is not None else None
        self.integration_rule = str(integration_rule).lower()
        self.fft_padding_factor = int(fft_padding_factor)
        self.fft_filter_alpha = float(fft_filter_alpha)
        self.fft_filter_power = int(fft_filter_power)

        if self.grid_x < 3:
            raise ValidationError("grid_points must be at least 3.")
        if self.spot <= 0.0:
            raise ValidationError(f"spot must be positive, got {self.spot}.")
        if self.maturity <= 0.0:
            raise ValidationError(f"maturity must be positive, got {self.maturity}.")
        if self.vol_max <= 0.0:
            raise ValidationError(f"volatility must be positive, got {self.vol_max}.")
        if self.num_std_devs <= 0.0:
            raise ValidationError(
                f"num_std_devs must be positive, got {self.num_std_devs}."
            )
        if self.num_std_devs < 3.0:
            raise ValidationError(
                f"num_std_devs should be at least 3, got {self.num_std_devs}."
            )
        if self.integration_rule not in ("trapezoid", "simpson"):
            raise ValidationError(
                "integration_rule must be one of trapezoid, simpson, got "
                f"{self.integration_rule}."
            )

        if self.fft_padding_factor < 1:
            raise ValidationError(
                f"fft_padding_factor must be >= 1, got {self.fft_padding_factor}."
            )
        if self.fft_filter_alpha < 0.0:
            raise ValidationError(
                f"fft_filter_alpha must be non-negative, got {self.fft_filter_alpha}."
            )
        if self.fft_filter_power < 1:
            raise ValidationError(
                f"fft_filter_power must be >= 1, got {self.fft_filter_power}."
            )
        if self.cell_width is not None and not (
            math.isfinite(self.cell_width) and self.cell_width > 0.0
        ):
            raise ValidationError(
                f"cell_width must be positive and finite, got {self.cell_width}."
            )
        if self.cell_stretch is not None and not 0.0 < self.cell_stretch <= 1.0:
            raise ValidationError(
                "cell_stretch must be in (0, 1], got "
                f"{self.cell_stretch}."
            )

        self.constant_c = math.exp(self._factor_c())
        log_c = math.log(self.constant_c)
        self.h = 2.0 * log_c / (self.grid_x - 1)
        half_width = log_c
        self.cell_snap_ratio = 1.0
        if self.cell_width is not None or self.cell_stretch is not None:
            snapped = (
                self.cell_width
                if self.cell_width is not None
                else snap_cell_width(self.h, self.barrier_logs, self.cell_stretch)
            )
            if snapped > self.h:
                # grid_x is deliberately untouched: the cell only ever
                # widens, so the node count is fixed and the domain grows
                # with it rather than the grid growing to keep the domain.
                self.cell_snap_ratio = snapped / self.h
                self.h = snapped
                half_width = 0.5 * (self.grid_x - 1) * self.h
                self.constant_c = math.exp(half_width)
        # ``margin`` (log units) widens the domain on both sides by whole cells: the same cell and alignment, so the
        # nodes a lattice without it would have keep their places
        extra_cells = int(math.ceil(float(margin) / self.h)) if margin > 0.0 else 0
        if extra_cells:
            extra_cells += extra_cells % 2                       # the composite rule's parity per side
            self.grid_x += 2 * extra_cells
            half_width = half_width + extra_cells * self.h
            self.constant_c = math.exp(half_width)
        self._barrier_cell_offset: Optional[float] = None

        grid_shift = 0.0
        if (
            self.align_log is not None
            and math.isfinite(self.align_log)
            and -half_width <= self.align_log <= half_width
        ):
            idx = int(round((self.align_log + half_width) / self.h))
            idx = max(0, min(idx, self.grid_x - 1))
            grid_shift = self.align_log - (-half_width + idx * self.h)

        if self.cell_snap_ratio == 1.0 and not extra_cells:
            # untouched arithmetic on the default path, so a grid that was
            # not snapped stays bit-identical to the one built before this
            # option existed
            self.grid = np.linspace(-log_c, log_c, self.grid_x) + grid_shift
        else:
            self.grid = (
                -half_width + np.arange(self.grid_x) * self.h + grid_shift
            )
        self.z_grid = -2.0 * half_width + np.arange(2 * self.grid_x - 1) * self.h
        self._weights: np.ndarray | None = None
        self._fft_filter_cache: dict[int, np.ndarray] = {}
        self._omega_fft_cache: dict[tuple[int, bool, bytes], np.ndarray] = {}
        #: one solve's step quantities on this lattice, kept by the V1 autocallable kernels (``v1/kernels.py``)
        self.step_cache: dict = {}
        self.spot_stencil = None

    @property
    def barrier_cell_offset(self) -> float:
        """Worst distance from a barrier to its nearest node, in log space.

        Zero once every separation is a whole number of cells. Computed on
        demand: the default path passes barriers in but never snaps, and
        this is a diagnostic, not an input to the grid.
        """
        if self._barrier_cell_offset is None:
            self._barrier_cell_offset = max(
                (
                    abs(gap / self.h - round(gap / self.h)) * self.h
                    for gap in _distinct_separations(self.barrier_logs, self.h)
                ),
                default=0.0,
            )
        return self._barrier_cell_offset

    def _factor_c(self) -> float:
        return (
            self.num_std_devs * self.vol_max * math.sqrt(self.maturity)
            + (1.0 + 0.5 * self.vol_max * self.vol_max) * self.maturity
        )

    def select_simpson_indices(self, bound_lr: float, bound_ur: float) -> Tuple[int, int, int]:
        p_lr = int(np.searchsorted(self.grid, bound_lr, side="left"))
        p_ur = int(np.searchsorted(self.grid, bound_ur, side="right")) - 1
        p_lr = max(0, min(p_lr, self.grid_x - 1))
        p_ur = max(0, min(p_ur, self.grid_x - 1))
        if p_ur <= p_lr:
            p_ur = min(p_lr + 1, self.grid_x - 1)
        p0 = (p_ur - p_lr) % 2
        if p_ur + p0 >= self.grid_x:
            p_ur -= 1
            p0 = (p_ur - p_lr) % 2
        return p_lr, p_ur, p0

    def simpson_weights(
        self, values: np.ndarray, p_lr: int, p_ur: int, p0: int
    ) -> np.ndarray:
        return self.simpson_weights_many(np.asarray(values, dtype=float)[None, :], p_lr, p_ur, p0)[0]

    def simpson_weights_many(
        self, values: np.ndarray, p_lr: int, p_ur: int, p0: int
    ) -> np.ndarray:
        values = np.asarray(values)
        if values.ndim != 2:
            raise NumericalError("values must be a 2D array.")
        if values.shape[1] != self.grid_x:
            raise NumericalError(
                f"values second dimension must be grid_x={self.grid_x}, "
                f"got {values.shape[1]}."
            )

        u_array = np.zeros((values.shape[0], 2 * self.grid_x - 1), dtype=values.dtype)
        if self.integration_rule == "trapezoid":
            u_array[:, p_lr : p_ur + 1] = values[:, p_lr : p_ur + 1]
            u_array[:, p_lr] *= 0.5
            u_array[:, p_ur] *= 0.5
            return u_array
        u_array[:, p_lr] = values[:, p_lr]
        u_array[:, p_ur + p0] = values[:, p_ur + p0]
        u_array[:, p_lr + 1 : p_ur + p0 : 2] = (
            4.0 * values[:, p_lr + 1 : p_ur + p0 : 2]
        )
        u_array[:, p_lr + 2 : p_ur + p0 - 1 : 2] = (
            2.0 * values[:, p_lr + 2 : p_ur + p0 - 1 : 2]
        )
        return u_array

    def simpson_weight_vector(self) -> np.ndarray:
        if self._weights is None:
            if self.integration_rule == "trapezoid":
                weights = np.ones(self.grid_x)
                weights[[0, -1]] = 0.5
                self._weights = weights * self.h
            else:
                weights = np.ones(self.grid_x)
                weights[1:-1:2] = 4.0
                weights[2:-1:2] = 2.0
                self._weights = weights * self.h / 3.0
        return self._weights

    def fft_length(self, base_len: int) -> Tuple[int, bool]:
        """The transform length of a convolution of two ``base_len`` sequences, and whether it runs on real FFTs.

        The padding factor fixes a legacy length ``L = factor * base_len`` (``base_len`` when the factor is 1). When
        ``L`` is even and at least ``2 * base_len - 1`` -- the length of the full LINEAR convolution, so no output
        index wraps whatever the inputs' support -- the transform runs instead on the smallest even 5-smooth length
        ``>= L`` (0.16.0 T5): the result is the same linear convolution, and the spectral filter, sampled on
        ``|fftfreq| / max|fftfreq|`` with ``max|fftfreq| = 1/2`` at every even length, is the same function of the
        physical frequency (sampled on a finer frequency grid, so its circular response periodises on the longer
        length); the moves measured are round-off, max 2.5e-13 rel on the synthetic V1 book (owner-signed). Real
        inputs then transform with ``rfft`` /
        ``irfft``. Any other ``L`` (the circular factor 1, an odd factor) is kept as it is, on complex FFTs.
        """
        base_len = int(base_len)
        legacy = base_len if self.fft_padding_factor <= 1 else int(self.fft_padding_factor * base_len)
        if legacy % 2 == 0 and legacy >= 2 * base_len - 1:
            return _even_5_smooth_at_least(legacy), True
        return legacy, False

    def convolution_fft(self, omega_array: np.ndarray, u_array: np.ndarray,
                        omega_fft: Optional[np.ndarray] = None) -> np.ndarray:
        """``omega_fft``: the kernel's transform at this length when the caller holds it (else computed)."""
        omega_array = np.asarray(omega_array).ravel()
        u_array = np.asarray(u_array).ravel()
        if len(omega_array) != len(u_array):
            raise NumericalError("omega_array and u_array must have the same length.")
        return self.convolution_fft_many(omega_array, u_array[None, :], omega_fft)[0]

    def convolution_fft_many(
        self, omega_array: np.ndarray, u_array: np.ndarray, omega_fft: Optional[np.ndarray] = None
    ) -> np.ndarray:
        omega_array = np.asarray(omega_array).ravel()
        u_array = np.asarray(u_array)
        if u_array.ndim != 2:
            raise NumericalError("u_array must be a 2D array.")
        if u_array.shape[1] != len(omega_array):
            raise NumericalError(
                "omega_array length must match u_array second dimension."
            )

        fft_len, real = self.fft_length(len(omega_array))
        if omega_fft is None:
            omega_fft = self._get_omega_fft(omega_array, fft_len, real)
        if real:
            u_fft = np.fft.rfft(u_array, n=fft_len, axis=1)
        else:
            u_fft = np.fft.fft(u_array, n=fft_len, axis=1)
        product = omega_fft.reshape(1, -1) * u_fft    # convolution_fft's operand order: each row is its 1-D result
        fft_filter = self._get_fft_filter(fft_len)
        if fft_filter is not None:
            shaped = fft_filter[: fft_len // 2 + 1] if real else fft_filter
            product *= shaped.reshape(1, -1)
        if real:
            f_array = np.fft.irfft(product, n=fft_len, axis=1)
        else:
            f_array = np.fft.ifft(product, axis=1).real
        scale = self.h if self.integration_rule == "trapezoid" else self.h / 3.0
        return f_array[:, self.grid_x - 1 : 2 * self.grid_x - 1] * scale

    def filtered_weights(self, u_array: np.ndarray) -> np.ndarray:
        """Move the spectral filter from the kernel onto the weighted values.

        ``convolution_fft`` multiplies the transforms of the kernel, the
        weighted values and the filter, so the filter may be carried by
        either factor. Carrying it here leaves an analytic kernel, which is
        what lets a readout evaluate the transition away from the nodes.
        Returns the input unchanged when no filter is configured; otherwise
        the filtered values on the whole padded lattice (``fft_length``).
        """
        u_array = np.asarray(u_array, dtype=float)
        fft_len, real = self.fft_length(u_array.shape[-1])
        return self.apply_fft_filter(u_array, fft_len, real)

    def apply_fft_filter(self, u_array: np.ndarray, fft_len: int, real: bool) -> np.ndarray:
        """The spectral filter of length ``fft_len`` applied circularly along the last axis (zero-padded to it);
        ``u_array`` unchanged when no filter is configured. ``real`` as ``fft_length`` returns it."""
        fft_filter = self._get_fft_filter(fft_len)
        if fft_filter is None:
            return u_array
        u_array = np.asarray(u_array, dtype=float)
        axis = u_array.ndim - 1
        if real:
            half = fft_filter[: fft_len // 2 + 1]
            shaped = half if axis == 0 else half.reshape(1, -1)
            return np.fft.irfft(np.fft.rfft(u_array, n=fft_len, axis=axis) * shaped, n=fft_len, axis=axis)
        spectrum = np.fft.fft(u_array, n=fft_len, axis=axis)
        shaped = fft_filter if axis == 0 else fft_filter.reshape(1, -1)
        return np.fft.ifft(spectrum * shaped, axis=axis).real

    def _get_omega_fft(self, omega_array: np.ndarray, fft_len: int, real: bool = False) -> np.ndarray:
        omega_array = np.ascontiguousarray(omega_array, dtype=float)
        key = (int(fft_len), bool(real), omega_array.tobytes())
        cached = self._omega_fft_cache.get(key)
        if cached is not None:
            return cached
        omega_fft = np.fft.rfft(omega_array, n=fft_len) if real else np.fft.fft(omega_array, n=fft_len)
        self._omega_fft_cache[key] = omega_fft
        return omega_fft

    def _get_fft_filter(self, length: int) -> Optional[np.ndarray]:
        if self.fft_filter_alpha <= 0.0:
            return None
        cached = self._fft_filter_cache.get(length)
        if cached is not None:
            return cached
        freq = np.fft.fftfreq(length)
        max_freq = np.max(np.abs(freq))
        if max_freq <= 0.0:
            return None
        scaled = np.abs(freq) / max_freq
        filt = np.exp(-self.fft_filter_alpha * (scaled ** self.fft_filter_power))
        self._fft_filter_cache[length] = filt
        return filt

    def bind_cubic_readout(self, bridge) -> None:
        """Share a four-node Lagrange row at log spot zero with the forward adjoint.

        A continuous knock-in kinks the alive value at the barrier. Move the
        stencil onto the alive side when spot is still alive and close to it.
        The knocked-in value itself is smooth across the barrier.
        """
        grid = self.grid
        if grid.size < 4:
            return
        upper = int(np.searchsorted(grid, 0.0))
        start = min(max(upper - 2, 0), grid.size - 4)
        if bridge is not None:
            barrier, reverse = bridge
            if reverse and barrier > 0.0:
                start = min(start, int(np.searchsorted(grid, barrier, side="right")) - 4)
            elif not reverse and barrier < 0.0:
                start = max(start, int(np.searchsorted(grid, barrier)))
        if start < 0 or start + 4 > grid.size:
            return
        nodes = slice(start, start + 4)
        offsets = grid[nodes]
        weights = np.ones(4)
        for index, point in enumerate(offsets):
            others = np.delete(offsets, index)
            weights[index] = np.prod(others / (others - point))
        self.spot_stencil = nodes, weights

    def interpolate(self, values: np.ndarray, x: float = 0.0) -> float:
        if x == 0.0 and self.spot_stencil is not None:
            nodes, weights = self.spot_stencil
            return float(weights @ values[nodes])
        return float(np.interp(x, self.grid, values))
