"""
Product-agnostic quadrature core for discretely monitored options.

Implements the recursion in Eq. (3.5) from docs/quad/quad.md using
boundary levels and linear payoff coefficients at observation dates.
"""

from dataclasses import dataclass
import math
from typing import NamedTuple, Sequence

import numpy as np
from scipy.stats import norm

from quantark.util.exceptions import NumericalError, ValidationError
from quantark.util.numerical import Tolerance
from quantark.asset.equity.engine.quad.v1.quad_math import QuadratureMath


@dataclass(frozen=True)
class QuadCoreInputs:
    """Inputs for the quadrature core recursion."""

    observation_times: Sequence[float]
    k_minus: Sequence[float]
    k_plus: Sequence[float]
    a_minus: Sequence[float]
    b_minus: Sequence[float]
    a_plus: Sequence[float]
    b_plus: Sequence[float]
    a_terminal: float
    b_terminal: float


@dataclass(frozen=True)
class QuadFactors:
    """Typed container for per-step payoff factors."""

    asset1: np.ndarray
    cash1: np.ndarray
    asset2: np.ndarray
    cash2: np.ndarray
    asset3: np.ndarray
    cash3: np.ndarray


class StepState(NamedTuple):
    """State at a single time step in the backward recursion."""
    y_array: np.ndarray
    u_array: np.ndarray
    values: tuple  # (v_bound_lr, v_bound_ur, v_xee_lr, v_xee_ur)
    points: tuple  # (p_lr, p_ur, p0)
    boundaries: tuple  # (bound_lr, bound_ur, xee_lr, xee_ur)


class QuadratureCore:
    """Quadrature core implementing Eq. (3.5) on a fixed log-price grid."""

    def __init__(
        self,
        grid_x: int,
        spot: float,
        observation_times: Sequence[float],
        rate: float | Sequence[float],
        div: float | Sequence[float],
        vol: float | Sequence[float],
    ) -> None:
        self.grid_x = int(grid_x)
        self.spot = float(spot)

        times = np.asarray(observation_times, dtype=float)
        if times.size == 0:
            raise ValidationError("observation_times must contain at least one entry.")
        if np.any(times <= Tolerance.ZERO):
            raise ValidationError("observation_times must be strictly positive.")
        if np.any(np.diff(times) <= Tolerance.ZERO):
            raise ValidationError("observation_times must be strictly increasing.")

        self.times = times
        self.grid_t = int(times.size)

        if self.grid_x < 3:
            raise ValidationError("grid_points must be at least 3.")
        if self.grid_t < 1:
            raise ValidationError("time_steps must be at least 1.")

        times_full = np.concatenate(([0.0], times))
        dt = np.diff(times_full)
        self.dt = np.concatenate(([0.0], dt))

        self.r = self._broadcast_param(rate, "rate")
        self.q = self._broadcast_param(div, "dividend_yield")
        self.vol = self._broadcast_param(vol, "volatility")

        if self.spot <= 0.0:
            raise ValidationError(f"spot must be positive, got {self.spot}.")
        if np.any(self.vol[1:] < 0.0):
            raise ValidationError("volatility must be non-negative.")
        if np.any(self.dt[1:] <= 0.0):
            raise ValidationError("observation_times must be strictly increasing.")

        # vol == 0.0 marks an exact zero-variance interval (holiday plateau
        # under a trading-clock surface; spec 2026-09-01 trading-clock-vol
        # §4.5) — it takes the deterministic-shift transition, never the
        # Gaussian kernel, so alpha/beta/tau for those steps are unused.
        self.tau = 0.5 * self.vol * self.vol * self.dt
        pos = self.vol > 0.0
        if np.any((self.tau[1:] <= 0.0) & pos[1:]):
            raise ValidationError("time step too small for quadrature solver.")

        # Positive-vol slots MUST evaluate the pre-trading-clock expressions
        # verbatim (vol**4, vol**2): pow(v, 4) and (v*v)**2 differ by an ulp
        # on ~half of realistic vols, and the all-positive path is
        # bitwise-frozen. Zero slots produce inf/nan here and are masked out.
        with np.errstate(divide="ignore", invalid="ignore"):
            self.alpha = np.where(
                pos,
                (self.r - self.q - 0.5 * self.vol * self.vol)
                / (self.vol * self.vol),
                0.0,
            )
            self.beta = np.where(
                pos,
                (self.r - self.q - 0.5 * self.vol * self.vol) ** 2 / self.vol**4
                + 2.0 * self.r / self.vol**2,
                0.0,
            )

        self.maturity = float(times[-1])
        vol_pos = self.vol[1:][self.vol[1:] > 0.0]
        if vol_pos.size == 0:
            raise ValidationError("at least one interval must carry variance.")
        vol_max = float(np.max(vol_pos))
        self._math = QuadratureMath(
            grid_x=self.grid_x,
            spot=self.spot,
            maturity=self.maturity,
            vol_max=vol_max,
        )
        self.constant_c = self._math.constant_c
        self.grid = self._math.grid
        self.h = self._math.h
        self._z_grid = self._math.z_grid

    def _broadcast_param(self, param: float | Sequence[float], name: str) -> np.ndarray:
        values = np.asarray(param, dtype=float)
        if values.shape == () or values.size == 1:
            return np.full(self.grid_t + 1, float(values.ravel()[0]))
        if values.size == self.grid_t:
            return np.concatenate(([float(values[0])], values.astype(float)))
        if values.size == self.grid_t + 1:
            return values.astype(float)
        raise ValidationError(
            f"{name} length must be 1, {self.grid_t}, or {self.grid_t + 1}."
        )

    def price(self, inputs: QuadCoreInputs) -> float:
        obs_times = np.asarray(inputs.observation_times, dtype=float)
        if obs_times.size != self.grid_t:
            raise ValidationError("observation_times length mismatch in QuadCoreInputs.")

        ko = self._pad_series(inputs.k_plus, "k_plus", math.inf)
        ki = self._pad_series(inputs.k_minus, "k_minus", 0.0)
        a_minus = self._pad_series(inputs.a_minus, "a_minus", 0.0)
        b_minus = self._pad_series(inputs.b_minus, "b_minus", 0.0)
        a_plus = self._pad_series(inputs.a_plus, "a_plus", 0.0)
        b_plus = self._pad_series(inputs.b_plus, "b_plus", 0.0)

        self.ko = ko
        self.ki = ki

        bound_upper = np.log(
            np.minimum(self.ko, self.spot * self.constant_c) / self.spot
        )
        bound_lower = np.log(
            np.maximum(self.ki, self.spot / self.constant_c) / self.spot
        )

        if np.any(bound_upper[1:] <= bound_lower[1:]):
            raise NumericalError("Invalid barrier bounds for quadrature grid.")

        asset2 = np.zeros(self.grid_t + 1)
        cash2 = np.zeros(self.grid_t + 1)
        asset2[-1] = float(inputs.a_terminal)
        cash2[-1] = float(inputs.b_terminal)
        factors = QuadFactors(
            asset1=a_minus,
            cash1=b_minus,
            asset2=asset2,
            cash2=cash2,
            asset3=a_plus,
            cash3=b_plus,
        )

        if self.grid_t == 1:
            value = self._option_value_at_previous_m(
                self.spot,
                self.ko[1],
                self.ki[1],
                factors,
                factor_index=1,
                step_index=1,
            )
            return float(value)

        m_minus_1_data = self._calculate_values_at_M_minus_1(
            bound_upper, bound_lower, factors
        )
        return self._backward_recursion(
            m_minus_1_data, bound_upper, bound_lower, factors
        )

    def _pad_series(self, series: Sequence[float], name: str, default: float) -> np.ndarray:
        values = np.asarray(series, dtype=float)
        if values.size == self.grid_t:
            padded = np.concatenate(([default], values))
        elif values.size == self.grid_t + 1:
            padded = values
        else:
            raise ValidationError(
                f"{name} length must be {self.grid_t} or {self.grid_t + 1}."
            )
        return padded.astype(float)

    def _factor_value_at_m(
        self,
        spot: np.ndarray | float,
        strike: float,
        epsilon: int,
        kind: str,
        step_index: int,
    ) -> np.ndarray:
        """Calculate factor value at time step m."""
        dt = float(self.dt[step_index])
        r = float(self.r[step_index])
        q = float(self.q[step_index])
        vol = float(self.vol[step_index])

        # Handle special strike values (zero, inf)
        if strike <= 0.0:
            if kind == "a":
                base = np.asarray(spot) * math.exp(-q * dt)
            else:
                base = math.exp(-r * dt)
            return base if epsilon >= 0 else np.zeros_like(base, dtype=float)
        if not math.isfinite(strike):
            if kind == "a":
                base = np.asarray(spot) * math.exp(-q * dt)
            else:
                base = math.exp(-r * dt)
            return base if epsilon <= 0 else np.zeros_like(base, dtype=float)

        if vol == 0.0:
            # sigma -> 0 limit: N(eps*d1) and N(eps*d2) collapse to the
            # forward-moneyness indicator (same sign-aware convention as
            # param/vol/vannavolga/bs_fx.py::_d1_d2).
            spot_array = np.asarray(spot, dtype=float)
            forward = spot_array * math.exp((r - q) * dt)
            itm = np.where(forward >= strike, 1.0, 0.0)
            ind = itm if epsilon >= 0 else 1.0 - itm
            if kind == "a":
                return spot_array * math.exp(-q * dt) * ind
            return math.exp(-r * dt) * ind

        spot_array = np.asarray(spot, dtype=float)
        sqrt_dt = math.sqrt(dt)
        log_term = np.log(spot_array / strike)
        d1 = (log_term + (r - q + 0.5 * vol * vol) * dt) / (vol * sqrt_dt)

        if kind == "a":
            return spot_array * math.exp(-q * dt) * norm.cdf(epsilon * d1)

        d2 = d1 - vol * sqrt_dt
        return math.exp(-r * dt) * norm.cdf(epsilon * d2)

    def _option_value_at_previous_m(
        self,
        spot: np.ndarray | float,
        strike_upper: float,
        strike_lower: float,
        factors: QuadFactors,
        factor_index: int,
        step_index: int,
    ) -> np.ndarray | float:
        """Calculate option value at previous observation time."""
        v1 = self._factor_value_at_m(spot, strike_lower, -1, "a", step_index)
        v2 = self._factor_value_at_m(spot, strike_lower, -1, "b", step_index)
        v3 = self._factor_value_at_m(spot, strike_lower, 1, "a", step_index)
        v4 = self._factor_value_at_m(spot, strike_upper, 1, "a", step_index)
        v5 = self._factor_value_at_m(spot, strike_lower, 1, "b", step_index)
        v6 = self._factor_value_at_m(spot, strike_upper, 1, "b", step_index)

        return (
            factors.asset1[factor_index] * v1
            + factors.cash1[factor_index] * v2
            + factors.asset2[factor_index] * (v3 - v4)
            + factors.cash2[factor_index] * (v5 - v6)
            + factors.asset3[factor_index] * v4
            + factors.cash3[factor_index] * v6
        )

    def _omega(self, x: np.ndarray, step_index: int) -> np.ndarray:
        tau = float(self.tau[step_index])
        alpha = float(self.alpha[step_index])
        return np.exp(-(x**2) / (4.0 * tau) - alpha * x)

    def _prefactor(self, step_index: int) -> float:
        tau = float(self.tau[step_index])
        beta = float(self.beta[step_index])
        return math.exp(-beta * tau) / math.sqrt(math.pi * tau) / 2.0

    def _calculate_integral_simpson(
        self, values: np.ndarray, p_lr: int, p_ur: int, p0: int
    ) -> np.ndarray:
        return self._math.simpson_weights(values, p_lr, p_ur, p0)

    def _calculate_convolution_fft(
        self, omega_array: np.ndarray, u_array: np.ndarray
    ) -> np.ndarray:
        return self._math.convolution_fft(omega_array, u_array)

    def _select_simpson_indices(
        self, bound_lr: float, bound_ur: float
    ) -> tuple[int, int, int]:
        return self._math.select_simpson_indices(bound_lr, bound_ur)

    def _calculate_tail_integral(
        self,
        x_array: np.ndarray,
        m: int,
        bound: float,
        xee: float,
        v_bound: float,
        v_xee: float,
        anchor_grid: float,
        anchor_value: float,
        is_left: bool,
    ) -> np.ndarray:
        """Calculate tail integral (left or right boundary)."""
        if is_left:
            weight = (anchor_grid - bound) / 6.0
        else:
            weight = (bound - anchor_grid) / 6.0
        return weight * (
            self._omega(x_array - bound, m) * v_bound
            + 4.0 * self._omega(x_array - xee, m) * v_xee
            + self._omega(x_array - anchor_grid, m) * anchor_value
        )

    def _add_barrier_payoff(
        self,
        y_array: np.ndarray,
        factors: QuadFactors,
        spot_array: np.ndarray,
        m: int,
    ) -> np.ndarray:
        """Add barrier payoff to y_array (extracted duplicate code)."""
        return (
            y_array
            + factors.asset3[m]
            * self._factor_value_at_m(spot_array, self.ko[m], 1, "a", m)
            + factors.cash3[m]
            * self._factor_value_at_m(spot_array, self.ko[m], 1, "b", m)
            + factors.asset1[m]
            * self._factor_value_at_m(spot_array, self.ki[m], -1, "a", m)
            + factors.cash1[m]
            * self._factor_value_at_m(spot_array, self.ki[m], -1, "b", m)
        )

    def _calculate_values_at_M_minus_1(
        self, bound_upper: np.ndarray, bound_lower: np.ndarray, factors: QuadFactors
    ) -> tuple:
        m_index = self.grid_t - 1
        bound_ur_m = float(bound_upper[m_index])
        bound_lr_m = float(bound_lower[m_index])
        p_lr_m, p_ur_m, p0_m = self._select_simpson_indices(bound_lr_m, bound_ur_m)

        xee_lr_m = 0.5 * (self.grid[p_lr_m] + bound_lr_m)
        xee_ur_m = 0.5 * (self.grid[p_ur_m + p0_m] + bound_ur_m)
        x_m = np.array([bound_lr_m, bound_ur_m, xee_lr_m, xee_ur_m])

        spot_array = self.spot * np.exp(x_m)
        # tilde_V_{M-1} must be evaluated with the TERMINAL boundary levels
        # K_M (Prop 3.3): the boundary points {B_{M-1}, xi_{M-1}} select WHERE
        # to evaluate, but the value function itself is the step-M payoff —
        # exactly as the grid-wide evaluation in _backward_recursion does.
        values = self._option_value_at_previous_m(
            spot_array, self.ko[self.grid_t], self.ki[self.grid_t], factors,
            factor_index=self.grid_t, step_index=self.grid_t
        )

        return (values, p_lr_m, p_ur_m, p0_m, x_m, bound_lr_m, bound_ur_m, xee_lr_m, xee_ur_m)

    def _backward_recursion(
        self,
        m_minus_1_data: tuple,
        bound_upper: np.ndarray,
        bound_lower: np.ndarray,
        factors: QuadFactors,
    ) -> float:
        values_at_m, p_lr_m, p_ur_m, p0_m, _, bound_lr_m, bound_ur_m, xee_lr_m, xee_ur_m = m_minus_1_data
        v_bound_lr_m, v_bound_ur_m, v_xee_lr_m, v_xee_ur_m = values_at_m

        spot_array = self.spot * np.exp(self.grid)
        y_array = self._option_value_at_previous_m(
            spot_array, self.ko[self.grid_t], self.ki[self.grid_t], factors,
            factor_index=self.grid_t, step_index=self.grid_t
        )
        u_array = self._calculate_integral_simpson(y_array, p_lr_m, p_ur_m, p0_m)

        for m in range(self.grid_t - 1, 1, -1):
            if float(self.tau[m]) == 0.0:
                # zero-variance interval: exact deterministic shift, the
                # Gaussian kernel (omega/prefactor) is never built.
                omega_array, prefactor = None, 0.0
            else:
                omega_array = self._omega(self._z_grid, m)
                prefactor = self._prefactor(m)
            state = self._calculate_values_in_process(
                m, u_array, omega_array, y_array, bound_upper, bound_lower, factors,
                (v_bound_lr_m, v_bound_ur_m, v_xee_lr_m, v_xee_ur_m),
                (p_lr_m, p_ur_m, p0_m),
                (bound_lr_m, bound_ur_m, xee_lr_m, xee_ur_m),
                prefactor,
            )
            y_array, u_array = state.y_array, state.u_array
            v_bound_lr_m, v_bound_ur_m, v_xee_lr_m, v_xee_ur_m = state.values
            p_lr_m, p_ur_m, p0_m = state.points
            bound_lr_m, bound_ur_m, xee_lr_m, xee_ur_m = state.boundaries

        return self._calculate_final_value(
            y_array, u_array, factors,
            (v_bound_lr_m, v_bound_ur_m, v_xee_lr_m, v_xee_ur_m),
            (p_lr_m, p_ur_m, p0_m),
            (bound_lr_m, bound_ur_m, xee_lr_m, xee_ur_m),
        )

    def _calculate_values_in_process(
        self,
        m: int,
        u_array: np.ndarray,
        omega_array: np.ndarray,
        y_array: np.ndarray,
        bound_upper: np.ndarray,
        bound_lower: np.ndarray,
        factors: QuadFactors,
        prev_values: tuple,
        prev_points: tuple,
        prev_boundaries: tuple,
        prefactor: float,
    ) -> StepState:
        if float(self.tau[m]) == 0.0:
            return self._deterministic_step(
                m, y_array, bound_upper, bound_lower, factors
            )

        bound_lr_m, bound_ur_m, xee_lr_m, xee_ur_m = prev_boundaries
        v_bound_lr_m, v_bound_ur_m, v_xee_lr_m, v_xee_ur_m = prev_values
        p_lr_m, p_ur_m, p0_m = prev_points

        bound_lr_m_n1 = float(bound_lower[m - 1])
        bound_ur_m_n1 = float(bound_upper[m - 1])
        p_lr_m_n1, p_ur_m_n1, p0_m_n1 = self._select_simpson_indices(bound_lr_m_n1, bound_ur_m_n1)
        xee_lr_m_n1 = 0.5 * (self.grid[p_lr_m_n1] + bound_lr_m_n1)
        xee_ur_m_n1 = 0.5 * (self.grid[p_ur_m_n1 + p0_m_n1] + bound_ur_m_n1)
        x_m_n1 = np.array([bound_lr_m_n1, bound_ur_m_n1, xee_lr_m_n1, xee_ur_m_n1])

        y1 = self._calculate_convolution_fft(omega_array, u_array)
        anchor_left = self.grid[p_lr_m]
        anchor_right = self.grid[p_ur_m + p0_m]

        y2 = self._calculate_tail_integral(
            self.grid, m, bound_lr_m, xee_lr_m, v_bound_lr_m, v_xee_lr_m,
            anchor_left, y_array[p_lr_m], is_left=True
        )
        y3 = self._calculate_tail_integral(
            self.grid, m, bound_ur_m, xee_ur_m, v_bound_ur_m, v_xee_ur_m,
            anchor_right, y_array[p_ur_m + p0_m], is_left=False
        )

        # Boundary value calculation
        grid_slice = self.grid[p_lr_m : p_ur_m + p0_m + 1]
        u_slice = u_array[p_lr_m : p_ur_m + p0_m + 1]
        omega_matrix = self._omega(x_m_n1[:, None] - grid_slice[None, :], m)
        a = np.sum(omega_matrix * u_slice[None, :], axis=1) * self.h / 3.0
        b = self._calculate_tail_integral(
            x_m_n1, m, bound_lr_m, xee_lr_m, v_bound_lr_m, v_xee_lr_m,
            anchor_left, y_array[p_lr_m], is_left=True
        )
        c = self._calculate_tail_integral(
            x_m_n1, m, bound_ur_m, xee_ur_m, v_bound_ur_m, v_xee_ur_m,
            anchor_right, y_array[p_ur_m + p0_m], is_left=False
        )

        spot_array = self.spot * np.exp(x_m_n1)
        v_bound_lr_m, v_bound_ur_m, v_xee_lr_m, v_xee_ur_m = (a + b + c) * prefactor + self._barrier_payoff(
            spot_array, factors, m
        )

        # Update y_array with barrier payoff
        y_array_new = self._add_barrier_payoff(
            (y1 + y2 + y3) * prefactor, factors, self.spot * np.exp(self.grid), m
        )
        u_array_new = self._calculate_integral_simpson(y_array_new, p_lr_m_n1, p_ur_m_n1, p0_m_n1)

        return StepState(
            y_array=y_array_new,
            u_array=u_array_new,
            values=(v_bound_lr_m, v_bound_ur_m, v_xee_lr_m, v_xee_ur_m),
            points=(p_lr_m_n1, p_ur_m_n1, p0_m_n1),
            boundaries=(bound_lr_m_n1, bound_ur_m_n1, xee_lr_m_n1, xee_ur_m_n1),
        )

    def _deterministic_step(
        self,
        m: int,
        y_array: np.ndarray,
        bound_upper: np.ndarray,
        bound_lower: np.ndarray,
        factors: QuadFactors,
    ) -> StepState:
        """sigma -> 0 limit of the transition: y_{m-1}(x) =
        e^{-r dt} * y_m(x + (r - q) dt), linear interpolation on the log
        grid (the only numerical error the Gaussian step already carries).
        Spec 2026-09-01 trading-clock-vol §4.5.
        """
        dt = float(self.dt[m])
        r, q = float(self.r[m]), float(self.q[m])
        shift = (r - q) * dt
        df = math.exp(-r * dt)

        bound_lr_m_n1 = float(bound_lower[m - 1])
        bound_ur_m_n1 = float(bound_upper[m - 1])
        p_lr, p_ur, p0 = self._select_simpson_indices(bound_lr_m_n1, bound_ur_m_n1)
        xee_lr = 0.5 * (self.grid[p_lr] + bound_lr_m_n1)
        xee_ur = 0.5 * (self.grid[p_ur + p0] + bound_ur_m_n1)
        x_m_n1 = np.array([bound_lr_m_n1, bound_ur_m_n1, xee_lr, xee_ur])

        y_shifted = df * np.interp(self.grid + shift, self.grid, y_array)
        v_quad = df * np.interp(x_m_n1 + shift, self.grid, y_array)

        spot_pts = self.spot * np.exp(x_m_n1)
        values = v_quad + self._barrier_payoff(spot_pts, factors, m)
        y_new = self._add_barrier_payoff(
            y_shifted, factors, self.spot * np.exp(self.grid), m
        )
        u_new = self._calculate_integral_simpson(y_new, p_lr, p_ur, p0)
        return StepState(
            y_array=y_new,
            u_array=u_new,
            values=tuple(values),
            points=(p_lr, p_ur, p0),
            boundaries=(bound_lr_m_n1, bound_ur_m_n1, xee_lr, xee_ur),
        )

    def _barrier_payoff(
        self, spot_array: np.ndarray, factors: QuadFactors, m: int
    ) -> np.ndarray:
        """Calculate barrier payoff at time step m."""
        return (
            factors.asset3[m] * self._factor_value_at_m(spot_array, self.ko[m], 1, "a", m)
            + factors.cash3[m] * self._factor_value_at_m(spot_array, self.ko[m], 1, "b", m)
            + factors.asset1[m] * self._factor_value_at_m(spot_array, self.ki[m], -1, "a", m)
            + factors.cash1[m] * self._factor_value_at_m(spot_array, self.ki[m], -1, "b", m)
        )

    def _calculate_final_value(
        self,
        y_array: np.ndarray,
        u_array: np.ndarray,
        factors: QuadFactors,
        final_values: tuple,
        final_points: tuple,
        final_boundaries: tuple,
    ) -> float:
        bound_lr_m, bound_ur_m, xee_lr_m, xee_ur_m = final_boundaries
        v_bound_lr_m, v_bound_ur_m, v_xee_lr_m, v_xee_ur_m = final_values
        p_lr_m, p_ur_m, p0_m = final_points
        if float(self.tau[1]) == 0.0:
            # zero-variance first interval (valuation date inside a holiday
            # block): V(0) = e^{-r dt} * y(shift) exactly.
            dt = float(self.dt[1])
            r, q = float(self.r[1]), float(self.q[1])
            value = math.exp(-r * dt) * float(
                np.interp((r - q) * dt, self.grid, y_array)
            )
            value += self._barrier_payoff(self.spot, factors, 1)
            return float(value)
        prefactor = self._prefactor(1)

        y1 = np.sum(
            self._omega(0.0 - self.grid[p_lr_m : p_ur_m + p0_m + 1], 1)
            * u_array[p_lr_m : p_ur_m + p0_m + 1]
            * self.h / 3.0
        )
        y2 = (self.grid[p_lr_m] - bound_lr_m) / 6.0 * (
            self._omega(0.0 - bound_lr_m, 1) * v_bound_lr_m
            + 4.0 * self._omega(0.0 - xee_lr_m, 1) * v_xee_lr_m
            + self._omega(0.0 - self.grid[p_lr_m], 1) * y_array[p_lr_m]
        )
        y3 = (bound_ur_m - self.grid[p_ur_m + p0_m]) / 6.0 * (
            self._omega(0.0 - bound_ur_m, 1) * v_bound_ur_m
            + 4.0 * self._omega(0.0 - xee_ur_m, 1) * v_xee_ur_m
            + self._omega(0.0 - self.grid[p_ur_m + p0_m], 1) * y_array[p_ur_m + p0_m]
        )

        final_value = (y1 + y2 + y3) * prefactor
        final_value += self._barrier_payoff(self.spot, factors, 1)
        return float(final_value)
