"""Crank-Nicolson PDE pricer for European options under a LocalVolSurface.

Backward PDE: V_t + 0.5 sigma(S,t)^2 S^2 V_SS + (r(t) - carry(t)) S V_S - r(t) V = 0.
The grid is evenly spaced in ln S and reaches a set number of local-vol standard deviations from
the spot; with an explicit upper bound it is evenly spaced in S on [0, Smax]. LAPACK banded
tri-diagonal solve, local vol at the temporal midpoint of each step. Rates/carry are PER-STEP forwards (no flat terminal rate);
boundary values use cumulative remaining discount factors so the term structure is
honored. Deterministic; never invokes Monte Carlo.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline

from quantark.util.exceptions import ValidationError
from quantark.util.numerical import safe_exp, solve_tridiag
from quantark.volmodels.localvol.reach import local_vol_reach
from quantark.volmodels.localvol.surface import LocalVolSurface

#: Local-vol standard deviations the default grid covers beyond the spot, and beyond the strike when that is further.
EUROPEAN_REACH_STD = 6.0


def european_lv_range(lv_surface: LocalVolSurface, s0: float, strike: float, T: float,
                      drift: float) -> Tuple[float, float]:
    """The (low, high) prices of the default grid of a European vanilla; ``drift`` is the average r - carry."""
    around_spot = local_vol_reach(lv_surface, s0, T, drift, EUROPEAN_REACH_STD)
    # one standard deviation past the strike: beyond it the boundary value is exact to the option's own (tiny) value
    around_strike = local_vol_reach(lv_surface, strike, T, drift, 1.0)
    return min(around_spot[0], around_strike[0]), max(around_spot[1], around_strike[1])


def _read_off(s_grid: np.ndarray, v: np.ndarray, s0: float) -> Tuple[float, float, float]:
    """(price, delta, gamma) at ``s0`` from a cubic spline through the solved price curve."""
    curve = CubicSpline(s_grid, v)
    return float(curve(s0)), float(curve(s0, 1)), float(curve(s0, 2))


def _solve_lv_pde(
    s0: float,
    strike: float,
    is_call: bool,
    T: float,
    lv_surface: LocalVolSurface,
    step_dt: np.ndarray,
    r_fwd: np.ndarray,
    carry_fwd: np.ndarray,
    n_s: int = 300,
    s_max_mult: Optional[float] = None,
    s_max: float = 0.0,
    theta: float = 0.5,
    rannacher: bool = True,
    s_range: Optional[Tuple[float, float]] = None,
):
    """Solve the local-vol Crank-Nicolson PDE; return ``(s_grid, v)`` (price curve vs S).

    Args:
        s0, strike, is_call, T: option/market spec (all positive; T > 0).
        lv_surface: positive LocalVolSurface.
        step_dt, r_fwd, carry_fwd: equal-length per-step arrays; sum(step_dt) should be T.
        n_s: number of spatial grid points (>= 4 -> >= 2 interior nodes).
        s_max_mult: None (default) = the ln S grid over ``european_lv_range``. A multiplier asks for the grid evenly
            spaced in S on [0, s_max_mult * max(s0, strike)].
        s_max: absolute upper bound of that evenly spaced S grid (overrides s_max_mult when > 0).
        s_range: (low, high) prices of the ln S grid, to hold it fixed across bumps; overrides s_max and s_max_mult.
        theta: scheme parameter (0.5 = Crank-Nicolson).
        rannacher: replace the first (terminal) step with two fully-implicit half-steps to
            damp the payoff kink (default on, matches the Heston/SLV ADI convention). The
            strike also always falls mid-cell (kink-averaging).
    """
    dt = np.asarray(step_dt, dtype=float)
    rf = np.asarray(r_fwd, dtype=float)
    cf = np.asarray(carry_fwd, dtype=float)
    M = dt.size
    if M < 1 or rf.size != M or cf.size != M:
        raise ValidationError("step_dt, r_fwd, carry_fwd must be equal-length, length >= 1")
    if not (np.all(np.isfinite(dt)) and np.all(dt > 0)):
        raise ValidationError("step_dt must be finite and positive")
    if not (np.all(np.isfinite(rf)) and np.all(np.isfinite(cf))):
        raise ValidationError("r_fwd and carry_fwd must be finite")
    if s0 <= 0 or strike <= 0 or T <= 0:
        raise ValidationError("s0, strike, T must be positive")
    if not np.isclose(float(dt.sum()), float(T), rtol=1e-9, atol=1e-12):
        raise ValidationError(f"sum(step_dt)={dt.sum()} must equal T={T}")
    if n_s < 4:
        raise ValidationError("n_s must be >= 4 (>= 2 interior nodes)")
    if not 0.0 <= theta <= 1.0:
        raise ValidationError("theta must be in [0, 1]")
    if s_max_mult is not None and s_max_mult <= 0:
        raise ValidationError("s_max_mult must be positive")

    N = int(n_s)
    if s_range is not None or (s_max <= 0 and s_max_mult is None):
        lo, hi = s_range if s_range is not None else european_lv_range(
            lv_surface, s0, strike, T, float(np.dot(rf - cf, dt)) / float(T))
        if not 0.0 < lo < min(s0, strike) or not hi > max(s0, strike):
            raise ValidationError("s_range must be positive and contain the spot and the strike")
        # Even spacing in ln S. The whole grid slides down by less than a cell so the strike is mid-cell.
        x_lo, h = float(np.log(lo)), float(np.log(hi / lo)) / (N - 2)
        cells = (float(np.log(strike)) - x_lo) / h
        s_grid = np.exp(x_lo - ((0.5 - cells) % 1.0) * h + h * np.arange(N))
        log_grid = True
    else:
        # Explicit upper bound: even spacing in S on [0, s_max].
        smax = float(s_max) if s_max > 0 else s_max_mult * max(s0, strike)
        if smax <= s0:
            raise ValidationError("s_max must exceed spot")
        # Strike mid-cell (kink-averaging): adjust the SPACING so K sits halfway between two nodes while s_grid[0]
        # stays exactly at S=0. GROW-ONLY: the largest cell index j whose midpoint hosts K with h >= h_nom, so the
        # recomputed smax never shrinks below the requested bound (which would reject valid deep-ITM contracts).
        h_nom = smax / (N - 1)
        j_cell = int(np.floor(strike / h_nom - 0.5))
        if j_cell >= 0:
            smax = (strike / (j_cell + 0.5)) * (N - 1)
        # else: strike sits in the first half-cell (already off-node); keep the original grid.
        s_grid = np.linspace(0.0, smax, N)
        h = smax / (N - 1)
        log_grid = False
    s_int = s_grid[1:-1]
    s_lo, s_hi = float(s_grid[0]), float(s_grid[-1])

    # node times t_0=0 .. t_M=T and cumulative remaining discount factors to T
    node_t = np.concatenate([[0.0], np.cumsum(dt)])
    step_df_r = np.asarray(safe_exp(-rf * dt), dtype=float)
    step_df_c = np.asarray(safe_exp(-cf * dt), dtype=float)
    df_r = np.ones(M + 1)       # df_r[k] = discount from t_k to T using r
    df_c = np.ones(M + 1)
    for k in range(M - 1, -1, -1):
        df_r[k] = df_r[k + 1] * step_df_r[k]
        df_c[k] = df_c[k + 1] * step_df_c[k]

    def bndry_from_df(dfr, dfc):
        if is_call:
            return 0.0, s_hi * float(dfc) - strike * float(dfr)
        return strike * float(dfr) - s_lo * float(dfc), 0.0

    def boundaries(node_index):
        return bndry_from_df(df_r[node_index], df_c[node_index])

    def theta_substep(v, dt_sub, theta_loc, t_mid, left_next, right_next,
                      left_curr, right_curr, r_m, carry_m):
        """One theta-step of size dt_sub (theta_loc=1 -> implicit Euler, 0.5 -> CN)."""
        sigma = np.asarray(lv_surface.local_vol(s_int, t_mid), dtype=float)
        if log_grid:
            alpha = 0.5 * sigma * sigma / (h * h)
            beta = (r_m - carry_m - 0.5 * sigma * sigma) / (2.0 * h)
        else:
            alpha = 0.5 * sigma * sigma * s_int * s_int / (h * h)
            beta = (r_m - carry_m) * s_int / (2.0 * h)
        A = alpha - beta            # coeff for V_{j-1}
        B = -2.0 * alpha - r_m      # coeff for V_j
        C = alpha + beta            # coeff for V_{j+1}
        v = v.copy()
        v[0], v[-1] = left_next, right_next
        sub_A = -theta_loc * dt_sub * A[1:]
        diag_A = 1.0 - theta_loc * dt_sub * B
        sup_A = -theta_loc * dt_sub * C[:-1]
        rhs = (1.0 + (1.0 - theta_loc) * dt_sub * B) * v[1:-1]
        rhs[:-1] += (1.0 - theta_loc) * dt_sub * C[:-1] * v[2:-1]
        rhs[1:] += (1.0 - theta_loc) * dt_sub * A[1:] * v[1:-2]
        rhs[0] += (1.0 - theta_loc) * dt_sub * A[0] * left_next + theta_loc * dt_sub * A[0] * left_curr
        rhs[-1] += (1.0 - theta_loc) * dt_sub * C[-1] * right_next + theta_loc * dt_sub * C[-1] * right_curr
        v[1:-1] = solve_tridiag(sub_A, diag_A, sup_A, rhs)
        v[0], v[-1] = left_curr, right_curr
        return v

    v = np.maximum(s_grid - strike, 0.0) if is_call else np.maximum(strike - s_grid, 0.0)

    for m in range(M - 1, -1, -1):
        dt_m = dt[m]
        r_m, carry_m = rf[m], cf[m]
        if rannacher and m == M - 1:
            # two fully-implicit half-steps for the first (terminal) step; exact
            # intermediate discount factors at the T - dt/2 half-node.
            dt_h = 0.5 * dt_m
            dfr_h = df_r[m + 1] * float(np.sqrt(step_df_r[m]))   # discount to T at T - dt_h
            dfc_h = df_c[m + 1] * float(np.sqrt(step_df_c[m]))
            l_hi, r_hi = boundaries(m + 1)
            l_mid, r_mid = bndry_from_df(dfr_h, dfc_h)
            l_lo, r_lo = boundaries(m)
            v = theta_substep(v, dt_h, 1.0, node_t[m + 1] - 0.5 * dt_h,
                              l_hi, r_hi, l_mid, r_mid, r_m, carry_m)
            v = theta_substep(v, dt_h, 1.0, node_t[m + 1] - 1.5 * dt_h,
                              l_mid, r_mid, l_lo, r_lo, r_m, carry_m)
        else:
            l_next, r_next = boundaries(m + 1)
            l_curr, r_curr = boundaries(m)
            v = theta_substep(v, dt_m, theta, node_t[m] + 0.5 * dt_m,
                              l_next, r_next, l_curr, r_curr, r_m, carry_m)

    return s_grid, v


def price_european_lv_pde(
    s0: float, strike: float, is_call: bool, T: float, lv_surface: LocalVolSurface,
    step_dt: np.ndarray, r_fwd: np.ndarray, carry_fwd: np.ndarray, n_s: int = 300,
    s_max_mult: Optional[float] = None, s_max: float = 0.0, theta: float = 0.5,
    rannacher: bool = True, s_range: Optional[Tuple[float, float]] = None,
) -> float:
    """Price a European vanilla under local volatility via Crank-Nicolson.

    See ``_solve_lv_pde`` for argument semantics.
    """
    s_grid, v = _solve_lv_pde(s0, strike, is_call, T, lv_surface, step_dt, r_fwd, carry_fwd,
                              n_s, s_max_mult, s_max, theta, rannacher, s_range)
    return _read_off(s_grid, v, s0)[0]


def price_delta_gamma_european_lv_pde(
    s0: float, strike: float, is_call: bool, T: float, lv_surface: LocalVolSurface,
    step_dt: np.ndarray, r_fwd: np.ndarray, carry_fwd: np.ndarray, n_s: int = 300,
    s_max_mult: Optional[float] = None, s_max: float = 0.0, theta: float = 0.5,
    rannacher: bool = True, s_range: Optional[Tuple[float, float]] = None,
) -> "tuple[float, float, float]":
    """(price, spot-delta, spot-gamma) from a single LV Crank-Nicolson solve.

    All three come from one cubic spline through the solved price curve, not from re-solves at bumped spots; the
    price is ``price_european_lv_pde``'s.
    """
    s_grid, v = _solve_lv_pde(s0, strike, is_call, T, lv_surface, step_dt, r_fwd, carry_fwd,
                              n_s, s_max_mult, s_max, theta, rannacher, s_range)
    return _read_off(s_grid, v, s0)
