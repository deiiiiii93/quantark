"""WS-C7: LV Crank-Nicolson Rannacher start-up + strike mid-cell grid."""
import numpy as np

from quantark.volmodels.localvol.pde_kernel import (
    _solve_lv_pde, price_european_lv_pde, price_delta_gamma_european_lv_pde,
)
from quantark.volmodels.localvol.surface import LocalVolSurface
from quantark.volmodels.black_scholes import bs_call_price, bs_put_price


def _flat_surface(vol=0.2):
    return LocalVolSurface(
        strike_grid=np.array([1.0, 1.0e6]),
        time_grid=np.array([0.0, 100.0]),
        lv_grid=np.full((2, 2), vol),
    )


def test_rannacher_default_is_on():
    import inspect
    for fn in (price_european_lv_pde, price_delta_gamma_european_lv_pde):
        assert inspect.signature(fn).parameters["rannacher"].default is True


def test_default_gamma_free_of_cn_oscillation_near_strike():
    # WS-C7 acceptance: the default (mid-cell grid + Rannacher) gives an oscillation-free
    # near-strike gamma profile. CN oscillation on an un-averaged kink would drive gamma
    # negative or zig-zag across the strike cells; the mid-cell placement (primary cure)
    # plus Rannacher start-up (robustness, matching the ADI convention) keeps gamma the
    # smooth, strictly non-negative bell it should be for a call. Tested across the
    # short-dated / coarse-time regimes where CN rings worst.
    s0, k, r, q = 100.0, 100.0, 0.03, 0.0
    surface = _flat_surface(0.2)
    for T, nt in [(0.05, 3), (0.02, 2), (0.1, 4), (0.5, 8)]:
        dt = np.full(nt, T / nt); rf = np.full(nt, r); cf = np.full(nt, q)
        s_grid, v = _solve_lv_pde(s0, k, True, T, surface, dt, rf, cf, n_s=201)
        gamma = np.gradient(np.gradient(v, s_grid), s_grid)
        window = (s_grid > 0.85 * k) & (s_grid < 1.15 * k)
        assert gamma[window].min() >= -1e-9, f"CN oscillation (negative gamma) at T={T},nt={nt}"


def test_rannacher_is_l_stable_at_ultra_coarse_steps():
    # Rannacher's two implicit half-steps are L-stable, so even a single ultra-coarse
    # backward step reprices near BS without CN's transient ringing.
    s0, k, T, r, q, vol = 100.0, 100.0, 0.25, 0.03, 0.0, 0.2
    surface = _flat_surface(vol)
    dt = np.array([T]); rf = np.array([r]); cf = np.array([q])   # ONE coarse step
    price = price_european_lv_pde(s0, k, True, T, surface, dt, rf, cf, n_s=400)
    # L-stability (not accuracy): a single step of first-order implicit-Euler half-steps
    # carries a real O(dt) error (~5% here), but the solution stays finite and ring-free.
    assert abs(price - bs_call_price(s0, k, T, vol, r, q)) < 0.35


def test_price_still_matches_bs_within_tolerance():
    s0, k, T, r, q, vol = 100.0, 105.0, 1.0, 0.03, 0.01, 0.2
    surface = _flat_surface(vol)
    dt = np.full(50, T / 50); rf = np.full(50, r); cf = np.full(50, q)
    price = price_european_lv_pde(s0, k, True, T, surface, dt, rf, cf, n_s=400)
    assert abs(price - bs_call_price(s0, k, T, vol, r, q)) < 0.05


def test_strike_is_mid_cell_and_boundary_nodes_preserved():
    s0, k, T, r, q = 100.0, 100.0, 1.0, 0.03, 0.0
    surface = _flat_surface(0.2)
    dt = np.full(10, T / 10); rf = np.full(10, r); cf = np.full(10, q)
    s_grid, _ = _solve_lv_pde(s0, k, True, T, surface, dt, rf, cf, n_s=101, s_max_mult=4.0)
    ds = s_grid[1] - s_grid[0]
    d = np.min(np.abs(s_grid - k))
    assert abs(d - ds / 2.0) < 0.02 * ds        # K exactly mid-cell
    assert s_grid[0] == 0.0                       # lower boundary node stays at S=0
    assert np.isclose(s_grid[-1], ds * (len(s_grid) - 1))


def test_default_grid_is_even_in_log_spot_with_the_strike_mid_cell():
    s0, k, T, r, q = 100.0, 93.0, 1.0, 0.03, 0.0
    dt = np.full(10, T / 10); rf = np.full(10, r); cf = np.full(10, q)
    x = np.log(_solve_lv_pde(s0, k, True, T, _flat_surface(0.2), dt, rf, cf, n_s=101)[0])
    h = x[1] - x[0]
    assert np.allclose(np.diff(x), h, rtol=1e-9)
    assert abs(((np.log(k) - x[0]) / h) % 1.0 - 0.5) < 1e-6
    # six standard deviations each way (0.2 x sqrt(1) each), plus the drift on the high side, less than a cell of slide
    assert np.log(s0) - 1.2 - h < x[0] <= np.log(s0) - 1.2 + 1e-9
    assert np.log(s0) + 1.23 - 1e-9 <= x[-1] < np.log(s0) + 1.23 + h


def test_deep_itm_low_strike_does_not_reject():
    # Codex code-review [high]: for strike << spot the mid-cell adjustment must NOT shrink
    # smax below spot and reject the contract. Deep-ITM call/put must price sanely.
    T, r, q, vol = 1.0, 0.03, 0.0, 0.2
    surface = _flat_surface(vol)
    dt = np.full(20, T / 20); rf = np.full(20, r); cf = np.full(20, q)
    for s0, k in [(100.0, 0.5), (100.0, 0.1), (100.0, 5.0), (500.0, 10.0)]:
        c = price_european_lv_pde(s0, k, True, T, surface, dt, rf, cf, n_s=101)
        p = price_european_lv_pde(s0, k, False, T, surface, dt, rf, cf, n_s=101)
        assert np.isfinite(c) and np.isfinite(p)
        # deep-ITM call ~ s0 - k*df ; deep-OTM put ~ 0
        assert abs(c - (s0 - k * np.exp(-r * T))) < 0.5
        assert -1e-9 <= p < 0.5


def test_explicit_smax_is_not_shrunk_below_domain():
    # grow-only: an explicit s_max must never be reduced below what covers spot.
    T, r, q, vol = 1.0, 0.03, 0.0, 0.2
    surface = _flat_surface(vol)
    dt = np.full(20, T / 20); rf = np.full(20, r); cf = np.full(20, q)
    s_grid, _ = _solve_lv_pde(100.0, 5.0, True, T, surface, dt, rf, cf, n_s=101, s_max=400.0)
    assert s_grid[0] == 0.0 and s_grid[-1] >= 400.0  # never shrinks below the requested bound


def test_put_and_low_spot_prices_match_bs():
    # The mid-cell change must not corrupt puts or low-spot cases (boundary economics).
    T, r, q, vol = 1.0, 0.03, 0.01, 0.2
    surface = _flat_surface(vol)
    dt = np.full(50, T / 50); rf = np.full(50, r); cf = np.full(50, q)
    for s0, k in [(100.0, 100.0), (60.0, 100.0), (100.0, 140.0)]:
        p_put = price_european_lv_pde(s0, k, False, T, surface, dt, rf, cf, n_s=400)
        assert abs(p_put - bs_put_price(s0, k, T, vol, r, q)) < 0.06
