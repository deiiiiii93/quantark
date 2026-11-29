import numpy as np
from quantark.volmodels.heston import HestonParams
from quantark.volmodels.slv.fokkerplanck.coordinates import z_extents, x_extents


def test_z_extents_envelope_v0_and_theta_strong_mean_reversion():
    # strong mean reversion: terminal law near theta, but v0 must still be inside
    p = HestonParams(v0=0.25, kappa=8.0, theta=0.04, sigma=0.3, rho=-0.5)
    t_nodes = np.linspace(0.0, 1.0, 13)          # includes t=0
    v_min, v_max = z_extents(p, eta=1.0, t_nodes=t_nodes, cir_quantile=1e-4, v_floor=1e-8)
    assert v_min <= min(p.v0, p.theta)
    assert v_max >= max(p.v0, p.theta)
    assert v_min > 0.0


def test_z_extents_skip_t0_no_nan():
    p = HestonParams(v0=0.04, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7)
    t_nodes = np.array([0.0, 0.25, 0.5, 1.0])
    v_min, v_max = z_extents(p, eta=1.0, t_nodes=t_nodes, cir_quantile=1e-4, v_floor=1e-8)
    assert np.isfinite(v_min) and np.isfinite(v_max) and v_max > v_min


def test_x_extents_widen_with_local_vol_level_and_carry():
    # higher sup local vol -> wider x span; positive carry shifts the drift envelope
    lo1, hi1 = x_extents(s0=100.0, b_fwd=np.zeros(10), step_dt=np.full(10, 0.1),
                         vbar2=0.04, x_span_stds=6.0)
    lo2, hi2 = x_extents(s0=100.0, b_fwd=np.zeros(10), step_dt=np.full(10, 0.1),
                         vbar2=0.16, x_span_stds=6.0)
    assert (hi2 - lo2) > (hi1 - lo1)
    assert lo1 < np.log(100.0) < hi1


# --- large-df CIR quantile (near-degenerate vol-of-vol) ---------------------------------------

from scipy.stats import ncx2  # noqa: E402

import pytest  # noqa: E402

from quantark.volmodels.slv.fokkerplanck import coordinates  # noqa: E402


@pytest.mark.parametrize("q", [1e-5, 1.0 - 1e-5])
@pytest.mark.parametrize("df", [1.0e7, 3.0e7, 1.0e8])
def test_large_df_quantile_matches_ncx2_ppf_above_the_switch(df, q):
    """At and above NCX2_ASYMPTOTIC_DF the Cornish-Fisher quantile replaces ncx2.ppf. In this
    range scipy's ppf is still finite and fast on every supported version, so compare directly:
    the error is a few 1e-12 relative (O(1/df) of the distance from the mean)."""
    assert df >= coordinates.NCX2_ASYMPTOTIC_DF
    nc = 1.54 * df                               # lam/d of a v0 = theta law at t = T/4
    exact = float(ncx2.ppf(q, df, nc))
    approx = coordinates._ncx2_ppf(q, df, nc)
    assert approx == pytest.approx(exact, rel=1e-10)
    assert abs(approx - exact) <= 1e-6 * abs(exact - (df + nc))


def test_below_the_switch_is_scipy_bit_for_bit():
    df, nc = 0.5 * coordinates.NCX2_ASYMPTOTIC_DF, 1.0e6
    for q in (1e-5, 1.0 - 1e-5):
        assert coordinates._ncx2_ppf(q, df, nc) == float(ncx2.ppf(q, df, nc))


def test_degenerate_vol_of_vol_extents_are_finite_and_tight():
    """sigma = 1e-9 (df = 3.2e17): scipy 1.15's ppf took ~190 s a call here and scipy >= 1.16
    returns NaN. The variance is pinned at theta = v0, so the extents hug it."""
    p = HestonParams(v0=0.04, kappa=2.0, theta=0.04, sigma=1e-9, rho=0.0)
    v_min, v_max = z_extents(p, eta=1.0, t_nodes=np.array([0.25, 0.5, 1.0]),
                             cir_quantile=1e-5, v_floor=1e-8)
    assert v_min < 0.04 < v_max
    assert v_max - v_min < 1e-9
