"""Fair strike of a variance swap by log-contract replication (quantark.volmodels.varswap)."""

import math

import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.optimize import brentq

from quantark.param.vol.vol_surface import FlatVolSurface
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import almost_equal

# Named tolerances (vol units, 0.20 = 20 points).
FLAT_TOL = 1e-8
REFERENCE_TOL = 1e-6

SPOT = 100.0
R, Q = 0.03, 0.01

# Raw SVI total variance in log SPOT moneyness y = ln(K/S) for T = 0.5.
SVI = dict(a=0.023, b=0.09, rho=-0.4, m=0.02, sigma=0.15)
SVI_T = 0.5


def _svi_w(y):
    p = SVI
    return p["a"] + p["b"] * (p["rho"] * (y - p["m"]) + math.sqrt((y - p["m"]) ** 2 + p["sigma"] ** 2))


def _svi_smile(moneyness):
    """Implied vol of strike K/S, from the SVI total variance."""
    return math.sqrt(_svi_w(math.log(moneyness)) / SVI_T)


def _gatheral_reference(r, q):
    """Fair vol by Gatheral's formula: var*T = int N'(z) w(k(z)) dz, z = k/sqrt(w) + sqrt(w)/2.

    Independent of the implementation: no option prices, no strike integration; z -> k by root finding.
    """
    shift = (r - q) * SVI_T  # ln(F/S): log-spot moneyness y = k + shift

    def w_of_k(k):
        return _svi_w(k + shift)

    def z_of_k(k):
        w = w_of_k(k)
        return k / math.sqrt(w) + math.sqrt(w) / 2.0

    zs = np.linspace(-9.0, 9.0, 3601)
    ws = np.array([w_of_k(brentq(lambda k, z=z: z_of_k(k) - z, -12.0, 12.0, xtol=1e-14)) for z in zs])
    density = np.exp(-0.5 * zs**2) / math.sqrt(2.0 * math.pi)
    total_variance = simpson(density * ws, x=zs)
    return math.sqrt(total_variance / SVI_T)


def _fair(smile, maturity, r=R, q=Q):
    from quantark.volmodels.varswap import variance_swap_fair_strike

    return variance_swap_fair_strike(smile, SPOT, r, q, maturity)


@pytest.mark.parametrize("maturity", [0.08, 0.25, 1.0, 3.0])
@pytest.mark.parametrize("sigma", [0.10, 0.2450, 0.60])
def test_flat_smile_gives_the_vol(maturity, sigma):
    assert almost_equal(_fair(lambda m: sigma, maturity), sigma, FLAT_TOL)


def test_flat_surface_object_gives_the_vol():
    surface = FlatVolSurface(0.2450)
    assert almost_equal(_fair(surface, 0.5), 0.2450, FLAT_TOL)


def test_skewed_svi_matches_gatheral_reference():
    ref = _gatheral_reference(R, Q)
    assert almost_equal(_fair(_svi_smile, SVI_T), ref, REFERENCE_TOL)


def test_skewed_svi_matches_reference_with_other_carry():
    ref = _gatheral_reference(0.0, 0.04)
    assert almost_equal(_fair(_svi_smile, SVI_T, r=0.0, q=0.04), ref, REFERENCE_TOL)


def test_fair_strike_exceeds_atm_forward_vol_on_negative_skew():
    atm_forward_vol = _svi_smile(math.exp((R - Q) * SVI_T))
    assert _fair(_svi_smile, SVI_T) > atm_forward_vol + 1e-3


@pytest.mark.parametrize("maturity", [0.0, -0.5])
def test_non_positive_maturity_raises(maturity):
    with pytest.raises(ValidationError):
        _fair(lambda m: 0.2, maturity)


@pytest.mark.parametrize("bad", [0.0, -0.1, float("nan")])
def test_non_positive_vol_raises(bad):
    with pytest.raises(ValidationError):
        _fair(lambda m: bad, 0.5)


def test_non_positive_spot_raises():
    from quantark.volmodels.varswap import variance_swap_fair_strike

    with pytest.raises(ValidationError):
        variance_swap_fair_strike(lambda m: 0.2, 0.0, R, Q, 0.5)


def test_real_rate_and_dividend_objects_match_float_inputs():
    from quantark.param.carry.dividend import FlatDividendYield
    from quantark.param.rrf.rate_curve import FlatRateCurve

    curve, div = FlatRateCurve(rate=R), FlatDividendYield(div_yield=Q)
    for maturity in (0.1, 0.25, SVI_T):
        by_float = _fair(_svi_smile, maturity)
        assert almost_equal(_fair(_svi_smile, maturity, r=curve, q=div), by_float, 1e-12)
        assert almost_equal(_fair(_svi_smile, maturity, r=R, q=div), by_float, 1e-12)
        assert almost_equal(_fair(_svi_smile, maturity, r=curve, q=Q), by_float, 1e-12)


# Linear-wing SVI quoted at one year (total variance in log spot moneyness for t = 1); the smile used at
# maturity T is the same vol curve, so total variance scales with T and the wing slope is T * b * (1 + |rho|).
SVI12 = dict(a=0.048, b=0.12, rho=-0.35, m=0.03, sigma=0.18)
LONG_TOL = 1e-6


def _svi12_w(y, p=SVI12):
    return p["a"] + p["b"] * (p["rho"] * (y - p["m"]) + math.sqrt((y - p["m"]) ** 2 + p["sigma"] ** 2))


def _long_reference(maturity, p=SVI12):
    """Gatheral z-space reference for total variance T * w1(y)."""
    shift = (R - Q) * maturity

    def w_of_k(k):
        return maturity * _svi12_w(k + shift, p)

    def z_of_k(k):
        w = w_of_k(k)
        return k / math.sqrt(w) + math.sqrt(w) / 2.0

    zs = np.linspace(-9.0, 9.0, 3601)
    ws = np.array([w_of_k(brentq(lambda k, z=z: z_of_k(k) - z, -1000.0, 1000.0, xtol=1e-14)) for z in zs])
    density = np.exp(-0.5 * zs**2) / math.sqrt(2.0 * math.pi)
    return math.sqrt(simpson(density * ws, x=zs) / maturity)


@pytest.mark.parametrize("maturity", [1.02, 1.5, 2.0, 3.0])
def test_linear_wing_svi_converges_at_long_maturities(maturity):
    smile = lambda m: math.sqrt(_svi12_w(math.log(m)))  # noqa: E731
    assert almost_equal(_fair(smile, maturity), _long_reference(maturity), LONG_TOL)


def test_wing_slope_above_two_raises_numerical_error():
    from quantark.util.exceptions import NumericalError

    p = dict(a=0.05, b=1.0, rho=-0.35, m=0.0, sigma=0.2)  # T * b * (1 + |rho|) = 2.16 > 2 at T = 1.6
    smile = lambda m: math.sqrt(_svi12_w(math.log(m), p))  # noqa: E731
    with pytest.raises(NumericalError):
        _fair(smile, 1.6)
