"""Barriers on a Dupire local vol by PDE: ``LocalVolDoubleBarrierPDESolver`` (new) and ``LocalVolBarrierPDESolver``.

What is pinned, on a flat local vol (where an independent answer exists):

* continuous monitoring, the knock-out rebate at expiry: ``DoubleBarrierOptionAnalyticalEngine``'s convention (its
  forward legs and its hit-at-valuation branch pay the rebate at the terminal payment time), knock-out call and put
  and knock-in. ``LocalVolBarrierPDESolver`` against ``BarrierAnalyticalEngine`` for the four single triggers.
* continuous monitoring, the knock-out rebate paid at the hit (``pay_at_hit=True``): the double against an exact
  eigenfunction series for the unit rebate; the single against ``BarrierAnalyticalEngine`` (it prices the hit-paid
  rebate leg).
* discrete monitoring on China business days (spec D22a: the desk's CQL steps one business day at a time and pays a
  knock-out rebate on the day the crossing is seen): ``observation_type=DISCRETE`` with ``observation_dates`` (year
  fractions ACT/365 from the valuation date) and ``pay_at_hit=True``. The reference below is independent of the PDE:
  the value is stepped backward between monitoring dates with the exact Gaussian transition of log S (a convolution
  on a fine log grid whose cells end on the barriers), and at each monitoring date the value on the far side of a
  barrier is set to the rebate (knock-out, paid that day) or to the European vanilla's value (knock-in).
"""
import time
from datetime import datetime, timedelta

import numpy as np
import pytest

from golden_compare import GOLDEN_REL_TOL
from scipy.signal import fftconvolve
from scipy.special import ndtr

from quantark.asset.equity.engine.analytical import BarrierAnalyticalEngine
from quantark.asset.equity.engine.analytical.double_barrier_option_engine import (
    DoubleBarrierOptionAnalyticalEngine,
)
from quantark.asset.equity.engine.pde import DoubleBarrierPDESolver, GridConfig
from quantark.asset.equity.engine.pde.barrier_vol_pde_solvers import LocalVolBarrierPDESolver
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import BarrierOption, DoubleBarrierOption, EuropeanVanillaOption
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.calendar.business_calendar import CalendarType, create_calendar
from quantark.util.enum import BarrierType, DoubleBarrierType, ObservationType, OptionType
from quantark.util.exceptions import PricingError, ValidationError
from quantark.util.numerical import is_close, is_greater_than_or_close
from quantark.volmodels.localvol import LocalVolSurface

SPOT, VOL, RATE, DIV = 100.0, 0.30, 0.02, 0.01
VALUATION = datetime(2026, 1, 5)
EXPIRY = datetime(2026, 7, 6)                     # a China business day: the last monitoring date is the expiry
T = (EXPIRY - VALUATION).days / 365.0

#: Flat LV against the closed forms and the series (continuous monitoring, the default grid, SPOT = 100): the PDE's
#: own discretisation error. Measured 2026-12-21: double knock-out 1.8e-5..5.5e-5, double knock-in 1.4e-4..2.5e-4,
#: the hit-paid series 1.1e-5, single 3.2e-5..2.6e-4. The bound sits about 4x above the largest.
CLOSED_FORM_TOL = 1e-3
#: Flat LV against the BS PDE solver of the same family on the same grid: the same operator, one sampled local-vol
#: row per step against the scalar stencil (as T2's LocalVolAmericanPDESolver): round-off only (measured 1.6e-13).
SAME_OPERATOR_TOL = 1e-9
#: Business-day monitoring against the exact reference (default grid: 400 points, 4 steps per business day; SPOT =
#: 100). Measured 2026-12-21: double 6.6e-5..1.7e-4; single 4.7e-5..2.8e-3 (the single's domain is wider, so its
#: cells are coarser at the barrier; the gap closes with the grid: 1.5e-4 at 1600 points and 16 steps a day). About
#: 3x above the largest of each family.
DOUBLE_DISCRETE_TOL = 5e-4
SINGLE_DISCRETE_TOL = 8e-3
#: The exact reference's own convergence (cell 2.5e-4 in log S against 1.25e-4): measured 5.8e-6 on SPOT = 100.
REFERENCE_SELF_TOL = 3e-5
#: The series at a barrier is the rebate itself (its sine terms vanish there).
SERIES_AT_BARRIER_TOL = 1e-6
#: D22a's unit rebate (per unit, business-day monitored) against the reference (measured 2.3e-4 at the default
#: grid), and the least amount by which continuous monitoring exceeds it (measured 4.8e-2; D22a: 0.8286 against
#: 0.7825).
D22A_UNIT_TOL = 1e-3
D22A_CONTINUOUS_GAP = 3e-2
#: The speed budget of the task: a 6-month barrier on an 800-point grid with daily steps.
SPEED_BUDGET_S = 1.0


def assert_close(got, want, tol):
    assert is_close(got, want, rel_tol=0.0, abs_tol=tol), (got, want, got - want)


def _env(vol=VOL, r=RATE, q=DIV, spot=SPOT):
    return PricingEnvironment(spot_quote=SpotQuote(spot=spot, asset_name="X"), vol_surface=FlatVolSurface(vol),
                              rate_curve=FlatRateCurve(rate=r), div_yield=FlatDividendYield(q),
                              valuation_date=VALUATION)


def _flat_lv(vol=VOL):
    return LocalVolSurface(strike_grid=np.array([1.0, 1.0e4]), time_grid=np.array([1.0]),
                           lv_grid=np.full((1, 2), float(vol)))


def _business_day_times(start=VALUATION, end=EXPIRY):
    """Year fractions (ACT/365 from the valuation date) of every China business day in (start, end]."""
    calendar = create_calendar(CalendarType.CHINA)
    days = (start + timedelta(days=i) for i in range(1, (end - start).days + 1))
    return [(d - start).days / 365.0 for d in days if calendar.is_business_day(d)]


OBS = _business_day_times()


def _double(call, strike, lower, upper, *, rebate=0.0, knock_in=False, at_hit=False, discrete=False):
    return DoubleBarrierOption(
        strike=strike, option_type=OptionType.CALL if call else OptionType.PUT, upper_barrier=upper,
        lower_barrier=lower, barrier_type=DoubleBarrierType.KNOCK_IN if knock_in else DoubleBarrierType.KNOCK_OUT,
        maturity=T, rebate=rebate, pay_at_hit=at_hit,
        observation_type=ObservationType.DISCRETE if discrete else ObservationType.CONTINUOUS,
        observation_dates=OBS if discrete else None)


def _single(kind, call, strike, level, *, rebate=0.0, at_hit=False, discrete=False):
    return BarrierOption(
        strike=strike, option_type=OptionType.CALL if call else OptionType.PUT, barrier=level,
        barrier_type=kind, maturity=T, rebate=rebate, pay_at_hit=at_hit,
        observation_type=ObservationType.DISCRETE if discrete else ObservationType.CONTINUOUS,
        observation_dates=OBS if discrete else None)


def _lv_double(params=None):
    from quantark.asset.equity.engine.pde import LocalVolDoubleBarrierPDESolver
    return LocalVolDoubleBarrierPDESolver(params, local_vol_surface=_flat_lv())


def _lv_single(params=None):
    return LocalVolBarrierPDESolver(params, local_vol_surface=_flat_lv())


# --- the independent references ----------------------------------------------------------------------------------

def _black_scholes(call, s, strike, tau, vol=VOL, r=RATE, q=DIV):
    tau = np.maximum(tau, 1e-300)
    sd = vol * np.sqrt(tau)
    d1 = (np.log(s / strike) + (r - q + 0.5 * vol * vol) * tau) / sd
    d2 = d1 - sd
    if call:
        return s * np.exp(-q * tau) * ndtr(d1) - strike * np.exp(-r * tau) * ndtr(d2)
    return strike * np.exp(-r * tau) * ndtr(-d2) - s * np.exp(-q * tau) * ndtr(-d1)


def discrete_reference(call, strike, lower, upper, *, knock_in, rebate, obs, at_hit=True, vol=VOL, r=RATE, q=DIV,
                       spot=SPOT, cell=2.5e-4):
    """Exact value of a barrier option monitored on ``obs`` (the last date is the expiry) under flat GBM.

    The state is the not-yet-triggered value on a uniform grid of log S whose cells end on the barrier(s). Between
    two monitoring dates the value is the discounted Gaussian expectation (the transition of log S over the interval,
    integrated over each cell: exact for a value that is constant on the cells). At each monitoring date the cells
    beyond a barrier take the knock-out rebate (paid that day; ``at_hit=False``: paid at expiry, so discounted from
    there) or, for a knock-in, the European vanilla's value for the remaining life. A knock-in never triggered pays
    the rebate at expiry.
    """
    obs = np.asarray(obs, dtype=float)
    expiry = float(obs[-1])
    mu = r - q - 0.5 * vol * vol
    gaps = np.diff(np.concatenate([[0.0], obs]))
    margin_step = 12.0 * vol * np.sqrt(gaps.max())
    margin_life = 12.0 * vol * np.sqrt(expiry) + abs(mu) * expiry
    anchor = np.log(upper) if upper else np.log(lower)
    if lower and upper:                            # both barriers on cell edges
        width = np.log(upper) - np.log(lower)
        cell = width / np.ceil(width / cell)
    lo = np.log(lower) - margin_step if lower else np.log(spot) - margin_life
    hi = np.log(upper) + margin_step if upper else np.log(spot) + margin_life
    x = anchor + cell * (np.arange(-int(np.ceil((anchor - lo) / cell)), int(np.ceil((hi - anchor) / cell))) + 0.5)
    s = np.exp(x)
    beyond = np.zeros(len(x), dtype=bool)
    if upper:
        beyond |= x > np.log(upper)
    if lower:
        beyond |= x < np.log(lower)
    payoff = np.maximum(s - strike, 0.0) if call else np.maximum(strike - s, 0.0)
    value = np.full(len(x), float(rebate)) if knock_in else payoff

    def monitor(v, t):
        v = v.copy()
        if knock_in:
            v[beyond] = _black_scholes(call, s[beyond], strike, expiry - t, vol, r, q)
        else:
            v[beyond] = rebate if at_hit else rebate * np.exp(-r * (expiry - t))
        return v

    value = monitor(value, expiry)
    for k in range(len(obs) - 1, 0, -1):
        dt = obs[k] - obs[k - 1]
        sd = vol * np.sqrt(dt)
        m = cell * np.arange(-int(np.ceil(10.0 * sd / cell)), int(np.ceil(10.0 * sd / cell)) + 1)
        weights = ndtr((m + 0.5 * cell - mu * dt) / sd) - ndtr((m - 0.5 * cell - mu * dt) / sd)
        value = monitor(np.exp(-r * dt) * fftconvolve(value, weights[::-1], mode="same"), obs[k - 1])
    t1 = obs[0]
    sd, centre = vol * np.sqrt(t1), np.log(spot) + mu * t1
    weights = ndtr((x + 0.5 * cell - centre) / sd) - ndtr((x - 0.5 * cell - centre) / sd)
    return float(np.exp(-r * t1) * weights @ value)


def unit_rebate_at_hit_continuous(lower, upper, expiry, *, vol=VOL, r=RATE, q=DIV, spot=SPOT, terms=400):
    """Exact value of 1 paid at the first exit from (lower, upper) before ``expiry`` under flat GBM.

    In y = ln(S/lower) on (0, w): V = G - H, G the perpetual value (1 at both ends; exponentials) and H the solution of
    the same equation with zero ends and H(y, 0) = G(y), by the sine series of the heat equation after the usual
    exponential substitution.
    """
    w = np.log(upper / lower)
    y0 = np.log(spot / lower)
    s2, nu = vol * vol, r - q - 0.5 * vol * vol
    root = np.sqrt(nu * nu + 2.0 * s2 * r)
    k1, k2 = (-nu + root) / s2, (-nu - root) / s2
    a, b = np.linalg.solve(np.array([[1.0, 1.0], [np.exp(k1 * w), np.exp(k2 * w)]]), np.ones(2))
    alpha, beta = -nu / s2, -r - nu * nu / (2.0 * s2)
    n = np.arange(1, terms + 1)
    omega = n * np.pi / w

    def sine_integral(c):        # int_0^w exp(c y) sin(omega y) dy
        return omega * (1.0 - (-1.0) ** n * np.exp(c * w)) / (c * c + omega * omega)

    coeff = (2.0 / w) * (a * sine_integral(k1 - alpha) + b * sine_integral(k2 - alpha))
    heat = np.sum(coeff * np.sin(omega * y0) * np.exp(-0.5 * s2 * omega * omega * expiry))
    perpetual = a * np.exp(k1 * y0) + b * np.exp(k2 * y0)
    return float(perpetual - np.exp(alpha * y0 + beta * expiry) * heat)


def test_the_references_check_themselves():
    """The discrete reference converges in its cell; the series' perpetual part is 1 at the barriers; a continuous
    knock-out's unit rebate is worth more than the business-day one (the crossing is seen sooner)."""
    args = dict(knock_in=False, rebate=1.0, obs=OBS)
    coarse = discrete_reference(True, 100.0, 80.0, 120.0, **args)
    fine = discrete_reference(True, 100.0, 80.0, 120.0, cell=1.25e-4, **args)
    assert_close(coarse, fine, REFERENCE_SELF_TOL)
    assert_close(unit_rebate_at_hit_continuous(80.0, 120.0, T, spot=80.0 * (1.0 + 1e-12)), 1.0, SERIES_AT_BARRIER_TOL)
    unit_discrete = (discrete_reference(True, 100.0, 80.0, 120.0, **args)
                     - discrete_reference(True, 100.0, 80.0, 120.0, knock_in=False, rebate=0.0, obs=OBS))
    assert unit_rebate_at_hit_continuous(80.0, 120.0, T) > unit_discrete


# --- the product: DoubleBarrierOption.pay_at_hit -----------------------------------------------------------------

def test_double_barrier_pay_at_hit_defaults_to_expiry_and_validates():
    assert _double(True, 100.0, 80.0, 120.0).pay_at_hit is False
    assert _double(True, 100.0, 80.0, 120.0, at_hit=True).pay_at_hit is True
    with pytest.raises(ValidationError):
        DoubleBarrierOption(strike=100.0, option_type=OptionType.CALL, upper_barrier=120.0, lower_barrier=80.0,
                            barrier_type=DoubleBarrierType.KNOCK_OUT, maturity=T, pay_at_hit="yes")


def test_double_barrier_analytic_refuses_a_hit_paid_rebate():
    """The closed form pays the rebate at expiry; a hit-paid rebate is refused, never priced on the other rule."""
    with pytest.raises(PricingError):
        DoubleBarrierOptionAnalyticalEngine().price(_double(True, 100.0, 80.0, 120.0, rebate=2.0, at_hit=True),
                                                    _env())


# --- LocalVolDoubleBarrierPDESolver: continuous, flat LV = the closed form ------------------------------------------

DOUBLE_CELLS = [     # (call, strike, lower, upper, rebate)
    (True, 100.0, 80.0, 125.0, 0.0),
    (True, 105.0, 75.0, 130.0, 3.0),
    (False, 100.0, 80.0, 125.0, 0.0),
    (False, 95.0, 70.0, 120.0, 3.0),
]


@pytest.mark.parametrize("call, strike, lower, upper, rebate", DOUBLE_CELLS, ids=str)
def test_flat_lv_double_knock_out_matches_the_closed_form_rebate_at_expiry(call, strike, lower, upper, rebate):
    """``DoubleBarrierOptionAnalyticalEngine`` pays a knock-out rebate at expiry: so does the product by default."""
    product = _double(call, strike, lower, upper, rebate=rebate)
    closed = DoubleBarrierOptionAnalyticalEngine().price(product, _env())
    assert_close(_lv_double().price(product, _env()), closed, CLOSED_FORM_TOL)


@pytest.mark.parametrize("call", [True, False], ids=["call", "put"])
def test_flat_lv_double_knock_in_matches_the_closed_form(call):
    product = _double(call, 100.0, 80.0, 125.0, rebate=2.0, knock_in=True)
    closed = DoubleBarrierOptionAnalyticalEngine().price(product, _env())
    assert_close(_lv_double().price(product, _env()), closed, CLOSED_FORM_TOL)


@pytest.mark.parametrize("at_hit", [False, True], ids=["at_expiry", "at_hit"])
@pytest.mark.parametrize("discrete", [False, True], ids=["continuous", "business_days"])
def test_flat_lv_double_equals_the_bs_double_barrier_pde(at_hit, discrete):
    """The same family on the same grid: only the coefficient rows differ (a flat row against the scalar)."""
    product = _double(True, 100.0, 80.0, 125.0, rebate=3.0, at_hit=at_hit, discrete=discrete)
    bs = DoubleBarrierPDESolver().price(product, _env())
    assert_close(_lv_double().price(product, _env()), bs, SAME_OPERATOR_TOL)


@pytest.mark.parametrize("call", [True, False], ids=["call", "put"])
def test_flat_lv_double_continuous_rebate_at_hit_matches_the_series(call):
    """KO(rebate R at the hit) = KO(no rebate) + R x (1 paid at the first exit): the closed form for the first, the
    exact series for the second."""
    lower, upper, rebate = 80.0, 125.0, 3.0
    no_rebate = DoubleBarrierOptionAnalyticalEngine().price(_double(call, 100.0, lower, upper), _env())
    exact = no_rebate + rebate * unit_rebate_at_hit_continuous(lower, upper, T)
    product = _double(call, 100.0, lower, upper, rebate=rebate, at_hit=True)
    assert_close(_lv_double().price(product, _env()), exact, CLOSED_FORM_TOL)


# --- LocalVolDoubleBarrierPDESolver: business-day monitoring = the exact discrete reference -----------------------

@pytest.mark.parametrize("call, strike", [(True, 105.0), (False, 95.0)], ids=["call", "put"])
def test_flat_lv_double_knock_out_on_business_days_pays_the_rebate_on_the_crossing_day(call, strike):
    lower, upper, rebate = 80.0, 125.0, 3.0
    exact = discrete_reference(call, strike, lower, upper, knock_in=False, rebate=rebate, obs=OBS)
    product = _double(call, strike, lower, upper, rebate=rebate, at_hit=True, discrete=True)
    assert_close(_lv_double().price(product, _env()), exact, DOUBLE_DISCRETE_TOL)


def test_flat_lv_double_business_days_rebate_at_expiry_matches_the_reference():
    """``pay_at_hit=False`` (the default) on business days: the rebate of the crossing day is paid at expiry; worth
    less than paid that day (r > 0)."""
    exact = discrete_reference(True, 105.0, 80.0, 125.0, knock_in=False, rebate=3.0, obs=OBS, at_hit=False)
    at_end = _lv_double().price(_double(True, 105.0, 80.0, 125.0, rebate=3.0, discrete=True), _env())
    on_day = _lv_double().price(_double(True, 105.0, 80.0, 125.0, rebate=3.0, at_hit=True, discrete=True), _env())
    assert_close(at_end, exact, DOUBLE_DISCRETE_TOL)
    assert on_day > at_end


@pytest.mark.parametrize("call, strike", [(True, 100.0), (False, 100.0)], ids=["call", "put"])
def test_flat_lv_double_knock_in_on_business_days_matches_the_reference(call, strike):
    """A knock-in seen on a business day beyond a barrier becomes the European vanilla; never seen, it pays the rebate
    at expiry."""
    exact = discrete_reference(call, strike, 85.0, 120.0, knock_in=True, rebate=2.0, obs=OBS)
    product = _double(call, strike, 85.0, 120.0, rebate=2.0, knock_in=True, discrete=True)
    assert_close(_lv_double().price(product, _env()), exact, DOUBLE_DISCRETE_TOL)


# --- LocalVolDoubleBarrierPDESolver: the contract -----------------------------------------------------------------

def test_double_greeks_keys_and_refusal_of_other_products():
    g = _lv_double().calculate_greeks(_double(True, 100.0, 80.0, 125.0, rebate=3.0), _env())
    assert set(g) == {"price", "delta", "gamma"}            # as LocalVolBarrierPDESolver (decision 21)
    assert all(np.isfinite(v) for v in g.values())
    with pytest.raises(PricingError):
        _lv_double().price(EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=T), _env())


def test_double_exported_beside_the_single_barrier_solver():
    import quantark.asset.equity.engine as engine_pkg
    import quantark.asset.equity.engine.pde as pde_pkg

    assert "LocalVolDoubleBarrierPDESolver" in pde_pkg.__all__
    assert "LocalVolDoubleBarrierPDESolver" in engine_pkg.__all__
    assert engine_pkg.LocalVolDoubleBarrierPDESolver is pde_pkg.LocalVolDoubleBarrierPDESolver


def test_double_session_parity():
    """A pricing session returns the direct price through the prepared LV adapter (not legacy-price)."""
    from quantark.execution import PricingRequest, PricingSession

    solver = _lv_double()
    product, env = _double(True, 100.0, 80.0, 125.0, rebate=3.0, at_hit=True, discrete=True), _env()
    direct = solver.price(product, env)
    with PricingSession() as session:
        outcome = session.execute(solver, PricingRequest(product=product, pricing_env=env))
    assert outcome.value == direct
    assert outcome.manifest.adapter_id != "legacy-price"


# --- LocalVolBarrierPDESolver: flat LV = BarrierAnalyticalEngine, the four triggers ---------------------------------

SINGLE_CELLS = [     # (kind, call, strike, level, rebate, at_hit)
    (BarrierType.UP_OUT, True, 100.0, 125.0, 3.0, False),
    (BarrierType.UP_OUT, False, 100.0, 115.0, 3.0, True),
    (BarrierType.DOWN_OUT, True, 100.0, 85.0, 3.0, True),
    (BarrierType.DOWN_OUT, False, 105.0, 80.0, 3.0, False),
    (BarrierType.UP_IN, True, 100.0, 115.0, 2.0, False),
    (BarrierType.UP_IN, False, 105.0, 110.0, 0.0, False),
    (BarrierType.DOWN_IN, True, 95.0, 90.0, 0.0, False),
    (BarrierType.DOWN_IN, False, 100.0, 85.0, 2.0, False),
]


@pytest.mark.parametrize("kind, call, strike, level, rebate, at_hit", SINGLE_CELLS, ids=str)
def test_flat_lv_single_matches_the_closed_form(kind, call, strike, level, rebate, at_hit):
    """Continuous monitoring; a knock-out's rebate at expiry or at the hit, a knock-in's at expiry when never in."""
    product = _single(kind, call, strike, level, rebate=rebate, at_hit=at_hit)
    closed = BarrierAnalyticalEngine().price(product, _env())
    assert_close(_lv_single().price(product, _env()), closed, CLOSED_FORM_TOL)


# --- LocalVolBarrierPDESolver: business-day monitoring = the exact discrete reference -----------------------------

@pytest.mark.parametrize("kind, call, strike, level, rebate", [
    (BarrierType.UP_OUT, True, 100.0, 115.0, 3.0),
    (BarrierType.UP_OUT, False, 100.0, 110.0, 3.0),
    (BarrierType.DOWN_OUT, False, 100.0, 85.0, 3.0),
    (BarrierType.DOWN_OUT, True, 100.0, 90.0, 3.0),
    (BarrierType.UP_IN, True, 100.0, 115.0, 2.0),
    (BarrierType.UP_IN, False, 105.0, 110.0, 2.0),
    (BarrierType.DOWN_IN, False, 100.0, 85.0, 2.0),
    (BarrierType.DOWN_IN, True, 95.0, 90.0, 2.0),
], ids=str)
def test_flat_lv_single_on_business_days_matches_the_reference(kind, call, strike, level, rebate):
    """Knock-outs pay the rebate on the crossing day (``pay_at_hit=True``); knock-ins become the vanilla on it."""
    up, knock_in = kind.is_up, kind.is_knock_in
    exact = discrete_reference(call, strike, None if up else level, level if up else None, knock_in=knock_in,
                               rebate=rebate, obs=OBS)
    product = _single(kind, call, strike, level, rebate=rebate, at_hit=not knock_in, discrete=True)
    assert_close(_lv_single().price(product, _env()), exact, SINGLE_DISCRETE_TOL)


def test_unit_rebate_on_business_days_the_d22a_case():
    """Spec D22a's case (6M, r = 0.02, q = 0, vol 0.35, up barrier 1.05 x spot): the value of a unit rebate paid on the
    crossing day, business-day monitored, against the reference; continuous monitoring is worth clearly more."""
    env = _env(vol=0.35, r=0.02, q=0.0)
    lv = LocalVolBarrierPDESolver(local_vol_surface=_flat_lv(0.35))

    def unit(discrete):
        legs = [lv.price(_single(BarrierType.UP_OUT, True, 100.0, 105.0, rebate=reb, at_hit=True, discrete=discrete),
                         env) for reb in (100.0, 0.0)]
        return (legs[0] - legs[1]) / 100.0

    ref = [discrete_reference(True, 100.0, None, 105.0, knock_in=False, rebate=reb, obs=OBS, vol=0.35, r=0.02,
                              q=0.0) for reb in (100.0, 0.0)]
    exact = (ref[0] - ref[1]) / 100.0
    assert_close(unit(True), exact, D22A_UNIT_TOL)
    assert is_greater_than_or_close(unit(False) - exact, D22A_CONTINUOUS_GAP)


# --- speed ----------------------------------------------------------------------------------------------------------

def _best_time(fn, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


@pytest.mark.parametrize("which", ["double", "single"])
def test_six_month_barrier_on_an_800_point_daily_grid_is_fast(which):
    params = PDEParams(grid=GridConfig(points=800, steps_per_day=1.0))
    if which == "double":
        solver, product = _lv_double(params), _double(True, 105.0, 80.0, 125.0, rebate=3.0, at_hit=True,
                                                      discrete=True)
    else:
        solver, product = _lv_single(params), _single(BarrierType.UP_OUT, True, 100.0, 115.0, rebate=3.0,
                                                      at_hit=True, discrete=True)
    env = _env()
    assert np.isfinite(solver.price(product, env))
    assert _best_time(lambda: solver.price(product, env)) < SPEED_BUDGET_S


def test_a_barrier_solve_on_a_smile_is_freed_by_reference_counting():
    """The prepared problem of a local-vol barrier (every step's coefficients, its factorizations) goes when the solve
    returns, with the cyclic collector off (it was kept, ~23 MB at the default grid, by a cycle through the problem's
    identity); the price is unchanged."""
    import gc
    import tracemalloc

    from quantark.param import GridVolSurface
    from quantark.volmodels.localvol import build_dupire_local_vol

    k = np.linspace(-0.6, 0.6, 13)
    times = np.array([0.1, 0.25, 0.5, 1.0, 1.5, 2.0])
    iv = 0.22 - 0.18 / np.maximum(times, 0.25)[:, None] ** 0.25 * k[None, :] + 0.10 * k[None, :] ** 2
    env = PricingEnvironment(spot_quote=SpotQuote(spot=100.0, asset_name="X"),
                             vol_surface=GridVolSurface(list(100.0 * np.exp(k)), list(times), iv),
                             rate_curve=FlatRateCurve(rate=0.03), div_yield=FlatDividendYield(0.01),
                             valuation_date=datetime(2026, 1, 5))
    surface = build_dupire_local_vol(env.vol_surface, spot=env.spot, rate_curve=env.rate_curve,
                                     div_yield=env.get_div_yield)
    option = BarrierOption(strike=100.0, option_type=OptionType.CALL, barrier=120.0, barrier_type=BarrierType.UP_OUT,
                           maturity=1.0, rebate=3.0, pay_at_hit=True, observation_type=ObservationType.DISCRETE,
                           observation_dates=list(np.arange(1, 246) / 245.0))
    solve = lambda: LocalVolBarrierPDESolver(local_vol_surface=surface).price(option, env)  # noqa: E731
    solve()
    gc.collect()
    gc.disable()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        price = solve()
        held = (tracemalloc.get_traced_memory()[0] - before) / 1e6
    finally:
        tracemalloc.stop()
        gc.enable()
    # recorded on arm64 with the kept matrices' price (d772ce19), then moved by the Dupire first row (2026-12-28)
    # and by the grid-reach check (2026-12-29: 2.6985734 before, 2.6988510 on a 1900-node, 6-deviation grid)
    assert price == pytest.approx(2.699192637710034, rel=GOLDEN_REL_TOL)
    assert held < 5.0, held
