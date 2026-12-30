"""Vanilla vol-model PDEs at default settings against their closed forms, prices and Greeks.

The Heston routes once solved on an evenly spaced variance axis with a Neumann row at v = 0, and the FX local-vol route
on a grid spaced 1% of spot read off by a straight line: a one-year at-the-money FX call at 10% vol came out a third
too high under Heston, and the local-vol gamma was zero. Values are per 100 of spot.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.pde import HestonPDESolver, HestonSLVPDESolver
from quantark.asset.equity.product.option import EuropeanVanillaOption
from quantark.asset.fx.engine.analytical import GarmanKohlhagenEngine
from quantark.asset.fx.engine.pde import FxHestonPDESolver, FxHestonSLVPDESolver, FxLocalVolPDESolver
from quantark.asset.fx.product.option.fx_vanilla_option import FxVanillaOption
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import FxPricingEnvironment, PricingEnvironment
from quantark.util.enum import OptionType
from quantark.volmodels.heston import HestonParams
from quantark.volmodels.heston.analytical_kernel import heston_call_price
from quantark.volmodels.heston.pde_kernel import price_barrier_heston_pde, price_european_heston_pde
from quantark.volmodels.localvol import LocalVolSurface
from quantark.volmodels.slv import LeverageSurface
from quantark.volmodels.slv.slv_pde_kernel import price_barrier_slv_pde

S, R, Q = 100.0, 0.03, 0.01
DAY = 1.0 / 365.0


def _params(vol, vol_of_vol, kappa=1.5, rho=-0.2):
    return HestonParams(v0=vol ** 2, kappa=kappa, theta=vol ** 2, sigma=vol_of_vol, rho=rho)


CASES = {
    "fx 6%": _params(0.06, 0.2),
    "fx 10%": _params(0.10, 0.3),
    "equity 20%": _params(0.20, 0.4, rho=-0.5),
    "equity 25%, Feller broken": _params(0.25, 1.0, kappa=2.0, rho=-0.7),
}
UNIT_LEVERAGE = LeverageSurface(np.array([0.0, 10.0]), np.array([20.0, 500.0]), np.ones((2, 2)))


def _fx_env(vol=0.1):
    return FxPricingEnvironment(
        valuation_date=datetime(2026, 1, 1), spot_quote=SpotQuote(spot=S), domestic_curve=FlatRateCurve(R),
        foreign_curve=FlatRateCurve(Q), vol_surface=FlatVolSurface(vol))


def _equity_env():
    return PricingEnvironment(
        valuation_date=datetime(2026, 1, 1), spot_quote=SpotQuote(spot=S), rate_curve=FlatRateCurve(R),
        div_yield=FlatDividendYield(Q), vol_surface=FlatVolSurface(0.2))


def _fx_call(strike, maturity):
    return FxVanillaOption(strike=strike, option_type=OptionType.CALL, maturity=maturity, notional_foreign=1.0)


def _equity_call(strike, maturity):
    return EuropeanVanillaOption(strike=strike, option_type=OptionType.CALL, maturity=maturity)


ROUTES = {
    "fx heston": (lambda p: FxHestonPDESolver(p), _fx_call, _fx_env),
    "fx slv, unit leverage": (lambda p: FxHestonSLVPDESolver(p, UNIT_LEVERAGE), _fx_call, _fx_env),
    "equity heston": (lambda p: HestonPDESolver(p), _equity_call, _equity_env),
    "equity slv, unit leverage": (lambda p: HestonSLVPDESolver(p, UNIT_LEVERAGE), _equity_call, _equity_env),
}


@pytest.mark.parametrize("maturity", [1.0 / 12.0, 1.0, 5.0])
@pytest.mark.parametrize("case", list(CASES))
def test_heston_price_matches_the_closed_form(case, maturity):
    params = CASES[case]
    for z in (-1.0, 0.0, 1.0):
        strike = S * np.exp((R - Q) * maturity + z * np.sqrt(params.theta * maturity))
        got = price_european_heston_pde(S, strike, True, maturity, params, R, Q)
        assert got == pytest.approx(heston_call_price(S, strike, maturity, params, R, Q), abs=0.03)


def test_the_historical_grid_would_fail_that_bar():
    """The bar above is one the old settings miss by far, so it guards the fix."""
    params = CASES["fx 10%"]
    strike = S * np.exp(R - Q)
    old = price_european_heston_pde(S, strike, True, 1.0, params, R, Q, grid_style="uniform", v0_boundary="neumann")
    assert old - heston_call_price(S, strike, 1.0, params, R, Q) > 1.0


@pytest.mark.parametrize("route", list(ROUTES))
@pytest.mark.parametrize("maturity", [1.0, 5.0])
def test_every_vanilla_route_has_the_closed_form_greeks(route, maturity):
    params = CASES["fx 10%"]
    make, contract, env = ROUTES[route]
    strike = S * np.exp((R - Q) * maturity)
    greeks = make(params).calculate_greeks(contract(strike, maturity), env())

    def exact(spot=S, tau=maturity):
        return heston_call_price(spot, strike, tau, params, R, Q)

    bump = 0.5
    assert greeks["price"] == pytest.approx(exact(), abs=0.02)
    assert greeks["delta"] == pytest.approx((exact(S + bump) - exact(S - bump)) / (2 * bump), abs=2e-3)
    assert greeks["gamma"] == pytest.approx((exact(S + bump) - 2 * exact() + exact(S - bump)) / bump ** 2, rel=0.03)
    assert greeks["theta"] == pytest.approx(exact(tau=maturity - DAY) - exact(), rel=0.01)


@pytest.mark.parametrize("route", list(ROUTES))
def test_the_greeks_base_price_is_the_price(route):
    make, contract, env = ROUTES[route]
    engine, product = make(CASES["fx 10%"]), contract(103.0, 1.0)
    assert engine.calculate_greeks(product, env())["price"] == engine.price(product, env())


@pytest.mark.parametrize("vol", [0.06, 0.10, 0.20])
@pytest.mark.parametrize("maturity", [7.0 / 365.0, 0.25, 1.0, 5.0])
def test_fx_local_vol_matches_garman_kohlhagen_on_a_flat_surface(vol, maturity):
    surface = LocalVolSurface(np.array([1.0, 1.0e4]), np.array([0.0, 10.0]), np.full((2, 2), vol))
    engine, env = FxLocalVolPDESolver(local_vol_surface=surface), _fx_env(vol)
    for z in (-1.0, 0.0, 0.5):
        product = _fx_call(S * np.exp((R - Q) * maturity + z * vol * np.sqrt(maturity)), maturity)
        exact, got = GarmanKohlhagenEngine().calculate_greeks(product, env), engine.calculate_greeks(product, env)
        assert engine.price(product, env) == pytest.approx(exact["price"], abs=2e-3)
        assert got["price"] == pytest.approx(exact["price"], abs=2e-3)
        assert got["delta"] == pytest.approx(exact["delta"], abs=1e-4)
        assert got["gamma"] == pytest.approx(exact["gamma"], rel=5e-3)
        assert got["rho_dom"] == pytest.approx(exact["rho_dom"], rel=5e-3)
        assert got["rho_for"] == pytest.approx(exact["rho_for"], rel=5e-3)


@pytest.mark.parametrize("slv", [False, True])
def test_barriers_agree_with_a_finer_grid_and_the_vanilla_limit(slv):
    params = CASES["fx 10%"]

    def knock_out(barrier, **grid):
        args = (S, 100.0, True, 1.0, params)
        if slv:
            return price_barrier_slv_pde(*args, UNIT_LEVERAGE, R, Q, barrier, True, True, **grid)
        return price_barrier_heston_pde(*args, R, Q, barrier, True, True, **grid)

    near = S * np.exp(0.15)
    # 2.772 +- 0.009 in an independent simulation (120,000 paths, bridge-corrected); the old grid gave 2.08
    assert knock_out(near) == pytest.approx(2.772, abs=0.02)
    assert knock_out(near) == pytest.approx(knock_out(near, n_x=300, n_v=140, n_t=200), abs=0.01)
    # a barrier out of reach leaves the vanilla
    assert knock_out(S * np.exp(1.2)) == pytest.approx(heston_call_price(S, 100.0, 1.0, params, R, Q), abs=0.03)


@pytest.mark.parametrize("slv", [False, True])
def test_a_discrete_barrier_does_not_drift_with_the_grid(slv):
    """The node on the barrier keeps the surviving half of its cell. Kept whole, it moved the barrier out by half a
    cell at every date: 3.046 on this grid and 3.029 on one four times finer, against 3.031 +- 0.010 in a simulation."""
    params, dates = CASES["fx 10%"], [1.0 - i / 12.0 for i in range(1, 13)]

    def monthly(**grid):
        args, tail = (S, 100.0, True, 1.0, params), (R, Q, S * np.exp(0.15), True, True)
        kw = dict(continuous=False, observe_taus=dates, n_t=120, **grid)
        return (price_barrier_slv_pde(*args, UNIT_LEVERAGE, *tail, **kw) if slv
                else price_barrier_heston_pde(*args, *tail, **kw))

    assert monthly() == pytest.approx(monthly(n_x=400), abs=4e-3)
    assert monthly() == pytest.approx(3.02, abs=0.02)
