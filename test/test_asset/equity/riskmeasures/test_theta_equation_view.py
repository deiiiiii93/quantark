"""Equation view of theta (spec .ship/2026-12-10-theta-equation-view).

theta = diffusion_theta + funding_theta + dividend_theta + event_theta + theta_residual, with the
alternative grouping carry_theta + discount_theta == funding_theta + dividend_theta.
"""

from datetime import datetime
import math

import numpy as np
import pytest

from quantark.asset.equity.engine.analytical.black_scholes_engine import BlackScholesEngine
from quantark.asset.equity.product.option.european_vanilla_option import EuropeanVanillaOption
from quantark.asset.equity.riskmeasures.greeks import numerical
from quantark.asset.equity.riskmeasures.greeks.theta_decomposition import (
    EQUATION_THETA_NAMES,
    ThetaStepCoefficients,
    equation_theta_components,
    local_vol_surface_for,
    theta_step_coefficients,
)
from quantark.asset.equity.riskmeasures.greeks_calculator import GreeksCalculator
from quantark.param import (
    DividendCurve,
    FlatRateCurve,
    FlatVolSurface,
    SpotQuote,
    TermVolSurface,
    ZeroCurve,
)
from quantark.param.carry import FlatDividendYield
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import OptionType
from quantark.volmodels.localvol import LocalVolSurface

VAL_DATE = datetime(2026, 12, 9)


def _env(rate=None, div=None, vol=None) -> PricingEnvironment:
    return PricingEnvironment(
        spot_quote=SpotQuote(spot=100.0),
        vol_surface=vol if vol is not None else FlatVolSurface(volatility=0.2),
        rate_curve=rate if rate is not None else FlatRateCurve(rate=0.03),
        div_yield=div if div is not None else FlatDividendYield(div_yield=0.02),
        valuation_date=VAL_DATE,
    )


def _term_env() -> PricingEnvironment:
    return _env(
        rate=ZeroCurve([(0.25, 0.02), (1.0, 0.04)]),
        div=DividendCurve([0.25, 1.0], [0.01, 0.03]),
        vol=TermVolSurface([0.25, 1.0], [0.15, 0.25]),
    )


def _call(maturity: float = 1.0) -> EuropeanVanillaOption:
    return EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=maturity)


def _scenario(product, env):
    return numerical.time_scenario(GreeksCalculator(), product, env, None, {})


# --------------------------------------------------------------------------- pure core


def test_names_are_the_seven_view_terms():
    assert EQUATION_THETA_NAMES == (
        "diffusion_theta", "funding_theta", "dividend_theta", "event_theta",
        "theta_residual", "carry_theta", "discount_theta",
    )


def _coeffs(**kw) -> ThetaStepCoefficients:
    base = dict(rstep=0.03 / 365, qstep=0.02 / 365, bstep=0.01 / 365, wstep=0.04 / 365, source="implied")
    base.update(kw)
    return ThetaStepCoefficients(**base)


def test_equation_terms_follow_the_pricing_equation():
    c = _coeffs()
    out = equation_theta_components(
        theta=-0.0114, price=8.26, delta=0.5485, gamma=0.0193, spot=100.0, coeffs=c, has_events=False,
    )
    s_delta = 100.0 * 0.5485
    assert out["diffusion_theta"] == pytest.approx(-0.5 * c.wstep * 100.0**2 * 0.0193, rel=1e-14)
    assert out["funding_theta"] == pytest.approx(c.rstep * (8.26 - s_delta), rel=1e-14)
    assert out["dividend_theta"] == pytest.approx(c.qstep * s_delta, rel=1e-14)
    assert out["carry_theta"] == pytest.approx(-(c.rstep - c.qstep) * s_delta, rel=1e-14)
    assert out["discount_theta"] == pytest.approx(c.rstep * 8.26, rel=1e-14)
    assert tuple(out) == EQUATION_THETA_NAMES


def test_identity_and_groupings_are_exact():
    out = equation_theta_components(
        theta=-0.0114, price=8.26, delta=0.5485, gamma=0.0193, spot=100.0, coeffs=_coeffs(), has_events=False,
    )
    total = (out["diffusion_theta"] + out["funding_theta"] + out["dividend_theta"]
             + out["event_theta"] + out["theta_residual"])
    assert total == pytest.approx(-0.0114, abs=1e-15)
    assert out["carry_theta"] + out["discount_theta"] == pytest.approx(
        out["funding_theta"] + out["dividend_theta"], abs=1e-15)


def test_remainder_is_gated_by_contract_events():
    kwargs = dict(theta=-0.02, price=8.26, delta=0.5485, gamma=0.0193, spot=100.0, coeffs=_coeffs())
    quiet = equation_theta_components(has_events=False, **kwargs)
    event = equation_theta_components(has_events=True, **kwargs)
    assert quiet["event_theta"] == 0.0
    assert event["theta_residual"] == 0.0
    assert event["event_theta"] == quiet["theta_residual"]
    assert quiet["theta_residual"] != 0.0


# --------------------------------------------------------------------------- step coefficients


def test_flat_market_coefficients_are_rate_times_step():
    env, call = _env(), _call()
    scenario = _scenario(call, env)
    tau = scenario["time_bump"]
    c = theta_step_coefficients(call, env, scenario, BlackScholesEngine())
    assert c.source == "implied"
    assert c.rstep == pytest.approx(0.03 * tau, rel=1e-9)
    assert c.qstep == pytest.approx(0.02 * tau, rel=1e-9)
    assert c.bstep == pytest.approx(0.01 * tau, rel=1e-9)
    assert c.wstep == pytest.approx(0.04 * tau, rel=1e-9)


def test_term_market_coefficients_are_the_slice_the_step_consumes():
    env, call = _term_env(), _call()
    scenario = _scenario(call, env)
    env1, T, T1 = scenario["env"], 1.0, scenario["product"].get_maturity(scenario["env"])
    c = theta_step_coefficients(call, env, scenario, BlackScholesEngine())
    r_slice = -math.log(env.get_discount_factor(T)) + math.log(env1.get_discount_factor(T1))
    b_slice = env.get_basis_yield(T) * T - env1.get_basis_yield(T1) * T1
    w_slice = env.get_vol(100.0, T) ** 2 * T - env1.get_vol(100.0, T1) ** 2 * T1
    assert c.rstep == pytest.approx(r_slice, rel=1e-12)
    assert c.bstep == pytest.approx(b_slice, rel=1e-12)
    assert c.qstep == pytest.approx(r_slice - b_slice, rel=1e-12)
    assert c.wstep == pytest.approx(w_slice, rel=1e-12)
    # the maturity slice of a rising curve, not today's short end
    assert c.rstep / scenario["time_bump"] > env.get_rate(scenario["time_bump"])


# --------------------------------------------------------------------------- local vol


def _skew_lv() -> LocalVolSurface:
    strikes = np.linspace(40.0, 250.0, 43)
    lv_row = 0.2 + 0.15 * (100.0 / strikes - 1.0)
    return LocalVolSurface(
        strike_grid=strikes, time_grid=np.array([0.0, 3.0]), lv_grid=np.vstack([lv_row, lv_row]),
    )


def test_local_vol_engines_resolve_their_surface():
    from quantark.asset.equity.engine.mc.barrier_vol_mc_engines import LocalVolBarrierMCEngine
    from quantark.asset.equity.engine.mc.local_vol_mc_engine import LocalVolMCEngine
    from quantark.asset.equity.engine.pde.local_vol_pde_solver import LocalVolPDESolver

    lv, env = _skew_lv(), _env()
    for engine in (LocalVolPDESolver(local_vol_surface=lv), LocalVolMCEngine(local_vol_surface=lv),
                   LocalVolBarrierMCEngine(local_vol_surface=lv)):
        assert local_vol_surface_for(engine, env) is lv


def test_non_local_vol_engines_resolve_none():
    assert local_vol_surface_for(BlackScholesEngine(), _env()) is None


def test_local_vol_coefficient_is_today_local_vol_at_spot():
    from quantark.asset.equity.engine.pde.local_vol_pde_solver import LocalVolPDESolver

    lv, env, call = _skew_lv(), _env(), _call()
    scenario = _scenario(call, env)
    c = theta_step_coefficients(call, env, scenario, LocalVolPDESolver(local_vol_surface=lv))
    assert c.source == "local_vol"
    assert c.wstep == pytest.approx(lv.local_vol(100.0, 0.0) ** 2 * scenario["time_bump"], rel=1e-12)
    assert c.rstep == pytest.approx(0.03 * scenario["time_bump"], rel=1e-9)
