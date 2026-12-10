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


# =========================================================================== calculator (T3)

from quantark.asset.equity.engine.pde import SnowballPDESolver  # noqa: E402
from quantark.asset.equity.engine.pde.local_vol_pde_solver import LocalVolPDESolver  # noqa: E402
from quantark.asset.equity.param import MCParams, PDEParams  # noqa: E402
from quantark.asset.equity.product.option import SnowballOption  # noqa: E402
from quantark.asset.equity.product.option.snowball_config import BarrierConfig  # noqa: E402
from quantark.param import CurveInterpolation, GridVolSurface  # noqa: E402
from quantark.param.rrf.trading_clock_curve import TradingClockRateCurve  # noqa: E402
from quantark.priceenv import CurveQuotingBasis  # noqa: E402
from quantark.util.calendar import CalendarType, DayCountConvention, create_calendar  # noqa: E402
from quantark.util.calendar.trading_clock import BusinessTimeMap, TradingClock  # noqa: E402
from quantark.util.enum import ObservationType  # noqa: E402

FRIDAY = datetime(2026, 6, 26)  # next CHINA_SSE trading day is Monday 06-29
SUMMING = ("diffusion_theta", "funding_theta", "dividend_theta", "event_theta", "theta_residual")


def _view(product, env, engine, clock=None, calc=None):
    calc = calc or GreeksCalculator()
    sfx = "" if clock is None else f"_{clock}"
    names = ["theta"] + list(EQUATION_THETA_NAMES)
    g = calc.calculate_numerical_greeks(product, env, engine, greeks=[n + sfx for n in names])
    return {n: g[n + sfx] for n in names}


def _scale(view):
    return max(abs(view["diffusion_theta"]), abs(view["funding_theta"]), abs(view["dividend_theta"]))


def _assert_closes(view, bound):
    M = _scale(view)
    assert M > 0.0
    assert sum(view[n] for n in SUMMING) == pytest.approx(view["theta"], abs=1e-12 * M)
    assert view["carry_theta"] + view["discount_theta"] == pytest.approx(
        view["funding_theta"] + view["dividend_theta"], abs=1e-12 * M)
    assert view["event_theta"] == 0.0
    assert abs(view["theta_residual"]) <= bound * M, view["theta_residual"] / M


def _calendar_env() -> PricingEnvironment:
    return PricingEnvironment(
        spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(0.2), rate_curve=FlatRateCurve(0.03),
        div_yield=FlatDividendYield(0.02), valuation_date=FRIDAY, calendar=create_calendar(CalendarType.CHINA_SSE),
    )


def _business_env() -> PricingEnvironment:
    return PricingEnvironment(
        spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(0.2), rate_curve=FlatRateCurve(0.03),
        div_yield=FlatDividendYield(0.02), valuation_date=FRIDAY,
        day_count_convention=DayCountConvention.BUSINESS_DAYS, bus_days_in_year=244,
        calendar=create_calendar(CalendarType.CHINA_SSE),
        rate_curve_quoting=CurveQuotingBasis.TRADING_YEAR, div_yield_quoting=CurveQuotingBasis.TRADING_YEAR,
    )


@pytest.mark.parametrize("option_type", [OptionType.CALL, OptionType.PUT])
def test_ac1_flat_vanilla_closes(option_type):
    product = EuropeanVanillaOption(strike=100.0, option_type=option_type, maturity=1.0)
    _assert_closes(_view(product, _env(), BlackScholesEngine()), 2e-3)


@pytest.mark.parametrize("option_type", [OptionType.CALL, OptionType.PUT])
def test_ac2_term_vanilla_closes(option_type):
    product = EuropeanVanillaOption(strike=100.0, option_type=option_type, maturity=1.0)
    _assert_closes(_view(product, _term_env(), BlackScholesEngine()), 2e-3)


def test_ac3_trading_clock_wrapped_term_rate_closes():
    cal = create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2028))
    time_map = BusinessTimeMap(TradingClock(cal, 244), FRIDAY, datetime(2028, 6, 26))
    wrapped = TradingClockRateCurve(
        ZeroCurve([(0.25, 0.02), (1.0, 0.04)], CurveInterpolation.LINEAR_ZERO), time_map)
    env = PricingEnvironment(
        rate_curve=wrapped, valuation_date=FRIDAY, spot_quote=SpotQuote(100.0),
        vol_surface=FlatVolSurface(0.2), div_yield=FlatDividendYield(0.02),
        day_count_convention=DayCountConvention.BUSINESS_DAYS, bus_days_in_year=244, calendar=cal,
        div_yield_quoting=CurveQuotingBasis.TRADING_YEAR,
    )
    _assert_closes(_view(_call(), env, BlackScholesEngine()), 2e-3)


def test_ac4_local_vol_flat_in_time_closes_on_local_sigma():
    lv, env = _skew_lv(), _env()
    engine = LocalVolPDESolver(PDEParams(accuracy="high"), local_vol_surface=lv)
    calc = GreeksCalculator()
    view = _view(_call(), env, engine, calc=calc)
    _assert_closes(view, 5e-3)
    gamma = calc.calculate_numerical_greeks(_call(), env, engine, greeks=["gamma"])["gamma"]
    tau = _scenario(_call(), env)["time_bump"]
    sigma = lv.local_vol(100.0, 0.0)
    assert view["diffusion_theta"] == pytest.approx(-0.5 * sigma**2 * tau * 100.0**2 * gamma, rel=1e-12)


def _snowball(ko_dates) -> SnowballOption:
    cfg = BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                        ko_observation_dates=list(ko_dates), ki_barrier=75.0, ki_continuous=True)
    return SnowballOption(initial_price=100.0, strike=100.0, barrier_config=cfg, contract_multiplier=1.0,
                          maturity=1.0)


def _monthly_from(first):
    return [first] + [first + i / 12 for i in range(1, 12) if first + i / 12 < 1.0] + [1.0]


def test_ac5_snowball_ko_step_is_an_event_and_quiet_step_is_small():
    env, engine = _env(), SnowballPDESolver()
    ko_tomorrow, quiet = _snowball(_monthly_from(1 / 365)), _snowball(_monthly_from(15 / 365))
    tau = _scenario(ko_tomorrow, env)["time_bump"]
    assert ko_tomorrow.theta_step_events(env, tau, env.valuation_date) != ()
    assert quiet.theta_step_events(env, tau, env.valuation_date) == ()

    event_view = _view(ko_tomorrow, env, engine)
    remainder = (event_view["theta"] - event_view["diffusion_theta"] - event_view["funding_theta"]
                 - event_view["dividend_theta"])
    assert event_view["theta_residual"] == 0.0
    assert event_view["event_theta"] == pytest.approx(remainder, abs=1e-15)

    quiet_view = _view(quiet, env, engine)
    assert quiet_view["event_theta"] == 0.0
    assert abs(quiet_view["theta_residual"]) <= 1e-2 * _scale(quiet_view)
    assert abs(event_view["event_theta"]) >= 10.0 * abs(quiet_view["theta_residual"])


def test_ac6_trading_day_clock_on_calendar_env_closes():
    _assert_closes(_view(_call(), _calendar_env(), BlackScholesEngine(), clock="1td"), 6e-3)


def test_ac6_trading_day_clock_on_business_env_closes():
    _assert_closes(_view(_call(), _business_env(), BlackScholesEngine(), clock="1td"), 2e-3)


def test_zero_scenario_reports_zero_terms():
    view = _view(_call(), _business_env(), BlackScholesEngine(), clock="1d")  # Fri -> Sat carries no time
    assert all(view[n] == 0.0 for n in EQUATION_THETA_NAMES)


class _CountingEngine(BlackScholesEngine):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def price(self, product, pricing_env, **kwargs):
        self.calls += 1
        return super().price(product, pricing_env, **kwargs)


@pytest.mark.parametrize("sfx", ["", "_1td"])
def test_ac7_view_adds_no_pricings(sfx):
    base = ["price", "delta", "gamma", "theta" + sfx]
    counts = []
    for names in (base, base + [n + sfx for n in EQUATION_THETA_NAMES]):
        engine = _CountingEngine()
        GreeksCalculator().calculate_numerical_greeks(_call(), _calendar_env(), engine, greeks=names)
        counts.append(engine.calls)
    assert counts[0] == counts[1]


def test_new_names_are_opt_in_and_numerical_only():
    from quantark.asset.equity.riskmeasures.greeks.registry import ANALYTICAL_AUTO_SET, DEFAULT_SET, REGISTRY

    for name in EQUATION_THETA_NAMES:
        assert REGISTRY[name].supports_clock
        assert name not in DEFAULT_SET
        assert name not in ANALYTICAL_AUTO_SET


def test_linear_products_report_zero():
    from quantark.asset.equity.engine.analytical.deltaone_engine import DeltaOneEngine
    from quantark.asset.equity.product.deltaone import SpotInstrument
    from quantark.util.enum import DeltaOneType

    spot = SpotInstrument(underlying="X", deltaone_type=DeltaOneType.STOCK)
    out = GreeksCalculator().calculate_numerical_greeks(
        spot, _env(), DeltaOneEngine(), greeks=list(EQUATION_THETA_NAMES))
    assert out == {n: 0.0 for n in EQUATION_THETA_NAMES}


def _grid_env() -> PricingEnvironment:
    strikes = list(100.0 * np.exp(np.linspace(-0.6, 0.6, 9)))
    mats = list(np.linspace(0.1, 2.0, 6))
    return _env(vol=GridVolSurface(strikes, mats, np.full((6, 9), 0.2)))


def test_ac12_heston_and_slv_are_served_never_refused():
    from quantark.asset.equity.engine.analytical.heston_analytical_engine import HestonAnalyticalEngine
    from quantark.asset.equity.engine.mc import HestonSLVMCEngine
    from quantark.volmodels.heston import HestonParams

    params = HestonParams(v0=0.04, kappa=1.5, theta=0.04, sigma=0.5, rho=-0.5)
    engines = (
        HestonAnalyticalEngine(params),
        HestonSLVMCEngine(params, eta=1.0, params=MCParams(num_paths=4_000, time_steps=20, seed=3)),
    )
    for engine in engines:
        assert local_vol_surface_for(engine, _grid_env()) is None
        view = _view(_call(), _grid_env(), engine)
        assert all(math.isfinite(view[n]) for n in EQUATION_THETA_NAMES)
        assert sum(view[n] for n in SUMMING) == pytest.approx(view["theta"], abs=1e-12 * max(1.0, _scale(view)))


def test_ac13_frozen_step_keeps_the_identity():
    env = PricingEnvironment(
        spot_quote=SpotQuote(spot=110.0), vol_surface=FlatVolSurface(0.2), rate_curve=FlatRateCurve(0.03),
        div_yield=FlatDividendYield(0.02), valuation_date=VAL_DATE,
    )
    product = _snowball([0.0] + [i / 12 for i in range(1, 13)])  # KO decided today, spot above the barrier
    assert _scenario(product, env)["frozen"]
    view = _view(product, env, SnowballPDESolver())
    assert all(math.isfinite(view[n]) for n in EQUATION_THETA_NAMES)
    assert sum(view[n] for n in SUMMING) == pytest.approx(view["theta"], abs=1e-12 * max(1.0, _scale(view)))
