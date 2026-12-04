"""0.19.0 final-review fix wave: markets built outside params move into params operations, bitwise.

Each refactor is pinned against a FROZEN copy of the consumer computation it replaces (the code as it stood at
4e2e6e7c), compared with ``==`` (no tolerance): the owner's rule is that riskmeasures, engines and other modules
take their markets only from params, and the move must not change a number.
"""
from __future__ import annotations

import dataclasses
import math
from datetime import datetime

import numpy as np
import pytest

from quantark.param import FlatRateCurve, FlatVolSurface, ZeroCurve
from quantark.param.carry import DividendCurve, FlatDividendYield
from quantark.param.curve import CurveInterpolation
from quantark.param.extrapolation import RateExtrapolation
from quantark.simm.taxonomy import IR_TENORS
from quantark.util.exceptions import NumericalError

GRID = [0.0, 1e-3, 0.02, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.5, 7.0, 10.0, 12.5, 15.0, 20.0, 25.0, 30.0,
        40.0, 50.0]


def _clock_map():
    from quantark.util.calendar import CalendarType, create_calendar
    from quantark.util.calendar.trading_clock import BusinessTimeMap, TradingClock

    return BusinessTimeMap(TradingClock(create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2058)), 244),
                           datetime(2026, 2, 9), datetime(2058, 2, 9))


def _rate_samples():
    from quantark.param.rrf.trading_clock_curve import TradingClockRateCurve

    lin = ZeroCurve([(0.25, 0.018), (1.0, 0.021), (5.0, 0.026), (10.0, 0.029)], CurveInterpolation.LINEAR_ZERO,
                    RateExtrapolation.FLAT_ZERO_RATE)
    loglin = ZeroCurve([(0.5, 0.02), (2.0, 0.024), (7.0, 0.031)])
    mono = ZeroCurve([(0.5, 0.02), (2.0, 0.024), (7.0, 0.031)], CurveInterpolation.MONOTONE_CONVEX)
    return [
        FlatRateCurve(0.04),
        FlatRateCurve(0.03).parallel_shifted(0.0015),
        lin,
        lin.parallel_shifted(-0.002),
        loglin,
        loglin.adjusted(0.001),
        mono.parallel_shifted(0.0005),
        FlatRateCurve(0.025).rolled(0.3),
        loglin.rolled(0.2),
        TradingClockRateCurve(lin, _clock_map()),
    ]


# ==================== finding 1: FI SIMM IR delta re-expresses the curve through params


def _frozen_resample(curve, vertices):
    """The curve FIPosition.get_simm_sensitivities built at 4e2e6e7c (frozen copy)."""
    rates = [curve.get_rate(t) for t in vertices]
    return ZeroCurve(list(zip(vertices, rates)), CurveInterpolation.LINEAR_ZERO, RateExtrapolation.FLAT_ZERO_RATE)


def _same_curve(a, b) -> None:
    assert type(a) is type(b) is ZeroCurve
    assert a.pillars == b.pillars
    assert (a.interpolation, a.extrapolation, a.zero_shift, a.valuation_date, a.node_roles,
            a.last_observable_tenor) == (b.interpolation, b.extrapolation, b.zero_shift, b.valuation_date,
                                         b.node_roles, b.last_observable_tenor)
    for t in GRID:
        assert a.get_rate(t) == b.get_rate(t)
        assert a.get_discount_factor(t) == b.get_discount_factor(t)


@pytest.mark.parametrize("curve", _rate_samples(), ids=lambda c: type(c).__name__)
def test_resampled_on_is_the_frozen_simm_construction(curve):
    vertices = list(IR_TENORS)
    _same_curve(curve.resampled_on(vertices), _frozen_resample(curve, vertices))


@pytest.mark.parametrize("curve", _rate_samples(), ids=lambda c: type(c).__name__)
def test_resampled_pillar_bump_is_the_frozen_vertex_bump(curve):
    """``pillar_bumped(v_k, +-h)`` is the same float addition as the frozen ``rates[k] += h`` / ``-= h``."""
    vertices = list(IR_TENORS)
    bump = 1e-4
    resampled = curve.resampled_on(vertices)
    base_rates = [curve.get_rate(t) for t in vertices]
    for k, tenor in enumerate(vertices):
        up_rates, down_rates = list(base_rates), list(base_rates)
        up_rates[k] += bump
        down_rates[k] -= bump
        frozen_up = ZeroCurve(list(zip(vertices, up_rates)), CurveInterpolation.LINEAR_ZERO,
                              RateExtrapolation.FLAT_ZERO_RATE)
        frozen_down = ZeroCurve(list(zip(vertices, down_rates)), CurveInterpolation.LINEAR_ZERO,
                                RateExtrapolation.FLAT_ZERO_RATE)
        _same_curve(resampled.pillar_bumped(tenor, bump), frozen_up)
        _same_curve(resampled.pillar_bumped(tenor, -bump), frozen_down)


def test_resampled_on_is_a_re_expression_not_curve_preserving():
    """Documented: the result is LINEAR_ZERO + FLAT_ZERO_RATE on the vertices, so between vertices it differs from
    a log-linear source; a source ``zero_shift`` is folded into the sampled rates (none is carried)."""
    src = ZeroCurve([(0.5, 0.02), (2.0, 0.035), (7.0, 0.031)]).adjusted(0.001)
    out = src.resampled_on([1.0, 5.0])
    assert out.zero_shift == 0.0
    assert out.pillars == [(1.0, src.get_rate(1.0)), (5.0, src.get_rate(5.0))]
    assert out.get_rate(3.0) != src.get_rate(3.0)


def _fi_position_and_env(rate_curve):
    from quantark.asset.bond.engine.discount.bond_discount_engine import BondDiscountEngine
    from quantark.asset.bond.product.couponbond.fixed_bond import FixedBond
    from quantark.portfolio.fi.position import FIPosition
    from quantark.priceenv import PricingEnvironment
    from quantark.util.calendar import BusinessDayConvention, CalendarType, DayCountConvention, create_calendar
    from quantark.util.enum import PaymentFrequency

    valuation = datetime(2026, 6, 13)
    env = PricingEnvironment(rate_curve=rate_curve, valuation_date=valuation)
    bond = FixedBond(
        issue_date=datetime(2021, 6, 30), maturity_date=datetime(2041, 6, 30), denominator=100.0,
        coupon_rate=0.0425, payment_frequency=PaymentFrequency.SEMI_ANNUAL,
        day_count_convention=DayCountConvention.ACT_ACT_ISDA, calendar=create_calendar(CalendarType.NONE),
        business_day_convention=BusinessDayConvention.UNADJUSTED, settlement_days=0,
    )
    pos = FIPosition(product=bond, quantity=200.0, entry_price=100.0, underlying="USD",
                     engine=BondDiscountEngine(pricing_env=env), entry_timestamp=valuation, notional_per_unit=100.0)
    return pos, env


def _frozen_simm_deltas(pos, env):
    """FIPosition.get_simm_sensitivities' delta loop at 4e2e6e7c (frozen copy): tenor -> delta."""
    base_curve = env.rate_curve
    vertices = list(IR_TENORS)
    base_rates = [base_curve.get_rate(t) for t in vertices]
    bump = 1e-4
    out = {}
    for k, tenor in enumerate(vertices):
        up_rates, down_rates = list(base_rates), list(base_rates)
        up_rates[k] += bump
        down_rates[k] -= bump
        up_env = dataclasses.replace(env, rate_curve=ZeroCurve(list(zip(vertices, up_rates)),
                                                               CurveInterpolation.LINEAR_ZERO,
                                                               RateExtrapolation.FLAT_ZERO_RATE))
        down_env = dataclasses.replace(env, rate_curve=ZeroCurve(list(zip(vertices, down_rates)),
                                                                 CurveInterpolation.LINEAR_ZERO,
                                                                 RateExtrapolation.FLAT_ZERO_RATE))
        out[tenor] = (pos.get_market_value(up_env) - pos.get_market_value(down_env)) / 2.0
    return out


@pytest.mark.parametrize("curve", [
    FlatRateCurve(0.04),
    ZeroCurve([(0.5, 0.02), (2.0, 0.024), (7.0, 0.031), (20.0, 0.036)]),
    ZeroCurve([(0.25, 0.018), (5.0, 0.026), (30.0, 0.033)], CurveInterpolation.LINEAR_ZERO,
              RateExtrapolation.FLAT_ZERO_RATE).parallel_shifted(0.001),
], ids=["flat", "loglinear", "linear-shifted"])
def test_fi_simm_ir_deltas_are_bitwise_the_frozen_computation(curve):
    from quantark.simm import SIMMConfig
    from quantark.util.numerical import is_zero

    pos, env = _fi_position_and_env(curve)
    sens = pos.get_simm_sensitivities(SIMMConfig(calculation_currency="USD", calculate_delta=True), {"USD": env})
    got = {s.tenor: s.amount for s in sens.sensitivities}
    frozen = {t: d for t, d in _frozen_simm_deltas(pos, env).items() if not is_zero(d)}
    assert len(got) >= 4
    assert got == frozen


# ==================== finding 3: stress / scenario q-node path asks is_dividend_curve


def _frozen_q_node_curve(div) -> bool:
    """``_q_node_curve`` at 4e2e6e7c (frozen copy): the duck-typed probe."""
    return (getattr(div, "yields", None) is not None and callable(getattr(div, "with_node_values", None))
            and getattr(div, "q_shift", 0.0) == 0.0
            and getattr(getattr(div, "base", None), "q_shift", 0.0) == 0.0)


def _q_samples():
    from test_param.test_params_only_guards import _carry_samples

    r = FlatRateCurve(0.02)
    dc = DividendCurve([0.5, 1.0, 2.0], [0.01, 0.02, 0.03])
    extra = [None, dc.adjusted(0.001).carry_invariant(r, futures_built=True),
             dc.carry_invariant(r, futures_built=True).adjusted(0.0)]
    return _carry_samples() + extra


@pytest.mark.parametrize("module", ["quantark.stresstest.stress.stress_applicator", "quantark.dynamicscenario.engine"])
def test_q_node_curve_answers_what_the_duck_probe_answered(module):
    import importlib

    from quantark.param import Carry
    from test_param.test_params_only_guards import concrete_market_classes

    fn = importlib.import_module(module)._q_node_curve
    samples = _q_samples()
    types = {type(s) for s in samples}
    assert all(any(issubclass(t, c) for t in types) for c in concrete_market_classes() if issubclass(c, Carry))
    answers = [fn(s) for s in samples]
    assert answers == [_frozen_q_node_curve(s) for s in samples]
    assert sum(answers) >= 3 and not all(answers)


@pytest.mark.parametrize("path", ["quantark/stresstest/stress/stress_applicator.py", "quantark/dynamicscenario/engine.py"])
def test_q_node_curve_asks_the_params_predicate(path):
    from test_param.test_params_only_guards import _source

    text = _source(path)
    assert 'getattr(div, "yields"' not in text and "is_dividend_curve(div)" in text


# ==================== finding 4: single-quote futures carry is a params builder


def _frozen_single_quote_carry(spot, maturity, price, rate_curve):
    """dividend_source.term_dividend_yield's one-quote branch at 4e2e6e7c (frozen copy)."""
    return FlatDividendYield(
        float(rate_curve.get_rate(maturity)) - math.log(price / float(spot)) / maturity
    ).carry_invariant(rate_curve, futures_built=True)


@pytest.mark.parametrize("rate_curve", [
    FlatRateCurve(0.018),
    ZeroCurve([(0.1, 0.017), (0.5, 0.019), (1.0, 0.021)], CurveInterpolation.LINEAR_ZERO,
              RateExtrapolation.FLAT_ZERO_RATE),
], ids=["flat", "linear"])
@pytest.mark.parametrize("spot, maturity, price", [(5000.0, 0.0833, 4975.4), (3800.0, 0.37, 3810.0),
                                                   (6000.0, 0.004, 5990.0)])
def test_futures_quote_carry_is_the_frozen_single_quote_branch(rate_curve, spot, maturity, price):
    from quantark.param.carry import futures_quote_carry

    got = futures_quote_carry(spot=spot, maturity=maturity, price=price, rate_curve=rate_curve)
    frozen = _frozen_single_quote_carry(spot, maturity, price, rate_curve)
    assert type(got) is type(frozen) and type(got.base) is type(frozen.base)
    assert got.base.div_yield == frozen.base.div_yield
    assert (got.base_rate_curve is rate_curve) and got.futures_built is frozen.futures_built is True
    bumped = rate_curve.parallel_shifted(0.001)
    t = np.array(GRID[1:])
    for r in (rate_curve, bumped):
        assert np.array_equal(got.dividend_yield(t, r), frozen.dividend_yield(t, r))
        for x in GRID[1:]:
            assert got.dividend_yield(x, r) == frozen.dividend_yield(x, r)
            assert got.carry_yield(x, r) == frozen.carry_yield(x, r)


def test_replay_single_quote_dividend_is_the_params_builder():
    from quantark.asset.equity.market import IndexFuturesQuote
    from quantark.backtest.replay.dividend_source import term_dividend_yield

    rate = FlatRateCurve(0.02)
    quote = IndexFuturesQuote(contract="IF2606", maturity=0.25, price=3950.0, multiplier=300.0)
    for ext in ("flat_q", "flat_forward_carry"):
        got = term_dividend_yield([quote], spot=4000.0, rate_curve=rate, extrapolation=ext)
        frozen = _frozen_single_quote_carry(4000.0, 0.25, 3950.0, rate)
        assert got.base.div_yield == frozen.base.div_yield
        assert got.dividend_yield(0.7, rate) == frozen.dividend_yield(0.7, rate)


# ==================== finding 5: VaR VV quote shift is a params op; vol-model risk asks the grid predicate


def _vv(atm=0.10, rr=-0.02, bf=0.004, **fields):
    from quantark.param.vol.vannavolga import DeltaConvention, FXEnv, SmileQuotes, VannaVolgaVolSurface

    return VannaVolgaVolSurface(FXEnv(spot=1.2, rd=0.05, rf=0.03, tau=0.75),
                                SmileQuotes(sigma_atm=atm, rr25=rr, bf25_2vol=bf), DeltaConvention.SPOT, **fields)


def _frozen_var_vv_shift(surface, change, floor):
    """quantark/var/fx/revaluation.py ``_shift_vol``'s VV branch at 4e2e6e7c (frozen copy)."""
    from quantark.param.vol.vannavolga import SmileQuotes

    q = surface.quotes
    sigma_25p, sigma_25c = q.sigma_25d()
    atm = max(floor, q.sigma_atm + change)
    s25c = max(floor, sigma_25c + change)
    s25p = max(floor, sigma_25p + change)
    return surface.with_quotes(SmileQuotes(sigma_atm=atm, rr25=s25c - s25p, bf25_2vol=0.5 * (s25c + s25p) - atm))


@pytest.mark.parametrize("surface", [_vv(), _vv(0.12, 0.015, 0.002), _vv(iv_shift=0.003), _vv(iv_scale=1.1)],
                         ids=["base", "pos-rr", "shifted", "scaled"])
@pytest.mark.parametrize("change", [0.01, -0.003, -0.0999, -0.5])
def test_vv_quote_vols_shifted_is_the_frozen_var_shift(surface, change):
    got = surface.quote_vols_shifted(change, floor=1e-6)
    frozen = _frozen_var_vv_shift(surface, change, 1e-6)
    assert type(got) is type(frozen)
    assert got.quotes == frozen.quotes and got.env == frozen.env
    assert (got.conv, got.premium_included_atm, got.iv_scale, got.iv_shift) == (
        frozen.conv, frozen.premium_included_atm, frozen.iv_scale, frozen.iv_shift)
    for k in (1.05, 1.15, 1.2, 1.25, 1.4):
        try:
            expected = frozen.get_vol(k, 0.75, 1.2)
        except NumericalError:       # a degenerate floored smile: both refuse the same strike
            with pytest.raises(NumericalError):
                got.get_vol(k, 0.75, 1.2)
            continue
        assert got.get_vol(k, 0.75, 1.2) == expected


def test_var_vv_vol_change_is_bitwise_the_frozen_shift():
    from quantark.var.fx.revaluation import _MIN_VOL, _shift_vol

    s = _vv()
    for change in (0.01, -0.02, -0.5):
        got, frozen = _shift_vol(s, change), _frozen_var_vv_shift(s, change, _MIN_VOL)
        assert got.quotes == frozen.quotes and got.get_vol(1.3, 0.75, 1.2) == frozen.get_vol(1.3, 0.75, 1.2)


def test_is_vanna_volga_surface():
    from quantark.param.vol.vannavolga import TermStructureVannaVolgaVolSurface, is_vanna_volga_surface

    assert is_vanna_volga_surface(_vv()) and is_vanna_volga_surface(_vv(iv_shift=0.01))
    assert not is_vanna_volga_surface(None)
    assert not is_vanna_volga_surface(FlatVolSurface(0.1))
    assert not is_vanna_volga_surface(TermStructureVannaVolgaVolSurface([_vv()]))


# ==================== finding 6: FX dynamic scenario acts on the effective flat vol


def _fx_portfolio(vol_surface):
    from quantark.asset.fx.engine.analytical import GarmanKohlhagenEngine
    from quantark.asset.fx.product import CurrencyPair
    from quantark.asset.fx.product.option import FxVanillaOption
    from quantark.param import SpotQuote
    from quantark.portfolio.fx import FXPortfolio
    from quantark.priceenv import FxPricingEnvironment
    from quantark.util.enum import OptionType

    env = FxPricingEnvironment(
        valuation_date=datetime(2026, 6, 12), spot_quote=SpotQuote(spot=1.20),
        domestic_curve=FlatRateCurve(rate=0.05), foreign_curve=FlatRateCurve(rate=0.03), vol_surface=vol_surface,
    )
    pf = FXPortfolio(portfolio_name="fx", pricing_environments={"EURUSD": env})
    pf.add_position(
        product=FxVanillaOption(currency_pair=CurrencyPair("EUR", "USD"), strike=1.25, option_type=OptionType.CALL,
                                maturity=1.0, notional_foreign=1_000_000.0),
        quantity=1.0, entry_price=0.0, underlying="EURUSD", engine=GarmanKohlhagenEngine())
    return pf


def _apply_vol_change(vol_surface, stress_type, value):
    from quantark.dynamicscenario import FXDynamicScenarioConfig, FXDynamicScenarioEngine
    from quantark.dynamicscenario.path.day_path import ParameterChange

    pf = _fx_portfolio(vol_surface)
    FXDynamicScenarioEngine(FXDynamicScenarioConfig())._apply_change(
        pf, "EURUSD", ParameterChange("volatility", stress_type, value))
    return pf.pricing_environments["EURUSD"].vol_surface


def test_fx_dynamic_percentage_vol_change_acts_on_the_adjusted_level():
    from quantark.stresstest.stress.stress_types import StressType

    adjusted = FlatVolSurface(0.10).adjusted(shift=0.02)          # effective vol 0.12
    out = _apply_vol_change(adjusted, StressType.PERCENTAGE, 0.5)
    assert out.get_vol(1.25, 1.0, 1.2) == pytest.approx(0.18, abs=1e-15)   # +50% of 0.12, not of 0.10


@pytest.mark.parametrize("stress_type, value", [("PERCENTAGE", 0.5), ("ABSOLUTE", -0.03), ("VALUE", 0.137)])
def test_fx_dynamic_vol_change_on_an_identity_flat_is_bitwise_the_frozen_path(stress_type, value):
    """Identity flat surface: ``flattened()`` is the surface itself, so the change is the frozen
    ``change.apply(vol) - vol`` handed to ``bump_env`` exactly as before."""
    from quantark.stresstest.stress.stress_types import StressType
    from quantark.var.fx.revaluation import bump_env

    st = StressType[stress_type]
    base = FlatVolSurface(0.10)
    out = _apply_vol_change(base, st, value)
    env = _fx_portfolio(base).pricing_environments["EURUSD"]
    new = st.apply(env.vol_surface.volatility, value)
    frozen = bump_env(env, vol_change=new - env.vol_surface.volatility).vol_surface
    assert out.volatility == frozen.volatility and (out.iv_scale, out.iv_shift) == (1.0, 0.0)


def test_fx_dynamic_market_state_reads_the_effective_flat_vol():
    from quantark.dynamicscenario import FXDynamicScenarioEngine

    state = FXDynamicScenarioEngine._market_state(_fx_portfolio(FlatVolSurface(0.10).adjusted(shift=0.02)))
    assert state.volatility == {"EURUSD": pytest.approx(0.12, abs=1e-15)}
    base = FXDynamicScenarioEngine._market_state(_fx_portfolio(FlatVolSurface(0.10)))
    assert base.volatility["EURUSD"] == 0.10
