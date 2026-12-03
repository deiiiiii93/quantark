"""Carry stresses across trading-clock wrappers (0.16.0 trading-clock run D2; params redesign 0.19.0 D15 / A8).

A carry stress reads the carry object at a tenor ``T`` on the environment's axis. On a wrapped environment the
curves are calendar quotes behind TradingClock wrappers: the read is on the calendar-quoted inners at
``T_cal = to_inner_time(T)`` and the stressed carry is re-exposed on the same clock.

0.19.0: the basis <-> dividend relationship modes are removed -- one carry object holds both views, so a basis
shock ``h`` is a carry shock (the dividend view moves by ``-h``, rate held; ``PERCENTAGE`` ``h = pct * b(T*)``).
The former INDEPENDENT tenor rule is the only one: a native (trading-year) curve next to a wrapped one is read at
``T``, never refused.
"""
from datetime import datetime

import pytest

from quantark.dynamicscenario.config import DynamicScenarioConfig
from quantark.dynamicscenario.engine import DynamicScenarioEngine
from quantark.dynamicscenario.path.day_path import ParameterChange
from quantark.param import SpotQuote
from quantark.param.carry import FlatDividendYield, TradingClockDividendYield
from quantark.param.rrf import TradingClockRateCurve
from quantark.param.rrf.rate_curve import FlatRateCurve
from quantark.param import CurveInterpolation, ZeroCurve
from quantark.param.extrapolation import RateExtrapolation
from quantark.param.vol.vol_surface import FlatVolSurface
from quantark.portfolio import Portfolio
from quantark.priceenv import CurveQuotingBasis, PricingEnvironment
from quantark.priceenv.clock_validation import relationship_tenor
from quantark.stresstest.scenario.scenario import Stress
from quantark.stresstest.stress.stress_applicator import StressApplicator
from quantark.stresstest.stress.stress_types import StressLevel, StressType
from quantark.util.calendar import CalendarType, DayCountConvention, create_calendar
from quantark.util.calendar.trading_clock import BusinessTimeMap, TradingClock

CAL = create_calendar(CalendarType.CHINA_SSE, year_range=(2025, 2028))
D0, H = datetime(2026, 2, 13), datetime(2027, 6, 1)
CQ, TQ = CurveQuotingBasis.CALENDAR_YEAR, CurveQuotingBasis.TRADING_YEAR
T = 0.5
#: a sloped rate inner: r(T) differs from r(T_cal), so a read at the wrong tenor shows
RATE = ZeroCurve([(0.25, 0.02), (1.5, 0.04)], CurveInterpolation.LINEAR_ZERO, RateExtrapolation.FLAT_ZERO_RATE)
STEP = 0.001
PCT = 0.1


def declared(rate=RATE, div=FlatDividendYield(0.02), **kw):
    base = dict(rate_curve=rate, div_yield=div, valuation_date=D0, spot_quote=SpotQuote(100.0),
                vol_surface=FlatVolSurface(0.2), day_count_convention=DayCountConvention.BUSINESS_DAYS,
                bus_days_in_year=244, calendar=CAL, rate_curve_quoting=CQ, div_yield_quoting=CQ, trading_clock_horizon=H)
    base.update(kw)
    return PricingEnvironment(**base)


def hand_wrapped():
    m = BusinessTimeMap(TradingClock(CAL, 244), D0, H)
    return PricingEnvironment(rate_curve=TradingClockRateCurve(RATE, m), valuation_date=D0,
                              div_yield=TradingClockDividendYield(FlatDividendYield(0.02), m),
                              spot_quote=SpotQuote(100.0), vol_surface=FlatVolSurface(0.2),
                              day_count_convention=DayCountConvention.BUSINESS_DAYS, bus_days_in_year=244,
                              calendar=CAL)


def stress(parameter, stress_type=StressType.ABSOLUTE, value=STEP):
    return Stress(parameter, stress_type, value, StressLevel.PORTFOLIO, metadata={"time_to_maturity": T})


def t_cal(env):
    return env.rate_curve.to_inner_time(T)


def apply_dynamic(env, parameter, stress_type=StressType.ABSOLUTE, value=STEP):
    engine = DynamicScenarioEngine(config=DynamicScenarioConfig())
    pf = Portfolio(portfolio_name="p", pricing_environments={"X": env})
    change = ParameterChange(parameter, stress_type, value, metadata={"time_to_maturity": T})
    engine._apply_parameter_change(env, change, pf, "X")


def test_tenor_maps_onto_the_calendar_axis():
    env = declared()
    assert relationship_tenor(env, T) == t_cal(env) != T
    native = PricingEnvironment(rate_curve=FlatRateCurve(0.03), valuation_date=D0)
    assert relationship_tenor(native, T) == T


@pytest.mark.parametrize("apply", ["stress", "dynamic"])
def test_percentage_basis_shock_reads_the_carry_at_t_cal(apply):
    """h = pct * b(T_cal) on the calendar inners; the sloped rate makes the tenor visible."""
    env = declared()
    c = t_cal(env)
    if apply == "stress":
        StressApplicator._apply_stress_to_env(env, stress("basis", StressType.PERCENTAGE, PCT))
    else:
        apply_dynamic(env, "basis", StressType.PERCENTAGE, PCT)
    assert type(env.div_yield) is TradingClockDividendYield and type(env.rate_curve) is TradingClockRateCurve
    expected = 0.02 - PCT * (RATE.get_rate(c) - 0.02)
    assert env.div_yield.inner.dividend_yield(1.0) == pytest.approx(expected, abs=1e-15)
    assert RATE.get_rate(c) != pytest.approx(RATE.get_rate(T), abs=1e-6)
    assert env.div_yield.time_map.anchor_date == env.valuation_date


@pytest.mark.parametrize("apply", ["stress", "dynamic"])
def test_absolute_basis_shock_moves_the_dividend_by_minus_h(apply):
    env = declared()
    if apply == "stress":
        StressApplicator._apply_stress_to_env(env, stress("basis"))
    else:
        apply_dynamic(env, "basis")
    assert type(env.div_yield) is TradingClockDividendYield
    assert env.div_yield.inner.dividend_yield(1.0) == pytest.approx(0.02 - STEP, abs=1e-15)


def test_hand_wrapped_env_keeps_the_carry_on_the_sources_map():
    env = hand_wrapped()
    StressApplicator._apply_stress_to_env(env, stress("dividend_yield"))
    assert type(env.div_yield) is TradingClockDividendYield
    assert env.div_yield.time_map.anchor_date == env.rate_curve.time_map.anchor_date
    assert env.div_yield.inner.dividend_yield(1.0) == pytest.approx(0.02 + STEP, abs=1e-15)


def test_partially_wrapped_env_reads_the_native_at_t():
    """Checkpoint finding: a native TRADING_YEAR source next to a wrapped rate is read at T, as in 0.15.0 (the
    former INDEPENDENT rule; the relationship refusal went with the modes)."""
    env = declared(div=FlatDividendYield(0.02), div_yield_quoting=TQ)
    assert type(env.div_yield) is FlatDividendYield and type(env.rate_curve) is TradingClockRateCurve
    assert relationship_tenor(env, T) == T


def test_calendar_axis_env_never_maps_the_tenor():
    m = BusinessTimeMap(TradingClock(CAL, 244), D0, H)
    env = PricingEnvironment(rate_curve=TradingClockRateCurve(RATE, m), valuation_date=D0, spot_quote=SpotQuote(100.0),
                             vol_surface=FlatVolSurface(0.2), calendar=CAL)
    assert relationship_tenor(env, T) == T
