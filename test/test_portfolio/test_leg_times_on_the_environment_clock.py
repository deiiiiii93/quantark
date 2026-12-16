"""A dated note's leg times are calendar dates, placed on the environment's clock as the note's own dates are.

Leg times are booked as days / 365 from the contract's start. On a BUSINESS_DAYS or ACT_360 environment the note's
observations sit at other times, so a leg read at its booked times could land on the wrong side of a knock-out and
count or miss a whole period. Every expected value below is written out from dates alone.
"""
from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pytest

from quantark.asset.equity.engine.mc import DCNMCEngine
from quantark.asset.equity.riskmeasures import GreeksCalculator
from quantark.cashleg import (
    AccrualLeg,
    AutocallableCashLeg,
    AutocallableLegType,
    BaseAmount,
    BaseAmountMode,
    DeterministicLeg,
    EventType,
    FoldMode,
    LegClock,
    LegDirection,
    LegSchedule,
    SurvivalBasis,
)
from quantark.param import SpotQuote
from quantark.portfolio import EquityPosition
from quantark.priceenv.clock_validation import CurveQuotingBasis
from quantark.priceenv.date_axis import env_time
from quantark.rfq.builders import (build_engine_from_termsheet, build_pricing_env_from_market_kwargs,
                                   build_product_from_termsheet)
from quantark.rfq.catalog import PRODUCT_SPECS, row_to_request
from quantark.util.calendar import BusinessDayConvention, CalendarType, DayCountConvention, create_calendar

from dcn_fixtures import DCN_A, calendar_env, make_dcn

START = datetime(2026, 12, 16)
RECEIVES = LegDirection.BUYER_RECEIVES
STREAMS = frozenset({EventType.KO, EventType.MATURITY_NO_KO, EventType.MATURITY_WITH_KI})
TRADING = dict(day_count_convention=DayCountConvention.BUSINESS_DAYS, calendar=create_calendar(CalendarType.CHINA_SSE),
               bus_days_in_year=244, rate_curve_quoting=CurveQuotingBasis.TRADING_YEAR,
               div_yield_quoting=CurveQuotingBasis.TRADING_YEAR)
CLOCKS = {
    "trading": TRADING,
    "trading_following": dict(TRADING, holiday_time_adjustment=BusinessDayConvention.FOLLOWING),
    "act_360": dict(day_count_convention=DayCountConvention.ACT_360),
}
AGES = [0, 47, 125]


def _note(**market):
    example = dict(PRODUCT_SPECS["snowball_option"].example, rate=0.02, engine="snowball_quad_engine")
    sheet = row_to_request("snowball_option", example, today=START.date()).request.termsheet_input
    env = replace(build_pricing_env_from_market_kwargs(sheet.market_kwargs), **market)
    return build_product_from_termsheet(sheet), env, build_engine_from_termsheet(sheet)


def _aged(env, age):
    return replace(env, valuation_date=START + timedelta(days=age))


def _position(product, engine, legs, **kwargs):
    return EquityPosition(product=product, quantity=1.0, entry_price=0.0, underlying="U", engine=engine,
                          entry_timestamp=START, cash_legs=legs, **kwargs)


def _ko_days(product):
    return [(r.observation_date - START).days for r in product.barrier_config.ko_observation_schedule.records]


def _interest(edges, basis, **kwargs):
    t = np.asarray(edges) / 365.0
    return AccrualLeg(RECEIVES, name="funding", rate=0.03, base=BaseAmount(1e6, BaseAmountMode.ABSOLUTE),
                      schedule=LegSchedule(t[:-1], t[1:], t[1:]), survival_basis=basis, **kwargs)


def _df(env, day):
    return env.get_discount_factor(env_time(env, START + timedelta(days=int(day))))


def _interest_by_hand(product, env, engine, edges, basis, age):
    """Each period paid on its date when the note is alive at its reference DATE, counting the ends by their dates."""
    p = engine.price_with_events(product, env, streams=STREAMS).event_distribution.probabilities
    ahead = [d for d in _ko_days(product) if d >= age]
    knock_outs = dict(zip(ahead, p[EventType.KO], strict=True))
    value = 0.0
    for a, b in zip(edges, edges[1:]):
        if b < age:
            continue
        ref = a if basis is SurvivalBasis.ENTER_PERIOD else b
        alive = 1.0 - sum(float(x) for d, x in knock_outs.items() if d <= ref)
        value += 1e6 * 0.03 * (b - a) / 365.0 * alive * _df(env, b)
    return value


#: FOLLOWING gives a holiday the next business day's time, where it IS that day's observation: only business days there
GRIDS = [(c, g) for c in CLOCKS for g in ("on_knock_out_dates", "day_before", "weekly")
         if c != "trading_following" or g == "on_knock_out_dates"]


@pytest.mark.parametrize("clock,grid", GRIDS)
@pytest.mark.parametrize("age", AGES)
@pytest.mark.parametrize("basis", list(SurvivalBasis))
def test_interest_counts_each_period_by_its_dates(clock, grid, age, basis):
    product, env, engine = _note(**CLOCKS[clock])
    env = _aged(env, age)
    ko = _ko_days(product)
    if grid == "weekly":
        edges = [0] + list(range(5, ko[-1] + 1, 7))
    else:
        edges = [0] + [d - (grid == "day_before") for d in ko]
    leg = _interest(edges, basis)
    pv = _position(product, engine, [leg]).get_trade_value_breakdown(env).leg_pvs[leg.leg_id].pv
    assert pv == pytest.approx(_interest_by_hand(product, env, engine, edges, basis, age), rel=1e-9)


@pytest.mark.parametrize("clock", CLOCKS)
@pytest.mark.parametrize("age", AGES)
def test_a_fixed_amount_is_discounted_from_its_date(clock, age):
    product, env, engine = _note(**CLOCKS[clock])
    leg = DeterministicLeg(RECEIVES, name="fee", amount=1e4, payment_time=200 / 365.0)
    env = _aged(env, age)
    pv = _position(product, engine, [leg]).get_trade_value_breakdown(env).leg_pvs[leg.leg_id].pv
    assert pv == pytest.approx(1e4 * _df(env, 200), rel=1e-12)


@pytest.mark.parametrize("clock", CLOCKS)
@pytest.mark.parametrize("age", AGES)
def test_a_rebate_leg_lines_up_with_the_note(clock, age):
    """Its observations must be the note's own: booked in days / 365 they were refused on these clocks."""
    product, env, engine = _note(**CLOCKS[clock])
    env = _aged(env, age)
    obs = tuple(d / 365.0 for d in _ko_days(product))
    leg = AutocallableCashLeg(RECEIVES, name="rebate", leg_type=AutocallableLegType.REBATE, notional=1e6, rate=0.05,
                              observation_schedule=obs, accrual_factors=obs, settlement_schedule=obs,
                              terminal_accrual_factor=obs[-1], terminal_settlement_time=obs[-1],
                              terminal_events=frozenset({EventType.MATURITY_NO_KO}))
    p = engine.price_with_events(product, env, streams=STREAMS).event_distribution.probabilities
    ahead = [d for d in _ko_days(product) if d >= age]
    by_hand = 1e6 * 0.05 * (sum(float(x) * d / 365.0 * _df(env, d) for d, x in zip(ahead, p[EventType.KO]))
                            + p[EventType.MATURITY_NO_KO] * obs[-1] * _df(env, ahead[-1]))
    pv = _position(product, engine, [leg]).get_trade_value_breakdown(env).leg_pvs[leg.leg_id].pv
    assert pv == pytest.approx(by_hand, rel=1e-9)


@pytest.mark.parametrize("clock", ["trading", "act_360"])
def test_folding_theta_and_a_run_rolled_position_read_the_same_clock(clock):
    product, env, engine = _note(**CLOCKS[clock])
    env = _aged(env, 125)
    leg = _interest([0] + _ko_days(product), SurvivalBasis.ENTER_PERIOD)
    plain = _position(product, engine, [leg])
    value = plain.get_trade_value(env)
    assert _position(product, engine, [leg], cash_leg_folding=FoldMode.TOTAL).get_trade_value(env) == pytest.approx(
        value, rel=1e-8)
    rolled = [leg.time_shift(125 / 365.0, keep_landing=True)]               # what a multi-day run hands over
    assert _position(product, engine, rolled, cash_legs_clock=LegClock.VALUATION).get_trade_value(env) == \
        pytest.approx(value, rel=1e-12)
    # one day on, the legs move by the environment's own step
    tomorrow = replace(env, valuation_date=env.valuation_date + timedelta(days=1))
    assert env.valuation_date.weekday() < 4                                 # tomorrow is a business day
    theta = plain.get_trade_risk(env, GreeksCalculator(), greeks=["theta"])
    legs_theta = theta.total["theta"] - theta.product["theta"]
    pv = [plain.get_trade_value_breakdown(e).leg_pvs[leg.leg_id].pv for e in (env, tomorrow)]
    assert legs_theta == pytest.approx(pv[1] - pv[0], rel=1e-3)


def test_the_position_is_placed_on_the_clock_once():
    product, env, engine = _note(**TRADING)
    env = _aged(env, 47)
    position = _position(product, engine, [_interest([0] + _ko_days(product), SurvivalBasis.ENTER_PERIOD)])
    placed = position.on_valuation_clock(env)
    assert placed.cash_legs_clock is LegClock.ENVIRONMENT and placed.on_valuation_clock(env) is placed
    assert position.cash_legs_clock is LegClock.CONTRACT                    # the booked position is untouched
    np.testing.assert_allclose(placed.cash_legs[0].schedule.period_ends,
                               [env_time(env, START + timedelta(days=d)) for d in _ko_days(product)], atol=1e-15)
    np.testing.assert_array_equal(placed.cash_legs[0].accrual_fractions(), position.cash_legs[0].accrual_fractions())


@pytest.mark.parametrize("convention", [DayCountConvention.CALENDAR_DAYS, DayCountConvention.ACT_365])
def test_a_calendar_clock_changes_nothing(convention):
    product, env, engine = _note(day_count_convention=convention)
    leg = _interest([0] + _ko_days(product), SurvivalBasis.ENTER_PERIOD)
    position = _position(product, engine, [leg])
    assert position.on_valuation_clock(env) is position
    assert position.on_valuation_clock(_aged(env, 47)).cash_legs_clock is LegClock.VALUATION


@pytest.mark.parametrize("clock", ["trading", "act_360"])
def test_a_dcn_is_dated_although_it_has_no_exercise_date(clock):
    product = make_dcn(DCN_A)
    env = replace(calendar_env(product), **CLOCKS[clock])
    engine = DCNMCEngine(num_paths=1 << 10, seed=7)
    today = env.valuation_date
    days = [(m.observation_date - today).days for m in product.schedule.monthly]
    leg = _interest([0] + days, SurvivalBasis.COMPLETE_PERIOD)
    dist = engine.price_with_events(product, env, streams=STREAMS).event_distribution
    knock_outs = list(zip(dist.stream_times[EventType.KO], dist.probabilities[EventType.KO], strict=True))
    by_hand = 0.0
    for a, b in zip([0] + days, days):
        t = env_time(env, today + timedelta(days=b))
        alive = 1.0 - sum(float(p) for s, p in knock_outs if s <= t + 1e-9)
        by_hand += 1e6 * 0.03 * (b - a) / 365.0 * alive * env.get_discount_factor(t)
    pv = _position(product, engine, [leg]).get_trade_value_breakdown(env).leg_pvs[leg.leg_id].pv
    assert pv == pytest.approx(by_hand, rel=1e-9)


def test_a_numeric_note_shares_its_numeric_times_with_its_legs():
    from quantark.asset.equity.engine.analytical import BlackScholesEngine
    from quantark.asset.equity.product.option import EuropeanVanillaOption
    from quantark.util.enum import OptionType

    _, env, _ = _note(**TRADING)
    option = EuropeanVanillaOption(strike=100.0, maturity=1.0, option_type=OptionType.CALL)
    leg = DeterministicLeg(RECEIVES, name="fee", amount=1e4, payment_time=0.5)
    position = _position(option, BlackScholesEngine(), [leg])
    assert position.on_valuation_clock(env) is position


def test_a_time_between_two_days_sits_between_them():
    product, env, engine = _note(**CLOCKS["act_360"])
    leg = DeterministicLeg(RECEIVES, name="fee", amount=1e4, payment_time=100.25 / 365.0)
    placed = _position(product, engine, [leg]).on_valuation_clock(env)
    assert placed.cash_legs[0].payment_time == pytest.approx(100.25 / 360.0, rel=1e-12)
