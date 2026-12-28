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
from quantark.asset.equity.lifecycle import PortfolioLifecycleManager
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
    SurvivalAnchor,
    SurvivalBasis,
)
from quantark.execution.errors import CapabilityError
from quantark.execution.greeks import TradeState, apply_greek_bump, run_greek_bump
from quantark.param import SpotQuote
from quantark.portfolio import EquityPosition, Portfolio
from quantark.priceenv.clock_validation import CurveQuotingBasis
from quantark.priceenv.date_axis import env_time
from quantark.rfq.builders import (build_engine_from_termsheet, build_pricing_env_from_market_kwargs,
                                   build_product_from_termsheet)
from quantark.rfq.catalog import PRODUCT_SPECS, row_to_request
from quantark.util.calendar import BusinessDayConvention, CalendarType, DayCountConvention, create_calendar
from quantark.util.calendar.day_counter import calculate_year_fraction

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


def _time(env, day):
    """Where the note puts ``day``: its records' own rule, time of day included."""
    when = START + timedelta(days=int(day))
    if when.date() <= env.valuation_date.date():
        return 0.0
    return calculate_year_fraction(env.valuation_date, when, env.day_count_convention, env.bus_days_in_year,
                                   calendar=env.calendar)


def _df(env, day):
    return env.get_discount_factor(_time(env, day))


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


GRIDS = {
    "on_knock_out_dates": lambda ko: ko,
    "day_before": lambda ko: [d - 1 for d in ko],
    "day_after": lambda ko: [d + 1 for d in ko[:-1]],
    "weekly": lambda ko: range(5, ko[-1] + 1, 7),
    "saturdays": lambda ko: range(3, ko[-1] + 1, 7),
    "daily": lambda ko: range(1, ko[-1] + 1),                               # crosses every holiday of the calendar
}


@pytest.mark.parametrize("hour", [0, 15])
@pytest.mark.parametrize("clock", [*CLOCKS, "calendar"])
@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("age", AGES)
@pytest.mark.parametrize("basis", list(SurvivalBasis))
def test_interest_counts_each_period_by_its_dates(clock, grid, age, basis, hour):
    product, env, engine = _note(**CLOCKS.get(clock, {}))
    env = _aged(env, age + hour / 24.0)
    edges = [0, *GRIDS[grid](_ko_days(product))]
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


@pytest.mark.parametrize("clock", ["trading", "trading_following"])
def test_a_note_alive_until_paid_is_counted_by_dates_too(clock):
    """A period ending on the Saturday after a Friday knock-out, paid that Friday, ends after the payment."""
    product, env, engine = _note(**CLOCKS[clock])
    ko = _ko_days(product)
    edges = [0] + [d + 1 for d in ko[:-1]]
    leg = _interest(edges, SurvivalBasis.COMPLETE_PERIOD, survival_until=SurvivalAnchor.PAYMENT)
    pv = _position(product, engine, [leg]).get_trade_value_breakdown(env).leg_pvs[leg.leg_id].pv
    by_hand = _interest_by_hand(product, env, engine, edges, SurvivalBasis.COMPLETE_PERIOD, 0)
    assert pv == pytest.approx(by_hand, rel=1e-9)                           # each knock-out is paid the day it happens


def test_a_rebate_leg_lines_up_with_the_note_inside_the_day():
    for market in ({}, *CLOCKS.values()):
        product, env, engine = _note(**market)
        env = _aged(env, 47 + 15 / 24.0)
        obs = tuple(d / 365.0 for d in _ko_days(product))
        leg = AutocallableCashLeg(RECEIVES, leg_type=AutocallableLegType.REBATE, notional=1e6, rate=0.05,
                                  observation_schedule=obs, accrual_factors=obs, settlement_schedule=obs,
                                  terminal_accrual_factor=obs[-1], terminal_settlement_time=obs[-1])
        assert _position(product, engine, [leg]).get_trade_value_breakdown(env).leg_pvs[leg.leg_id].pv > 0.0


def _rebate(product, **kwargs):
    obs = tuple(d / 365.0 for d in _ko_days(product))
    return AutocallableCashLeg(RECEIVES, name="rebate", leg_type=AutocallableLegType.REBATE, notional=1e6, rate=0.05,
                               observation_schedule=obs, accrual_factors=obs, settlement_schedule=obs,
                               terminal_accrual_factor=obs[-1], terminal_settlement_time=obs[-1],
                               terminal_events=frozenset({EventType.MATURITY_NO_KO}), **kwargs)


def _rebate_by_hand(product, env, engine, days):
    """1e6 x 5 % x the accrual to each knock-out in ``days`` (whole days from the start), then to maturity."""
    p = engine.price_with_events(product, env, streams=STREAMS).event_distribution.probabilities
    last = _ko_days(product)[-1]
    return 1e6 * 0.05 * (sum(float(x) * d / 365.0 * _df(env, d) for d, x in zip(days, p[EventType.KO], strict=True))
                         + p[EventType.MATURITY_NO_KO] * last / 365.0 * _df(env, last))


@pytest.mark.parametrize("folding", [None, FoldMode.TOTAL])
@pytest.mark.parametrize("hour", [10, 16])
@pytest.mark.parametrize("clock", ["calendar", *CLOCKS])
def test_a_rebate_leg_follows_the_note_inside_a_knock_out_day(clock, hour, folding):
    """The note counts today's observation as past, so its leg has no entry for it (refused before)."""
    product, env, engine = _note(**CLOCKS.get(clock, {}))
    day = _ko_days(product)[1]
    inside = _aged(env, day + hour / 24.0)
    position = _position(product, engine, [_rebate(product)], cash_leg_folding=folding)
    expected = _rebate_by_hand(product, inside, engine, [d for d in _ko_days(product) if d > day])
    pv = position.get_trade_value(inside) - engine.price(product, inside)
    assert pv == pytest.approx(expected, rel=1e-9 if folding is None else 1e-6)
    # at midnight today's observation is still ahead for both
    morning = _aged(env, day)
    expected = _rebate_by_hand(product, morning, engine, [d for d in _ko_days(product) if d >= day])
    assert position.get_trade_value(morning) - engine.price(product, morning) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("clock", ["calendar", "trading", "act_360"])
def test_an_observation_later_today_is_still_counted(clock):
    product, env, engine = _note(**CLOCKS.get(clock, {}))
    record = product.barrier_config.ko_observation_schedule.records[1]
    day = _ko_days(product)[1]
    record.observation_date += timedelta(hours=15)
    position = _position(product, engine, [_rebate(product)])
    for hour, ahead in ((10, [d for d in _ko_days(product) if d >= day]), (16, [d for d in _ko_days(product) if d > day])):
        inside = _aged(env, day + hour / 24.0)
        pv = position.get_trade_value(inside) - engine.price(product, inside)
        assert pv == pytest.approx(_rebate_by_hand(product, inside, engine, ahead), rel=1e-9), hour


@pytest.mark.parametrize("route", [None, FoldMode.TOTAL])
@pytest.mark.parametrize("clock", ["calendar", "trading", "act_360"])
def test_rebate_theta_around_a_knock_out_day_reads_the_note_it_moves_to(clock, route):
    """From the knock-out day theta is tomorrow's value less today's. From the day before, theta keeps the observation
    it lands on (its own rule for the note, 2026-10-07), and so does the leg."""
    from quantark.asset.equity.riskmeasures.greeks.theta_shift import shift_for_theta

    product, env, engine = _note(**CLOCKS.get(clock, {}))
    ko, gc = _ko_days(product), GreeksCalculator()
    middle = next(d for d in ko if (START + timedelta(days=d)).weekday() in (1, 2))      # both steps are one day
    position = _position(product, engine, [_rebate(product)], cash_leg_folding=route)
    for age in (middle - 1, middle):
        today = _aged(env, age + 10 / 24.0)
        tomorrow = replace(today, valuation_date=today.valuation_date + timedelta(days=1))
        note, ahead = product, [d for d in ko if d > age]
        if age < middle:
            note = shift_for_theta(product, today, 1 / 365.0, tomorrow.valuation_date).product
        after, before = (_rebate_by_hand(n, e, engine, ahead) for n, e in ((note, tomorrow), (product, today)))
        risk = position.get_trade_risk(today, gc, greeks=["theta"])
        alone = _position(product, engine, [_rebate(product)]).get_trade_risk(today, gc, greeks=["theta"]).product
        # up to 0.18 of the 25,500 leg value is the calculator's bumped lattice (the note's own theta shows it too);
        # a missed or doubled knock-out is thousands
        assert risk.total["theta"] - alone["theta"] == pytest.approx(after - before, abs=0.5), age


def test_leg_theta_is_the_next_business_day_with_periods_ending_on_saturdays():
    product, env0, engine = _note(**TRADING)
    leg = _interest([0, *range(3, 366, 7)], SurvivalBasis.ENTER_PERIOD)
    position = _position(product, engine, [leg])
    for age in (9, 16, 100, 121):
        env = _aged(env0, age)
        tomorrow = replace(env, valuation_date=env.calendar.add_business_days(env.valuation_date, 1))
        theta = position.get_trade_risk(env, GreeksCalculator(), greeks=["theta"])
        pv = [position.get_trade_value_breakdown(e).leg_pvs[leg.leg_id].pv for e in (env, tomorrow)]
        assert theta.total["theta"] - theta.product["theta"] == pytest.approx(pv[1] - pv[0], rel=2e-3)


@pytest.mark.parametrize("route", ["events", "folded", "kernel"])
@pytest.mark.parametrize("hour", [0, 15])
@pytest.mark.parametrize("clock", ["calendar", "trading", "act_360"])
def test_leg_theta_is_tomorrow_less_today_also_with_a_payment_due_tomorrow(clock, hour, route):
    """Inside the day the note has today and tomorrow both at time 0: a payment due tomorrow is not paid yet."""
    product, env, engine = _note(**CLOCKS.get(clock, {}))
    ko = _ko_days(product)
    obs = tuple(d / 365.0 for d in ko)
    paying = [
        DeterministicLeg(RECEIVES, name="fee", amount=1e4, payment_time=ko[1] / 365.0),
        _interest([0, *ko], SurvivalBasis.ENTER_PERIOD),
        _interest([0, *range(3, 366, 7)], SurvivalBasis.COMPLETE_PERIOD),
    ]
    rebate = AutocallableCashLeg(RECEIVES, leg_type=AutocallableLegType.REBATE, notional=1e6, rate=0.05,
                                 observation_schedule=obs, accrual_factors=obs, settlement_schedule=obs,
                                 terminal_accrual_factor=obs[-1], terminal_settlement_time=obs[-1])
    # the day before a payment, and a plain day (where the rebate's observations are the note's on both days)
    for day, legs in ((ko[1] - 1, paying), (ko[2] - 12, [*paying, rebate])):
        position = _position(product, engine, legs, cash_leg_folding=FoldMode.TOTAL if route == "folded" else None)
        today = _aged(env, day + hour / 24.0)
        tomorrow = replace(today, valuation_date=today.valuation_date + timedelta(days=1))
        assert today.valuation_date.weekday() < 4
        gc = GreeksCalculator()
        if route == "kernel":
            placed = position.on_valuation_clock(today)
            base = TradeState(product=product, pricing_env=today, cash_legs=tuple(placed.cash_legs), engine=engine,
                              quantity=1.0, streams=STREAMS, greeks_params=None)
            cells = [run_greek_bump(b, base, apply_greek_bump(b, base, gc), gc) for b in ("base", "theta")]
            theta = cells[1]["leg_sum"] - cells[0]["leg_sum"]
        else:
            risk = position.get_trade_risk(today, gc, greeks=["theta"])
            alone = _position(product, engine, legs).get_trade_risk(today, gc, greeks=["theta"]).product["theta"]
            theta = risk.total["theta"] - alone
        legs_pv = [sum(leg.pv for leg in _position(product, engine, legs).get_trade_value_breakdown(e).leg_pvs.values())
                   for e in (today, tomorrow)]
        assert theta == pytest.approx(legs_pv[1] - legs_pv[0], abs=2e-2)


@pytest.mark.parametrize("clock", [LegClock.VALUATION, LegClock.ENVIRONMENT])
def test_a_run_starts_from_the_clock_the_legs_are_marked_with(clock):
    product, env0, engine = _note(**TRADING)
    env = _aged(env0, 47)
    due = START + timedelta(days=67)
    at = 20 / 365.0 if clock is LegClock.VALUATION else env_time(env, due)
    fee = DeterministicLeg(RECEIVES, name="fee", amount=250.0, payment_time=at)
    position = _position(product, engine, [fee], cash_legs_clock=clock)
    position.underlying = "U"
    portfolio = Portfolio(portfolio_name="p", pricing_environments={"U": env}, creation_date=env.valuation_date,
                          trade_value=True)
    portfolio.positions["note"] = position
    expected = position.get_trade_value_breakdown(env).leg_pvs[fee.leg_id].pv
    assert expected == pytest.approx(250.0 * _df(env, 67), rel=1e-12)
    manager = PortfolioLifecycleManager(base_date=env.valuation_date, trade_value=True)
    manager.register_positions(portfolio)
    if clock is LegClock.ENVIRONMENT:                                       # no calendar dates to book the flows on
        with pytest.raises(CapabilityError, match="days / 365"):
            manager.register_leg_books(portfolio)
        return
    manager.register_leg_books(portfolio)
    assert position.get_trade_value_breakdown(env).leg_pvs[fee.leg_id].pv == pytest.approx(expected, rel=1e-9)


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
