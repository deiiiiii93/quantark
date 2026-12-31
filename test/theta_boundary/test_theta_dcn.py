"""Theta of a DCN: the note rolls to the bumped date and carries what the as-of date decided.

A DCN measures its times from its schedule's valuation date, so a bumped environment alone does not age it. The
reference is the contract rebuilt from its schedule spec on the bumped date, priced directly.
"""
from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta

import pytest

from quantark.asset.equity.engine.pde.dcn_pde_solver import DCNPDEEngine
from quantark.asset.equity.engine.quad.v2.dcn import DCNQuadEngineV2
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option.dcn_grid import build_dcn_grid_context
from quantark.asset.equity.product.option.dcn_option import DCNDirection, DCNOption
from quantark.asset.equity.riskmeasures.greeks.theta_shift import (
    bumped_trade_value, bumped_trade_value_folded, bumped_value, shift_cash_legs, shift_for_theta)
from quantark.asset.equity.riskmeasures.greeks_calculator import GreeksCalculator
from quantark.cashleg import AutocallableCashLeg, AutocallableLegType, LegDirection
from quantark.cashleg.folding import FoldMode, _event_structure

from dcn_fixtures import DCN_A, make_dcn
from test_asset.equity.engine_pde.test_dcn_lifecycle_state import env_on

START = DCN_A["valuation_date"]
OBS = datetime(2024, 12, 3)      # month 23: a coupon and knock-out row
DAY = 1 / 365.0


def _engine():
    return DCNPDEEngine(PDEParams(accuracy="fast"))


def _rolled(product, date, **changes):
    schedule = dataclasses.replace(product.schedule.spec, valuation_date=date).build(product.schedule.calendar)
    names = ("notional", "initial_price", "direction", "coupon_barrier_ratio", "ko_barrier_ratio", "ki_barrier_ratio",
             "ki_put_strike_ratio", "coupon_rate", "ko_coupon_rate", "participation", "coupon_counted_days",
             "coupon_days_denom", "settlement_date", "knocked_in_at_valuation", "settlement_convention")
    return DCNOption(**{**{n: getattr(product, n) for n in names}, "schedule": schedule, **changes})


def _shift(product, env, days=1):
    return shift_for_theta(product, env, days / 365.0, env.valuation_date + timedelta(days=days))


def _case(d, spot=6000.0, **kw):
    return make_dcn(DCN_A, valuation_date=d, **kw), env_on(d, spot=spot)


@pytest.mark.parametrize("engine", [_engine, DCNQuadEngineV2])
def test_theta_is_the_rolled_contract_less_todays(engine):
    product, env = _case(START)
    tomorrow = START + timedelta(days=1)
    expected = (engine().price(_rolled(product, tomorrow), env_on(tomorrow, spot=6000.0))
                - engine().price(product, env))
    theta = GreeksCalculator().calculate_numerical_theta(product, env, engine())
    assert abs(expected) > 1.0
    assert theta == pytest.approx(expected, rel=1e-3)


def test_the_booked_contract_is_untouched():
    product, env = _case(START)
    before = product.schedule
    shift = _shift(product, env)
    assert product.schedule is before and before.valuation_date == START
    assert shift.product.schedule.valuation_date == START + timedelta(days=1)


def _levels(product):
    return product.ki_barrier, product.coupon_barrier, product.ko_barrier


def test_a_coupon_decided_today_is_carried():
    product, _ = _case(OBS)
    _, coupon, ko = _levels(product)
    spot = 0.5 * (coupon + ko)
    env = env_on(OBS, spot=spot)
    shift = _shift(product, env)
    ctx = build_dcn_grid_context(product, env)
    cash = (product.direction_sign * product.participation * product.coupon_rate * ctx.coupon_accruals[0]
            * product.notional)
    pay = float(ctx.coupon_pay_times[0])
    assert pay > DAY
    assert shift.fixed_pv == pytest.approx(cash * shift.env.get_discount_factor(pay - DAY), rel=1e-12)
    assert not shift.terminated
    assert all(m.observation_date > OBS for m in shift.product.schedule.monthly)


def test_a_seller_carries_the_coupon_it_owes():
    product, _ = _case(OBS, direction=DCNDirection.SELLER)
    _, coupon, ko = _levels(product)
    assert _shift(product, env_on(OBS, spot=0.5 * (coupon + ko))).fixed_pv < 0.0


def test_a_knock_in_decided_today_is_carried():
    product, _ = _case(START)
    env = env_on(START, spot=0.99 * product.ki_barrier)
    shift = _shift(product, env)
    assert shift.product.knocked_in_at_valuation and not product.knocked_in_at_valuation


def test_a_knock_out_decided_today_ends_the_note():
    product, _ = _case(OBS)
    env = env_on(OBS, spot=1.01 * product.ko_barrier)
    shift = _shift(product, env)
    assert shift.terminated
    engine = _engine()
    pay = float(build_dcn_grid_context(product, env).ko_pay_times[0])
    expected = engine.price(product, env) * env.get_discount_factor(pay - DAY) / env.get_discount_factor(pay)
    assert bumped_value(engine, shift) == pytest.approx(expected, rel=1e-12)


def test_an_observation_on_the_bumped_date_is_kept():
    eve = OBS - timedelta(days=1)
    product, env = _case(eve)
    shift = _shift(product, env)
    assert shift.fixed_pv == 0.0
    assert shift.product.schedule.monthly[0].observation_date == OBS


def test_a_row_todays_close_has_already_observed_is_not_decided_again():
    product, _ = _case(OBS)
    _, coupon, ko = _levels(product)
    closed = _rolled(product, OBS)
    closed.schedule = closed.schedule.without_observed_through(OBS)
    assert _shift(closed, env_on(OBS, spot=0.5 * (coupon + ko))).fixed_pv == 0.0


# --- cash legs --------------------------------------------------------------------------------------------------

def _leg(product, env):
    s = _event_structure(product, env)
    times = tuple(e.determination_time for e in s.ko)
    return AutocallableCashLeg(
        LegDirection.BUYER_RECEIVES, leg_id="rebate", leg_type=AutocallableLegType.REBATE, notional=1e6, rate=0.01,
        observation_schedule=times, accrual_factors=tuple(1.0 + t for t in times),
        settlement_schedule=tuple(e.payment_time for e in s.ko), terminal_accrual_factor=3.0,
        terminal_settlement_time=s.ki.payment_time)


@pytest.mark.parametrize("date", [START, OBS, OBS - timedelta(days=1)])
@pytest.mark.parametrize("days", [1, 3])
def test_both_leg_routes_price_the_shifted_trade(date, days):
    """The reported failure: the leg aged, the note did not, and both routes refused the mismatch."""
    product, env = _case(date)
    leg, engine = _leg(product, env), _engine()
    shift = _shift(product, env, days)
    npv, legs = bumped_trade_value(engine, shift, [leg], streams=leg.required_event_types(), unit_of=lambda e: 1.0)
    total = bumped_trade_value_folded(engine, shift, [leg], quantity=1.0, unit_of=lambda e: 1.0,
                                      mode=FoldMode.TOTAL).total
    assert total == pytest.approx(npv + legs, rel=1e-6)
    if not shift.terminated:
        moved, = shift_cash_legs([leg], shift)
        axis = [e.determination_time for e in _event_structure(shift.product, shift.env).ko]
        assert moved.observation_schedule == pytest.approx(axis, abs=1e-12)


def test_explicit_event_times_are_refused_not_priced_unaged():
    from quantark.asset.equity.product.option.dcn_option import DCNEventTimes
    from quantark.execution.errors import CapabilityError

    product, env = _case(START)
    ctx = build_dcn_grid_context(product, env)
    n = len(product.schedule.daily_ki_dates)
    twin = product.with_event_times(DCNEventTimes(tuple(ctx.times[-n:]), tuple(ctx.coupon_pay_times),
                                                  tuple(ctx.ko_pay_times), ctx.loss_pay_time))
    with pytest.raises(CapabilityError):
        _shift(twin, env)
