"""Cash legs folded into a KO-reset whose second schedule starts at the knock-in (REBASED): contract variants.

``test_rebased_cash_legs_end_to_end`` holds every leg type to a path-by-path valuation on one numeric contract. Here the
folded trade is held to the event route on the same paths across the contract's other shapes, and against the ABSOLUTE
contract it equals when only one knock-in date exists.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.ko_reset_rebased_axis import rebased_knock_out_axis
from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine
from quantark.asset.equity.engine.mc.snowball_vol_mc_engines import HestonSnowballMCEngine
from quantark.asset.equity.param import MCParams
from quantark.asset.equity.settlement import SettlementConvention, SettlementLagUnit
from quantark.cashleg import (
    AccrualLeg, AutocallableCashLeg, AutocallableLegType, BaseAmount, BaseAmountMode, FixedPayoffLeg,
    LegDirection, LegSchedule, PaymentTrigger)
from quantark.cashleg.folding import FoldMode, folded_trade_value, note_end_schedule
from quantark.execution.errors import CapabilityError
from quantark.util.enum import CouponPayType
from quantark.util.enum.engine_enums import MonteCarloMethod
from quantark.util.enum.option_enums import PostKOScheduleMode
from quantark.util.exceptions import ValidationError
from quantark.volmodels.heston import HestonParams

from lifecycle_ko_reset.conftest import START, env
from lifecycle_ko_reset.test_dated_rebased_schedule import GENERATED, KI_DATES, _dated, dated_rebased

ENV = env(97.0, START)
LAG = SettlementConvention(lag=5 / 365, lag_unit=SettlementLagUnit.YEAR_FRACTION)
HESTON = HestonParams(v0=0.09, kappa=2.0, theta=0.09, sigma=0.3, rho=-0.5)


def _expiry_pay(product):
    product.accrual_config = replace(product.accrual_config, coupon_pay_type=CouponPayType.EXPIRY)
    return product


def _no_knock_out_after_knock_in(product):
    product.barrier_config = replace(product.barrier_config, disable_ko_after_ki=True)
    return product


CONTRACTS = {
    "dated": dated_rebased,
    "late_exercise": lambda: dated_rebased(exercise_date=datetime(2026, 12, 1)),
    "settlement_lag": lambda: dated_rebased(settlement_convention=LAG),
    "expiry_pay": lambda: _expiry_pay(dated_rebased(settlement_convention=LAG)),
    "no_ko_after_ki": lambda: _no_knock_out_after_knock_in(dated_rebased()),
}
MC = dict(seed=3, num_paths=4096)
ENGINES = {
    "gbm": lambda: SnowballMCEngine(params=MCParams(**MC)),
    "gbm_pseudo": lambda: SnowballMCEngine(params=MCParams(**MC), method=MonteCarloMethod.PSEUDO),
    "heston": lambda: HestonSnowballMCEngine(HESTON, params=MCParams(**MC)),
}


def _legs(product, e):
    """A leg on every foldable stream: accrual to the end, a payment at each kind of end, a per-observation rebate."""
    slots = rebased_knock_out_axis(product, e).slots
    times = sorted({t for _, t, _ in slots})
    ends = np.array([0.1, 0.25, 0.5, 0.75])
    accrual = AccrualLeg(direction=LegDirection.BUYER_PAYS, rate=0.04, leg_id="accrual",
                         base=BaseAmount(value=200_000.0, mode=BaseAmountMode.ABSOLUTE),
                         schedule=LegSchedule(period_starts=np.r_[0.0, ends[:-1]], period_ends=ends,
                                              payment_times=ends))
    fixed = [FixedPayoffLeg(direction=LegDirection.BUYER_RECEIVES, amount=1_000.0 * (i + 1), trigger=t, leg_id=t.value)
             for i, t in enumerate((PaymentTrigger.AT_KO, PaymentTrigger.AT_MATURITY_NO_KO,
                                    PaymentTrigger.AT_MATURITY_WITH_KI))]
    rebate = AutocallableCashLeg(
        direction=LegDirection.BUYER_RECEIVES, leg_id="rebate", leg_type=AutocallableLegType.REBATE, notional=1e5,
        rate=0.05, observation_schedule=tuple(times), accrual_factors=tuple(times), settlement_schedule=tuple(times),
        terminal_accrual_factor=1.0, terminal_settlement_time=times[-1])
    return [accrual, *fixed, rebate]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("contract", CONTRACTS)
@pytest.mark.parametrize("quantity", [1.0, -250.0])
def test_folded_equals_the_event_route_on_the_same_paths(engine, contract, quantity):
    product, make = CONTRACTS[contract](), ENGINES[engine]
    legs = _legs(product, ENV)
    route = make().price_with_events(product, ENV)
    expected = {leg.leg_id: leg.value(route.event_distribution, ENV, 1.0) for leg in legs}
    folded = folded_trade_value(make(), product, ENV, legs, quantity=quantity, unit_notional=1.0,
                                mode=FoldMode.DRILLDOWN)
    assert folded.npv == route.npv
    assert folded.per_leg == pytest.approx(expected, abs=1e-6)
    assert folded.total == pytest.approx(quantity * route.npv + sum(expected.values()), abs=1e-6)
    # the comparison is of cash that exists: knock-outs of both schedules and both maturities have mass
    assert all(abs(expected[t.value]) > 1.0 for t in (PaymentTrigger.AT_KO, PaymentTrigger.AT_MATURITY_NO_KO,
                                                      PaymentTrigger.AT_MATURITY_WITH_KI))


def test_one_knock_in_date_is_the_absolute_contract():
    kw = dict(ki_dates=KI_DATES[:1], exercise_date=GENERATED[0][-1])
    rebased = dated_rebased(**kw)
    absolute = dated_rebased(**kw, post=_dated(GENERATED[0], 95.0), mode=PostKOScheduleMode.ABSOLUTE)
    legs = _legs(rebased, ENV)
    a, b = (folded_trade_value(ENGINES["gbm"](), p, ENV, legs, quantity=1.0, unit_notional=1.0, mode=FoldMode.TOTAL)
            for p in (rebased, absolute))
    assert a.total == pytest.approx(b.total, abs=1e-8)


def test_the_axis_lists_every_reachable_date_once():
    axis = rebased_knock_out_axis(dated_rebased(), ENV)
    days = [round(t * 365) for _, t, _ in axis.slots]
    pre = [("pre", (d - START.to_pydatetime()).days) for d in KI_DATES]
    post = {("post", (d - START.to_pydatetime()).days) for dates in GENERATED.values() for d in dates}
    assert list(zip((s for s, _, _ in axis.slots), days)) == sorted({*pre, *post}, key=lambda r: (r[1], r[0] != "pre"))
    assert axis.post_index.shape == (2, 2) and axis.pre_index.shape == (2,)


def test_an_overlay_for_other_dates_is_refused():
    from quantark.cashleg.folding import fold_cash_legs

    other = dated_rebased(months=(1, 2, 3))
    overlay = fold_cash_legs(_legs(other, ENV), other, ENV, quantity=1.0, unit_notional=1.0)
    with pytest.raises(ValidationError, match="overlay"):
        ENGINES["gbm"]().price_folded(dated_rebased(), ENV, overlay)


def test_a_knocked_in_note_without_its_knock_in_date_is_refused():
    product = dated_rebased()
    product._otc_lifecycle_knocked_in = True
    with pytest.raises(ValidationError, match="knock-in"):
        rebased_knock_out_axis(product, ENV)


def test_the_booking_schedule_of_ends_still_refuses():
    """``note_end_schedule`` promises one schedule per note; this one depends on the knock-in date."""
    with pytest.raises(CapabilityError, match="REBASED"):
        note_end_schedule(dated_rebased(), ENV)
