"""quantark contracts and markets for the cells of ``test/autocall_path_reference.py``.

Numeric clock: observation times are day / 252, knock-out dates every 21st day, knock-in records every day.
"""
from __future__ import annotations

from datetime import datetime
from typing import List

from autocall_path_reference import (DAYS_PER_YEAR, KO_EVERY, RATE, S0, VOL, Contract, Market, _levels)

from quantark.asset.equity.product.option.observation_schedule import ObservationRecord, ObservationSchedule
from quantark.asset.equity.product.option.snowball_config import AccrualConfig, BarrierConfig, PayoffConfig
from quantark.asset.equity.product.option.snowball_option import SnowballOption
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.param.carry.dividend import DividendCurve
from quantark.param.curve.interpolation import CurveInterpolation
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import ProtectionType
from quantark.util.enum.option_enums import ObservationType

VALUATION_DATE = datetime(2026, 3, 16)


def env(market: Market) -> PricingEnvironment:
    if market.term_q:
        times, yields = market.dividend_pillars()
        div = DividendCurve(times=times, yields=yields, interpolation=CurveInterpolation.LOG_LINEAR_DF)
    else:
        div = FlatDividendYield(0.06)
    return PricingEnvironment(rate_curve=FlatRateCurve(RATE), valuation_date=VALUATION_DATE,
                              spot_quote=SpotQuote(market.spot), vol_surface=FlatVolSurface(VOL), div_yield=div)


def ko_times(market: Market) -> List[float]:
    return [d / DAYS_PER_YEAR for d in range(KO_EVERY, market.days + 1, KO_EVERY)]


def ki_times(market: Market) -> List[float]:
    return [d / DAYS_PER_YEAR for d in range(1, market.days + 1)]


def schedule(times, levels) -> ObservationSchedule:
    return ObservationSchedule(records=[ObservationRecord(observation_time=t, barrier=float(b))
                                        for t, b in zip(times, levels)])


def ko_schedule(levels, market: Market) -> ObservationSchedule:
    times = ko_times(market)
    return schedule(times, _levels(levels, len(times)))


def ki_schedule(level: float, market: Market) -> ObservationSchedule:
    times = ki_times(market)
    return schedule(times, [level] * len(times))


def barrier_config(contract: Contract, market: Market, *, ko_rate=None) -> BarrierConfig:
    kos = ko_schedule(contract.ko_barrier, market)
    levels = [r.barrier for r in kos.records]
    kwargs: dict = dict(ko_barrier=levels, ko_rate=contract.coupon if ko_rate is None else ko_rate,
                  ko_observation_type=ObservationType.DISCRETE, ko_observation_schedule=kos)
    if contract.ki_barrier is not None:
        kwargs.update(ki_barrier=contract.ki_barrier, ki_observation_type=ObservationType.DISCRETE,
                      ki_observation_schedule=ki_schedule(contract.ki_barrier, market))
    return BarrierConfig(**kwargs)


def payoff_config(contract: Contract) -> PayoffConfig:
    if contract.floor is None:
        return PayoffConfig(rebate_rate=contract.rebate, include_principal=True,
                            participation_rate=contract.participation)
    return PayoffConfig(rebate_rate=contract.rebate, include_principal=True, participation_rate=contract.participation,
                        protection_type=ProtectionType.PARTIAL, protection_rate=contract.floor)


def ki_termination(contract: Contract, market: Market):
    """The reference ``ki_termination`` kind: the snowball's terms, the knock-in settles the note."""
    from quantark.asset.equity.product.option import KnockInTerminationSnowballOption

    return KnockInTerminationSnowballOption(
        initial_price=S0, strike=contract.strike, maturity=float(market.years),
        barrier_config=barrier_config(contract, market), payoff_config=payoff_config(contract),
        accrual_config=AccrualConfig())


def ko_reset_trigger(contract: Contract, market: Market, **overrides):
    """The reference ``conditional`` kind as a knock-out-reset snowball with a separate reset trigger.

    Schedule 1 is the snowball's (knock-out level and coupon); schedule 2 is the conditional knock-out level and coupon
    on the same dates, in force from the trigger observation (the knock-in records, every day), that observation
    included. A triggered, never-knocked-in note pays the conditional rebate; ``contract.triggered`` books the note
    already triggered at valuation. ``overrides`` replace any constructor argument (e.g. ``post_barrier_config``,
    ``reset_trigger_barrier=None`` for the plain KO-reset on the same terms)."""
    from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption

    post = ko_schedule(contract.conditional_ko_barrier, market)
    kwargs: dict = dict(
        initial_price=S0, strike=contract.strike, maturity=float(market.years),
        barrier_config=barrier_config(contract, market),
        post_barrier_config=BarrierConfig(ko_barrier=[r.barrier for r in post.records],
                                          ko_rate=contract.conditional_coupon,
                                          ko_observation_type=ObservationType.DISCRETE, ko_observation_schedule=post),
        payoff_config=payoff_config(contract), accrual_config=AccrualConfig(),
        reset_trigger_barrier=contract.trigger, post_trigger_rebate_rate=contract.conditional_rebate,
        triggered_at_valuation=contract.triggered)
    kwargs.update(overrides)
    return KnockOutResetSnowballOption(**kwargs)


def snowball(contract: Contract, market: Market) -> SnowballOption:
    """The reference ``snowball`` kind: annualized coupon and rebate, principal included."""
    return SnowballOption(initial_price=S0, strike=contract.strike, maturity=float(market.years),
                          barrier_config=barrier_config(contract, market),
                          payoff_config=payoff_config(contract), accrual_config=AccrualConfig())
