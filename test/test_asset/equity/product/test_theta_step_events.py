"""``theta_step_events``: the discrete contract records in a theta step's window (t0, t1] (spec 2026-12-10 D7).

Per family: a record in the window (or landing on t1) is reported with its label; one ON t0 and one after t1 are not;
knock-in observations and continuous monitoring never are.
"""

from datetime import datetime, timedelta

import pytest

from quantark.asset.equity.product.option import (
    AsianObservationRecord,
    AsianOption,
    BarrierOption,
    CashOrNothingDigitalOption,
    DoubleBarrierOption,
    DoubleOneTouchOption,
    EuropeanVanillaOption,
    KnockOutResetSnowballOption,
    ObservationRecord,
    ObservationSchedule,
    OneTouchOption,
    PhoenixOption,
    SnowballOption,
)
from quantark.asset.equity.product.option.accumulator_option import AccumulatorOption
from quantark.asset.equity.product.option.double_sharkfin_option import DoubleSharkfinOption
from quantark.asset.equity.product.option.phoenix_config import CouponBarrierConfig
from quantark.asset.equity.product.option.range_accrual_config import (
    RangeAccrualConfig,
    RangeAccrualObservationRecord,
)
from quantark.asset.equity.product.option.range_accrual_option import RangeAccrualOption
from quantark.asset.equity.product.option.single_sharkfin_option import SingleSharkfinOption
from quantark.asset.equity.product.option.snowball_config import BarrierConfig, PayoffConfig
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import (
    BarrierDirection,
    BarrierType,
    DoubleBarrierType,
    ObservationType,
    OptionType,
    PostKOScheduleMode,
    TouchType,
)
from dcn_fixtures import DCN_A, make_dcn

T0 = datetime(2024, 1, 2)
DAY = 1.0 / 365.0
MONTHLY = [i / 12 for i in range(1, 13)]
QUARTERLY = [0.25, 0.5, 0.75, 1.0]


def _env(valuation_date: datetime = T0) -> PricingEnvironment:
    return PricingEnvironment(
        spot_quote=SpotQuote(spot=100.0),
        vol_surface=FlatVolSurface(volatility=0.2),
        rate_curve=FlatRateCurve(rate=0.03),
        div_yield=FlatDividendYield(div_yield=0.02),
        valuation_date=valuation_date,
    )


def _numeric_step(product, time_bump: float, env=None):
    """A numeric-clock step of ``time_bump`` years (bumped date by whole days, irrelevant to numeric records)."""
    env = env or _env()
    return product.theta_step_events(env, time_bump, env.valuation_date + timedelta(days=round(time_bump * 365)))


def _dated_step(product, days: int, valuation_date: datetime = T0):
    """A date-clock step of ``days`` calendar days from ``valuation_date``."""
    env = _env(valuation_date)
    return product.theta_step_events(env, days * DAY, valuation_date + timedelta(days=days))


def _aged(product, time_bump: float):
    """``product`` aged by ``time_bump`` with the record landing on the bumped instant kept at time 0."""
    product.time_shift(time_bump, T0 + timedelta(days=round(time_bump * 365)), _env(), keep_landing=True)
    return product


# --------------------------------------------------------------------------------------------------------------------
# Base product and families without discrete records
# --------------------------------------------------------------------------------------------------------------------
def test_base_default_is_empty():
    vanilla = EuropeanVanillaOption(strike=100.0, maturity=1.0, option_type=OptionType.CALL)
    assert vanilla.theta_step_events(_env(), DAY, T0 + timedelta(days=1)) == ()
    assert _numeric_step(vanilla, 1.0) == ()


def test_digital_has_no_events():
    digital = CashOrNothingDigitalOption(strike=100.0, maturity=1.0, option_type=OptionType.CALL, payout=1.0)
    assert _numeric_step(digital, 0.5) == ()


# --------------------------------------------------------------------------------------------------------------------
# Shared window helper
# --------------------------------------------------------------------------------------------------------------------
class TestScheduleWindow:
    def test_numeric_records_in_window(self):
        schedule = ObservationSchedule(records=[ObservationRecord(observation_time=t) for t in (0.0, 0.1, 0.2, 0.3)])
        env = _env()
        hits = schedule.records_in_step(env, 0.2, T0 + timedelta(days=73))
        assert [r.observation_time for r in hits] == [0.1, 0.2]

    def test_numeric_landing_within_zero_tolerance(self):
        schedule = ObservationSchedule(records=[ObservationRecord(observation_time=0.2 + 1e-13)])
        assert len(schedule.records_in_step(_env(), 0.2, T0)) == 1
        schedule = ObservationSchedule(records=[ObservationRecord(observation_time=0.2 + 1e-6)])
        assert schedule.records_in_step(_env(), 0.2, T0) == []

    def test_dated_records_by_calendar_day(self):
        dates = [T0, T0 + timedelta(days=1, hours=15), T0 + timedelta(days=3), T0 + timedelta(days=4)]
        schedule = ObservationSchedule(records=[ObservationRecord(observation_date=d) for d in dates])
        hits = schedule.records_in_step(_env(), 3 * DAY, T0 + timedelta(days=3))
        assert [r.observation_date for r in hits] == dates[1:3]


# --------------------------------------------------------------------------------------------------------------------
# Autocallables
# --------------------------------------------------------------------------------------------------------------------
def _snowball(*, ko_type=ObservationType.DISCRETE, ki_daily=True, ki_continuous=False) -> SnowballOption:
    ki_dates = [i / 252 for i in range(1, 253)] if ki_daily and not ki_continuous else None
    cfg = BarrierConfig(
        ko_barrier=103.0,
        ko_rate=0.15,
        ko_observation_type=ko_type,
        ko_observation_dates=list(MONTHLY),
        ki_barrier=75.0 if (ki_daily or ki_continuous) else None,
        ki_observation_type=ObservationType.CONTINUOUS if ki_continuous else ObservationType.DISCRETE,
        ki_observation_dates=ki_dates,
        ki_continuous=ki_continuous,
    )
    return SnowballOption(initial_price=100.0, strike=100.0, barrier_config=cfg, maturity=1.0)


class TestSnowballNumeric:
    def test_ko_landing_on_t1(self):
        assert _numeric_step(_snowball(), 1 / 12) == ("ko_observation",)

    def test_ko_inside_window(self):
        assert _numeric_step(_snowball(), 1 / 12 + 5 * DAY) == ("ko_observation",)

    def test_ko_after_t1_not_reported_and_ki_ignored(self):
        # the window holds ~20 daily knock-in observations but no knock-out
        assert _numeric_step(_snowball(), 1 / 12 - 1e-6) == ()

    def test_ko_on_t0_not_reported(self):
        aged = _aged(_snowball(), 1 / 12)
        assert aged.barrier_config.ko_observation_schedule.records[0].observation_time == 0.0
        assert _numeric_step(aged, DAY) == ()

    def test_continuous_ko_not_reported(self):
        assert _numeric_step(_snowball(ko_type=ObservationType.CONTINUOUS, ki_daily=False), 1 / 12) == ()

    def test_continuous_ki_not_reported(self):
        assert _numeric_step(_snowball(ki_continuous=True), DAY) == ()

    def test_settlement_in_window_is_a_payment(self):
        records = [ObservationRecord(observation_time=t, settlement_time=t + 3 * DAY) for t in MONTHLY]
        cfg = BarrierConfig(
            ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
            ko_observation_schedule=ObservationSchedule(records=records),
        )
        product = SnowballOption(initial_price=100.0, strike=100.0, barrier_config=cfg, maturity=1.0)
        assert _numeric_step(product, 1 / 12 + 3 * DAY) == ("ko_observation", "payment")
        aged = _aged(product, 1 / 12)  # the knock-out ON t0 settles inside the next step
        assert _numeric_step(aged, 3 * DAY) == ("payment",)
        assert _numeric_step(aged, 2 * DAY) == ()


def _dated_snowball() -> SnowballOption:
    ko_dates = [T0 + timedelta(days=30 * i) for i in range(1, 13)]
    ki_dates = [T0 + timedelta(days=i) for i in range(1, 361)]
    return SnowballOption(
        initial_price=100.0, strike=100.0, initial_date=T0, exercise_date=ko_dates[-1],
        barrier_config=BarrierConfig(
            ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
            ko_observation_schedule=ObservationSchedule(
                records=[ObservationRecord(observation_date=d, barrier=103.0) for d in ko_dates]),
            ki_barrier=75.0, ki_observation_type=ObservationType.DISCRETE,
            ki_observation_schedule=ObservationSchedule(
                records=[ObservationRecord(observation_date=d, barrier=75.0) for d in ki_dates]),
        ),
        payoff_config=PayoffConfig(rebate_rate=0.15, include_principal=False),
    )


class TestSnowballDated:
    def test_ko_date_landing_on_bumped_date(self):
        assert _dated_step(_dated_snowball(), 30) == ("ko_observation",)

    def test_ko_date_after_bumped_date_and_daily_ki_ignored(self):
        assert _dated_step(_dated_snowball(), 29) == ()

    def test_ko_date_on_valuation_date_not_reported(self):
        assert _dated_step(_dated_snowball(), 1, valuation_date=T0 + timedelta(days=30)) == ()
        assert _dated_step(_dated_snowball(), 30, valuation_date=T0 + timedelta(days=30)) == ("ko_observation",)


def _phoenix(ki_continuous=True) -> PhoenixOption:
    cfg = BarrierConfig(
        ko_barrier=105.0, ko_rate=0.0, ko_observation_type=ObservationType.DISCRETE,
        ko_observation_dates=list(QUARTERLY), ki_barrier=70.0,
        ki_observation_type=ObservationType.CONTINUOUS if ki_continuous else ObservationType.DISCRETE,
        ki_observation_dates=None if ki_continuous else [i / 252 for i in range(1, 253)],
        ki_continuous=ki_continuous,
    )
    coupon = CouponBarrierConfig(coupon_barrier=80.0, coupon_rate=0.02)
    return PhoenixOption(initial_price=100.0, strike=100.0, barrier_config=cfg, coupon_config=coupon, maturity=1.0)


class TestPhoenix:
    def test_observation_is_ko_and_coupon(self):
        assert _numeric_step(_phoenix(), 0.25) == ("ko_observation", "coupon_observation")

    def test_outside_window_and_ki(self):
        assert _numeric_step(_phoenix(ki_continuous=False), 0.25 - 1e-6) == ()
        assert _numeric_step(_phoenix(), 0.2) == ()

    def test_on_t0_not_reported(self):
        assert _numeric_step(_aged(_phoenix(), 0.25), DAY) == ()


def _ko_reset(mode=PostKOScheduleMode.ABSOLUTE) -> KnockOutResetSnowballOption:
    pre = BarrierConfig(
        ko_barrier=104.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
        ko_observation_dates=[0.5, 1.0], ki_barrier=75.0, ki_observation_type=ObservationType.DISCRETE,
        ki_observation_dates=[i / 252 for i in range(1, 253)],
    )
    post_dates = [0.3, 0.6, 1.0] if mode == PostKOScheduleMode.ABSOLUTE else [0.2, 1.0]
    post = BarrierConfig(
        ko_barrier=97.0, ko_rate=0.03, ko_observation_type=ObservationType.DISCRETE,
        ko_observation_dates=post_dates,
    )
    return KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, barrier_config=pre, post_barrier_config=post,
        maturity=2.0 if mode == PostKOScheduleMode.REBASED else 1.0, post_ko_mode=mode,
    )


class TestKOResetSnowball:
    def test_pre_schedule_ko(self):
        assert _numeric_step(_ko_reset(), 0.5) == ("ko_observation",)

    def test_absolute_post_schedule_ko(self):
        assert _numeric_step(_ko_reset(), 0.3) == ("ko_observation",)

    def test_quiet_step_with_knock_ins(self):
        assert _numeric_step(_ko_reset(), 0.29) == ()

    def test_rebased_post_offsets_are_not_times(self):
        assert _numeric_step(_ko_reset(PostKOScheduleMode.REBASED), 0.2) == ()


# --------------------------------------------------------------------------------------------------------------------
# Barrier family
# --------------------------------------------------------------------------------------------------------------------
def _barrier(barrier_type, observation_type=ObservationType.DISCRETE) -> BarrierOption:
    up = barrier_type in (BarrierType.UP_IN, BarrierType.UP_OUT)
    return BarrierOption(
        strike=100.0, option_type=OptionType.CALL, barrier=120.0 if up else 80.0, barrier_type=barrier_type,
        maturity=1.0, observation_type=observation_type,
        observation_dates=list(QUARTERLY) if observation_type == ObservationType.DISCRETE else None,
    )


class TestBarrier:
    @pytest.mark.parametrize("barrier_type", [BarrierType.UP_OUT, BarrierType.DOWN_OUT])
    def test_knock_out_observation(self, barrier_type):
        assert _numeric_step(_barrier(barrier_type), 0.25) == ("barrier_observation",)
        assert _numeric_step(_barrier(barrier_type), 0.25 - 1e-6) == ()
        assert _numeric_step(_aged(_barrier(barrier_type), 0.25), DAY) == ()

    @pytest.mark.parametrize("barrier_type", [BarrierType.UP_IN, BarrierType.DOWN_IN])
    def test_knock_in_observation_not_reported(self, barrier_type):
        assert _numeric_step(_barrier(barrier_type), 0.25) == ()

    def test_continuous_not_reported(self):
        assert _numeric_step(_barrier(BarrierType.UP_OUT, ObservationType.CONTINUOUS), 0.25) == ()

    def test_dated_knock_out(self):
        dates = [T0 + timedelta(days=91 * i) for i in range(1, 5)]
        product = BarrierOption(
            strike=100.0, option_type=OptionType.CALL, barrier=120.0, barrier_type=BarrierType.UP_OUT,
            exercise_date=dates[-1], observation_type=ObservationType.DISCRETE,
            observation_schedule=ObservationSchedule(records=[ObservationRecord(observation_date=d) for d in dates]),
        )
        assert _dated_step(product, 91) == ("barrier_observation",)
        assert _dated_step(product, 90) == ()
        assert _dated_step(product, 1, valuation_date=dates[0]) == ()


def _double_barrier(barrier_type, observation_type=ObservationType.DISCRETE) -> DoubleBarrierOption:
    return DoubleBarrierOption(
        strike=100.0, option_type=OptionType.CALL, upper_barrier=120.0, lower_barrier=80.0,
        barrier_type=barrier_type, maturity=1.0, observation_type=observation_type,
        observation_dates=list(QUARTERLY) if observation_type == ObservationType.DISCRETE else None,
    )


class TestDoubleBarrier:
    def test_knock_out(self):
        assert _numeric_step(_double_barrier(DoubleBarrierType.KNOCK_OUT), 0.25) == ("barrier_observation",)
        assert _numeric_step(_double_barrier(DoubleBarrierType.KNOCK_OUT), 0.2) == ()
        assert _numeric_step(_aged(_double_barrier(DoubleBarrierType.KNOCK_OUT), 0.25), DAY) == ()

    def test_knock_in_and_continuous(self):
        assert _numeric_step(_double_barrier(DoubleBarrierType.KNOCK_IN), 0.25) == ()
        product = _double_barrier(DoubleBarrierType.KNOCK_OUT, ObservationType.CONTINUOUS)
        assert _numeric_step(product, 0.25) == ()


class TestSharkfins:
    @staticmethod
    def _single(observation_type):
        return SingleSharkfinOption(
            strike=100.0, option_type=OptionType.CALL, barrier=120.0, maturity=1.0,
            observation_type=observation_type,
            observation_dates=list(QUARTERLY) if observation_type == ObservationType.DISCRETE else None,
        )

    @staticmethod
    def _double(observation_type):
        return DoubleSharkfinOption(
            strike=100.0, option_type=OptionType.CALL, upper_barrier=120.0, lower_barrier=80.0, maturity=1.0,
            observation_type=observation_type,
            observation_dates=list(QUARTERLY) if observation_type == ObservationType.DISCRETE else None,
        )

    @pytest.mark.parametrize("build", ["_single", "_double"])
    def test_discrete(self, build):
        make = getattr(self, build)
        assert _numeric_step(make(ObservationType.DISCRETE), 0.25) == ("barrier_observation",)
        assert _numeric_step(make(ObservationType.DISCRETE), 0.2) == ()
        assert _numeric_step(_aged(make(ObservationType.DISCRETE), 0.25), DAY) == ()

    @pytest.mark.parametrize("build", ["_single", "_double"])
    @pytest.mark.parametrize("observation_type", [ObservationType.CONTINUOUS, ObservationType.EXPIRY])
    def test_continuous_and_expiry(self, build, observation_type):
        assert _numeric_step(getattr(self, build)(observation_type), 0.25) == ()


class TestTouches:
    @pytest.mark.parametrize("touch_type", [TouchType.ONE_TOUCH, TouchType.NO_TOUCH])
    def test_one_touch(self, touch_type):
        def make(observation_type=ObservationType.DISCRETE):
            return OneTouchOption(
                barrier=120.0, barrier_direction=BarrierDirection.UP, maturity=1.0, touch_type=touch_type,
                observation_type=observation_type,
                observation_dates=list(QUARTERLY) if observation_type == ObservationType.DISCRETE else None,
            )

        assert _numeric_step(make(), 0.25) == ("barrier_observation",)
        assert _numeric_step(make(), 0.2) == ()
        assert _numeric_step(_aged(make(), 0.25), DAY) == ()
        assert _numeric_step(make(ObservationType.CONTINUOUS), 0.25) == ()

    @pytest.mark.parametrize("touch_type", [TouchType.DOUBLE_ONE_TOUCH, TouchType.DOUBLE_NO_TOUCH])
    def test_double_one_touch(self, touch_type):
        def make(observation_type=ObservationType.DISCRETE):
            return DoubleOneTouchOption(
                upper_barrier=120.0, lower_barrier=80.0, maturity=1.0, touch_type=touch_type,
                observation_type=observation_type,
                observation_dates=list(QUARTERLY) if observation_type == ObservationType.DISCRETE else None,
            )

        assert _numeric_step(make(), 0.25) == ("barrier_observation",)
        assert _numeric_step(make(), 0.2) == ()
        assert _numeric_step(_aged(make(), 0.25), DAY) == ()
        assert _numeric_step(make(ObservationType.CONTINUOUS), 0.25) == ()


# --------------------------------------------------------------------------------------------------------------------
# Fixing products
# --------------------------------------------------------------------------------------------------------------------
def _accumulator() -> AccumulatorOption:
    return AccumulatorOption(
        strike=95.0, knock_out_barrier=105.0, initial_price=100.0, daily_share_accumulation=1.0,
        maturity=0.25, observation_dates=[i / 252 for i in range(1, 64)],
    )


class TestAccumulator:
    def test_daily_fixing_every_step(self):
        assert _numeric_step(_accumulator(), 1 / 252) == ("ko_observation", "accrual_fixing")
        assert _numeric_step(_accumulator(), 1 / 252 - 1e-6) == ()
        assert _numeric_step(_aged(_accumulator(), 1 / 252), 0.5 / 252) == ()


class TestAsian:
    def test_legacy_times(self):
        product = AsianOption(strike=100.0, maturity=1.0, observation_times=list(QUARTERLY))
        assert _numeric_step(product, 0.25) == ("averaging_fixing",)
        assert _numeric_step(product, 0.2) == ()

    def test_uniform_schedule(self):
        product = AsianOption(strike=100.0, maturity=1.0, num_observations=4)
        assert _numeric_step(product, 0.25) == ("averaging_fixing",)
        assert _numeric_step(product, 0.2) == ()

    def test_continuous_averaging_not_reported(self):
        product = AsianOption(strike=100.0, maturity=1.0, num_observations=None)
        assert _numeric_step(product, 0.25) == ()

    def test_records_numeric_and_on_t0(self):
        records = [AsianObservationRecord(observation_time=t) for t in (0.0, 0.25, 0.5)]
        product = AsianOption(strike=100.0, maturity=0.5, observation_records=records)
        assert _numeric_step(product, 0.25) == ("averaging_fixing",)
        assert _numeric_step(product, 0.1) == ()

    def test_dated_records(self):
        dates = [T0 + timedelta(days=30 * i) for i in range(1, 4)]
        records = [AsianObservationRecord(observation_date=d) for d in dates]
        product = AsianOption(strike=100.0, exercise_date=dates[-1], observation_records=records)
        assert _dated_step(product, 30) == ("averaging_fixing",)
        assert _dated_step(product, 29) == ()
        assert _dated_step(product, 1, valuation_date=dates[0]) == ()


class TestRangeAccrual:
    CONFIG = RangeAccrualConfig(upper_barrier=110.0, lower_barrier=90.0)

    def test_numeric_times(self):
        product = RangeAccrualOption(
            initial_price=100.0, range_config=self.CONFIG, maturity=1.0, observation_times=list(QUARTERLY)
        )
        assert _numeric_step(product, 0.25) == ("accrual_fixing",)
        assert _numeric_step(product, 0.2) == ()

    def test_dated_records(self):
        dates = [T0 + timedelta(days=30 * i) for i in range(1, 4)]
        records = [RangeAccrualObservationRecord(observation_date=d) for d in dates]
        product = RangeAccrualOption(
            initial_price=100.0, range_config=self.CONFIG, exercise_date=dates[-1], observation_records=records
        )
        assert _dated_step(product, 30) == ("accrual_fixing",)
        assert _dated_step(product, 29) == ()
        assert _dated_step(product, 1, valuation_date=dates[0]) == ()


class TestDCN:
    def test_monthly_rows_and_payments(self):
        product = make_dcn(DCN_A)
        first = product.schedule.monthly[0]
        assert first.is_coupon_obs and first.is_ko_obs
        start = DCN_A["valuation_date"]
        to_first = (first.observation_date - start).days
        assert _dated_step(product, to_first, valuation_date=start) == ("ko_observation", "coupon_observation")
        # a step over daily knock-in dates only
        assert _dated_step(product, to_first - 1, valuation_date=start) == ()
        # the first row ON t0: not reported, its payment inside the step is
        to_pay = (first.coupon_payment_date - first.observation_date).days
        assert to_pay > 0
        assert _dated_step(product, to_pay, valuation_date=first.observation_date) == ("payment",)
        assert _dated_step(product, to_pay - 1, valuation_date=first.observation_date) == ()


def test_window_bounds_use_the_zero_tolerance_at_t0():
    """A record a rounding error away from t0 is ON t0 (CLAUDE.md numerical rule, CP1 review)."""
    from quantark.asset.equity.product.option.observation_schedule import (
        in_theta_step,
        observed_not_before_valuation,
    )

    env = PricingEnvironment(
        spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(0.2), rate_curve=FlatRateCurve(0.03),
        div_yield=FlatDividendYield(0.02), valuation_date=datetime(2026, 12, 9),
    )
    tau = 1.0 / 365.0
    assert not in_theta_step(env, tau, None, time=1e-17)
    assert in_theta_step(env, tau, None, time=tau)
    assert observed_not_before_valuation(env, time=-1e-17)
    assert not observed_not_before_valuation(env, time=-1e-3)
