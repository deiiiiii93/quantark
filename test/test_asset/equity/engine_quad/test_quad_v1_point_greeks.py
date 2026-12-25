"""QUAD V1 spot Greeks curve read off the exact first step (``SnowballQuadEngine.calculate_spot_greeks_curve``).

The node gradient of the t=0 surface it replaces was up to 58 hands off next to a discrete knock-in level and 316 next
to a continuous one, on prices good to 1e-4. A hand is 1/2500 of per-unit delta (50m notional, index 100, 200 per
point).
"""
import copy
import pickle
from datetime import datetime, timedelta

import numpy as np
import pytest

from quantark.asset.equity.engine.quad import (
    KITerminationSnowballQuadEngine,
    KITerminationSnowballQuadEngineV2,
    KOResetSnowballQuadEngine,
    KOResetSnowballQuadEngineV2,
    PhoenixQuadEngine,
    PhoenixQuadEngineV2,
    SnowballQuadEngine,
    SnowballQuadEngineV2,
)
from quantark.asset.equity.engine.quad.v1.first_step import GaussianFirstStep
from quantark.asset.equity.param import QuadParams
from quantark.asset.equity.param.quad_v2_params import QuadV2Params
from quantark.asset.equity.product.option.autocallable_package_helpers import (
    create_conditional_snowball,
    create_ki_termination_snowball,
)
from quantark.asset.equity.product.option.phoenix_helpers import create_standard_phoenix
from quantark.asset.equity.product.option.snowball_helpers import create_ko_reset_snowball, create_standard_snowball
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import ObservationType
from quantark.util.enum.option_enums import CouponPayType

HAND = 1.0 / 2500.0
VALUATION = datetime(2026, 1, 2)
DAILY = [(i + 1) / 261.0 for i in range(261)]
FROM_MONTH_3 = [(i + 3) / 12.0 for i in range(10)]
FROM_WEEK_1 = [7 / 365.0] + [(i + 1) / 12.0 for i in range(12)]


def _env(spot=100.0):
    return PricingEnvironment(
        spot_quote=SpotQuote(spot=float(spot)), vol_surface=FlatVolSurface(volatility=0.22),
        rate_curve=FlatRateCurve(rate=0.02), div_yield=FlatDividendYield(div_yield=0.03), valuation_date=VALUATION,
    )


def _snowball(ko_dates=FROM_MONTH_3, continuous=False, reverse=False):
    monitoring = (dict(ki_continuous=True, ki_observation_type=ObservationType.CONTINUOUS) if continuous else
                  dict(ki_continuous=False, ki_observation_type=ObservationType.DISCRETE, ki_observation_dates=DAILY))
    return create_standard_snowball(
        initial_price=100.0, strike=100.0, maturity=1.0, ko_barrier=97.0 if reverse else 103.0, ko_rate=0.10,
        ki_barrier=125.0 if reverse else 75.0, num_observations=len(ko_dates), include_principal=False,
        ko_observation_dates=list(ko_dates), is_reverse=reverse, **monitoring)


def _phoenix(memory=False, continuous=False, pay=CouponPayType.INSTANT):
    monitoring = (dict(ki_continuous=True, ki_observation_type=ObservationType.CONTINUOUS) if continuous else
                  dict(ki_continuous=False, ki_observation_type=ObservationType.DISCRETE, ki_observation_dates=DAILY))
    return create_standard_phoenix(
        initial_price=100.0, strike=100.0, maturity=1.0, ko_barrier=103.0, ko_rate=0.0, ki_barrier=75.0,
        coupon_barrier=80.0, coupon_rate=0.01, num_observations=10, memory_coupon=memory,
        coupon_pay_type=pay, include_principal=False, ko_observation_dates=FROM_MONTH_3, **monitoring)


def _ko_reset():
    return create_ko_reset_snowball(
        initial_price=100.0, strike=100.0, maturity_pre=1.0, maturity_post=1.5, pre_ko_barrier=103.0, pre_ko_rate=0.10,
        post_ko_barrier=95.0, post_ko_rate=0.03, ki_barrier=75.0, pre_lockout=2, ki_observation_dates=DAILY,
        include_principal=False)


def _ki_termination():
    return create_ki_termination_snowball(
        initial_price=100.0, put_strike=100.0, maturity=1.0, ko_barrier=103.0, ko_rate=0.10, rebate_rate=0.10,
        ki_barrier=75.0, ko_observation_dates=FROM_MONTH_3, ki_observation_dates=DAILY)


def _conditional(triggered=False):
    return create_conditional_snowball(
        initial_price=100.0, strike=100.0, maturity=1.0, ko_barrier=103.0, ko_rate=0.10, rebate_rate=0.10,
        ki_barrier=75.0, trigger_barrier=85.0, conditional_ko_barrier=95.0, conditional_coupon=0.04,
        ko_observation_dates=FROM_MONTH_3, ki_observation_dates=DAILY, triggered_at_valuation=triggered)


def _knocked_in(product):
    product._otc_lifecycle_knocked_in = True
    return product


def _aged(product, elapsed=0.7):
    product = copy.deepcopy(product)
    product.time_shift(elapsed, VALUATION + timedelta(days=round(elapsed * 365)), _env())
    return product


#: per state: frozen (multiple of the knock-in level, price, delta) of the Gaussian-transition reference ladder
#: (lobe_remeasure.py, 1001..16001 nodes, 2026-11-29; delta differentiated on the transition density, radius < 0.2 hand)
_GAUSSIAN = {
    ("snowball", 0.0): [(0.97, -27.3699444633, 0.9856459421), (0.995, -25.3546114969, 1.2200811022),
                        (1.0084, -24.0486152401, 1.3595000502), (1.035, -21.2987041163, 1.3692088081)],
    ("snowball", 0.7): [(0.97, -27.2999173071, 0.9927203768), (0.995, -24.9755535706, 2.1505653590),
                        (1.0084, -22.1960107813, 2.9697697631), (1.035, -16.6189390285, 2.7038920576)],
    ("phoenix", 0.0): [(0.97, -27.6190841512, 0.9442179715), (0.995, -25.7672400500, 1.0606588794),
                       (1.0084, -24.6612734419, 1.1298981764), (1.035, -22.3974118879, 1.1245070841)],
    ("phoenix", 0.7): [(0.97, -27.2754906832, 0.9959836771), (0.995, -25.1374941642, 1.6725407083),
                       (1.0084, -23.0964016500, 2.1481492771), (1.035, -19.0307207611, 1.9734436039)],
    ("ko_reset", 0.0): [(0.97, -26.5321390138, 1.0382188007), (0.995, -24.5434498852, 1.0950151968),
                        (1.0084, -23.4247295758, 1.1266813874), (1.035, -21.1718934824, 1.1241275126)],
    ("ko_reset", 0.7): [(0.97, -26.8286076899, 1.0544613445), (0.995, -24.6041775556, 1.6544438894),
                        (1.0084, -22.6262960265, 2.0722327831), (1.035, -18.6766397403, 1.9257436503)],
}
_BUILD = {"snowball": (_snowball, SnowballQuadEngine), "phoenix": (_phoenix, PhoenixQuadEngine),
          "ko_reset": (_ko_reset, KOResetSnowballQuadEngine)}


@pytest.mark.parametrize("name, elapsed", sorted(_GAUSSIAN))
def test_delta_next_to_a_daily_knock_in_matches_the_gaussian_reference(name, elapsed):
    build, engine = _BUILD[name]
    product = _aged(build()) if elapsed else build()
    for multiple, price, delta in _GAUSSIAN[name, elapsed]:
        spot = 75.0 * multiple
        (row,) = engine(QuadParams()).calculate_spot_greeks_curve(product, _env(spot), [spot])
        assert row["price"] == pytest.approx(price, abs=2e-4)
        assert row["delta"] == pytest.approx(delta, abs=1.0 * HAND)


_NEAR_KI = [73.5, 74.8, 75.02, 75.1, 75.3, 76.0, 79.9, 90.0, 100.0, 102.9, 103.5, 110.0]
_NEAR_TRIGGER = [74.8, 75.3, 80.0, 84.5, 84.9, 85.2, 86.0, 95.0, 100.0, 102.5, 103.5]
_NEAR_KI_REVERSE = [90.0, 96.5, 97.2, 100.0, 118.0, 124.0, 124.8, 124.98, 125.3, 127.0]
_AGAINST_V2 = {
    "daily_ki_far": (_snowball, SnowballQuadEngine, SnowballQuadEngineV2, _NEAR_KI),
    "daily_ki_near": (lambda: _snowball(FROM_WEEK_1), SnowballQuadEngine, SnowballQuadEngineV2, _NEAR_KI),
    "daily_ki_aged": (lambda: _aged(_snowball()), SnowballQuadEngine, SnowballQuadEngineV2, _NEAR_KI),
    "continuous_ki_far": (lambda: _snowball(continuous=True), SnowballQuadEngine, SnowballQuadEngineV2, _NEAR_KI),
    "continuous_ki_near": (lambda: _snowball(FROM_WEEK_1, True), SnowballQuadEngine, SnowballQuadEngineV2, _NEAR_KI),
    "reverse_daily": (lambda: _snowball(reverse=True), SnowballQuadEngine, SnowballQuadEngineV2, _NEAR_KI_REVERSE),
    "reverse_continuous": (lambda: _snowball(continuous=True, reverse=True), SnowballQuadEngine, SnowballQuadEngineV2,
                           _NEAR_KI_REVERSE),
    "knocked_in": (lambda: _knocked_in(_snowball()), SnowballQuadEngine, SnowballQuadEngineV2, _NEAR_KI),
    "phoenix": (_phoenix, PhoenixQuadEngine, PhoenixQuadEngineV2, _NEAR_KI),
    "phoenix_memory": (lambda: _phoenix(memory=True), PhoenixQuadEngine, PhoenixQuadEngineV2, _NEAR_KI),
    "phoenix_continuous": (lambda: _phoenix(continuous=True), PhoenixQuadEngine, PhoenixQuadEngineV2, _NEAR_KI),
    "phoenix_expiry": (lambda: _phoenix(pay=CouponPayType.EXPIRY), PhoenixQuadEngine, PhoenixQuadEngineV2, _NEAR_KI),
    "ko_reset_triggered": (lambda: _conditional(True), KOResetSnowballQuadEngine, KOResetSnowballQuadEngineV2,
                           _NEAR_TRIGGER),
    "ko_reset_trigger": (_conditional, KOResetSnowballQuadEngine, KOResetSnowballQuadEngineV2, _NEAR_TRIGGER),
    "ko_reset": (_ko_reset, KOResetSnowballQuadEngine, KOResetSnowballQuadEngineV2, _NEAR_KI),
    "ki_termination": (_ki_termination, KITerminationSnowballQuadEngine, KITerminationSnowballQuadEngineV2, _NEAR_KI),
}


def _v2(engine):
    # the KO-reset helper's two schedules differ by one ulp on their common dates
    return engine(QuadV2Params(event_time_tolerance=1e-12) if engine is KOResetSnowballQuadEngineV2 else QuadV2Params())


@pytest.mark.parametrize("case", sorted(_AGAINST_V2))
def test_one_curve_matches_quad_v2_at_every_level(case):
    build, engine, engine_v2, levels = _AGAINST_V2[case]
    rows = engine(QuadParams()).calculate_spot_greeks_curve(build(), _env(), levels)
    reference = _v2(engine_v2).calculate_spot_greeks_curve(build(), _env(), levels)
    assert {row["calculation_mode"] for row in rows} == {"engine_grid"}
    for row, ref in zip(rows, reference, strict=True):
        assert row["spot"] == ref["spot"]
        assert row["price"] == pytest.approx(ref["price"], abs=5e-4), row["spot"]
        assert row["delta"] == pytest.approx(ref["delta"], abs=1.0 * HAND), row["spot"]
        assert row["gamma"] == pytest.approx(ref["gamma"], abs=1e-3), row["spot"]


@pytest.mark.parametrize("touch", [None, (np.log(0.97), False), (np.log(1.04), True)])
@pytest.mark.parametrize("std", [0.002, 0.03])
def test_centre_derivatives_match_central_differences(touch, std):
    """V', V'' of the quadrature in its centre, the bridge's touch probability included."""
    grid = np.linspace(-1.0, 1.0, 401)
    centres = np.array([-0.02, 0.0, 0.013])
    step = 1e-3 * std

    def quadrature(shift):
        return GaussianFirstStep(grid, grid[1] - grid[0], mean=0.1 * std, std=std, disc=0.99, centres=centres + shift,
                                 breakpoints=[0.01], touch=touch, kinks=() if touch is None else (touch[0],))

    def states(fs):
        return np.where(fs.y > 0.01, 1.0 + fs.y, np.cos(3.0 * fs.y)), np.exp(fs.y)

    value, first, second = quadrature(0.0).centre_derivatives(*states(quadrature(0.0)))
    up, down = (quadrature(s).expect_bridged(*states(quadrature(s))) for s in (step, -step))
    assert np.allclose(value, quadrature(0.0).expect_bridged(*states(quadrature(0.0))), rtol=1e-13)
    assert np.allclose(first, (up - down) / (2.0 * step), rtol=1e-5, atol=1e-5)
    assert np.allclose(second, (up - 2.0 * value + down) / step ** 2, rtol=1e-4, atol=1e-2)


@pytest.mark.parametrize("case", ["daily_ki_far", "continuous_ki_near", "phoenix_memory", "ko_reset", "ki_termination"])
def test_the_curve_leaves_the_price_and_the_engine_alone(case):
    build, engine, _, _ = _AGAINST_V2[case]
    product, env = build(), _env()
    fresh = engine(QuadParams()).price(product, env)
    used = engine(QuadParams())
    (row,) = used.calculate_spot_greeks_curve(product, env, [100.0])
    exact = used._last_first_step is not None
    assert row["price"] == pytest.approx(fresh, abs=1e-12 * abs(fresh) + 1e-13 if exact else 1e-4)
    assert used.price(product, env) == fresh
    clone = pickle.loads(pickle.dumps(copy.copy(used)))
    assert clone.price(product, env) == fresh
    # another contract on the same engine: nothing of the first solve is read again
    other = _aged(build())
    assert used.calculate_spot_greeks_curve(other, env, [76.0]) == engine(QuadParams()).calculate_spot_greeks_curve(
        other, env, [76.0])


def test_auto_converge_reads_the_accepted_grid():
    params = QuadParams(auto_converge=True)
    product, env = _snowball(FROM_WEEK_1), _env(75.63)
    (row,) = SnowballQuadEngine(params).calculate_spot_greeks_curve(product, env, [75.63])
    (ref,) = SnowballQuadEngineV2(QuadV2Params()).calculate_spot_greeks_curve(product, env, [75.63])
    # the curve's quadrature has fewer centres than the price's, so other end pieces: equal to its own accuracy
    assert row["price"] == pytest.approx(SnowballQuadEngine(params).price(product, env), rel=1e-9)
    assert row["delta"] == pytest.approx(ref["delta"], abs=1.0 * HAND)
    assert row["gamma"] == pytest.approx(ref["gamma"], abs=1e-3)


def _dated(ko_dates, ki_dates, maturity):
    return create_standard_snowball(
        initial_price=100.0, strike=100.0, maturity=maturity, ko_barrier=103.0, ko_rate=0.10, ki_barrier=75.0,
        num_observations=len(ko_dates), include_principal=False, ko_observation_dates=list(ko_dates),
        ki_continuous=False, ki_observation_type=ObservationType.DISCRETE, ki_observation_dates=list(ki_dates))


_DAY = 1.0 / 365.0
_FAR_FROM_SPOT = {
    # the base spot cannot reach the first knock-out within the engine's tail envelope; the levels next to it can
    "ko_tomorrow_spot_90": (lambda: _dated([_DAY, 0.5, 1.0], [_DAY * k for k in range(1, 366)], 1.0), 90.0,
                            [75.1, 90.0, 102.0, 102.9, 103.2, 106.0]),
    "ko_in_an_hour_spot_100": (lambda: _dated([_DAY / 24.0, 0.5, 1.0], [_DAY * k for k in range(1, 366)], 1.0), 100.0,
                               [100.0, 102.7, 102.95, 103.05, 104.0]),
    # a short life: the base lattice ends near the knock-in level, or before it
    "seven_days_left": (lambda: _dated([7 * _DAY], [_DAY * k for k in range(1, 8)], 7 * _DAY), 100.0,
                        [60.0, 73.5, 75.1, 76.0, 100.0, 103.2, 140.0]),
    "four_days_left": (lambda: _dated([4 * _DAY], [_DAY * k for k in range(1, 5)], 4 * _DAY), 100.0,
                       [60.0, 73.5, 75.1, 76.0, 100.0, 103.2, 140.0]),
}


@pytest.mark.parametrize("case", sorted(_FAR_FROM_SPOT))
def test_levels_far_from_the_base_spot_match_quad_v2(case):
    build, spot, levels = _FAR_FROM_SPOT[case]
    engine = SnowballQuadEngine(QuadParams())
    rows = engine.calculate_spot_greeks_curve(build(), _env(spot), levels)
    reference = SnowballQuadEngineV2(QuadV2Params()).calculate_spot_greeks_curve(build(), _env(spot), levels)
    for row, ref in zip(rows, reference, strict=True):
        assert row["price"] == pytest.approx(ref["price"], abs=5e-4), row["spot"]
        assert row["delta"] == pytest.approx(ref["delta"], abs=1.0 * HAND), row["spot"]
        assert row["gamma"] == pytest.approx(ref["gamma"], abs=2e-3), row["spot"]
    at_spot = next(row for row in rows if row["spot"] == spot)
    price = SnowballQuadEngine(QuadParams()).price(build(), _env(spot))
    assert at_spot["price"] == pytest.approx(price, rel=1e-9)
    assert engine.price(build(), _env(spot)) == price


_FAR_OTHER_FAMILIES = {
    "phoenix": (_phoenix, PhoenixQuadEngine, PhoenixQuadEngineV2),
    "phoenix_continuous": (lambda: _phoenix(continuous=True), PhoenixQuadEngine, PhoenixQuadEngineV2),
    "ko_reset": (_ko_reset, KOResetSnowballQuadEngine, KOResetSnowballQuadEngineV2),
    "ki_termination": (_ki_termination, KITerminationSnowballQuadEngine, KITerminationSnowballQuadEngineV2),
    "reverse": (lambda: _snowball(reverse=True), SnowballQuadEngine, SnowballQuadEngineV2),
}


@pytest.mark.parametrize("family", sorted(_FAR_OTHER_FAMILIES))
def test_other_families_far_from_the_base_spot_match_quad_v2(family):
    """Six days of life left, levels across both barriers and beyond the base spot's own lattice."""
    build, engine, engine_v2 = _FAR_OTHER_FAMILIES[family]
    product = _aged(build(), elapsed=1.0 - 6 / 365.0)
    levels = [70.0, 96.5, 97.3, 110.0, 124.8, 125.2, 140.0] if family == "reverse" else [
        60.0, 73.5, 74.9, 75.1, 76.0, 90.0, 102.9, 103.2, 140.0]
    rows = engine(QuadParams()).calculate_spot_greeks_curve(product, _env(100.0), levels)
    reference = _v2(engine_v2).calculate_spot_greeks_curve(product, _env(100.0), levels)
    for row, ref in zip(rows, reference, strict=True):
        assert row["price"] == pytest.approx(ref["price"], abs=5e-4), row["spot"]
        assert row["delta"] == pytest.approx(ref["delta"], abs=1.0 * HAND), row["spot"]
