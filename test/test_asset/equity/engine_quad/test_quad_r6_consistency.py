"""QUAD V1 R6 consistency items closed in 0.18.0.

* Phoenix price honours ``KnockInMonitoringMode.BGK_APPROXIMATION`` as Snowball does; price and statistics build one
  lattice from the BGK-shifted barrier, so the statistics reconcile with the price.
* KO-reset's cash-leg fold refusal reads ``_auto_converges()`` (KO-reset never runs the ladder).
* KO-reset sizes its lattice on the term vol and runs the knock-out reachability filter as Snowball does.

Every assertion is a same-tree property or A/B comparison (no base literals): the 0.18.0 barrier correction moves V1
numbers after these items land.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.quad.v1.ko_reset import KOResetSnowballQuadEngine
from quantark.asset.equity.engine.quad.v1.phoenix import PhoenixQuadEngine
from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine
from quantark.asset.equity.param import QuadParams
from quantark.asset.equity.product.option import PhoenixOption, SnowballOption
from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption
from quantark.asset.equity.product.option.observation_schedule import ObservationRecord, ObservationSchedule
from quantark.asset.equity.product.option.phoenix_config import CouponBarrierConfig
from quantark.asset.equity.product.option.snowball_config import AccrualConfig, BarrierConfig, PayoffConfig
from quantark.param import ContinuousDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.calendar import DayCountConvention
from quantark.util.enum import CouponPayType, ObservationType
from quantark.util.enum.engine_enums import KnockInMonitoringMode
from quantark.util.enum.option_enums import PostKOScheduleMode
from quantark.util.exceptions import ValidationError

BGK = KnockInMonitoringMode.BGK_APPROXIMATION
MONTHLY = [k / 12 for k in range(3, 13)]
DAILY = [(k + 1) / 252 for k in range(252)]
#: reconciliation and same-lattice identities: round-off of one march
IDENTITY_TOL = 1e-12


def env(spot=100.0, vol=0.22, r=0.03, q=0.01):
    return PricingEnvironment(spot_quote=SpotQuote(spot=spot), vol_surface=FlatVolSurface(volatility=vol),
                              rate_curve=FlatRateCurve(rate=r), div_yield=ContinuousDividendYield(div_yield=q),
                              valuation_date=datetime(2024, 1, 1))


def phoenix(ki_dates=DAILY, ki_barrier=75.0, continuous=False, memory=False):
    if continuous:
        ki = dict(ki_observation_type=ObservationType.CONTINUOUS, ki_continuous=True)
    else:
        ki = dict(ki_observation_type=ObservationType.DISCRETE, ki_observation_dates=list(ki_dates),
                  ki_continuous=False)
    return PhoenixOption(
        initial_price=100.0, strike=100.0, maturity=1.0, contract_multiplier=1.0,
        barrier_config=BarrierConfig(ko_barrier=103.0, ko_rate=0.0, ko_observation_type=ObservationType.DISCRETE,
                                     ko_observation_dates=list(MONTHLY), ki_barrier=ki_barrier, **ki),
        coupon_config=CouponBarrierConfig(coupon_barrier=80.0, coupon_rate=0.01, coupon_pay_type=CouponPayType.INSTANT,
                                          day_count_convention=DayCountConvention.ACT_365, memory_coupon=memory),
        payoff_config=PayoffConfig(rebate_rate=0.0, include_principal=True),
    )


def snowball(ki_dates):
    return SnowballOption(
        initial_price=100.0, strike=100.0, maturity=1.0, contract_multiplier=1.0,
        barrier_config=BarrierConfig(ko_barrier=103.0, ko_rate=0.10, ko_observation_type=ObservationType.DISCRETE,
                                     ko_observation_dates=list(MONTHLY), ki_barrier=75.0,
                                     ki_observation_type=ObservationType.DISCRETE, ki_observation_dates=list(ki_dates),
                                     ki_continuous=False),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=True),
    )


def _schedule(times, level):
    return ObservationSchedule(records=[ObservationRecord(observation_time=float(t), barrier=level) for t in times])


def ko_reset(ko_records=None):
    obs = (0.25, 0.5, 0.75, 1.0)
    return KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, maturity=2.0, contract_multiplier=1.0,
        barrier_config=BarrierConfig(
            ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
            ko_observation_schedule=ko_records or _schedule(obs, 103.0), ki_barrier=80.0,
            ki_observation_type=ObservationType.DISCRETE, ki_observation_schedule=_schedule(obs, 80.0)),
        post_barrier_config=BarrierConfig(
            ko_barrier=95.0, ko_rate=0.03, ko_observation_type=ObservationType.DISCRETE,
            ko_observation_schedule=_schedule((0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0), 95.0)),
        accrual_config=AccrualConfig(is_annualized=True, is_annualized_ki=True, is_annualized_rebate=True),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=True),
        post_ko_mode=PostKOScheduleMode.ABSOLUTE,
    )


# --- Phoenix BGK ------------------------------------------------------------------------------------------------------

def _bgk_level(engine, product, market):
    maturity = product.get_maturity(market)
    vol = market.get_vol(product.strike, maturity)
    return engine._bgk_equivalent_continuous_ki_barrier(
        product, product.resolve_ki_observations(market), market, vol, maturity)


def test_phoenix_bgk_prices_the_continuous_note_at_the_bgk_level():
    market, product = env(), phoenix()
    engine = PhoenixQuadEngine(QuadParams(ki_monitoring_mode=BGK))
    level = _bgk_level(engine, product, market)
    assert level < 75.0                                  # down-in barrier shifted toward the spot side
    twin = phoenix(continuous=True, ki_barrier=level)
    bgk = engine.price(product, market)
    continuous = PhoenixQuadEngine(QuadParams()).price(twin, market)
    assert bgk == pytest.approx(continuous, rel=IDENTITY_TOL, abs=0.0)


def test_phoenix_bgk_differs_from_exact_discrete():
    market, product = env(), phoenix()
    exact = PhoenixQuadEngine(QuadParams()).price(product, market)
    bgk = PhoenixQuadEngine(QuadParams(ki_monitoring_mode=BGK)).price(product, market)
    assert bgk != exact                                  # the mode is no longer ignored by the price
    assert abs(bgk - exact) < 5e-4 * abs(exact)          # and it approximates the daily schedule


def test_phoenix_bgk_statistics_reconcile_with_the_price_on_one_lattice():
    market, product = env(), phoenix()
    engine = PhoenixQuadEngine(QuadParams(ki_monitoring_mode=BGK))
    price = engine.price(product, market)
    price_spot_grid = np.array(engine._last_spot_greeks_grid[0])
    stats = engine.calculate_event_stats(product, market)
    assert stats.pv == price
    assert abs(stats.reconciliation_error) <= IDENTITY_TOL * abs(price)
    stats_grid = engine._last_v1_march.math_utils.grid           # the statistics march's own lattice (log-moneyness)
    assert np.array_equal(market.spot * np.exp(stats_grid), price_spot_grid)


def test_phoenix_bgk_refusals_match_snowball():
    market = env()
    irregular = [(m + 1) / 12.0 for m in range(6)] + [0.5 + (i + 1) / 252.0 for i in range(126)]
    with pytest.raises(ValidationError) as snow:
        SnowballQuadEngine(QuadParams(ki_monitoring_mode=BGK)).price(snowball(irregular), market)
    with pytest.raises(ValidationError) as phx:
        PhoenixQuadEngine(QuadParams(ki_monitoring_mode=BGK)).price(phoenix(ki_dates=irregular), market)
    assert str(phx.value) == str(snow.value)


def test_phoenix_bgk_honours_a_knock_in_observed_at_the_valuation_instant():
    market = env(spot=70.0)
    dates = [0.0] + DAILY
    product = phoenix(ki_dates=dates)
    carried = phoenix(ki_dates=dates)
    carried._otc_lifecycle_knocked_in = True
    engine = PhoenixQuadEngine(QuadParams(ki_monitoring_mode=BGK))
    assert engine.price(product, market) == pytest.approx(engine.price(carried, market), rel=IDENTITY_TOL, abs=0.0)


def test_phoenix_default_mode_is_exact_discrete_and_unchanged_by_the_bgk_route():
    market, product = env(), phoenix()
    assert QuadParams().ki_monitoring_mode is KnockInMonitoringMode.EXACT_DISCRETE
    default = PhoenixQuadEngine(QuadParams()).price(product, market)
    explicit = PhoenixQuadEngine(QuadParams(ki_monitoring_mode=KnockInMonitoringMode.EXACT_DISCRETE)).price(
        product, market)
    assert default == explicit


# --- KO-reset fold refusal --------------------------------------------------------------------------------------------

def test_ko_reset_fold_refusal_ignores_auto_converge():
    engine = KOResetSnowballQuadEngine(QuadParams(auto_converge=True))
    assert engine._auto_converges() is False
    assert engine.fold_drilldown_refusal(ko_reset(), env()) is None


def test_snowball_fold_refusal_still_reads_auto_converge():
    engine = SnowballQuadEngine(QuadParams(auto_converge=True))
    assert engine.fold_drilldown_refusal(snowball(MONTHLY), env()) is not None


# --- KO-reset sizing and reachability ----------------------------------------------------------------------------------

def _term_env():
    from quantark.param.vol.vol_surface import TermStructureVolSurface

    market = env()
    market.vol_surface = TermStructureVolSurface(times=[0.12, 0.29, 0.5, 1.0, 2.0], vols=[0.18, 0.30, 0.22, 0.20, 0.21])
    return market


def test_ko_reset_sizes_its_lattice_on_the_largest_step_vol(monkeypatch):
    market, product = _term_env(), ko_reset()
    engine = KOResetSnowballQuadEngine(QuadParams())
    step_vols = []
    original = engine._term_step_params

    def spy(*args, **kwargs):
        rate_vec, div_vec, vol_vec = original(*args, **kwargs)
        step_vols.append(np.array(vol_vec))
        return rate_vec, div_vec, vol_vec

    monkeypatch.setattr(engine, "_term_step_params", spy)
    engine.price(product, market)
    scalar = market.get_vol(product.strike, product.get_maturity(market))
    assert engine._last_sizing.vol == float(np.max(step_vols[-1]))   # Snowball's rule: the largest step vol
    assert engine._last_sizing.vol > scalar                          # not the scalar vol at maturity


def _with_early_far_record(level):
    """Schedule 1 led by a one-day record whose level ``level`` lies beyond the reach envelope at one day."""
    obs = (0.25, 0.5, 0.75, 1.0)
    records = [ObservationRecord(observation_time=1.0 / 365.0, barrier=level)] + [
        ObservationRecord(observation_time=float(t), barrier=103.0) for t in obs]
    return ko_reset(ObservationSchedule(records=records))


def test_ko_reset_reachability_verdicts_index_schedule_one_then_two():
    market = env()
    engine = KOResetSnowballQuadEngine(QuadParams())
    engine.price(_with_early_far_record(130.0), market)
    assert engine._last_ignored_ko_observation_indices == (0,)
    engine.price(ko_reset(), market)
    assert engine._last_ignored_ko_observation_indices == ()


def test_ko_reset_unreachable_record_has_no_trigger_but_keeps_its_row():
    market = env()
    engine = KOResetSnowballQuadEngine(QuadParams())
    stats = engine.calculate_event_stats(_with_early_far_record(130.0), market)
    assert len(stats.observations.probability) == 4 + 1 + 8   # the suppressed record keeps its (zero) row
    assert stats.observations.probability[0] == 0.0
    assert abs(stats.reconciliation_error) <= IDENTITY_TOL * abs(stats.pv)


def test_ko_reset_two_unreachable_levels_price_identically():
    """Both suppressed: the same lattice, the same events, so the same number (the filter removes the trigger)."""
    market = env()
    engine = KOResetSnowballQuadEngine(QuadParams())
    near = engine.price(_with_early_far_record(130.0), market)
    grid_near = np.array(engine._last_spot_greeks_grid[0])
    far = engine.price(_with_early_far_record(1e300), market)
    assert np.array_equal(np.array(engine._last_spot_greeks_grid[0]), grid_near)
    assert near == far


@pytest.mark.parametrize("route", ["forward", "stacked"])
def test_ko_reset_suppressed_record_with_mass_stays_suppressed_in_the_statistics(route):
    """A reach envelope of 3 sd suppresses a one-day 104 record that carries real mass (P0 ~ 3.3e-4 unfiltered). The
    adjoint pass replays the statistics march's event closures after the call's nested ``price`` solve: they must
    keep their own solve's suppressed set (review 2026-11-30 Critical)."""
    market = env()
    engine = KOResetSnowballQuadEngine(QuadParams(barrier_reach_stddevs=3.0))
    engine._v1_statistics_route = route
    stats = engine.calculate_event_stats(_with_early_far_record(104.0), market)
    assert stats.observations.probability[0] == 0.0
    assert abs(stats.reconciliation_error) <= IDENTITY_TOL * abs(stats.pv)
    unfiltered = KOResetSnowballQuadEngine(QuadParams()).calculate_event_stats(_with_early_far_record(104.0), market)
    assert unfiltered.observations.probability[0] > 1e-4     # the record does carry mass when it is applied


def _step_down():
    times = [2.0 / 365.0, 0.25, 0.5, 0.75, 1.0]
    levels = [110.0, 102.0, 101.0, 100.0, 99.0]
    return ko_reset(ObservationSchedule(records=[ObservationRecord(observation_time=t, barrier=b)
                                                 for t, b in zip(times, levels)]))


@pytest.mark.parametrize("spot", [93.45, 93.50])
def test_ko_reset_alignment_does_not_jump_when_a_far_record_flips_reachable(spot):
    """The 2-day 110 record flips reachable between spot 93.45 and 93.50; the alignment candidates are always the
    reachable record levels (Snowball's rule), so the lattice and the price equal the unfiltered solve on both sides
    (the flip only removes a trigger whose mass is below double precision)."""
    product, market = _step_down(), env(spot=spot)
    on = KOResetSnowballQuadEngine(QuadParams())
    off = KOResetSnowballQuadEngine(QuadParams(filter_unreachable_barriers=False))
    p_on, p_off = on.price(product, market), off.price(product, market)
    assert on._last_ignored_ko_observation_indices == ((0,) if spot < 93.475 else ())
    assert np.array_equal(on._last_spot_greeks_grid[0], off._last_spot_greeks_grid[0])
    assert p_on == pytest.approx(p_off, rel=IDENTITY_TOL, abs=0.0)


def test_ko_reset_carried_knock_in_aligns_to_the_reachable_schedule_two_levels():
    """Knocked in: schedule 2 is in force. Its one-day 101 record lies outside a 0.5 sd envelope, so the verdict
    indexes it after schedule 1's records and the lattice aligns to the reachable schedule-2 level 95."""
    obs1 = (0.25, 0.5, 0.75, 1.0)
    product = KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, maturity=2.0, contract_multiplier=1.0,
        barrier_config=BarrierConfig(
            ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
            ko_observation_schedule=_schedule(obs1, 103.0), ki_barrier=80.0,
            ki_observation_type=ObservationType.DISCRETE, ki_observation_schedule=_schedule(obs1, 80.0)),
        post_barrier_config=BarrierConfig(
            ko_barrier=95.0, ko_rate=0.03, ko_observation_type=ObservationType.DISCRETE,
            ko_observation_schedule=ObservationSchedule(records=[ObservationRecord(observation_time=1.0 / 365.0,
                                                                                   barrier=101.0)]
                                                        + list(_schedule((0.5, 1.0, 1.5, 2.0), 95.0).records))),
        accrual_config=AccrualConfig(is_annualized=True, is_annualized_ki=True, is_annualized_rebate=True),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=True),
        post_ko_mode=PostKOScheduleMode.ABSOLUTE,
    )
    product._otc_lifecycle_knocked_in = True
    market = env()
    engine = KOResetSnowballQuadEngine(QuadParams(barrier_reach_stddevs=0.5))
    engine.price(product, market)
    n_pre = 4
    assert n_pre + 0 in engine._last_ignored_ko_observation_indices
    spot_grid = np.asarray(engine._last_spot_greeks_grid[0])
    assert np.min(np.abs(spot_grid - 95.0)) <= 1e-9 * 95.0               # a node on the reachable level in force
    unfiltered = KOResetSnowballQuadEngine(QuadParams(barrier_reach_stddevs=0.5, filter_unreachable_barriers=False))
    unfiltered.price(product, market)
    assert not np.array_equal(np.asarray(unfiltered._last_spot_greeks_grid[0]), spot_grid)
