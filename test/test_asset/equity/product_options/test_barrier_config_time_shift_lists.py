"""``BarrierConfig.time_shift`` keeps per-observation lists in step with their side (0.19.1, follow-up #18).

Ageing drops the observations that are now behind the valuation date from the front of each schedule. A list-valued
``ko_barrier`` / ``ko_rate`` (KO side) or ``ki_barrier`` (KI side) used to keep its full length, so the aged product
failed ``validate()``. Each list is now cut to its side's surviving observations; a side whose observations are all
spent keeps its last value as a scalar (no observation reads it).
"""
from __future__ import annotations

from datetime import datetime

import pytest

from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine
from quantark.asset.equity.param import QuadParams
from quantark.asset.equity.product.option import SnowballOption
from quantark.asset.equity.product.option.snowball_config import BarrierConfig, PayoffConfig
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import ObservationType

KO_TIMES = [k / 12 for k in range(3, 13)]           # 10 monthly KO observations
KO_LEVELS = [103.0 - 0.5 * k for k in range(10)]    # step-down
KO_RATES = [0.10 + 0.01 * k for k in range(10)]
KI_TIMES = [k / 12 for k in range(1, 13)]           # 12 monthly KI observations
KI_LEVELS = [80.0 - 0.5 * k for k in range(12)]


def env():
    return PricingEnvironment(spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(volatility=0.22),
                              rate_curve=FlatRateCurve(rate=0.03), div_yield=FlatDividendYield(div_yield=0.01),
                              valuation_date=datetime(2024, 1, 1))


def snowball(ko_barrier=103.0, ko_rate=0.10, ki_barrier=75.0, ki_times=KI_TIMES, ko_times=KO_TIMES, maturity=1.0):
    return SnowballOption(
        initial_price=100.0, strike=100.0, maturity=maturity, contract_multiplier=1.0,
        barrier_config=BarrierConfig(ko_barrier=ko_barrier, ko_rate=ko_rate,
                                     ko_observation_type=ObservationType.DISCRETE, ko_observation_dates=list(ko_times),
                                     ki_barrier=ki_barrier, ki_observation_type=ObservationType.DISCRETE,
                                     ki_observation_dates=list(ki_times), ki_continuous=False),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=True),
    )


def aged(product, elapsed):
    product.time_shift(elapsed, None, env())
    product.validate()
    return product


def _records(schedule):
    return list(schedule.records) if schedule is not None else []


@pytest.mark.parametrize("field, value", [("ko_barrier", KO_LEVELS), ("ko_rate", KO_RATES)])
def test_ko_side_lists_follow_the_surviving_observations(field, value):
    product = aged(snowball(**{field: list(value)}), 0.4)   # observations at 0.25 and 1/3 have passed
    config = product.barrier_config
    survivors = _records(config.ko_observation_schedule)
    assert len(survivors) == 8
    assert getattr(config, field) == list(value)[-8:]
    if field == "ko_barrier":
        assert [r.barrier for r in survivors] == list(value)[-8:]
    SnowballQuadEngine(QuadParams()).price(product, env())  # the aged product prices


def test_ki_side_list_follows_its_own_side():
    product = aged(snowball(ki_barrier=list(KI_LEVELS)), 0.4)  # KI at 1/12, 2/12, 3/12, 4/12 have passed
    config = product.barrier_config
    assert len(_records(config.ki_observation_schedule)) == 8
    assert config.ki_barrier == KI_LEVELS[-8:]
    assert config.ko_barrier == 103.0
    SnowballQuadEngine(QuadParams()).price(product, env())


def test_a_spent_side_keeps_its_last_value_as_a_scalar():
    # KI observed only in the first quarter; KO lives to maturity
    product = aged(snowball(ki_barrier=[80.0, 79.0, 78.0], ki_times=[1 / 12, 2 / 12, 3 / 12]), 0.4)
    config = product.barrier_config
    assert _records(config.ki_observation_schedule) == []
    assert config.ki_barrier == 78.0
    SnowballQuadEngine(QuadParams()).price(product, env())


def test_scalar_products_age_exactly_as_before():
    product = aged(snowball(), 0.4)
    config = product.barrier_config
    assert config.ko_barrier == 103.0 and config.ko_rate == 0.10 and config.ki_barrier == 75.0


def test_a_list_misaligned_before_the_shift_is_left_to_validation():
    with pytest.raises(Exception):
        snowball(ko_barrier=KO_LEVELS[:5])          # refused at construction, as before


# -- the tracker's post-close ageing (final review, fix 1) -----------------------------------------------------------

# A whole-day time kept as its exact float ``d * (1/365)`` can sit an ulp above ``d / 365``; the tracker ages the
# pricing copy by ``d / 365`` and then drops the record left an ulp ahead (``drop_observed_residue``). The lists that
# ``time_shift`` aligned to the record count must lose that entry too.
_DAY = 1 / 365
_RESIDUE_DAY = next(d for d in range(1, 365) if d * _DAY > d / 365)     # 3
_TRACKER_KO_DAYS = [_RESIDUE_DAY + 30 * j for j in range(8)]
_TRACKER_KI_DAYS = [_RESIDUE_DAY + 60 * j for j in range(4)]


def _tracker_snowball(ko_barrier, ko_rate, ki_barrier):
    ko_times = [d * _DAY for d in _TRACKER_KO_DAYS]
    return snowball(ko_barrier=ko_barrier, ko_rate=ko_rate, ki_barrier=ki_barrier, ko_times=ko_times,
                    ki_times=[d * _DAY for d in _TRACKER_KI_DAYS], maturity=ko_times[-1])


def _aged_on_the_tracker(product):
    import pandas as pd

    from quantark.asset.equity.lifecycle.autocallable import AutocallableLifecycleTracker

    start = pd.Timestamp(2024, 1, 1)
    tracker = AutocallableLifecycleTracker(product=product, quantity=1.0, start_date=start)
    close = start + pd.Timedelta(days=_RESIDUE_DAY)
    return tracker.product_for_pricing(close, PricingEnvironment(
        spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(volatility=0.22),
        rate_curve=FlatRateCurve(rate=0.03), div_yield=FlatDividendYield(div_yield=0.01),
        valuation_date=close.to_pydatetime()))


def test_the_tracker_post_close_ageing_trims_the_lists_with_the_observed_residue():
    ko_levels = [103.0 - 0.5 * j for j in range(8)]
    ko_rates = [0.10 + 0.01 * j for j in range(8)]
    ki_levels = [80.0 - 0.5 * j for j in range(4)]
    product = _aged_on_the_tracker(_tracker_snowball(list(ko_levels), list(ko_rates), list(ki_levels)))
    product.validate()
    config = product.barrier_config
    ko_survivors = _records(config.ko_observation_schedule)
    ki_survivors = _records(config.ki_observation_schedule)
    assert len(ko_survivors) == 7 and len(ki_survivors) == 3            # the day-3 records are gone
    assert config.ko_barrier == ko_levels[-7:] == [r.barrier for r in ko_survivors]
    assert config.ko_rate == ko_rates[-7:]
    assert config.ki_barrier == ki_levels[-3:] == [r.barrier for r in ki_survivors]
    SnowballQuadEngine(QuadParams()).price(product, env())


def test_the_tracker_post_close_ageing_of_a_scalar_product_is_unchanged():
    product = _aged_on_the_tracker(_tracker_snowball(103.0, 0.10, 75.0))
    product.validate()
    config = product.barrier_config
    assert config.ko_barrier == 103.0 and config.ko_rate == 0.10 and config.ki_barrier == 75.0
    assert len(_records(config.ko_observation_schedule)) == 7 and len(_records(config.ki_observation_schedule)) == 3
