"""DiscreteQuadEngine sizes its lattice from the product's shortest diffusion step.

Root cause (pricer cross-check 2026-12): the barrier truncation of each step's
Gaussian integral (composite Simpson + its 3-point tail at the barrier) carries an
error O((h / s)^4), s = sigma_i sqrt(dt_i) the one-step standard deviation. The old
floor was 2 cells per s, so a 1Y daily one-touch priced +1.39 bp (up 110) and
+1.83 bp (down 90) above the converged value. The domain width has no effect
(same h on a 1.5x wider domain: identical error to 1e-4 bp).
"""

import math
from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.quad.v1.discrete import DiscreteQuadEngine
from quantark.asset.equity.param import QuadParams
from quantark.asset.equity.product.option import BarrierOption
from quantark.asset.equity.product.option.one_touch_option import OneTouchOption
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import BarrierDirection, BarrierType, ObservationType, OptionType
from quantark.util.exceptions import NumericalError

SIG = 0.22


def _env(vol=SIG):
    return PricingEnvironment(
        valuation_date=datetime(2026, 11, 5),
        spot_quote=SpotQuote(spot=100.0),
        vol_surface=FlatVolSurface(volatility=vol),
        rate_curve=FlatRateCurve(rate=0.02),
        div_yield=FlatDividendYield(div_yield=0.06),
    )


def _daily_one_touch(direction, barrier, days, step=1):
    return OneTouchOption(
        barrier=barrier,
        barrier_direction=BarrierDirection.UP if direction == "up" else BarrierDirection.DOWN,
        maturity=days / 365, rebate=1.0, payment_at_hit=False,
        observation_type=ObservationType.DISCRETE,
        observation_dates=[i / 365 for i in range(step, days + 1, step)],
    )


def _cells_per_step_std(n_points, days, step=1, vol=SIG):
    T = days / 365
    log_c = 10.0 * vol * math.sqrt(T) + (1.0 + 0.5 * vol * vol) * T
    h = 2.0 * log_c / (n_points - 1)
    return vol * math.sqrt(step / 365) / h


@pytest.mark.parametrize("direction,barrier", [("up", 110.0), ("dn", 90.0)])
def test_daily_one_touch_1y_converged_at_default_grid(direction, barrier):
    """The cross-check case: default engine within 0.15 bp of the converged lattice
    (16001 points, 28.6 cells per step std: 0.0000 bp from 32001). Measured at the
    default 4 cells: +0.06 bp (up), +0.11 bp (down); before the fix +1.39 / +1.83 bp."""
    env = _env()
    product = _daily_one_touch(direction, barrier, 365)
    default = DiscreteQuadEngine().price(product, env)
    converged = DiscreteQuadEngine(QuadParams(grid_points=16001)).price(product, env)
    assert abs(default - converged) * 1e4 < 0.15, (default - converged) * 1e4


def test_grid_floor_is_cells_per_one_step_std_and_odd():
    engine = DiscreteQuadEngine()
    times = np.array([i / 365 for i in range(1, 366)])
    n = engine._select_grid_points(times, 1.0, SIG)
    assert n % 2 == 1
    assert _cells_per_step_std(n, 365) >= engine.params.discrete_min_stddev_cells
    # one cell fewer would not meet it: the floor is the smallest odd count that does
    assert _cells_per_step_std(n - 2, 365) < engine.params.discrete_min_stddev_cells


def test_floor_uses_each_step_own_vol():
    """Per-interval vols: the binding step is min(vol_i sqrt(dt_i)), not max vol x min dt."""
    engine = DiscreteQuadEngine()
    times = np.array([0.5, 0.5 + 1 / 365, 1.0])
    vols = np.array([0.30, 0.10, 0.30])
    n = engine._select_grid_points(times, 1.0, vols)
    log_c = 10.0 * 0.30 + (1.0 + 0.5 * 0.09)
    h = 2.0 * log_c / (n - 1)
    assert 0.10 * math.sqrt(1 / 365) / h >= engine.params.discrete_min_stddev_cells


def test_short_daily_schedule_untouched():
    """Where the requested 1001 points already resolve the step, the price is the requested lattice's."""
    env = _env()
    product = _daily_one_touch("up", 110.0, 92, step=7)  # 3M weekly
    assert DiscreteQuadEngine().price(product, env) == DiscreteQuadEngine(
        QuadParams(grid_points=1001, discrete_min_stddev_cells=0.0)).price(product, env)


def test_low_vol_daily_prices_within_the_default_cap():
    """Low vol, daily, 1Y: s = 0.02 sqrt(1/365) needs ~9.2k points, above the snowball engines'
    max_adaptive_grid_points (5001) but within discrete_max_grid_points (50001): it prices, and the
    shared cap plays no part."""
    env = _env(vol=0.02)
    product = _daily_one_touch("up", 103.0, 365)
    times = np.array([i / 365 for i in range(1, 366)])
    engine = DiscreteQuadEngine()
    need = engine._select_grid_points(times, 1.0, 0.02)
    assert QuadParams().max_adaptive_grid_points < need <= engine.params.discrete_max_grid_points
    explicit = DiscreteQuadEngine(QuadParams(grid_points=need)).price(product, env)
    assert engine.price(product, env) == explicit
    assert DiscreteQuadEngine(QuadParams(max_adaptive_grid_points=101)).price(product, env) == explicit


def test_refinement_past_the_cap_is_a_loud_numerical_error():
    """Past discrete_max_grid_points the engine refuses rather than price an unresolved lattice;
    a lower cap reproduces it on the 1Y 2 % case, and an explicit grid_points is always honoured."""
    env = _env(vol=0.02)
    product = _daily_one_touch("up", 103.0, 365)
    with pytest.raises(NumericalError, match="discrete_max_grid_points"):
        DiscreteQuadEngine(QuadParams(discrete_max_grid_points=5001)).price(product, env)
    assert math.isfinite(DiscreteQuadEngine(
        QuadParams(grid_points=12001, discrete_max_grid_points=5001)).price(product, env))


def test_discrete_max_grid_points_is_validated():
    from quantark.util.exceptions import ValidationError
    with pytest.raises(ValidationError, match="discrete_max_grid_points"):
        QuadParams(discrete_max_grid_points=100)


def test_barrier_option_daily_converged_at_default_grid():
    """Guard on a discrete knock-out call, 1Y daily up-and-out (measured: old rule -0.009 bp,
    new -0.0004 bp of the 100 notional -- the KO call's zero-rebate barrier is milder than a touch)."""
    env = _env()
    product = BarrierOption(
        strike=100.0, option_type=OptionType.CALL, barrier=115.0, barrier_type=BarrierType.UP_OUT,
        maturity=1.0, rebate=0.0, observation_type=ObservationType.DISCRETE,
        observation_dates=[i / 365 for i in range(1, 366)],
    )
    default = DiscreteQuadEngine().price(product, env)
    converged = DiscreteQuadEngine(QuadParams(grid_points=16001)).price(product, env)
    assert abs(default - converged) < 1.5e-5 * 100.0  # 0.15 bp of the 100 notional
