"""FORWARD_BUCKET rho-q on continuous monitoring: both legs price on a declared piecewise-constant forward law.

A flat dividend's forward-bucket plan prices the base and every bumped leg on
``DividendCurve(LOG_LINEAR_DF, FLAT_FORWARD_CARRY)``. That form, and every ``LOG_LINEAR_DF`` dividend / carry
curve, declares its exact degree-1 law. Before it declared none, so on a continuous knock-in:

* QUAD V2 with default params (``continuous_term_structure="exact"``) raised ``NotImplementedError`` on every leg;
* QUAD V1 / PDE with ``continuous_steps_per_year > 0`` refined the time grid on that undeclared form, so the rho-q
  depended on the refinement (QUAD V1 at 48 steps: base 0.0791682 vs 0.0795657 at 0 steps);
* the analytical barrier in ``"exact"`` mode refused.

Measured after (1Y monthly snowball, continuous KI 75; flat r 3 %, q 1 %): QUAD V2's bucket rho-q is within 3.3e-6
of the PDE's on every bucket, and QUAD V1 / PDE give the same rho-q at 0 and 48 steps per year.
"""
import pytest

from quantark.asset.equity.engine.analytical import BarrierAnalyticalEngine
from quantark.asset.equity.engine.analytical.term_segments import carry_segments
from quantark.asset.equity.engine.continuous_ki_support import continuous_coefficient_model
from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
from quantark.asset.equity.engine.quad import SnowballQuadEngine, SnowballQuadEngineV2
from quantark.asset.equity.param import EngineParams, PDEParams, QuadParams
from quantark.asset.equity.product.option import BarrierOption
from quantark.asset.equity.riskmeasures import (BucketedBumpShape, BucketedGreekCoordinate, BucketedGreeksRequest,
                                                GreeksCalculator)
from quantark.asset.equity.riskmeasures.bucketed_coordinates.bump_plans import carry_plan
from quantark.asset.equity.riskmeasures.bucketed_greeks import default_tenor_buckets
from quantark.param import CarryCurve, CurveInterpolation, DividendCurve, FlatDividendYield, FlatRateCurve
from quantark.param.extrapolation import CarryExtrapolation
from quantark.util.enum import BarrierType, ObservationType, OptionType
from test_asset.equity.product_other.test_quad_v2_engine import environment, snowball

RHOQ, FB = BucketedGreekCoordinate.CARRY_RHOQ, BucketedBumpShape.FORWARD_BUCKET
H, T = 1e-4, 1.0
SNOW = snowball(times=tuple(round(i / 12, 12) for i in range(1, 13)), ko=103.0, ki=75.0, continuous=True)
UO = BarrierOption(strike=100.0, option_type=OptionType.CALL, barrier=120.0, barrier_type=BarrierType.UP_OUT,
                   maturity=T, rebate=0.0, participation_rate=1.0, pay_at_hit=False,
                   observation_type=ObservationType.CONTINUOUS)
LL = CurveInterpolation.LOG_LINEAR_DF


def _env(div):
    env = environment(vol=0.22, r=0.03)
    env.rate_curve = FlatRateCurve(0.03)
    env.div_yield = div
    return env


DIVIDENDS = {
    "flat": FlatDividendYield(0.01),
    "dividend curve LL + flat carry yield": DividendCurve([0.25, 0.5, 1.0], [0.01, 0.015, 0.012], interpolation=LL,
                                                          extrapolation=CarryExtrapolation.FLAT_CARRY_YIELD),
    "carry curve LL + flat carry yield": CarryCurve([(0.25, 0.004), (0.5, 0.006), (1.0, 0.02)], LL,
                                                    CarryExtrapolation.FLAT_CARRY_YIELD),
}


def _rhoq(product, env, engine):
    result = GreeksCalculator().calculate_bucketed_greeks(
        product, env, engine, BucketedGreeksRequest(coordinates=(RHOQ,), bump_shape=FB, carry_bump=H))
    points = result.by_coordinate(RHOQ)
    assert all(p.status == "ok" for p in points), [p.error for p in points]
    return [p.reported for p in points], points[0].base_price


@pytest.mark.parametrize("name", list(DIVIDENDS))
def test_every_leg_of_the_forward_bucket_plan_declares_an_exact_coefficient_model(name):
    env = _env(DIVIDENDS[name])
    plan = carry_plan(env, FB, default_tenor_buckets(T), False, T, H)
    for market in [plan.base] + [slot.up for slot in plan.slots]:
        leg = _env(market)
        assert continuous_coefficient_model(leg)[0] is True
        segments = carry_segments(leg, T, EngineParams(continuous_term_structure="exact"))   # refused before
        assert segments is None or segments.exact


@pytest.mark.parametrize("name", list(DIVIDENDS))
def test_quad_v2_default_prices_the_forward_bucket_rhoq_and_agrees_with_the_pde(name):
    env = _env(DIVIDENDS[name])
    v2, _ = _rhoq(SNOW, env, SnowballQuadEngineV2())                 # raised NotImplementedError before
    pde, _ = _rhoq(SNOW, env, SnowballPDESolver())
    assert v2 == pytest.approx(pde, abs=2e-5)                         # measured <= 3.3e-6


def test_the_refinement_density_no_longer_moves_the_rhoq():
    env = _env(DIVIDENDS["flat"])
    for engine_at in (lambda n: SnowballQuadEngine(QuadParams(continuous_steps_per_year=n)),
                      lambda n: SnowballPDESolver(params=PDEParams(continuous_steps_per_year=n))):
        assert _rhoq(SNOW, env, engine_at(0)) == _rhoq(SNOW, env, engine_at(48))


def test_analytical_exact_mode_prices_the_forward_bucket_rhoq():
    env = _env(DIVIDENDS["flat"])
    exact = _rhoq(UO, env, BarrierAnalyticalEngine(EngineParams(continuous_term_structure="exact")))   # refused before
    assert exact == _rhoq(UO, env, BarrierAnalyticalEngine())
