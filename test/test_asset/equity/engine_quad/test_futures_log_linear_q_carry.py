"""``flat_q_log_linear`` futures carry on continuous monitoring (QUAD V2, PDE) and in node-based rho-q."""

from datetime import datetime

import pytest

from quantark.asset.equity.engine.analytical import BlackScholesEngine
from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
from quantark.asset.equity.engine.quad import SnowballQuadEngineV2
from quantark.asset.equity.market import IndexFuturesQuote
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option.european_vanilla_option import EuropeanVanillaOption
from quantark.asset.equity.riskmeasures import BucketedGreekCoordinate, BucketedGreeksRequest, GreeksCalculator
from quantark.backtest.replay.carry_context import CarryCurveContext
from quantark.param import FlatRateCurve, ZeroCurve
from quantark.util.enum import OptionType
from test_asset.equity.product_other.test_quad_v2_engine import environment, snowball

RATES = {"flat": FlatRateCurve(0.02), "term": ZeroCurve([(0.1, 0.012), (0.5, 0.018), (1.0, 0.024)])}
TENORS = (15.0 / 365.0, 43.0 / 365.0, 134.0 / 365.0, 225.0 / 365.0)
PRICES = (99.6, 98.9, 96.4, 94.2)
ANCHOR = 5000.0 / 365.0
SNOW = snowball(times=tuple(round(i / 12, 12) for i in range(1, 13)), ko=103.0, ki=75.0, continuous=True)


def _context(rate, extrapolation="flat_q_log_linear", horizon=None):
    quotes = tuple(IndexFuturesQuote(f"F{i}", t, p, 200.0) for i, (t, p) in enumerate(zip(TENORS, PRICES), 1))
    context = CarryCurveContext(quotes, 100.0, rate, extrapolation, "index", datetime(2026, 1, 5))
    return context if horizon is None else context.anchored(horizon)


def _env(context):
    env = environment(vol=0.22, r=0.02)
    env.rate_curve, env.div_yield = context.rate_curve, context.dividend()
    return env


@pytest.mark.parametrize("rate", sorted(RATES))
@pytest.mark.parametrize("horizon", [None, ANCHOR])
def test_quad_v2_prices_a_continuous_knock_in_and_its_last_bucket(rate, horizon):
    base = _context(RATES[rate], horizon=horizon)
    bumped = base.bump_future("F4", 0.005 * PRICES[-1])
    quad, pde = SnowballQuadEngineV2(), SnowballPDESolver(PDEParams(accuracy="high"))
    q0, q1, p0, p1 = (e.price(SNOW, _env(c)) for e in (quad, pde) for c in (base, bumped))
    assert q0 == pytest.approx(p0, abs=1e-2)                # 1 bp of a 100 notional
    assert q1 - q0 == pytest.approx(p1 - p0, abs=1e-3)      # 0.1 bp on the bucket


def test_the_linear_zero_q_convention_is_still_refused_there():
    with pytest.raises(NotImplementedError):
        SnowballQuadEngineV2().price(SNOW, _env(_context(RATES["flat"], "flat_q")))


def test_the_anchor_moves_the_last_bucket_not_the_price():
    plain, held = _context(RATES["flat"]), _context(RATES["flat"], horizon=ANCHOR)
    call = EuropeanVanillaOption(strike=100.0, maturity=1.0, option_type=OptionType.CALL)
    price = {id(c): BlackScholesEngine().price(call, _env(c)) for c in (plain, held)}
    assert price[id(plain)] == pytest.approx(price[id(held)], abs=1e-12)
    buckets = [BlackScholesEngine().price(call, _env(c.bump_future("F4", 1e-3))) - price[id(c)] for c in (plain, held)]
    fade = TENORS[-1] * (ANCHOR - 1.0) / (ANCHOR - TENORS[-1])
    assert buckets[1] / buckets[0] == pytest.approx(fade, rel=1e-4)
    assert 0.55 < fade < 0.65


def test_node_rhoq_reports_the_listed_tenors_only():
    call = EuropeanVanillaOption(strike=100.0, maturity=1.0, option_type=OptionType.CALL)
    request = BucketedGreeksRequest(coordinates=(BucketedGreekCoordinate.CARRY_RHOQ,))
    labels = [
        [p.name for p in GreeksCalculator().calculate_bucketed_greeks(
            call, _env(c), BlackScholesEngine(), request).by_coordinate(BucketedGreekCoordinate.CARRY_RHOQ)]
        for c in (_context(RATES["flat"]), _context(RATES["flat"], horizon=ANCHOR))
    ]
    assert labels[0] == labels[1]
    assert len(labels[1]) == len(TENORS)
