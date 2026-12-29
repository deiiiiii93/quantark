"""A q curve with the same q on every node prices autocallables like ``FlatDividendYield``: QUAD V1, QUAD V2, PDE and MC."""

import math
from datetime import datetime

import pytest

from quantark.asset.equity.engine.mc.phoenix_mc_engine import PhoenixMCEngine
from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine
from quantark.asset.equity.engine.pde.phoenix_pde_solver import PhoenixPDESolver
from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
from quantark.asset.equity.engine.quad import PhoenixQuadEngine, PhoenixQuadEngineV2, SnowballQuadEngine, SnowballQuadEngineV2
from quantark.asset.equity.market import IndexFuturesQuote
from quantark.asset.equity.market.index_futures_curve import futures_q_curve
from quantark.asset.equity.param import MCParams
from quantark.asset.equity.product.option.phoenix_config import CouponBarrierConfig
from quantark.asset.equity.product.option.phoenix_option import PhoenixOption
from quantark.asset.equity.product.option.snowball_config import BarrierConfig, PayoffConfig
from quantark.asset.equity.product.option.snowball_option import SnowballOption
from quantark.backtest.replay.dividend_source import term_dividend_yield
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.param.curve.interpolation import CurveInterpolation
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import ObservationType

SPOT, RATES = 100.0, FlatRateCurve(0.02)
TENORS = tuple(d / 365.0 for d in (32, 95, 186, 277))      # listed futures: inside the note's life
ANCHOR = 5000.0 / 365.0
MONTHS = tuple(i / 12 for i in range(1, 13))

ENGINES = {
    ("snowball", "quad_v1"): SnowballQuadEngine,
    ("snowball", "quad_v2"): SnowballQuadEngineV2,
    ("snowball", "pde"): SnowballPDESolver,
    ("snowball", "mc"): lambda: SnowballMCEngine(params=MCParams(num_paths=4096, seed=7)),
    ("phoenix", "quad_v1"): PhoenixQuadEngine,
    ("phoenix", "quad_v2"): PhoenixQuadEngineV2,
    ("phoenix", "pde"): PhoenixPDESolver,
    ("phoenix", "mc"): lambda: PhoenixMCEngine(params=MCParams(num_paths=4096, seed=7)),
}


def _nodes_curve(q, tail=None):
    """Forward q flat between the futures nodes, with the far anchor of the desk curve."""
    return futures_q_curve(TENORS, [q] * len(TENORS), RATES, interpolation=CurveInterpolation.LOG_LINEAR_DF,
                           tail_anchor=(ANCHOR, q if tail is None else tail))


def _futures_curve(q):
    """The library's own build, from futures priced at ``q``."""
    quotes = [IndexFuturesQuote(f"F{i}", t, SPOT * math.exp((RATES.get_rate(t) - q) * t), 200.0) for i, t in enumerate(TENORS)]
    return term_dividend_yield(quotes, spot=SPOT, rate_curve=RATES, extrapolation="flat_forward_carry")


CURVES = {"equal_nodes": _nodes_curve, "futures_build": _futures_curve}


def _env(carry):
    return PricingEnvironment(rate_curve=RATES, valuation_date=datetime(2026, 1, 5), spot_quote=SpotQuote(SPOT),
                              vol_surface=FlatVolSurface(0.22), div_yield=carry)


def _note(kind):
    barriers = dict(ko_barrier=103.0, ko_observation_type=ObservationType.DISCRETE, ko_observation_dates=list(MONTHS[2:] if kind == "snowball" else MONTHS),
                    ki_barrier=75.0, ki_observation_type=ObservationType.DISCRETE, ki_observation_dates=list(MONTHS))
    common = dict(initial_price=SPOT, strike=SPOT, contract_multiplier=1.0, maturity=1.0)
    if kind == "snowball":
        return SnowballOption(barrier_config=BarrierConfig(ko_rate=0.12, **barriers),
                              payoff_config=PayoffConfig(rebate_rate=0.12, include_principal=False), **common)
    return PhoenixOption(barrier_config=BarrierConfig(ko_rate=0.0, **barriers), payoff_config=PayoffConfig(include_principal=False),
                         coupon_config=CouponBarrierConfig(coupon_barrier=75.0, coupon_rate=0.10, memory_coupon=False), **common)


@pytest.mark.parametrize("q", [0.137, -0.008], ids=["discount", "premium"])
@pytest.mark.parametrize("kind, engine", ENGINES, ids=["-".join(k) for k in ENGINES])
def test_a_flat_curve_prices_like_flat_q(kind, engine, q):
    make, note = ENGINES[kind, engine], _note(kind)
    flat = make().price(note, _env(FlatDividendYield(q)))
    for name, curve in CURVES.items():
        assert make().price(note, _env(curve(q))) == pytest.approx(flat, rel=0, abs=1e-8), name      # 1e-6 bp of the 100 notional


@pytest.mark.parametrize("kind, engine", ENGINES, ids=["-".join(k) for k in ENGINES])
def test_the_engine_reads_the_curve_beyond_the_last_future(kind, engine):
    """The identity above would also hold for an engine that read one q off the curve: a different tail must move the price."""
    make, note = ENGINES[kind, engine], _note(kind)
    flat, bent = (make().price(note, _env(c)) for c in (_nodes_curve(0.137), _nodes_curve(0.137, tail=0.05)))
    assert abs(bent - flat) > 1e-3
