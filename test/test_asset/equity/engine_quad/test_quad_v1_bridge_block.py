"""The V1 continuous-KI bridge block carries the exact endpoint correction at the barrier.

The block is a dense slice of the engine's bridge kernel stack. A block rebuilt from the raw hit factor skips
``_bridge_endpoint_correction`` and lost up to 32.7 bp of notional on a low-vol / high-carry note.
"""
from datetime import datetime

import pytest

from quantark.asset.equity.engine.quad import PhoenixQuadEngine, SnowballQuadEngine
from quantark.asset.equity.engine.quad.v1 import kernels
from quantark.asset.equity.product.option import PhoenixOption, SnowballOption
from quantark.asset.equity.product.option.phoenix_config import CouponBarrierConfig
from quantark.asset.equity.product.option.snowball_config import BarrierConfig, PayoffConfig
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import CouponPayType, ObservationType


def _note(phoenix):
    monthly = [m / 12 for m in range(3, 13)]
    terms = dict(initial_price=100.0, strike=100.0, contract_multiplier=1.0, maturity=1.0,
                 barrier_config=BarrierConfig(ko_barrier=103.0, ko_rate=0.0 if phoenix else 0.12,
                                              ko_observation_type=ObservationType.DISCRETE,
                                              ko_observation_dates=monthly, ki_barrier=75.0, ki_continuous=True,
                                              ki_observation_type=ObservationType.CONTINUOUS),
                 payoff_config=PayoffConfig(rebate_rate=0.0 if phoenix else 0.12, include_principal=True))
    if phoenix:
        return PhoenixOption(**terms, coupon_config=CouponBarrierConfig(
            coupon_barrier=80.0, coupon_rate=0.01, coupon_pay_type=CouponPayType.INSTANT))
    return SnowballOption(**terms)


#: low-vol notes, where the block runs (a wider kernel's region passes the block's 192-node cap)
@pytest.mark.parametrize("vol,q,spot", [(0.02, 0.30, 100.0), (0.02, 0.035, 77.0)])
@pytest.mark.parametrize("engine,phoenix", [(SnowballQuadEngine, False), (PhoenixQuadEngine, True)])
def test_block_matches_the_corrected_kernel_loop(monkeypatch, engine, phoenix, vol, q, spot):
    env = PricingEnvironment(spot_quote=SpotQuote(spot=spot), vol_surface=FlatVolSurface(volatility=vol),
                             rate_curve=FlatRateCurve(rate=0.0 if q == 0.30 else 0.025),
                             div_yield=FlatDividendYield(div_yield=q), valuation_date=datetime(2024, 1, 2))
    calls = []
    original = kernels._bridge_block
    monkeypatch.setattr(kernels, "_bridge_block", lambda *args: calls.append(1) or original(*args))
    with_block = engine().price(_note(phoenix), env)
    assert calls, "the dense block path must run on this note"
    monkeypatch.setattr(engine, "_BRIDGE_BLOCK", False)
    calls.clear()
    loop = engine().price(_note(phoenix), env)
    assert not calls
    assert with_block == pytest.approx(loop, rel=1e-12, abs=1e-10)
