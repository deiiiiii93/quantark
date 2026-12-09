"""BarrierOptionMCEngine scales price and standard error by ``contract_multiplier``.

A barrier contract is ``contract_multiplier`` units of the per-unit payoff (vanilla
leg, rebate and knock-out cash alike), as the analytical, QUAD and PDE routes price
it. The MC engine used to return the per-unit value whatever the multiplier.
"""

from datetime import datetime

import pytest

from quantark.asset.equity.engine.mc.barrier_option_mc_engine import BarrierOptionMCEngine
from quantark.asset.equity.engine.mc.barrier_vol_mc_engines import LocalVolBarrierMCEngine
from quantark.asset.equity.engine.quad.v1.discrete import DiscreteQuadEngine
from quantark.asset.equity.param import MCParams
from quantark.asset.equity.product.option import BarrierOption
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import BarrierType, ObservationType, OptionType
from quantark.util.enum.engine_enums import MonteCarloMethod

MULT = 0.01
VAL = datetime(2026, 11, 5)


def _env(spot=100.0):
    return PricingEnvironment(
        valuation_date=VAL,
        spot_quote=SpotQuote(spot=spot),
        vol_surface=FlatVolSurface(volatility=0.2),
        rate_curve=FlatRateCurve(rate=0.02),
        div_yield=FlatDividendYield(div_yield=0.01),
    )


def _barrier(mult, observation_type=ObservationType.DISCRETE, barrier=120.0,
             barrier_type=BarrierType.UP_OUT, rebate=3.0, maturity=0.5, **kw):
    if observation_type == ObservationType.DISCRETE and "exercise_date" not in kw:
        kw["observation_dates"] = [k / 52 for k in range(1, 27)]
    return BarrierOption(
        strike=100.0, option_type=OptionType.CALL, barrier=barrier, barrier_type=barrier_type,
        maturity=None if "exercise_date" in kw else maturity, rebate=rebate,
        observation_type=observation_type, contract_multiplier=mult, **kw,
    )


def _price(method, product, env):
    engine = BarrierOptionMCEngine(params=MCParams(num_paths=4096, time_steps=26, seed=7), method=method)
    return engine.price(product, env), engine.get_last_std_error()


ROUTES = [
    ("discrete-pseudo", MonteCarloMethod.PSEUDO, {}),
    ("discrete-quasi", MonteCarloMethod.QUASI, {}),
    ("discrete-rqmc", MonteCarloMethod.RANDOMIZED_QUASI, {}),
    ("continuous-ko", MonteCarloMethod.PSEUDO, {"observation_type": ObservationType.CONTINUOUS}),
    ("continuous-ki", MonteCarloMethod.PSEUDO, {"observation_type": ObservationType.CONTINUOUS,
                                                "barrier_type": BarrierType.UP_IN}),
    ("expiry-pseudo", MonteCarloMethod.PSEUDO, {"observation_type": ObservationType.EXPIRY}),
    ("expiry-rqmc", MonteCarloMethod.RANDOMIZED_QUASI, {"observation_type": ObservationType.EXPIRY}),
]


@pytest.mark.parametrize("name,method,kw", ROUTES, ids=[r[0] for r in ROUTES])
def test_price_and_std_error_scale_with_multiplier(name, method, kw):
    env = _env()
    p1, se1 = _price(method, _barrier(1.0, **kw), env)
    pm, sem = _price(method, _barrier(MULT, **kw), env)
    assert p1 > 0.0
    assert pm == pytest.approx(MULT * p1, rel=1e-12)
    assert sem == pytest.approx(MULT * se1, rel=1e-12)


def test_matches_quad_with_multiplier():
    """The cross-check case shape: QUAD v1 scales, so MC must agree with it at multiplier 0.01."""
    env = _env()
    product = _barrier(MULT)
    engine = BarrierOptionMCEngine(params=MCParams(num_paths=2 ** 16, seed=1), method=MonteCarloMethod.PSEUDO)
    mc = engine.price(product, env)
    se = engine.get_last_std_error()
    quad = DiscreteQuadEngine().price(product, env)
    assert abs(mc - quad) < 4.0 * se, (mc, quad, se)


def test_immediate_knock_out_cash_scales():
    """Spot beyond a continuous up-and-out barrier: the rebate is paid now, per unit."""
    env = _env(spot=125.0)
    kw = {"observation_type": ObservationType.CONTINUOUS}
    p1, _ = _price(MonteCarloMethod.PSEUDO, _barrier(1.0, **kw), env)
    pm, _ = _price(MonteCarloMethod.PSEUDO, _barrier(MULT, **kw), env)
    assert p1 > 0.0
    assert pm == pytest.approx(MULT * p1, rel=1e-12)


def test_knocked_in_now_vanilla_scales():
    """Spot beyond a continuous up-and-in barrier: the vanilla MC route, price and s.e."""
    env = _env(spot=125.0)
    kw = {"observation_type": ObservationType.CONTINUOUS, "barrier_type": BarrierType.UP_IN}
    p1, se1 = _price(MonteCarloMethod.PSEUDO, _barrier(1.0, **kw), env)
    pm, sem = _price(MonteCarloMethod.PSEUDO, _barrier(MULT, **kw), env)
    assert p1 > 0.0
    assert pm == pytest.approx(MULT * p1, rel=1e-12)
    assert sem == pytest.approx(MULT * se1, rel=1e-12)


@pytest.mark.parametrize("spot", [125.0, 110.0])
@pytest.mark.parametrize("barrier_type", [BarrierType.UP_OUT, BarrierType.UP_IN])
def test_expiry_value_scales_rebate_and_payoff_alike(spot, barrier_type):
    """At the exercise instant the vanilla leg was scaled (``get_payoff``) but the rebate /
    knock-out cash was not; both routes reading ``barrier_expiry_value`` now scale both."""
    env = _env(spot=spot)
    kw = {"observation_type": ObservationType.CONTINUOUS, "exercise_date": VAL, "barrier_type": barrier_type}
    for engine_cls in (BarrierOptionMCEngine, LocalVolBarrierMCEngine):
        v1 = engine_cls(MCParams(num_paths=256, seed=1)).price(_barrier(1.0, **kw), env)
        vm = engine_cls(MCParams(num_paths=256, seed=1)).price(_barrier(MULT, **kw), env)
        assert v1 > 0.0
        assert vm == pytest.approx(MULT * v1, rel=1e-12), engine_cls.__name__
