"""T9 (params redesign 0.19.0, A11 / A15): the risk stack's per-class rebuild sites hand numbers back through params
operations instead of testing classes and constructing a market from another market's data.

Behaviour pinned here:

* basis stress (stress applicator and dynamic scenario) on a CARRY-input object is ``parallel_shifted(-h)``: the
  carry keeps its shape (sanctioned move 3: 0.19.0 T5 flattened it to ``FlatDividendYield(max(0, q(T*) - h))``);
  dividend-input objects keep the T5 rules (node path / flat rebuild with the floors);
* the dividend stress keeps the flat rebuild for a carry with no dividend nodes (bitwise; not a sanctioned move);
* a flat vol / rate stressed while it carries an adjustment field acts on its EFFECTIVE level (the field is folded
  in, ``flattened``), where the pre-T9 rebuilds silently dropped an ``iv_shift`` / ``iv_scale``;
* backtest market scenarios shift through ``parallel_shifted`` (the adjustment fields survive);
* VaR builds new objects (nothing is mutated; ``FlatDividendYield`` is frozen) with the pre-T9 arithmetic;
* the scoped source guard (no concrete params class test / market constructor in the T9 modules outside a named
  allowlist) moved to ``test_params_only_guards.py`` (T11), which resolves imports and attribute access.
"""
from __future__ import annotations

import copy
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantark.param import FlatRateCurve, FlatVolSurface, SpotQuote, ZeroCurve
from quantark.param.carry import CarryCurve, DividendCurve, FlatCarryYield, FlatDividendYield
from quantark.param.vol.vol_surface import GridVolSurface, TermVolSurface
from quantark.priceenv import PricingEnvironment
from quantark.stresstest.scenario.scenario import Stress
from quantark.stresstest.stress.stress_applicator import StressApplicator
from quantark.stresstest.stress.stress_types import StressLevel, StressType

D0 = datetime(2026, 1, 5)
TENORS = (0.1, 0.5, 1.0, 1.7, 3.0)


def _env(div=None, vol=None, rate=None):
    return PricingEnvironment(rate_curve=rate or FlatRateCurve(0.02), valuation_date=D0,
                              spot_quote=SpotQuote(100.0), vol_surface=vol or FlatVolSurface(0.2), div_yield=div)


def _carry_inputs():
    r = FlatRateCurve(0.02)
    return {
        "carry_curve": CarryCurve([(0.5, 0.004), (1.0, 0.01), (2.0, 0.018)]),
        "flat_carry": FlatCarryYield(0.012),
        # no dividend nodes on the base (a carry-invariant over a DividendCurve takes the node path, as in T5)
        "carry_invariant": FlatDividendYield(0.012).carry_invariant(ZeroCurve([(0.5, 0.018), (2.0, 0.024)])),
        "futures_shifted": DividendCurve([0.5, 1.0, 2.0], [0.01, 0.02, 0.03]).carry_invariant(
            r, futures_built=True).adjusted(0.005),
    }


def _basis(h):
    return Stress(parameter="basis", stress_type=StressType.ABSOLUTE, stress_value=h, level=StressLevel.PORTFOLIO)


# =========================================================================== basis stress: carry input keeps its shape


@pytest.mark.parametrize("name", sorted(_carry_inputs()))
@pytest.mark.parametrize("h", [0.004, 0.05])        # 0.05 drives q(T*) - h below 0: the T5 floor no longer applies
def test_basis_stress_on_carry_input_is_a_parallel_shift(name, h):
    div = _carry_inputs()[name]
    env = _env(div)
    StressApplicator._stress_basis(env, _basis(h))
    want = div.parallel_shifted(-h)
    assert type(env.div_yield) is type(want)
    for t in TENORS:
        assert env.get_div_yield(t) == want.dividend_yield(t, env.rate_curve)


@pytest.mark.parametrize("name", sorted(_carry_inputs()))
def test_dynamic_basis_change_on_carry_input_is_a_parallel_shift(name):
    from quantark.dynamicscenario.engine import DynamicScenarioEngine
    from quantark.dynamicscenario.path.day_path import ParameterChange

    div = _carry_inputs()[name]
    env = _env(div)
    change = ParameterChange("basis", StressType.ABSOLUTE, 0.03, metadata={"time_to_maturity": 1.0})
    DynamicScenarioEngine()._apply_native_parameter_change(env, change, SimpleNamespace(positions={}), "X",
                                                           time_to_maturity=1.0)
    want = div.parallel_shifted(-0.03)
    for t in TENORS:
        assert env.get_div_yield(t) == want.dividend_yield(t, env.rate_curve)


def test_basis_stress_on_dividend_input_keeps_the_t5_rules():
    # node path (floored per node) and the flat rebuild (floored at T*) are unchanged
    curve = DividendCurve([0.5, 1.0, 2.0], [0.01, 0.02, 0.03])
    env = _env(curve)
    StressApplicator._stress_basis(env, _basis(0.015))
    assert env.div_yield == curve.with_node_values([max(0.0, y - 0.015) for y in curve.yields])
    env = _env(FlatDividendYield(0.01))
    StressApplicator._stress_basis(env, _basis(0.015))
    assert env.div_yield == FlatDividendYield(0.0)
    env = _env(None)
    StressApplicator._stress_basis(env, _basis(-0.004))
    assert env.div_yield == FlatDividendYield(0.004)


# =========================================================================== dividend stress: flat rebuild, bitwise


@pytest.mark.parametrize("name", sorted(_carry_inputs()))
@pytest.mark.parametrize("kind,value", [(StressType.PERCENTAGE, 0.1), (StressType.ABSOLUTE, -0.004),
                                        (StressType.VALUE, 0.011)])
def test_dividend_stress_on_a_carry_without_nodes_is_the_flat_rebuild(name, kind, value):
    div = _carry_inputs()[name]
    env = _env(div)
    q = float(env.get_div_yield(1.0))
    StressApplicator._stress_dividend(env, Stress("dividend", kind, value, StressLevel.PORTFOLIO))
    new = kind.apply(q, value)
    assert env.div_yield == FlatDividendYield(0.0 if new < 0 else new)


def test_dividend_stress_on_a_plain_flat_keeps_its_bound():
    env = _env(FlatDividendYield(0.02, bound=None))
    StressApplicator._stress_dividend(env, Stress("dividend", StressType.ABSOLUTE, 0.01, StressLevel.PORTFOLIO))
    assert env.div_yield == FlatDividendYield(0.03, bound=None)


# =========================================================================== flat vol / rate: the effective level


@pytest.mark.parametrize("kind,value", [(StressType.PERCENTAGE, 0.1), (StressType.ABSOLUTE, 0.02),
                                        (StressType.VALUE, 0.3)])
def test_vol_stress_on_an_adjusted_flat_acts_on_the_effective_vol(kind, value):
    surface = FlatVolSurface(0.2).adjusted(shift=0.01, scale=1.1)
    eff = surface.get_vol(100.0, 1.0, 100.0)
    env = _env(vol=surface)
    StressApplicator._stress_volatility(env, Stress("vol", kind, value, StressLevel.PORTFOLIO))
    assert env.vol_surface == FlatVolSurface(kind.apply(eff, value))


@pytest.mark.parametrize("kind,value", [(StressType.PERCENTAGE, 0.1), (StressType.ABSOLUTE, 0.02),
                                        (StressType.VALUE, 0.3)])
def test_vol_stress_on_a_plain_flat_and_term_is_bitwise(kind, value):
    env = _env(vol=FlatVolSurface(0.2))
    StressApplicator._stress_volatility(env, Stress("vol", kind, value, StressLevel.PORTFOLIO))
    assert env.vol_surface == FlatVolSurface(kind.apply(0.2, value))
    term = TermVolSurface([0.5, 1.0], [0.2, 0.25])
    env = _env(vol=term)
    StressApplicator._stress_volatility(env, Stress("vol", kind, value, StressLevel.PORTFOLIO))
    assert env.vol_surface.vols == [kind.apply(0.2, value), kind.apply(0.25, value)]
    assert env.vol_surface.times == [0.5, 1.0]


def test_rate_stress_on_a_shifted_flat_folds_the_shift_bitwise():
    curve = FlatRateCurve(0.03).adjusted(0.002)
    env = _env(rate=curve)
    StressApplicator._stress_rate(env, Stress("rate", StressType.PERCENTAGE, 0.1, StressLevel.PORTFOLIO))
    assert env.rate_curve == FlatRateCurve(curve.get_rate(1.0) * 1.1)


def test_dynamic_vol_change_on_an_adjusted_flat_acts_on_the_effective_vol():
    from quantark.dynamicscenario.engine import DynamicScenarioEngine
    from quantark.dynamicscenario.path.day_path import ParameterChange

    surface = FlatVolSurface(0.2).adjusted(shift=0.01)
    env = _env(vol=surface)
    change = ParameterChange("vol", StressType.PERCENTAGE, 0.1)
    DynamicScenarioEngine()._apply_native_parameter_change(env, change, SimpleNamespace(positions={}), "X")
    assert env.vol_surface == FlatVolSurface(surface.get_vol(1.0, 1.0, 1.0) * 1.1)


def test_fx_vol_stress_and_var_shift_act_on_the_effective_vol():
    from quantark.stresstest.fx.fx_stress_applicator import FXStressApplicator
    from quantark.var.fx.revaluation import _shift_vol

    surface = FlatVolSurface(0.1).adjusted(shift=0.01)
    env = SimpleNamespace(vol_surface=surface)
    import dataclasses as _dc

    @_dc.dataclass
    class _Env:
        vol_surface: object

    out = FXStressApplicator._stress_vol(_Env(surface), Stress("vol", StressType.ABSOLUTE, 0.02,
                                                                StressLevel.PORTFOLIO))
    assert out.vol_surface == FlatVolSurface(surface.get_vol(1.0, 1.0, 1.0) + 0.02)
    assert _shift_vol(surface, 0.02) == FlatVolSurface(max(1e-6, surface.get_vol(1.0, 1.0, 1.0) + 0.02))
    assert _shift_vol(FlatVolSurface(0.1), -0.5) == FlatVolSurface(1e-6)
    assert env.vol_surface is surface


# =========================================================================== backtest market scenarios


def test_market_scenario_shift_keeps_the_adjustment_fields():
    from quantark.backtest.strategy.scenarios import MarketScenario, apply_scenario

    env = _env(vol=FlatVolSurface(0.2).adjusted(shift=0.01), rate=FlatRateCurve(0.03).adjusted(0.001))
    out = apply_scenario(env, MarketScenario("up", vol_shift=0.05, rate_shift=0.01))
    assert out.vol_surface == env.vol_surface.parallel_shifted(0.05)
    assert out.vol_surface.iv_shift == 0.01 + 0.05
    assert out.rate_curve == FlatRateCurve(0.04, zero_shift=0.001)
    plain = apply_scenario(_env(), MarketScenario("up", vol_shift=0.05, rate_shift=0.01))
    assert plain.vol_surface == FlatVolSurface(0.2 + 0.05) and plain.rate_curve == FlatRateCurve(0.02 + 0.01)


# =========================================================================== VaR: new objects, pre-T9 arithmetic


@pytest.mark.parametrize("engine", ["historical", "monte_carlo"])
def test_var_stressed_environment_builds_new_objects(engine):
    if engine == "historical":
        from quantark.var.engines.historical import HistoricalVaREngine as E
    else:
        from quantark.var.engines.monte_carlo import MonteCarloVaREngine as E

    base = _env(FlatDividendYield(0.015), vol=FlatVolSurface(0.2), rate=FlatRateCurve(0.03))
    snapshot = copy.deepcopy(base)
    scenario = pd.Series({"spot_return": 0.02, "vol_change": -0.25, "rate_shift": 0.001, "div_yield_shift": -0.02})
    out = E._create_stressed_environment(None, base, scenario)
    assert out.spot == 100.0 * (1.0 + 0.02)
    assert out.vol_surface == FlatVolSurface(max(0.0001, 0.2 - 0.25))
    assert out.rate_curve == FlatRateCurve(0.03 + 0.001)
    assert out.div_yield == FlatDividendYield(max(0.0, 0.015 - 0.02))
    for field in ("spot_quote", "vol_surface", "rate_curve", "div_yield"):
        assert getattr(base, field) == getattr(snapshot, field)          # the base env is untouched
    # a term vol / curve has no flat level: unshocked, as before
    term = _env(DividendCurve([0.5, 1.0], [0.01, 0.02]), vol=TermVolSurface([0.5, 1.0], [0.2, 0.25]),
                rate=ZeroCurve([(0.5, 0.02), (1.0, 0.03)]))
    out = E._create_stressed_environment(None, term, scenario)
    assert (out.vol_surface, out.div_yield) == (term.vol_surface, term.div_yield)
    assert out.rate_curve.describe() == term.rate_curve.describe()


# =========================================================================== volmodels grid bump through the op


def test_volmodels_grid_bump_keeps_the_shift_field():
    from quantark.volmodels.risk.contracts import SurfaceBump
    from quantark.volmodels.risk.scenarios import bump_grid_vol_surface

    g = GridVolSurface(strikes=[90.0, 110.0], maturities=[0.5, 1.0], iv_grid=np.array([[0.2, 0.21], [0.22, 0.23]]),
                       iv_shift=0.01)
    out = bump_grid_vol_surface(g, SurfaceBump.parallel(0.01), 1)
    assert np.array_equal(out.iv_grid, g.iv_grid + 0.01) and out.iv_shift == 0.01
    assert np.array_equal(g.iv_grid, np.array([[0.2, 0.21], [0.22, 0.23]]))
