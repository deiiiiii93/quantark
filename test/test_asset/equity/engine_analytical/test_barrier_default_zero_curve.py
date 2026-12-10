"""The analytical barrier family on the DEFAULT ``ZeroCurve`` (``LOG_LINEAR_DF`` + ``FLAT_FORWARD_RATE``).

The default curve declares its exact degree-1 ``-ln DF`` law (piecewise-constant forward between the pillars, the
last discrete forward continued beyond them), so ``carry_segments`` takes the EXACT path on it -- also under
``continuous_term_structure='exact'``, which refused it before. The segments are the ones the ``piecewise_constant``
model already used (the declared knots ARE the pillars), so the price is unchanged: measured bitwise over 17 products
x 5 default-ZeroCurve markets, 0.013 bp of spot or less from the term-aware PDE (high).

The undeclared reference is the same curve as a ``ZeroCurve`` SUBCLASS: identical arithmetic, no declared law
(laws are declared for the exact class only), so it prices through the ``piecewise_constant`` model.
"""
import pytest

from quantark.asset.equity.engine.analytical.term_segments import carry_segments
from quantark.asset.equity.engine.pde.barrier_pde_solver import BarrierPDESolver
from quantark.asset.equity.param import EngineParams, PDEParams
from quantark.param import FlatDividendYield, ZeroCurve
from quantark.util.enum import BarrierType, OptionType
from test_asset.equity.engine_analytical.test_barrier_term_carry import (
    S0, T, _barrier, env_of, im_like_curve, product_cases)

#: steep then inverted forwards; the last pillar beyond T
PILLARS = [(0.1, 0.015), (0.3, 0.030), (0.6, 0.045), (1.5, 0.020)]
#: every pillar inside the life: the FLAT_FORWARD_RATE tail prices the last 0.2 years
SHORT_PILLARS = [(0.05, 0.010), (0.2, 0.025), (0.4, 0.040), (0.6, 0.050), (0.8, 0.055)]


class _UndeclaredZeroCurve(ZeroCurve):
    """The same curve without a declared law (a subclass may override the arithmetic, so it declares none)."""


def _markets():
    return {
        "flat q": lambda cls, p: env_of(FlatDividendYield(0.03), rate=cls(p)),
        "carry curve": lambda cls, p: env_of(im_like_curve(), rate=cls(p)),   # q T = R(T) - B(T): read under the rate
    }


@pytest.mark.parametrize("pillars", [PILLARS, SHORT_PILLARS], ids=["last pillar beyond T", "tail inside the life"])
@pytest.mark.parametrize("market", list(_markets()))
def test_default_zero_curve_takes_the_exact_path_at_an_unchanged_price(market, pillars):
    make = _markets()[market]
    declared, undeclared = make(ZeroCurve, pillars), make(_UndeclaredZeroCurve, pillars)
    exact, model = carry_segments(declared, T, EngineParams()), carry_segments(undeclared, T, EngineParams())
    assert exact is not None and exact.exact and model is not None and not model.exact
    assert exact.times == model.times
    assert exact.rates == pytest.approx(model.rates, abs=1e-15) and exact.divs == pytest.approx(model.divs, abs=1e-15)
    strict = EngineParams(continuous_term_structure="exact")
    for case, (engine, product) in product_cases().items():
        price = engine.price(product, declared)
        assert price == pytest.approx(engine.price(product, undeclared), abs=1e-12), case   # measured: bitwise
        assert type(engine)(strict).price(product, declared) == price, case      # refused before: no law declared


def test_default_zero_curve_matches_the_term_aware_pde():
    env = env_of(FlatDividendYield(0.03), rate=ZeroCurve(SHORT_PILLARS))
    product = _barrier(BarrierType.UP_OUT, OptionType.CALL, 120.0)
    pde = BarrierPDESolver(params=PDEParams(accuracy="high")).price(product, env)
    from quantark.asset.equity.engine.analytical import BarrierAnalyticalEngine

    assert BarrierAnalyticalEngine().price(product, env) == pytest.approx(pde, abs=3e-5 * S0)   # measured 0.002 bp
