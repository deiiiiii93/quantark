"""AsianOptionMCEngine prices one contract as ``contract_multiplier`` units of the per-unit payoff.

The simulated paths used to return the per-unit value at any multiplier (price ratio 1.000 at 0.01) while
the all-past-fixings branches scaled through ``get_payoff`` -- every branch now scales exactly once, price
and standard error alike, as the analytical engine does.
"""

from datetime import datetime, timedelta

import pytest

from quantark.asset.equity.engine.analytical.asian_option_analytical_engine import AsianOptionAnalyticalEngine
from quantark.asset.equity.engine.mc import AsianOptionMCEngine
from quantark.asset.equity.param import MCParams
from quantark.asset.equity.product.option.asian_option import AsianObservationRecord, AsianOption
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import AsianStrikeType, AveragingType, OptionType
from quantark.util.enum.engine_enums import MonteCarloMethod

MULT = 0.01
VAL = datetime(2026, 11, 5)
METHODS = [MonteCarloMethod.PSEUDO, MonteCarloMethod.QUASI, MonteCarloMethod.RANDOMIZED_QUASI]


def _env(spot=100.0):
    return PricingEnvironment(valuation_date=VAL, spot_quote=SpotQuote(spot=spot),
                              vol_surface=FlatVolSurface(0.2), rate_curve=FlatRateCurve(0.02),
                              div_yield=FlatDividendYield(0.01))


def _simulated(mult, strike_type=AsianStrikeType.FIXED, averaging=AveragingType.ARITHMETIC):
    return AsianOption(strike=100.0, option_type=OptionType.CALL, asian_strike_type=strike_type,
                       averaging_type=averaging, maturity=1.0, initial_price=100.0, num_observations=12,
                       contract_multiplier=mult)


def _partially_fixed(mult):
    records = [AsianObservationRecord(observation_time=-0.5, observed_price=96.0),
               AsianObservationRecord(observation_time=-0.25, observed_price=104.0)]
    records += [AsianObservationRecord(observation_time=k / 4) for k in range(1, 3)]
    return AsianOption(strike=100.0, option_type=OptionType.CALL, maturity=0.5, initial_price=100.0,
                       observation_records=records, contract_multiplier=mult)


def _fully_fixed(mult, strike_type=AsianStrikeType.FIXED):
    records = [AsianObservationRecord(observation_time=-k / 4, observed_price=p)
               for k, p in ((3, 99.0), (2, 106.0), (1, 108.0))]
    return AsianOption(strike=100.0, option_type=OptionType.CALL, asian_strike_type=strike_type,
                       maturity=0.25, initial_price=100.0, observation_records=records, contract_multiplier=mult)


def _run(method, product, env=None):
    engine = AsianOptionMCEngine(MCParams(num_paths=4096, seed=5), method=method)
    price = engine.price(product, env or _env())
    return price, engine.get_last_std_error()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("build", [
    _simulated,
    lambda m: _simulated(m, averaging=AveragingType.GEOMETRIC),
    lambda m: _simulated(m, strike_type=AsianStrikeType.FLOATING),
    _partially_fixed,
], ids=["fixed-arith", "fixed-geo", "floating", "partially-fixed"])
def test_simulated_branches_scale_price_and_std_error(method, build):
    p1, se1 = _run(method, build(1.0))
    pm, sem = _run(method, build(MULT))
    assert p1 > 0.0 and se1 > 0.0
    assert pm == pytest.approx(MULT * p1, rel=1e-12)
    assert sem == pytest.approx(MULT * se1, rel=1e-12)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("strike_type", [AsianStrikeType.FIXED, AsianStrikeType.FLOATING])
def test_fully_fixed_branch_scales_once(method, strike_type):
    """Every fixing past, T > 0: no simulation -- it already scaled via get_payoff and must not double."""
    p1, se1 = _run(method, _fully_fixed(1.0, strike_type), _env(spot=110.0))
    pm, sem = _run(method, _fully_fixed(MULT, strike_type), _env(spot=110.0))
    assert p1 > 0.0 and se1 == 0.0 and sem == 0.0
    assert pm == pytest.approx(MULT * p1, rel=1e-12)


def test_fully_fixed_value_is_the_discounted_settled_payoff():
    env = _env()
    product = _fully_fixed(MULT)
    expected = env.get_discount_factor(0.25) * MULT * max((99.0 + 106.0 + 108.0) / 3.0 - 100.0, 0.0)
    assert _run(MonteCarloMethod.PSEUDO, product, env)[0] == pytest.approx(expected, rel=1e-12)


def test_expiry_instant_scales_once():
    records = [AsianObservationRecord(observation_date=VAL - timedelta(days=91 * k), observed_price=p)
               for k, p in ((3, 99.0), (2, 106.0), (1, 108.0))]

    def build(mult):
        return AsianOption(strike=100.0, option_type=OptionType.CALL, exercise_date=VAL, initial_price=100.0,
                           observation_records=records, contract_multiplier=mult)

    v1, vm = _run(MonteCarloMethod.PSEUDO, build(1.0))[0], _run(MonteCarloMethod.PSEUDO, build(MULT))[0]
    assert v1 > 0.0
    assert vm == pytest.approx(MULT * v1, rel=1e-12)


def test_ratio_matches_the_analytical_twin():
    env = _env()
    analytical = AsianOptionAnalyticalEngine()
    a_ratio = analytical.price(_simulated(MULT), env) / analytical.price(_simulated(1.0), env)
    mc_ratio = _run(MonteCarloMethod.PSEUDO, _simulated(MULT))[0] / _run(MonteCarloMethod.PSEUDO, _simulated(1.0))[0]
    assert a_ratio == pytest.approx(MULT, rel=1e-12)
    assert mc_ratio == pytest.approx(a_ratio, rel=1e-12)
