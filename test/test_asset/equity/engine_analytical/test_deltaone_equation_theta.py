"""DeltaOneEngine.equation_theta_components (spec .ship/2026-12-10-theta-equation-view, Decision 11 / AC9)."""

from datetime import datetime
import math

import pytest

from quantark.asset.equity.engine.analytical.deltaone_engine import DeltaOneEngine
from quantark.asset.equity.product.deltaone import Futures, SpotInstrument
from quantark.asset.equity.riskmeasures.greeks.theta_decomposition import EQUATION_THETA_NAMES
from quantark.param import FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.param.carry import FlatCarryYield, FlatDividendYield
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import DeltaOneType

S, R, Q, M, T = 100.0, 0.03, 0.02, 300.0, 0.5


def _env(carry_input: bool = False) -> PricingEnvironment:
    div = FlatCarryYield(carry_yield=R - Q) if carry_input else FlatDividendYield(div_yield=Q)
    return PricingEnvironment(
        spot_quote=SpotQuote(spot=S), vol_surface=FlatVolSurface(0.2), rate_curve=FlatRateCurve(R),
        div_yield=div, valuation_date=datetime(2026, 12, 9),
    )


def _futures(**kw) -> Futures:
    return Futures(underlying="X", multiplier=M, maturity=T, **kw)


@pytest.mark.parametrize("carry_input", [False, True])
def test_theoretical_futures_follow_the_margined_equation(carry_input):
    engine, env = DeltaOneEngine(), _env(carry_input)
    product = _futures(basis=2.0, basis_decay_rate=1.5)
    out = engine.equation_theta_components(product, env)
    greeks = engine.calculate_greeks(product, env)
    s_delta = S * M * math.exp((R - Q) * T)
    assert tuple(out) == EQUATION_THETA_NAMES
    assert out["diffusion_theta"] == 0.0
    assert out["funding_theta"] == pytest.approx(-R * s_delta / 365.0, rel=1e-12)
    assert out["dividend_theta"] == pytest.approx(Q * s_delta / 365.0, rel=1e-12)
    assert out["carry_theta"] == pytest.approx(-(R - Q) * s_delta / 365.0, rel=1e-12)
    assert out["discount_theta"] == 0.0
    assert out["event_theta"] == 0.0
    basis_decay = M * 2.0 * 1.5 * math.exp(-1.5 * T) / 365.0
    assert out["theta_residual"] == pytest.approx(basis_decay, rel=1e-9)
    summing = ("diffusion_theta", "funding_theta", "dividend_theta", "event_theta", "theta_residual")
    assert sum(out[n] for n in summing) == pytest.approx(greeks["theta"], rel=1e-12)


def test_calculate_greeks_is_unchanged_by_the_new_method():
    engine, env, product = DeltaOneEngine(), _env(), _futures()
    before = engine.calculate_greeks(product, env)
    engine.equation_theta_components(product, env)
    assert engine.calculate_greeks(product, env) == before
    assert not set(EQUATION_THETA_NAMES) & set(before)


def test_mtm_futures_report_zero():
    engine = DeltaOneEngine(use_market_price=True)
    product = _futures(market_price=101.0)
    assert engine.equation_theta_components(product, _env()) == {n: 0.0 for n in EQUATION_THETA_NAMES}


def test_spot_instrument_reports_zero():
    spot = SpotInstrument(underlying="X", deltaone_type=DeltaOneType.STOCK)
    out = DeltaOneEngine().equation_theta_components(spot, _env())
    assert out == {n: 0.0 for n in EQUATION_THETA_NAMES}


def test_non_delta_one_product_is_refused_like_calculate_greeks():
    from quantark.asset.equity.product.option.european_vanilla_option import EuropeanVanillaOption
    from quantark.util.enum import OptionType
    from quantark.util.exceptions import PricingError

    call = EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0)
    with pytest.raises(PricingError):
        DeltaOneEngine().equation_theta_components(call, _env())


def test_expired_futures_report_zero():
    out = DeltaOneEngine().equation_theta_components(Futures(underlying="X", multiplier=M, maturity=0.0), _env())
    assert out == {n: 0.0 for n in EQUATION_THETA_NAMES}
