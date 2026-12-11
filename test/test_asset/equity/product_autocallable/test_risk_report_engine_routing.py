"""The autocallable risk report prices each autocallable on its own engine under every switch.

Before the fix the report's QUAD V1 and PDE routes built the plain snowball engines for a KO-reset (they ignore schedule 2:
a 2Y monthly KO-reset read 20-83 bp of notional rich) and could not price a Phoenix at all; QUAD V2 already dispatched by
exact type. The routing now mirrors the replay engine factory.
"""

import warnings
from datetime import date

import numpy as np
import pytest

from quantark.asset.equity.product.option import SnowballOption
from quantark.asset.equity.product.option.autocallable_package_helpers import create_conditional_snowball
from quantark.asset.equity.product.option.phoenix_helpers import create_standard_phoenix
from quantark.asset.equity.product.option.snowball_config import BarrierConfig
from quantark.asset.equity.report.autocallable_risk_report import _select_snowball_pricing_engine
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment


def ko_reset_2y():
    """2Y monthly KO-reset: knock-out 103 / 15 % p.a.; after a daily-close knock-in at 75 the knock-out drops to 100 / 5 %."""
    return create_conditional_snowball(initial_price=100.0, strike=100.0, maturity=2.0, ko_barrier=103.0, ko_rate=0.15,
                                       rebate_rate=0.15, ki_barrier=75.0, trigger_barrier=75.0,
                                       conditional_ko_barrier=100.0, conditional_coupon=0.05, num_observations=24,
                                       ki_observation_dates=list(np.arange(1, 505) / 252.0))


def phoenix():
    return create_standard_phoenix(initial_price=100.0, strike=100.0, maturity=1.0, ko_barrier=103.0, ki_barrier=75.0,
                                   coupon_barrier=80.0, coupon_rate=0.01, num_observations=12)


def plain():
    return SnowballOption(initial_price=100.0, strike=100.0, maturity=1.0,
                          barrier_config=BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_dates=[0.5, 1.0],
                                                       ki_barrier=75.0, ki_observation_dates=[0.5, 1.0]))


def env(spot):
    return PricingEnvironment(rate_curve=FlatRateCurve(0.02), valuation_date=date(2026, 1, 5), spot_quote=SpotQuote(spot),
                              vol_surface=FlatVolSurface(0.22), div_yield=FlatDividendYield(0.06))


def select(product, preference, quad_engine="v2"):
    engine, _ = _select_snowball_pricing_engine(preference=preference, quad_params=None, pde_params=None, mc_params=None,
                                                quad_engine=quad_engine, product=product)
    return engine


@pytest.mark.parametrize("builder, preference, quad_engine, engine_name", [
    (ko_reset_2y, ("quad",), "v1", "KOResetSnowballQuadEngine"),
    (ko_reset_2y, ("pde",), "v2", "KOResetSnowballPDESolver"),
    (ko_reset_2y, ("quad",), "v2", "KOResetSnowballQuadEngineV2"),
    (ko_reset_2y, ("mc",), "v2", "SnowballMCEngine"),
    (phoenix, ("quad",), "v1", "PhoenixQuadEngine"),
    (phoenix, ("pde",), "v2", "PhoenixPDESolver"),
    (phoenix, ("quad",), "v2", "PhoenixQuadEngineV2"),
    (phoenix, ("mc",), "v2", "PhoenixMCEngine"),
    (plain, ("quad",), "v1", "SnowballQuadEngine"),
    (plain, ("pde",), "v2", "SnowballPDESolver"),
    (plain, ("mc",), "v2", "SnowballMCEngine"),
])
def test_each_autocallable_gets_its_own_engine(builder, preference, quad_engine, engine_name):
    assert type(select(builder(), preference, quad_engine)).__name__ == engine_name


def test_no_product_keeps_the_plain_snowball_engines():
    """The comparison report hands no product (its structures are plain snowballs)."""
    assert type(select(None, ("quad",), "v1")).__name__ == "SnowballQuadEngine"
    assert type(select(None, ("pde",))).__name__ == "SnowballPDESolver"


@pytest.mark.parametrize("spot", [80.0, 90.0, 100.0])
@pytest.mark.parametrize("preference, quad_engine", [(("quad",), "v1"), (("pde",), "v2")])
def test_ko_reset_report_price_matches_quad_v2(preference, quad_engine, spot):
    """The report's V1 / PDE price of a 2Y KO-reset agrees with QUAD V2 to 1 bp of notional (the plain snowball engines
    were 20-83 bp rich here)."""
    product, market = ko_reset_2y(), env(spot)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = select(product, ("quad",), "v2").price(product, market)
        value = select(product, preference, quad_engine).price(product, market)
    assert abs(value - reference) < 0.01  # notional 100: 0.01 = 1 bp
