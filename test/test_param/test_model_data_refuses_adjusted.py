"""Engines that read a model's own data refuse an adjusted surface (0.19.0, spec A1).

``parallel_shifted`` on SABR / Vanna-Volga surfaces now returns the same class carrying ``iv_shift`` (it used to be a
``ParallelShiftVolSurface`` wrapper these engines refused by type). SABR MC reads the SABR parameters, the VV barrier
engine the quotes, the local-vol family the grid's ``iv_grid`` -- none applies the field, so pricing would silently
ignore the bump. They refuse it instead, as before.
"""
from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.mc import SABRMCEngine
from quantark.asset.equity.param import MCParams
from quantark.asset.equity.product.option import EuropeanVanillaOption
from quantark.util.enum import OptionType
from quantark.param import FlatRateCurve, SpotQuote
from quantark.param.vol.sabr.sabr_surface import SABRVolSurface
from quantark.param.vol.vol_surface import GridVolSurface, require_unadjusted_model_surface
from quantark.priceenv import PricingEnvironment
from quantark.util.exceptions import MarketDataError


def test_helper_is_a_no_op_for_unadjusted_surfaces():
    surface = SABRVolSurface.from_params(alpha=0.2, beta=1.0, rho=-0.3, nu=0.4)
    require_unadjusted_model_surface(surface, "x")
    require_unadjusted_model_surface(None, "x")


@pytest.mark.parametrize("adjust", [lambda s: s.parallel_shifted(0.01), lambda s: s.adjusted(scale=1.1)])
def test_sabr_mc_refuses_an_adjusted_sabr_surface(adjust):
    surface = adjust(SABRVolSurface.from_params(alpha=0.2, beta=1.0, rho=-0.3, nu=0.4, maturity=1.0))
    env = PricingEnvironment(rate_curve=FlatRateCurve(rate=0.0), valuation_date=datetime(2026, 6, 24),
                             spot_quote=SpotQuote(spot=100.0), vol_surface=surface)
    option = EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0)
    with pytest.raises(MarketDataError, match="adjustment fields"):
        SABRMCEngine(params=MCParams(num_paths=1000, time_steps=4, seed=1)).price(option, env)


def test_grid_adjusted_is_refused_by_the_helper():
    grid = GridVolSurface(strikes=[90.0, 110.0], maturities=[0.5, 1.0], iv_grid=np.full((2, 2), 0.2))
    require_unadjusted_model_surface(grid.parallel_shifted(0.01), "local_vol")      # native: still a plain grid
    with pytest.raises(MarketDataError, match="adjustment fields"):
        require_unadjusted_model_surface(grid.adjusted(shift=0.01), "local_vol")
