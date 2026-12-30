"""The local-vol PDE checks how far its auto grid reaches before pricing, in the model's own standard deviations.

The grid is sized on the environment's vol quote at the strike. Away from the strike the local vol can be far higher, so
the grid could end before a loss cap's kink and truncate the price (up to 0.76 per 100 on a stored index surface).
"""
from __future__ import annotations

import logging
from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.pde import (
    LocalVolAmericanPDESolver,
    LocalVolBarrierPDESolver,
    LocalVolSnowballPDESolver,
)
from quantark.asset.equity.engine.pde.grid import GridConfig
from quantark.asset.equity.engine.pde.local_vol_pde_solver import LocalVolPDESolver
from quantark.asset.equity.engine.pde.local_vol_surface import LOCAL_VOL_REACH_STD, local_vol_reach
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import AmericanOption, BarrierOption, EuropeanVanillaOption
from quantark.asset.equity.product.option.snowball_helpers import create_standard_snowball
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, GridVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import BarrierType, ObservationType, OptionType
from quantark.util.enum.option_enums import ProtectionType
from quantark.util.exceptions import PricingError
from quantark.volmodels.localvol import LocalVolSurface

STRIKES = np.array([40.0, 60.0, 80.0, 100.0, 120.0, 160.0])
SKEW = LocalVolSurface(strike_grid=STRIKES, time_grid=np.array([0.1, 2.0]),
                       lv_grid=np.array([[0.70, 0.50, 0.33, 0.22, 0.20, 0.22]] * 2))


def _env(vol: float, spot: float = 80.0) -> PricingEnvironment:
    return PricingEnvironment(
        spot_quote=SpotQuote(spot=spot), vol_surface=FlatVolSurface(volatility=vol),
        rate_curve=FlatRateCurve(rate=0.02), div_yield=FlatDividendYield(div_yield=0.04),
        valuation_date=datetime(2024, 1, 1))


def _surface_env(surface) -> PricingEnvironment:
    base = _env(0.2, spot=100.0)
    return PricingEnvironment(spot_quote=base.spot_quote, vol_surface=surface, rate_curve=base.rate_curve,
                              div_yield=base.div_yield, valuation_date=base.valuation_date)


def _capped(cap: float = 0.6):
    product = create_standard_snowball(initial_price=100.0, strike=100.0, maturity=2.0)
    product.payoff_config = replace(product.payoff_config, protection_type=ProtectionType.PARTIAL, protection_rate=cap)
    return product


def _price(vol: float, grid: GridConfig = None, product=None) -> float:
    params = PDEParams() if grid is None else PDEParams(grid=grid)
    return LocalVolSnowballPDESolver(params=params, local_vol_surface=SKEW).price(product or _capped(), _env(vol))


def test_reach_on_a_flat_surface_is_the_lognormal_distance():
    flat = LocalVolSurface(strike_grid=np.array([50.0, 200.0]), time_grid=np.array([0.0]), lv_grid=np.full((1, 2), 0.3))
    lo, hi = local_vol_reach(flat, 100.0, 1.44, 0.0, LOCAL_VOL_REACH_STD)
    h = LOCAL_VOL_REACH_STD * 0.3 * 1.2
    np.testing.assert_allclose([lo, hi], [100.0 * np.exp(-h), 100.0 * np.exp(h)], rtol=1e-12)
    lo_q, hi_q = local_vol_reach(flat, 100.0, 1.44, -0.05, LOCAL_VOL_REACH_STD)                # a falling forward moves only the lower edge
    assert lo_q == pytest.approx(lo * np.exp(-0.05 * 1.44), rel=1e-12) and hi_q == pytest.approx(hi, rel=1e-12)


@pytest.mark.parametrize("spot", [20.0, 80.0, 500.0])
def test_reach_brackets_the_spot_wherever_it_sits_on_the_strike_grid(spot):
    lo, hi = local_vol_reach(SKEW, spot, 1.0, 0.0, LOCAL_VOL_REACH_STD)
    assert 0.0 < lo < spot < hi and np.isfinite(hi)
    if spot == 20.0:                                                      # below every strike: the first vol carries on
        assert lo == pytest.approx(20.0 * np.exp(-LOCAL_VOL_REACH_STD * 0.70), rel=1e-12)


@pytest.mark.parametrize("vol", [0.10, 0.15, 0.22, 0.60])
def test_a_loss_capped_note_does_not_depend_on_the_vol_quote(vol):
    """The quote only sizes the grid. Before the check, 0.10, 0.15 and 0.22 were 3.2, 1.1 and 0.13 per 100 too low."""
    wide = _price(0.40, GridConfig(num_std=9.0, points=1200))
    assert _price(vol) == pytest.approx(wide, abs=3e-3)


def test_the_bound_grid_reaches_the_local_vol_distance_and_a_wide_quote_is_left_alone():
    solver = LocalVolPDESolver(local_vol_surface=SKEW)
    option = EuropeanVanillaOption(strike=100.0, maturity=1.0, option_type=OptionType.PUT)
    for vol, extends in ((0.10, True), (1.50, False)):
        env = _env(vol)
        request = solver.grid_request(option, solver.market_snapshot(option, env), 1.0)
        layout = solver.grid_binder.bind(request, solver.market_snapshot(option, env))
        plain = solver.grid_binder.bind(replace(request, reach_prices=()), solver.market_snapshot(option, env))
        lo, hi = layout.spatial.bounds
        assert lo <= request.reach_prices[0] * (1 + 1e-12) and hi >= request.reach_prices[1] * (1 - 1e-12)
        assert (layout.spatial.bounds != plain.spatial.bounds) is extends


def test_explicit_bounds_win_and_a_short_one_is_warned_about(caplog):
    grid = GridConfig(bounds=(45.0, None))
    solver = LocalVolSnowballPDESolver(params=PDEParams(grid=grid), local_vol_surface=SKEW)
    with caplog.at_level(logging.WARNING):
        solver.price(_capped(), _env(0.21))
    assert any("stop short of" in r.getMessage() for r in caplog.records)


def test_bumped_greeks_reuse_the_base_grid():
    greeks = LocalVolSnowballPDESolver(local_vol_surface=SKEW).calculate_greeks(_capped(), _env(0.15))
    wide = LocalVolSnowballPDESolver(params=PDEParams(grid=GridConfig(num_std=14.0, points=1200)),
                                     local_vol_surface=SKEW).calculate_greeks(_capped(), _env(0.30))
    assert greeks["delta"] == pytest.approx(wide["delta"], abs=2e-3)


STEEP = GridVolSurface(list(STRIKES), [0.1, 0.5, 1.0, 2.0],
                       np.tile([0.62, 0.46, 0.32, 0.22, 0.17, 0.14], (4, 1)))


def _touch_out():
    return BarrierOption(strike=100.0, option_type=OptionType.PUT, barrier=125.0, barrier_type=BarrierType.UP_OUT,
                         maturity=1.0, observation_type=ObservationType.DISCRETE,
                         observation_dates=[0.25, 0.5, 0.75, 1.0])


@pytest.mark.parametrize("solver_class, product", [
    (LocalVolPDESolver, lambda: EuropeanVanillaOption(strike=100.0, maturity=1.0, option_type=OptionType.PUT)),
    (LocalVolAmericanPDESolver, lambda: AmericanOption(strike=100.0, maturity=1.0, option_type=OptionType.PUT)),
    (LocalVolBarrierPDESolver, _touch_out),
    (LocalVolSnowballPDESolver, _capped),
], ids=["european", "american", "barrier", "snowball"])
def test_the_grid_frozen_for_greeks_is_the_grid_the_price_binds(solver_class, product):
    """A bump context binds its layout outside the price's own call, where no surface is built yet. It must still be
    sized on the surface built from the environment, or base and bumped prices sit on different grids (1e-4 on a
    one-year European before ``request_geometry`` entered the surface scope)."""
    product = product()
    env = _surface_env(STEEP)
    solver = solver_class()
    context = solver.create_bump_context(product, env)
    assert context._frozen_base_layout.request.reach_prices
    assert context.price(product, env) == solver.price(product, env)


def test_a_grid_request_without_the_surface_is_refused():
    solver, option = LocalVolPDESolver(), EuropeanVanillaOption(strike=100.0, maturity=1.0, option_type=OptionType.PUT)
    env = _surface_env(STEEP)
    with pytest.raises(PricingError, match="needs the local-vol surface"):
        solver.grid_request(option, solver.market_snapshot(option, env), 1.0)
