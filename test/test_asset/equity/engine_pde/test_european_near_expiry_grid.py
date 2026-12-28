"""The default European PDE grid up to three months to expiry, against Black-Scholes on strike 100."""
from datetime import datetime

import pytest

from quantark.asset.equity.engine.analytical import BlackScholesEngine
from quantark.asset.equity.engine.pde import AmericanPDESolver, EuropeanPDESolver, LocalVolPDESolver
from quantark.asset.equity.engine.pde.barrier_pde_solver import BarrierPDESolver
from quantark.asset.equity.engine.pde.double_barrier_pde_solver import DoubleBarrierPDESolver
from quantark.asset.equity.engine.pde.grid import GridConfig
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import AmericanOption, EuropeanVanillaOption
from quantark.execution import PricingRequest, PricingSession
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import OptionType

BS = BlackScholesEngine()
PUT, CALL = OptionType.PUT, OptionType.CALL


def env(spot, vol=0.22):
    return PricingEnvironment(spot_quote=SpotQuote(spot), vol_surface=FlatVolSurface(vol), rate_curve=FlatRateCurve(0.03),
                              div_yield=FlatDividendYield(0.01), valuation_date=datetime(2026, 9, 15))


def european(maturity, kind=PUT, strike=100.0):
    return EuropeanVanillaOption(strike=strike, maturity=maturity, option_type=kind)


#: the worst default error was 1.1e-3 (one day, 45 % volatility); measured now 1.0e-4 up to 22 %, 2.1e-4 at 45 %
@pytest.mark.parametrize("days", [0.5, 1, 2, 5, 14, 30, 91])
@pytest.mark.parametrize("vol, bound", [(0.08, 1.1e-4), (0.22, 1.1e-4), (0.45, 2.2e-4)])
def test_the_default_price_is_close_to_black_scholes(days, vol, bound):
    solver = EuropeanPDESolver()
    for spot in (80.0, 92.0, 97.0, 100.0, 103.0, 110.0, 130.0):
        for kind in (PUT, CALL):
            option, market = european(days / 365.0, kind), env(spot, vol)
            assert solver.price(option, market) == pytest.approx(BS.price(option, market), abs=bound), (spot, kind)


def test_the_delta_at_the_strike_a_day_before_expiry():
    option, market = european(1 / 365.0), env(100.0, 0.45)
    up, down = (BS.price(option, env(100.0 + h, 0.45)) for h in (0.01, -0.01))
    # 1.0e-3 before
    assert EuropeanPDESolver().calculate_greeks(option, market)["delta"] == pytest.approx((up - down) / 0.02, abs=2e-4)


@pytest.mark.parametrize("grid", [GridConfig(points=400, steps_per_day=4), GridConfig(points=600, time_steps=50)])
def test_an_explicit_grid_is_left_alone(grid):
    params = PDEParams(grid=grid)
    for days in (1, 30):
        option = european(days / 365.0)
        assert EuropeanPDESolver(params).price(option, env(97.0)) == EuropeanPDESolver(
            params, near_expiry_grid=False).price(option, env(97.0))


def test_beyond_three_months_nothing_changes():
    option = european(0.2501)
    assert EuropeanPDESolver().price(option, env(97.0)) == EuropeanPDESolver(near_expiry_grid=False).price(option, env(97.0))
    option = european(0.2499)
    assert EuropeanPDESolver().price(option, env(97.0)) != EuropeanPDESolver(near_expiry_grid=False).price(option, env(97.0))


def test_the_bump_context_keeps_the_setting():
    for solver in (EuropeanPDESolver(), EuropeanPDESolver(near_expiry_grid=False)):
        assert solver.create_bump_context(european(0.1), env(100.0)).near_expiry_grid is solver.near_expiry_grid


@pytest.mark.parametrize("refined", [True, False])
def test_a_pricing_session_prices_on_the_solver_s_own_grid(refined):
    solver, option, market = EuropeanPDESolver(near_expiry_grid=refined), european(5 / 365.0), env(97.0)
    with PricingSession() as session:
        other = EuropeanPDESolver(near_expiry_grid=not refined)
        session.execute(other, PricingRequest(product=option, pricing_env=market))       # fills the shared caches first
        result = session.execute(solver, PricingRequest(product=option, pricing_env=market))
    assert float(result.value) == solver.price(option, market) != other.price(option, market)


def test_a_knock_in_and_the_local_vol_route_keep_the_preset_grid():
    """A live knock-in is vanilla less knock-out: refining the vanilla alone would break the cancellation."""
    for solver in (BarrierPDESolver(PDEParams()), DoubleBarrierPDESolver(PDEParams())):
        assert solver._vanilla_solver().near_expiry_grid is False
    assert LocalVolPDESolver().near_expiry_grid is False


def test_the_default_american_put_is_not_below_the_european():
    for days in (1, 5, 30, 91, 92):
        for spot in (80.0, 100.0, 110.0, 130.0):
            american = AmericanPDESolver().price(AmericanOption(strike=110.0, maturity=days / 365.0, option_type=PUT), env(spot))
            assert american >= EuropeanPDESolver().price(european(days / 365.0, strike=110.0), env(spot)) - 1e-5, (days, spot)
