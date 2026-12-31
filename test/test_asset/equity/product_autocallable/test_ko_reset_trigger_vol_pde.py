"""A KO-reset with a separate reset trigger on the Heston / SLV 2D ADI PDE.

The march carries a third surface (triggered, not knocked in, on the second schedule), with the 1D solver's event stages
on every variance node. References: the 1D KO-reset PDE at the flat-vol limit, the Heston Monte Carlo kernel at a real
vol of variance, and the contracts the trigger degenerates to.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from autocall_path_reference import CONTRACTS, MARKETS  # noqa: E402
import autocall_reference_builders as B  # noqa: E402

from quantark.asset.equity.engine.mc.snowball_vol_mc_engines import HestonSnowballMCEngine  # noqa: E402
from quantark.asset.equity.engine.pde import (  # noqa: E402
    HestonKOResetSnowballPDESolver, HestonSLVKOResetSnowballPDESolver)
from quantark.asset.equity.engine.pde.ko_reset_snowball_pde_solver import KOResetSnowballPDESolver  # noqa: E402
from quantark.asset.equity.param import MCParams, PDEParams  # noqa: E402
from quantark.cashleg import (  # noqa: E402
    AccrualLeg, BaseAmount, BaseAmountMode, FixedPayoffLeg, LegDirection, LegSchedule, PaymentTrigger)
from quantark.cashleg.folding import FoldMode, folded_trade_value  # noqa: E402
from quantark.volmodels.heston import HestonParams  # noqa: E402
from quantark.volmodels.slv.leverage import LeverageSurface  # noqa: E402

VOL = 0.22
FLAT = HestonParams(v0=VOL ** 2, kappa=2.0, theta=VOL ** 2, sigma=1e-3, rho=0.0)
HESTON = HestonParams(v0=VOL ** 2, kappa=2.0, theta=VOL ** 2, sigma=0.5, rho=-0.6)
GRID = dict(n_x=201, n_v=21, n_t=250)
SMALL = dict(n_x=81, n_v=12, n_t=126)
CELLS = ["conditional", "conditional_triggered"]
MARKET = MARKETS["1y_flat"]
ENV = B.env(MARKET)


def _product(cell="conditional", **overrides):
    return B.ko_reset_trigger(CONTRACTS[cell], MARKET, **overrides)


CONTRACT = {**{cell: (lambda cell=cell: _product(cell)) for cell in CELLS},
            # exercised half a year after both schedules end: the not-knocked-in surfaces are seeded inside the march
            **{f"{cell}_late_exercise": (lambda cell=cell: _product(cell, maturity=1.5)) for cell in CELLS}}


@pytest.mark.parametrize("name", CONTRACT)
def test_the_flat_vol_limit_is_the_1d_pde(name):
    product = CONTRACT[name]()
    # the gap is the daily knock-in's time step, the plain KO-reset's own: 0.045 at 250 steps, 0.005 at 1000 (either on
    # 201 to 801 spot nodes); nothing depends on the variance, so few variance nodes
    solver = HestonKOResetSnowballPDESolver(FLAT, n_x=201, n_v=12, n_t=1000)
    reference = KOResetSnowballPDESolver(params=PDEParams())
    assert solver.price(product, ENV) == pytest.approx(reference.price(product, ENV), abs=0.01)


@pytest.mark.parametrize("cell", CELLS)
def test_a_real_vol_of_variance_is_the_heston_monte_carlo(cell):
    product = _product(cell)
    prices = [HestonSnowballMCEngine(HESTON, params=MCParams(seed=seed, num_paths=1 << 14)).price(product, ENV)
              for seed in range(8)]
    error = float(np.std(prices, ddof=1)) / len(prices) ** 0.5
    assert HestonKOResetSnowballPDESolver(HESTON, **GRID).price(product, ENV) == pytest.approx(
        float(np.mean(prices)), abs=3.0 * error + 0.02)


def test_the_trigger_changes_the_price():
    """The three contracts the old route could not tell apart."""
    solver = HestonKOResetSnowballPDESolver(HESTON, **SMALL)
    plain = _product(reset_trigger_barrier=None, post_trigger_rebate_rate=None)
    prices = [solver.price(p, ENV) for p in (plain, _product(), _product("conditional_triggered"))]
    assert min(abs(a - b) for a, b in zip(prices, prices[1:] + prices[:1])) > 0.2


def test_a_trigger_at_the_knock_in_level_is_the_plain_ko_reset():
    level = _product().barrier_config.ki_barrier
    plain = _product(reset_trigger_barrier=None, post_trigger_rebate_rate=None)
    solver = HestonKOResetSnowballPDESolver(HESTON, **SMALL)
    assert solver.price(_product(reset_trigger_barrier=level), ENV) == pytest.approx(solver.price(plain, ENV), abs=1e-9)


def test_a_carried_knock_in_does_not_read_the_trigger():
    solver = HestonKOResetSnowballPDESolver(HESTON, **SMALL)
    prices = []
    for overrides in ({}, dict(reset_trigger_barrier=None, post_trigger_rebate_rate=None)):
        product = _product(**overrides)
        product._otc_lifecycle_knocked_in = True
        prices.append(solver.price(product, ENV))
    assert prices[0] == pytest.approx(prices[1], abs=1e-12)


def test_unit_leverage_slv_is_heston():
    leverage = LeverageSurface(time_grid=np.array([0.0, 2.0]), strike_grid=np.array([20.0, 100.0, 400.0]),
                               leverage_grid=np.ones((2, 3)))
    a = HestonKOResetSnowballPDESolver(HESTON, **SMALL).price(_product(), ENV)
    b = HestonSLVKOResetSnowballPDESolver(HESTON, leverage_surface=leverage, **SMALL).price(_product(), ENV)
    assert b == pytest.approx(a, abs=1e-9)


@pytest.mark.parametrize("cell", CELLS)
def test_delta_at_the_flat_vol_limit(cell):
    product = _product(cell)
    delta = HestonKOResetSnowballPDESolver(FLAT, **GRID).calculate_greeks(product, ENV)["delta"]
    assert delta == pytest.approx(KOResetSnowballPDESolver(params=PDEParams()).calculate_greeks(product, ENV)["delta"],
                                  abs=0.01)


@pytest.mark.parametrize("name", CONTRACT)
def test_event_statistics_are_the_1d_solvers_at_the_flat_vol_limit(name):
    product = CONTRACT[name]()
    solver = HestonKOResetSnowballPDESolver(FLAT, **GRID)
    stats = solver.calculate_event_stats(product, ENV)
    reference = KOResetSnowballPDESolver(params=PDEParams()).calculate_event_stats(product, ENV)
    assert stats.pv == pytest.approx(solver.price(product, ENV), abs=1e-9)
    assert abs(stats.reconciliation_error) < 1e-8 and abs(stats.probability_residual) < 1e-6
    np.testing.assert_array_equal(stats.observations.times, reference.observations.times)
    assert stats.observations.probability == pytest.approx(reference.observations.probability, abs=3e-3)
    for row in ("maturity", "ki_settlement"):
        assert getattr(stats, row).probability == pytest.approx(getattr(reference, row).probability, abs=3e-3)
    # as on the 1D solver: the forward pass does not carry the third surface
    assert "knock_in.probability" in stats.unavailable and "trigger_probability" in stats.unavailable


@pytest.mark.parametrize("name", CONTRACT)
def test_folded_cash_legs_equal_the_event_route(name):
    product, solver = CONTRACT[name](), HestonKOResetSnowballPDESolver(HESTON, **SMALL)
    ends = np.array([0.25, 0.5, 0.75, 1.0])
    legs = [AccrualLeg(direction=LegDirection.BUYER_PAYS, rate=0.04, base=BaseAmount(value=100.0,
                       mode=BaseAmountMode.ABSOLUTE), schedule=LegSchedule(
                           period_starts=np.r_[0.0, ends[:-1]], period_ends=ends, payment_times=ends)),
            *(FixedPayoffLeg(direction=LegDirection.BUYER_RECEIVES, amount=2.0, trigger=t)
              for t in (PaymentTrigger.AT_KO, PaymentTrigger.AT_MATURITY_NO_KO, PaymentTrigger.AT_MATURITY_WITH_KI))]
    route = solver.price_with_events(product, ENV)
    expected = route.npv + sum(leg.value(route.event_distribution, ENV, 1.0) for leg in legs)
    total = folded_trade_value(solver, product, ENV, legs, quantity=1.0, unit_notional=1.0, mode=FoldMode.TOTAL).total
    assert total == pytest.approx(expected, abs=1e-6)
