"""PDE delta of an autocallable at its maturity instant is the slope of the value it reads there.

At zero time to maturity the PDE solvers decide the pending observations on the spot and read a scalar (no grid). That
value is piecewise affine in the spot: a knocked-in note's put (participation, airbag, protection floor), a call rebate,
or a constant. Before the fix the GREEKS readout returned delta 0 for every such note (a knocked-in snowball in its loss
region read 0 where QUAD V1, QUAD V2, MC and the bump all read the participation 0.8).

Each case checks the solver's own delta against the central difference of the solver's own price with a step small
enough to stay inside one affine piece, so it is exact to round-off; and gamma is 0.
"""

import warnings
from datetime import datetime

import pytest

from quantark.asset.equity.engine.pde import KOResetSnowballPDESolver, PhoenixPDESolver, SnowballPDESolver
from quantark.asset.equity.engine.pde_engine import PDEEngine
from quantark.asset.equity.engine.quad.v2 import KOResetSnowballQuadEngineV2, SnowballQuadEngineV2
from quantark.asset.equity.product.option import SnowballOption
from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption
from quantark.asset.equity.product.option.observation_schedule import ObservationRecord, ObservationSchedule
from quantark.asset.equity.product.option.phoenix_helpers import create_standard_phoenix
from quantark.asset.equity.product.option.snowball_config import AccrualConfig, AirbagConfig, BarrierConfig, PayoffConfig
from quantark.asset.equity.riskmeasures import GreeksCalculator
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import GreeksCalculationMode, ObservationType, ProtectionType

H = 1e-4  # central-difference half step: far inside every affine piece of the cases below


def env(spot):
    return PricingEnvironment(rate_curve=FlatRateCurve(0.03), valuation_date=datetime(2026, 3, 16),
                              spot_quote=SpotQuote(spot), vol_surface=FlatVolSurface(0.25),
                              div_yield=FlatDividendYield(0.01))


def _schedule(level, settlement=None):
    return ObservationSchedule(records=[ObservationRecord(observation_time=0.0, barrier=level,
                                                          settlement_time=settlement)])


def expiring(cls=SnowballOption, *, carried=False, reverse=False, payoff=None, airbag=None, settlement=None,
             accrual=None):
    """A note at its maturity instant: knock-out 103 (97 reverse) and knock-in 80 (120 reverse) observed now only."""
    ko, ki = (97.0, 120.0) if reverse else (103.0, 80.0)
    bc = BarrierConfig(ko_barrier=ko, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                       ko_observation_schedule=_schedule(ko, settlement), ki_barrier=ki,
                       ki_observation_type=ObservationType.DISCRETE, ki_observation_schedule=_schedule(ki, settlement))
    kw = dict(initial_price=100.0, strike=100.0, maturity=1.0, barrier_config=bc, is_reverse=reverse,
              payoff_config=payoff or PayoffConfig(protection_type=ProtectionType.PARTIAL, protection_rate=0.3,
                                                   participation_rate=0.8))
    if airbag is not None:
        kw["airbag_config"] = airbag
    if accrual is not None:
        kw["accrual_config"] = accrual
    if cls is KnockOutResetSnowballOption:
        kw["post_barrier_config"] = BarrierConfig(ko_barrier=100.0, ko_rate=0.03, ko_observation_type=ObservationType.DISCRETE,
                                                  ko_observation_schedule=_schedule(100.0, settlement))
    p = cls(**kw, knocked_in_at_valuation=carried)
    p.maturity = 0.0
    return p


def _price(solver, product, spot):
    return solver.price(product, env(spot))


def check(solver_cls, product, spot, want_slope):
    solver = solver_cls()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        greeks = solver.calculate_greeks(product, env(spot))
        fd = (_price(solver_cls(), product, spot + H) - _price(solver_cls(), product, spot - H)) / (2 * H)
    assert greeks["price"] == pytest.approx(_price(solver_cls(), product, spot), rel=1e-14)
    assert greeks["delta"] == pytest.approx(fd, rel=1e-6, abs=1e-9)
    assert greeks["delta"] == pytest.approx(want_slope, rel=1e-12, abs=1e-12)
    assert greeks["gamma"] == 0.0


@pytest.mark.parametrize("solver_cls, cls", [(SnowballPDESolver, SnowballOption),
                                             (KOResetSnowballPDESolver, KnockOutResetSnowballOption)])
@pytest.mark.parametrize("carried, spot, slope", [
    (True, 90.0, 0.8),    # knocked in earlier, in the loss region: participation
    (False, 72.0, 0.8),   # knocked in now (spot below 80), loss region
    (False, 55.0, 0.0),   # knocked in now, on the 30 % floor
    (True, 101.0, 0.0),   # knocked in, above the strike: no loss
    (False, 90.0, 0.0),   # never knocked in: the fixed rebate
    (True, 105.0, 0.0),   # knocked out now: fixed cash
])
def test_expiring_snowball_family_delta_is_the_payoff_slope(solver_cls, cls, carried, spot, slope):
    check(solver_cls, expiring(cls, carried=carried), spot, slope)


def test_expiring_reverse_snowball_knocked_in_has_negative_slope():
    """A reverse note loses as the spot RISES above the strike: slope -participation."""
    check(SnowballPDESolver, expiring(carried=True, reverse=True), 110.0, -0.8)


def test_expiring_airbag_below_its_barrier_reads_the_airbag_participation():
    airbag = AirbagConfig(airbag_barrier=85.0, airbag_participation_rate=0.5, airbag_strike=95.0)
    check(SnowballPDESolver, expiring(carried=True, airbag=airbag), 82.0, 0.5)
    check(SnowballPDESolver, expiring(carried=True, airbag=airbag), 90.0, 0.8)


def test_expiring_never_knocked_in_call_rebate_above_its_strike():
    payoff = PayoffConfig(call_rebate_enabled=True, call_strike=95.0, call_participation_rate=0.6,
                          protection_type=ProtectionType.PARTIAL, protection_rate=0.3, participation_rate=0.8)
    check(SnowballPDESolver, expiring(payoff=payoff), 100.0, 0.6)
    check(SnowballPDESolver, expiring(payoff=payoff), 90.0, 0.0)


def test_expiring_delta_is_discounted_like_the_price():
    """A redemption paid after the maturity instant: price and delta both carry DF(payment)."""
    product = expiring(carried=True, settlement=0.05)
    solver = SnowballPDESolver()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        greeks = solver.calculate_greeks(product, env(90.0))
    df = solver.price(product, env(90.0)) / product.get_payoff(90.0, env(90.0), knocked_in=True)
    assert greeks["delta"] == pytest.approx(0.8 * df, rel=1e-12)


def test_expiring_phoenix_knocked_in_delta_is_the_put_slope():
    product = create_standard_phoenix(initial_price=100.0, strike=100.0, maturity=1.0, ko_barrier=103.0, ki_barrier=80.0,
                                      coupon_barrier=80.0, coupon_rate=0.01, num_observations=1)
    product.knocked_in_at_valuation = True
    product.maturity = 0.0
    check(PhoenixPDESolver, product, 90.0, 1.0)


@pytest.mark.parametrize("cls, v2", [(SnowballOption, SnowballQuadEngineV2),
                                     (KnockOutResetSnowballOption, KOResetSnowballQuadEngineV2)])
def test_pde_auto_delta_agrees_with_quad_v2_at_expiry(cls, v2):
    """AUTO reads the PDE engine's own Greeks; at expiry it now agrees with QUAD V2 (it read 0 against 0.8)."""
    product, market = expiring(cls, carried=True), env(90.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pde = GreeksCalculator(greeks_mode=GreeksCalculationMode.AUTO).calculate(
            product=product, pricing_env=market, engine=PDEEngine(), greeks=["delta"])
        quad = GreeksCalculator(greeks_mode=GreeksCalculationMode.AUTO).calculate(
            product=product, pricing_env=market, engine=v2(), greeks=["delta"])
    assert pde["delta"] == pytest.approx(quad["delta"], rel=1e-9)
    assert pde["delta"] == pytest.approx(0.8, rel=1e-12)


@pytest.mark.parametrize("solver_cls, cls", [(SnowballPDESolver, SnowballOption),
                                             (KOResetSnowballPDESolver, KnockOutResetSnowballOption)])
def test_expiring_annualized_knock_in_slope_carries_the_product_tenor(solver_cls, cls):
    """``is_annualized_ki`` scales the put by the knocked-in leg's tenor (the KO-reset's post-knock-in tenor): the
    solver's delta is the central difference of its own price (no slope code in the expectation) and is non-zero."""
    product = expiring(cls, carried=True, accrual=AccrualConfig(is_annualized=False, is_annualized_ki=True))
    solver = solver_cls()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        delta = solver.calculate_greeks(product, env(90.0))["delta"]
        fd = (_price(solver_cls(), product, 90.0 + H) - _price(solver_cls(), product, 90.0 - H)) / (2 * H)
    assert delta == pytest.approx(fd, rel=1e-6)
    assert delta != 0.0


def test_expiring_knock_in_termination_note_never_knocked_in_call_rebate():
    """The knock-in-termination solver's expired note: never knocked in, the call rebate's slope (it read 0)."""
    from quantark.asset.equity.engine.pde import KITerminationSnowballPDESolver
    from quantark.asset.equity.product.option.ki_termination_snowball_option import KnockInTerminationSnowballOption

    payoff = PayoffConfig(call_rebate_enabled=True, call_strike=95.0, call_participation_rate=0.6,
                          protection_type=ProtectionType.PARTIAL, protection_rate=0.3, participation_rate=0.8)
    check(KITerminationSnowballPDESolver, expiring(KnockInTerminationSnowballOption, payoff=payoff), 100.0, 0.6)
    check(KITerminationSnowballPDESolver, expiring(KnockInTerminationSnowballOption, payoff=payoff), 72.0, 0.8)


@pytest.mark.parametrize("post_trigger_rate, slope", [(None, 0.6), (0.02, 0.0)])
def test_expiring_ko_reset_never_knocked_in_rebates_read_the_pre_knock_in_tenor(post_trigger_rate, slope):
    """A flat (not annualized) call rebate on a KO-reset: V0's slope; triggered with a post-trigger rate (call rebates
    refused with it, so a fixed rebate there) 0. Untriggered note, spot between the trigger and the knock-out."""
    payoff = PayoffConfig(call_rebate_enabled=post_trigger_rate is None, call_strike=95.0, call_participation_rate=0.6,
                          protection_type=ProtectionType.PARTIAL, protection_rate=0.3, participation_rate=0.8)
    product = expiring(KnockOutResetSnowballOption, payoff=payoff, accrual=AccrualConfig(is_annualized=False))
    check(KOResetSnowballPDESolver, product, 100.0, slope)
