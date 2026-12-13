"""Autocallable notes built from existing products by helpers (spec 2026-12-10 N1-N5, D10/D14-D16, A3/A4/A10/A13).

Three layers:

1. validation of each helper's terms;
2. exact pointwise payoff identities (A4): on grids of maturity closes, knock-in closes and knock-out records, the
   quantity-weighted cash of the legs (knock-out record payoffs, never-knocked-in V0, knocked-in V1, knock-in
   settlement) equals the target payoff to 1e-12 relative; the booster package also equals the three-snowball
   replication record by record and close by close;
3. every helper priced on MC, PDE, QUAD V1 and QUAD V2 (legs summed with their quantities) against its pinned
   independent path-wise reference cells (A3 tolerances: ``check_mc`` / ``check_grid``).

MC standard error of a two-leg package: each leg is priced with the same seed and the legs' standard errors are added
with their absolute quantities (sum of |q| x SE). That bounds the package's true standard error from above whatever the
correlation between the legs, so the MC bound is never too tight.
"""
import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pytest

TEST_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TEST_ROOT))

from autocall_path_reference import CONTRACTS, MARKETS, S0, check_grid, check_mc  # noqa: E402
from autocall_reference_builders import env, ki_times, ko_times  # noqa: E402

from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine  # noqa: E402
from quantark.asset.equity.engine.pde_engine import PDEEngine  # noqa: E402
from quantark.asset.equity.engine.quad.engine_switch import create_quad_v2_engine  # noqa: E402
from quantark.asset.equity.engine.quad.v1.ki_termination import KITerminationSnowballQuadEngine  # noqa: E402
from quantark.asset.equity.engine.quad.v1.ko_reset import KOResetSnowballQuadEngine  # noqa: E402
from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine  # noqa: E402
from quantark.asset.equity.param import MCParams  # noqa: E402
from quantark.asset.equity.product.option import (KnockInTerminationSnowballOption,  # noqa: E402
                                                  KnockOutResetSnowballOption, ProductLeg, SnowballOption,
                                                  create_booster_legs, create_conditional_snowball,
                                                  create_ki_fixed_loss_snowball, create_ki_rebate_snowball_legs,
                                                  create_ki_termination_snowball)
from quantark.asset.equity.product.option.snowball_config import (AccrualConfig, BarrierConfig,  # noqa: E402
                                                                  PayoffConfig)
from quantark.util.enum import ProtectionType  # noqa: E402
from quantark.util.enum.option_enums import ObservationType  # noqa: E402
from quantark.util.exceptions import ValidationError  # noqa: E402

REL = 1e-12


# ---------------------------------------------------------------------------------------------------------------------
# Helper inputs from the reference contracts and markets
# ---------------------------------------------------------------------------------------------------------------------
def _clock(market):
    return dict(initial_price=S0, maturity=float(market.years), ko_observation_dates=ko_times(market))


def _ko_levels(contract, market):
    levels = [float(b) for b in contract.ko_barrier]
    return levels[0] if len(levels) == 1 else levels[:len(ko_times(market))]


def ki_termination_note(contract_name="ki_termination", market_name="1y_flat"):
    c, m = CONTRACTS[contract_name], MARKETS[market_name]
    return create_ki_termination_snowball(
        **_clock(m), ki_observation_dates=ki_times(m), put_strike=c.strike, floor_strike=c.strike - c.floor * S0,
        ko_barrier=_ko_levels(c, m), ko_rate=c.coupon, rebate_rate=c.rebate, ki_barrier=c.ki_barrier)


def ki_fixed_loss_note(contract_name="ki_fixed_loss", market_name="1y_flat"):
    c, m = CONTRACTS[contract_name], MARKETS[market_name]
    return create_ki_fixed_loss_snowball(
        **_clock(m), ki_observation_dates=ki_times(m), ki_loss=c.loss, ko_barrier=_ko_levels(c, m), ko_rate=c.coupon,
        rebate_rate=c.rebate, ki_barrier=c.ki_barrier)


def ki_rebate_legs(contract_name="ki_rebate", market_name="1y_flat"):
    c, m = CONTRACTS[contract_name], MARKETS[market_name]
    return create_ki_rebate_snowball_legs(
        **_clock(m), ki_observation_dates=ki_times(m), ko_barrier=_ko_levels(c, m), ko_rate=c.coupon,
        rebate_rate=c.rebate, ki_barrier=c.ki_barrier, ki_rebate_rate=c.ki_rebate,
        ki_rebate_strike=c.ki_rebate_strike)


def conditional_note(contract_name="conditional", market_name="1y_flat"):
    c, m = CONTRACTS[contract_name], MARKETS[market_name]
    return create_conditional_snowball(
        **_clock(m), ki_observation_dates=ki_times(m), strike=c.strike, ko_barrier=_ko_levels(c, m), ko_rate=c.coupon,
        rebate_rate=c.rebate, ki_barrier=c.ki_barrier, trigger_barrier=c.trigger,
        conditional_ko_barrier=[float(b) for b in c.conditional_ko_barrier][0],
        conditional_coupon=c.conditional_coupon, conditional_rebate_rate=c.conditional_rebate,
        triggered_at_valuation=c.triggered)


def booster_legs(contract_name="booster", market_name="1y_flat"):
    c, m = CONTRACTS[contract_name], MARKETS[market_name]
    return create_booster_legs(**_clock(m), ko_barriers=_ko_levels(c, m), participation=c.booster_participation)


def as_legs(built):
    return built if isinstance(built, tuple) else (ProductLeg(built, 1.0),)


@pytest.mark.parametrize("fixed_loss", [False, True], ids=["spot_linked", "fixed_loss"])
def test_daily_ki_termination_at_spot_90_matches_refined_v2(fixed_loss):
    """A unit principal, daily KI and ten KO dates. The fixed loss reaches its floor at the KI level."""
    from quantark.asset.equity.param.quad_v2_params import QuadV2Params
    from test_asset.equity.product_other.test_quad_v2_engine import environment

    terms = dict(initial_price=100.0, maturity=1.0, contract_multiplier=0.01,
                 ko_rate=0.15, rebate_rate=0.15, ko_barrier=100.0,
                 ko_observation_dates=[day / 365 for day in (102, 120, 152, 182, 214, 242, 273, 305, 337, 365)],
                 ki_observation_dates=[day / 365 for day in range(1, 366)])
    if fixed_loss:
        product = create_ki_fixed_loss_snowball(**terms, ki_loss=0.20, ki_barrier=80.0)
    else:
        product = create_ki_termination_snowball(**terms, put_strike=100.0, ki_barrier=75.0)
    market = environment(spot=90.0, vol=0.22, r=0.02, q=0.06)
    reference = create_quad_v2_engine(product, QuadV2Params(cells_per_sd=8.0)).price(product, market)
    engine = KITerminationSnowballQuadEngine()
    value = engine.price(product, market)
    assert abs(value - reference) * 10000 < 0.01
    statistics = engine.calculate_event_stats(product, market)
    assert statistics.pv == value
    assert abs(statistics.reconciliation_error) < 1e-11


# ---------------------------------------------------------------------------------------------------------------------
# 1. Validation
# ---------------------------------------------------------------------------------------------------------------------
class _Dummy:
    pass


@pytest.mark.parametrize("quantity", [0.0, 0, float("nan"), float("inf"), True, "1"])
def test_product_leg_refuses_a_bad_quantity(quantity):
    with pytest.raises(ValidationError):
        ProductLeg(ki_termination_note(), quantity)


def test_product_leg_refuses_a_non_product_and_stores_a_float():
    with pytest.raises(ValidationError):
        ProductLeg(_Dummy(), 1.0)
    leg = ProductLeg(ki_termination_note(), -2)
    assert isinstance(leg.quantity, float) and leg.quantity == -2.0


def test_product_leg_is_frozen():
    leg = ProductLeg(ki_termination_note(), 1.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        leg.quantity = 3.0


def _n1(**over):
    kw = dict(initial_price=100.0, maturity=1.0, put_strike=100.0, floor_strike=70.0, ko_barrier=103.0, ko_rate=0.18,
              rebate_rate=0.18, ki_barrier=75.0)
    kw.update(over)
    return create_ki_termination_snowball(**kw)


@pytest.mark.parametrize("over", [dict(floor_strike=101.0), dict(floor_strike=-0.5), dict(put_strike=150.0,
                                  floor_strike=40.0), dict(put_strike=0.0), dict(initial_price=-1.0),
                                  dict(maturity=0.0), dict(ko_barrier=[]), dict(ki_barrier=-75.0),
                                  dict(ko_rate=float("nan")), dict(contract_multiplier=0.0),
                                  dict(ko_observation_dates=[])])
def test_ki_termination_refuses(over):
    with pytest.raises(ValidationError):
        _n1(**over)


def test_ki_termination_builds_the_termination_product_with_a_partial_floor():
    p = _n1()
    assert type(p) is KnockInTerminationSnowballOption
    assert p.strike == 100.0 and p.payoff_config.protection_type == ProtectionType.PARTIAL
    assert p.payoff_config.protection_rate == pytest.approx(0.30, rel=REL)
    assert p.barrier_config.ki_observation_type == ObservationType.DISCRETE and not p.barrier_config.ki_continuous
    assert len(p.barrier_config.ko_observation_schedule.records) == 12
    assert len(p.barrier_config.ki_observation_schedule.records) == 252
    no_floor = _n1(floor_strike=None)
    assert no_floor.payoff_config.protection_type == ProtectionType.NONE


def _n2(**over):
    kw = dict(initial_price=100.0, maturity=1.0, ki_loss=0.2, ko_barrier=103.0, ko_rate=0.18, rebate_rate=0.18,
              ki_barrier=75.0)
    kw.update(over)
    return create_ki_fixed_loss_snowball(**kw)


@pytest.mark.parametrize("loss", [-0.01, 1.01, float("nan")])
def test_ki_fixed_loss_refuses_a_loss_outside_zero_one(loss):
    with pytest.raises(ValidationError):
        _n2(ki_loss=loss)


@pytest.mark.parametrize("loss", [0.0, 1.0])
def test_ki_fixed_loss_accepts_the_end_points(loss):
    assert _n2(ki_loss=loss).payoff_config.protection_rate == loss


def test_ki_fixed_loss_strike_is_the_highest_knock_in_level_plus_the_loss():
    p = _n2(ki_barrier=[70.0 + 0.02 * i for i in range(252)])
    assert p.strike == pytest.approx(70.0 + 0.02 * 251 + 20.0, rel=REL)
    assert p.payoff_config.participation_rate == 1.0 and p.airbag_config.airbag_barrier is None


def _n3(**over):
    kw = dict(initial_price=100.0, maturity=1.0, ko_barrier=100.0, ko_rate=0.053, rebate_rate=0.04, ki_barrier=80.0,
              ki_rebate_rate=0.005, ki_rebate_strike=90.0)
    kw.update(over)
    return create_ki_rebate_snowball_legs(**kw)


@pytest.mark.parametrize("over", [dict(ki_rebate_rate=-0.001), dict(ki_rebate_rate=0.6, maturity=2.0),
                                  dict(ki_rebate_rate=0.6, maturity=2.0, ki_rebate_strike=None),
                                  dict(ki_rebate_strike=0.0), dict(ki_rebate_rate=float("inf"))])
def test_ki_rebate_refuses(over):
    with pytest.raises(ValidationError):
        _n3(**over)


def test_ki_rebate_floor_reads_the_built_legs_tenor():
    _, short = _n3(maturity=2.0)
    tenor = short.product.get_contract_tenor()
    assert short.quantity == -1.0
    assert short.product.payoff_config.protection_rate == 0.005 * tenor
    assert short.product.airbag_config.airbag_strike == 90.0 + 0.005 * tenor * 100.0


def test_ki_rebate_leg_shapes():
    main, rebate = _n3(ki_rebate_strike=None)
    assert (main.quantity, rebate.quantity) == (1.0, 1.0)
    assert main.product.payoff_config.protection_type == ProtectionType.FULL
    assert rebate.product.barrier_config.ki_barrier is None and not rebate.product.payoff_config.include_principal


def _n4(**over):
    kw = dict(initial_price=100.0, strike=100.0, maturity=1.0, ko_barrier=103.0, ko_rate=0.18, rebate_rate=0.18,
              ki_barrier=75.0, trigger_barrier=85.0, conditional_ko_barrier=100.0, conditional_coupon=0.08,
              conditional_rebate_rate=0.08)
    kw.update(over)
    return create_conditional_snowball(**kw)


@pytest.mark.parametrize("over", [dict(trigger_barrier=70.0), dict(trigger_barrier=104.0),
                                  dict(conditional_ko_observation_dates=[0.5]), dict(protection_rate=1.2),
                                  dict(participation_rate=0.0), dict(strike=-1.0)])
def test_conditional_refuses(over):
    with pytest.raises(ValidationError):
        _n4(**over)


def test_conditional_books_the_ko_reset_with_the_trigger():
    p = _n4(triggered_at_valuation=True)
    assert type(p) is KnockOutResetSnowballOption and p.has_reset_trigger and p.triggered_at_valuation
    assert p.effective_post_trigger_rebate_rate == 0.08
    assert _n4(conditional_rebate_rate=None).post_trigger_rebate_rate is None


def _n5(**over):
    kw = dict(initial_price=100.0, maturity=1.0, ko_barriers=110.0, participation=0.5)
    kw.update(over)
    return create_booster_legs(**kw)


@pytest.mark.parametrize("over", [dict(participation=0.0), dict(participation=1.01), dict(participation=-0.2),
                                  dict(ko_barriers=99.0), dict(ko_barriers=[99.0] + [110.0] * 11),
                                  dict(ko_barriers=[110.0] * 11), dict(ko_barriers=[])])
def test_booster_refuses(over):
    with pytest.raises(ValidationError):
        _n5(**over)


def test_booster_accepts_full_participation_and_a_first_level_at_the_initial_price():
    legs = _n5(participation=1.0, ko_barriers=[100.0] + [110.0] * 11)
    assert legs[0].product.knocked_in_at_valuation


def test_booster_knocked_in_leg_carries_a_knock_in_level_at_the_initial_price_on_the_knock_out_dates():
    a, b = _n5()
    assert a.product.knocked_in_at_valuation and a.product.barrier_config.ki_barrier == 100.0
    assert a.product.barrier_config.ki_observation_dates == a.product.barrier_config.ko_observation_dates
    assert b.product.barrier_config.ki_barrier is None and not b.product.knocked_in_at_valuation


# ---------------------------------------------------------------------------------------------------------------------
# 2. Exact pointwise payoff identities (A4)
# ---------------------------------------------------------------------------------------------------------------------
SPOTS = np.concatenate([np.linspace(0.5, 260.0, 521), [70.0, 75.0, 80.0, 85.0, 99.999, 100.0, 100.001, 103.0, 110.0]])
MULTIPLIERS = (1.0, 3.0)


def _close(a, b):
    assert a == pytest.approx(b, rel=REL, abs=0.0), (a, b)


def _ko_payoffs(product, e):
    return np.asarray(product.get_ko_observation_profile(e)["payoffs"], dtype=float)


def _package_ko_payoffs(legs, e):
    return sum(leg.quantity * _ko_payoffs(leg.product, e) for leg in legs)


def _maturity_cash(product, knocked_in, spot, e):
    """A leg's maturity cash when the note is not knocked out: V1 when the leg is knocked in (the note knocked in and
    the leg monitors the knock-in, or the leg is knocked in at valuation), else V0."""
    if product.knocked_in_at_valuation or (knocked_in and product.has_ki_barrier):
        return product.get_maturity_payoff_v1(spot, e)
    return product.get_maturity_payoff_v0(spot, e)


def _package(legs, knocked_in, spot, e):
    return sum(leg.quantity * _maturity_cash(leg.product, knocked_in, spot, e) for leg in legs)


def _ko_reset_ko_payoffs(product, profile, e):
    """A knock-out-reset schedule's record cash, as the engines pay it: principal + S0 x rate x accrual factor."""
    principal = product.initial_price * product.contract_multiplier
    return np.asarray([principal + principal * rate * product.compute_ko_accrual_factor(t, record, e)
                       for t, rate, record in zip(profile["observation_times"], profile["rates"],
                                                  profile["records"])])


def _snowball_ko_targets(product, coupon, e):
    t = np.asarray(product.get_ko_observation_profile(e)["observation_times"], dtype=float)
    principal = product.initial_price * product.contract_multiplier
    return principal + coupon * t * product.initial_price * product.contract_multiplier


@pytest.mark.parametrize("multiplier", MULTIPLIERS)
def test_ki_termination_settlement_is_the_floored_put_on_the_knock_in_close(multiplier):
    m = MARKETS["2y_term"]
    kp, kb = 100.0, 70.0
    p = create_ki_termination_snowball(**_clock(m), ki_observation_dates=ki_times(m), put_strike=kp, floor_strike=kb,
                                       ko_barrier=103.0, ko_rate=0.18, rebate_rate=0.18, ki_barrier=75.0,
                                       contract_multiplier=multiplier)
    e = env(m)
    principal = S0 * multiplier
    for s in SPOTS:
        _close(p.get_knock_in_settlement(s, e), principal + max(kb - kp, min(s - kp, 0.0)) * multiplier)
    np.testing.assert_allclose(_ko_payoffs(p, e), _snowball_ko_targets(p, 0.18, e), rtol=REL, atol=0.0)
    _close(p.get_maturity_payoff_v0(S0, e), principal + 0.18 * 2.0 * principal)


@pytest.mark.parametrize("multiplier", MULTIPLIERS)
@pytest.mark.parametrize("loss", [0.0, 0.2, 1.0])
def test_ki_fixed_loss_settlement_is_the_principal_less_the_loss_on_every_knock_in_close(loss, multiplier):
    m = MARKETS["1y_flat"]
    levels = [70.0 + 0.02 * i for i in range(252)]   # per-record knock-in levels
    p = create_ki_fixed_loss_snowball(**_clock(m), ki_observation_dates=ki_times(m), ki_loss=loss, ko_barrier=103.0,
                                      ko_rate=0.18, rebate_rate=0.18, ki_barrier=levels, contract_multiplier=multiplier)
    e = env(m)
    principal = S0 * multiplier
    for s in SPOTS[SPOTS <= max(levels)]:
        _close(p.get_knock_in_settlement(s, e), principal * (1.0 - loss))
    np.testing.assert_allclose(_ko_payoffs(p, e), _snowball_ko_targets(p, 0.18, e), rtol=REL, atol=0.0)
    _close(p.get_maturity_payoff_v0(S0, e), principal + 0.18 * principal)


@pytest.mark.parametrize("multiplier", MULTIPLIERS)
@pytest.mark.parametrize("strike", [90.0, None])
@pytest.mark.parametrize("market_name", ["1y_flat", "2y_term"])
def test_ki_rebate_package_cash(market_name, strike, multiplier):
    m = MARKETS[market_name]
    c, k, rebate = 0.053, 0.005, 0.04
    legs = create_ki_rebate_snowball_legs(**_clock(m), ki_observation_dates=ki_times(m), ko_barrier=100.0, ko_rate=c,
                                          rebate_rate=rebate, ki_barrier=80.0, ki_rebate_rate=k,
                                          ki_rebate_strike=strike, contract_multiplier=multiplier)
    e = env(m)
    tenor = legs[0].product.get_contract_tenor()
    assert tenor == float(m.years)
    principal = S0 * multiplier
    np.testing.assert_allclose(_package_ko_payoffs(legs, e), _snowball_ko_targets(legs[0].product, c, e), rtol=REL,
                               atol=0.0)
    for s in SPOTS:
        _close(_package(legs, False, s, e), principal + rebate * tenor * principal)
        if strike is not None and s == strike:
            continue   # the one close where the target's "at or below" and the package's "below" differ
        pays = strike is None or s <= strike
        _close(_package(legs, True, s, e), principal + k * tenor * principal * pays)


def test_ki_rebate_package_at_exactly_the_strike_pays_the_principal():
    """At a maturity close exactly on the strike the package pays the principal alone (strictly below pays); a single
    close has zero probability, so no price moves."""
    legs = _n3()
    _close(_package(legs, True, 90.0, None), 100.0)
    _close(_package(legs, True, np.nextafter(90.0, 0.0), None), 100.5)


@pytest.mark.parametrize("multiplier", MULTIPLIERS)
def test_conditional_note_cash(multiplier):
    m = MARKETS["2y_term"]
    p = create_conditional_snowball(**_clock(m), ki_observation_dates=ki_times(m), strike=100.0, ko_barrier=103.0,
                                    ko_rate=0.18, rebate_rate=0.18, ki_barrier=75.0, trigger_barrier=85.0,
                                    conditional_ko_barrier=100.0, conditional_coupon=0.08,
                                    conditional_rebate_rate=0.08, contract_multiplier=multiplier)
    e = env(m)
    principal = S0 * multiplier
    pre, post = p.get_pre_ko_observation_profile(e), p.get_post_ko_observation_profile(e)
    t = np.asarray(pre["observation_times"], dtype=float)
    np.testing.assert_allclose(post["observation_times"], t, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(pre["barriers"], 103.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(post["barriers"], 100.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(_ko_reset_ko_payoffs(p, pre, e), principal + 0.18 * t * principal, rtol=REL,
                               atol=0.0)
    np.testing.assert_allclose(_ko_reset_ko_payoffs(p, post, e), principal + 0.08 * t * principal, rtol=REL,
                               atol=0.0)
    assert p.resolve_reset_trigger_levels(e) == [85.0] * len(ki_times(m))
    for s in SPOTS:
        _close(p.get_maturity_payoff_v0(s, e), principal + 0.18 * 2.0 * principal)
        _close(p.get_maturity_payoff_v0_triggered(s, e), principal + 0.08 * 2.0 * principal)
        _close(p.get_maturity_payoff_v1(s, e), principal + min(s - 100.0, 0.0) * multiplier)


def _booster_target_maturity(s, levels, p, multiplier):
    b1, bn = levels[0], levels[-1]
    return (S0 + p * (bn - S0) - p * max(b1 - s, 0.0) - (1.0 - p) * max(S0 - s, 0.0)) * multiplier


BOOSTER_CASES = [("booster", "1y_flat"), ("booster", "2y_term"), ("booster_step", "1y_flat"),
                 ("booster_step", "2y_term")]


def _three_snowball_replication(levels, p, m, multiplier):
    """The booster as three snowballs on the booster's knock-out dates: (+1) a knocked-in note with principal, strike
    B_1, knock-out coupons (B_k - S0) / S0; (-(1 - p)) the same knocked-in note without principal, its loss floored
    at B_1 - S0; (+p) a note with no knock-in, no principal, zero coupons and rebate (B_N - S0) / S0. Flat amounts."""
    times = ko_times(m)
    rates = [(b - S0) / S0 for b in levels]

    def note(include_principal, protection, knocked_in, rebate=0.0, coupons=None):
        if knocked_in:
            bc = BarrierConfig(ko_barrier=list(levels), ko_rate=rates, ko_observation_dates=list(times),
                               ki_barrier=S0, ki_observation_type=ObservationType.DISCRETE,
                               ki_observation_dates=list(times))
        else:
            bc = BarrierConfig(ko_barrier=list(levels), ko_rate=coupons, ko_observation_dates=list(times))
        payoff = (PayoffConfig(rebate_rate=rebate, include_principal=include_principal) if protection is None else
                  PayoffConfig(rebate_rate=rebate, include_principal=include_principal,
                               protection_type=ProtectionType.PARTIAL, protection_rate=protection))
        return SnowballOption(initial_price=S0, strike=levels[0], maturity=float(m.years), barrier_config=bc,
                              payoff_config=payoff, accrual_config=AccrualConfig(is_annualized=False),
                              contract_multiplier=multiplier, knocked_in_at_valuation=knocked_in)

    return (ProductLeg(note(True, None, True), 1.0),
            ProductLeg(note(False, (levels[0] - S0) / S0, True), -(1.0 - p)),
            ProductLeg(note(False, None, False, rebate=(levels[-1] - S0) / S0, coupons=0.0), p))


@pytest.mark.parametrize("multiplier", MULTIPLIERS)
@pytest.mark.parametrize("contract_name, market_name", BOOSTER_CASES)
def test_booster_package_cash_and_three_snowball_replication(contract_name, market_name, multiplier):
    c, m = CONTRACTS[contract_name], MARKETS[market_name]
    p = c.booster_participation
    levels = [float(b) for b in c.ko_levels(len(ko_times(m)))]
    legs = create_booster_legs(**_clock(m), ko_barriers=levels, participation=p, contract_multiplier=multiplier)
    replication = _three_snowball_replication(levels, p, m, multiplier)
    e = env(m)
    ko_target = np.asarray([(S0 + p * (b - S0)) * multiplier for b in levels])
    np.testing.assert_allclose(_package_ko_payoffs(legs, e), ko_target, rtol=REL, atol=0.0)
    np.testing.assert_allclose(_package_ko_payoffs(legs, e), _package_ko_payoffs(replication, e), rtol=REL, atol=0.0)
    for s in np.concatenate([SPOTS, levels]):
        target = _booster_target_maturity(s, levels, p, multiplier)
        for knocked_in in (False, True):   # no knock-in barrier on the note: the cash cannot depend on it
            package = _package(legs, knocked_in, s, e)
            _close(package, target)
            _close(package, _package(replication, knocked_in, s, e))


def test_booster_package_legs_v1_v0_read_the_right_state():
    """The rebate leg has no knock-in, so it only ever pays V0; the knocked-in leg only ever pays V1 at maturity."""
    a, b = _n5()
    assert not b.product.has_ki_barrier and a.product.knocked_in_at_valuation


# ---------------------------------------------------------------------------------------------------------------------
# 3. Engine cells against the pinned path-wise references (AC6, A3)
# ---------------------------------------------------------------------------------------------------------------------
MC_PATHS = 65536

_V1_ENGINES = {
    SnowballOption: SnowballQuadEngine,
    KnockOutResetSnowballOption: KOResetSnowballQuadEngine,
    KnockInTerminationSnowballOption: KITerminationSnowballQuadEngine,
}


def _mc_package(legs, e):
    """(price, standard error): legs on the same seed, standard errors added with |quantity| (an upper bound)."""
    price = se = 0.0
    for leg in legs:
        mc = SnowballMCEngine(params=MCParams(seed=11, num_paths=MC_PATHS, use_qmc=False, use_antithetic=True))
        price += leg.quantity * mc.price(leg.product, e)
        se += abs(leg.quantity) * mc.get_last_std_error()
    return price, se


def _grid_package(legs, e, engine):
    total = 0.0
    for leg in legs:
        if engine == "pde":
            pricer = PDEEngine()
        elif engine == "quad_v1":
            pricer = _V1_ENGINES[type(leg.product)]()
        else:
            pricer = create_quad_v2_engine(leg.product, None)
        total += leg.quantity * pricer.price(leg.product, e)
    return total


BUILDERS = {
    "ki_termination": ki_termination_note,
    "ki_fixed_loss": ki_fixed_loss_note,
    "ki_rebate": ki_rebate_legs,
    "ki_rebate_always": ki_rebate_legs,
    "conditional": conditional_note,
    "booster": booster_legs,
    "booster_step": booster_legs,
}
CELLS = [(c, mk) for c in BUILDERS for mk in ("1y_flat", "2y_term")]
ENGINES = ("mc", "pde", "quad_v1", "quad_v2")


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("contract_name, market_name", CELLS, ids=["|".join(c) for c in CELLS])
def test_helper_matches_the_path_reference(contract_name, market_name, engine):
    legs = as_legs(BUILDERS[contract_name](contract_name, market_name))
    e = env(MARKETS[market_name])
    if engine == "mc":
        price, se = _mc_package(legs, e)
        check_mc(price, se, contract_name, market_name)
    else:
        check_grid(_grid_package(legs, e, engine), contract_name, market_name)


def test_booster_knocked_in_leg_is_priced_knocked_in_on_every_engine():
    """A13: the knocked-in leg's value differs from the same contract not knocked in (whose knock-in level at the
    initial price is then live), so every engine reads the knocked-in state."""
    a, _ = booster_legs()
    e = env(MARKETS["1y_flat"])
    live = SnowballOption(initial_price=a.product.initial_price, strike=a.product.strike, maturity=1.0,
                          barrier_config=a.product.barrier_config, payoff_config=a.product.payoff_config,
                          airbag_config=a.product.airbag_config, accrual_config=a.product.accrual_config)
    for engine in ("pde", "quad_v1", "quad_v2"):
        knocked, fresh = (_grid_package((ProductLeg(x, 1.0),), e, engine) for x in (a.product, live))
        assert not math.isclose(knocked, fresh, rel_tol=1e-6), engine
