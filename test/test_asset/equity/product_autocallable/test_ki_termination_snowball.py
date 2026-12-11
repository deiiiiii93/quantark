"""KnockInTerminationSnowballOption: a knock-in ends the note and settles on the knock-in close (spec 2026-12-10 N1).

Product contract (T2); the engine tests (AC1-AC3) follow in the engine sections below.
"""
import math
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from autocall_path_reference import CONTRACTS, MARKETS, check_grid, check_mc  # noqa: E402
from autocall_reference_builders import barrier_config, env, ki_termination, snowball  # noqa: E402

from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine  # noqa: E402
from quantark.asset.equity.engine.pde.ki_termination_snowball_pde_solver import (  # noqa: E402
    KITerminationSnowballPDESolver)
from quantark.asset.equity.engine.pde_engine import PDEEngine  # noqa: E402
from quantark.asset.equity.engine.pde.grid.config import GridConfig  # noqa: E402
from quantark.asset.equity.param import MCParams, PDEParams  # noqa: E402
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote  # noqa: E402
from quantark.priceenv import PricingEnvironment  # noqa: E402
from quantark.util.enum.engine_enums import MonteCarloMethod  # noqa: E402

from quantark.asset.equity.product.option import KnockInTerminationSnowballOption, SnowballOption  # noqa: E402
from quantark.asset.equity.product.option.observation_schedule import (LIFECYCLE_KNOCKED_IN,  # noqa: E402
                                                                       ObservationRecord, ObservationSchedule)
from quantark.asset.equity.product.option.snowball_config import (AccrualConfig, BarrierConfig,  # noqa: E402
                                                                  PayoffConfig)
from quantark.util.enum import ProtectionType  # noqa: E402
from quantark.util.enum.option_enums import ObservationType  # noqa: E402
from quantark.util.exceptions import ValidationError  # noqa: E402

CONTRACT = CONTRACTS["ki_termination"]
MARKET = MARKETS["1y_flat"]


def product(**over):
    p = ki_termination(CONTRACT, MARKET)
    return p if not over else KnockInTerminationSnowballOption(
        initial_price=100.0, strike=over.pop("strike", 100.0), maturity=1.0,
        barrier_config=over.pop("barrier_config", p.barrier_config),
        payoff_config=over.pop("payoff_config", p.payoff_config), accrual_config=AccrualConfig(), **over)


# ---------------------------------------------------------------------------------------------------------------------
# settlement amount (D7)
@pytest.mark.parametrize("spot", [74.0, 60.0, 30.0, 5.0])
def test_settlement_is_the_floored_put_on_the_knock_in_close(spot):
    """principal + max(-floor * S0, min(S - K, 0)): the floored loss with K = 100, floor 30 % (Kb = 70)."""
    assert product().get_knock_in_settlement(spot) == pytest.approx(100.0 + max(-30.0, min(spot - 100.0, 0.0)),
                                                                     rel=0, abs=1e-12)


def test_settlement_equals_the_snowball_knock_in_payoff():
    p = product()
    for spot in (10.0, 50.0, 74.9):
        assert p.get_knock_in_settlement(spot) == p.get_maturity_payoff_v1(spot)


# ---------------------------------------------------------------------------------------------------------------------
# refusals (D8, A6, A12)
def test_continuous_knock_in_is_refused():
    bc = barrier_config(CONTRACT, MARKET)
    cont = replace(bc, ki_observation_type=ObservationType.CONTINUOUS, ki_continuous=True,
                   ki_observation_schedule=None)
    with pytest.raises(ValidationError, match="DISCRETE"):
        product(barrier_config=cont)


def test_disable_ko_after_ki_is_refused():
    with pytest.raises(ValidationError, match="disable_ko_after_ki"):
        product(barrier_config=replace(barrier_config(CONTRACT, MARKET), disable_ko_after_ki=True))


def test_reverse_is_refused():
    with pytest.raises(ValidationError):
        product(is_reverse=True)


def test_knocked_in_at_valuation_is_refused_under_every_spelling():
    with pytest.raises(ValidationError, match="knocked in"):
        product(knocked_in_at_valuation=True)
    p = product()
    with pytest.raises(ValidationError, match="knocked in"):
        p.knocked_in_at_valuation = True
    with pytest.raises(ValidationError, match="knocked in"):
        setattr(p, LIFECYCLE_KNOCKED_IN, True)
    assert p.knocked_in_at_valuation is False


def test_no_knock_in_barrier_is_a_plain_snowball_contract():
    bc = BarrierConfig(ko_barrier=103.0, ko_rate=0.18, ko_observation_type=ObservationType.DISCRETE,
                       ko_observation_schedule=barrier_config(CONTRACT, MARKET).ko_observation_schedule)
    p = product(barrier_config=bc)
    assert not p.has_ki_barrier


# ---------------------------------------------------------------------------------------------------------------------
# decisions at the valuation instant (A11, D12)
def _at_zero(ko_level, ki_level):
    sched = lambda level: ObservationSchedule(records=[ObservationRecord(observation_time=t, barrier=level)  # noqa: E731
                                                       for t in (0.0, 0.5, 1.0)])
    bc = BarrierConfig(ko_barrier=ko_level, ko_rate=0.10, ko_observation_type=ObservationType.DISCRETE,
                       ko_observation_schedule=sched(ko_level), ki_barrier=ki_level,
                       ki_observation_type=ObservationType.DISCRETE, ki_observation_schedule=sched(ki_level))
    return KnockInTerminationSnowballOption(initial_price=100.0, strike=100.0, maturity=1.0, barrier_config=bc,
                                            payoff_config=PayoffConfig(protection_type=ProtectionType.PARTIAL,
                                                                       protection_rate=0.3))


def test_knock_in_at_valuation_instant_terminates():
    p = _at_zero(103.0, 75.0)
    d = p.decide_observations_at_valuation(70.0, env(MARKET))
    assert d.terminated_at_knock_in and not d.knocked_in and not d.knocked_out
    assert d.settlement_amount == p.get_knock_in_settlement(70.0)
    assert d.ki_record.observation_time == 0.0


def test_knock_out_wins_a_tie_at_valuation():
    p = _at_zero(60.0, 75.0)                               # 70 breaches both: the knock-out wins
    d = p.decide_observations_at_valuation(70.0, env(MARKET))
    assert d.knocked_out and not d.terminated_at_knock_in


def test_nothing_at_valuation():
    d = _at_zero(103.0, 75.0).decide_observations_at_valuation(90.0, env(MARKET))
    assert not (d.knocked_out or d.knocked_in or d.terminated_at_knock_in)


def test_carried_knock_in_is_refused():
    with pytest.raises(ValidationError):
        _at_zero(103.0, 75.0).decide_observations_at_valuation(90.0, env(MARKET), knocked_in=True)


# ---------------------------------------------------------------------------------------------------------------------
# schedules, theta events, cache key
def test_knock_in_settlements_are_paid_on_the_record():
    records = product().resolve_ki_settlements(env(MARKET))
    assert len(records) == 252
    assert all(r.settlement_time == pytest.approx(r.observation_time, abs=1e-12) for r in records)


def test_theta_step_with_a_knock_in_record_is_an_event():
    p = product()
    labels = p.theta_step_events(env(MARKET), 1.0 / 252.0, None)
    assert "barrier_observation" in labels


def test_cache_key_differs_from_the_plain_snowball():
    p, s = product(), snowball(CONTRACT, MARKET)
    assert p.cache_key() != s.cache_key()
    assert p.cache_key()["product_type"] == "KnockInTerminationSnowballOption"
    assert p != s and isinstance(p, SnowballOption)


# =====================================================================================================================
# MC engine (T3: AC1-AC3 Monte Carlo parts)
def mc_engine(seed=11, num_paths=32768, **kw):
    return SnowballMCEngine(params=MCParams(seed=seed, num_paths=num_paths, use_qmc=False, use_antithetic=True), **kw)


def flat_env(spot, rate=0.03, div=0.01, vol=0.25):
    return PricingEnvironment(rate_curve=FlatRateCurve(rate), valuation_date=datetime(2026, 3, 16),
                              spot_quote=SpotQuote(spot), vol_surface=FlatVolSurface(vol),
                              div_yield=FlatDividendYield(div))


def _records(level, times, settlement=None):
    return ObservationSchedule(records=[
        ObservationRecord(observation_time=t, barrier=level,
                          settlement_time=None if settlement is None else settlement.get(t))
        for t in times])


def _two_level(ko_level, ki_level, ko_times, ki_times, *, ki_settlement=None, maturity=1.0, protection=0.3):
    bc = BarrierConfig(ko_barrier=ko_level, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                       ko_observation_schedule=_records(ko_level, ko_times), ki_barrier=ki_level,
                       ki_observation_type=ObservationType.DISCRETE,
                       ki_observation_schedule=_records(ki_level, ki_times, ki_settlement))
    payoff = (PayoffConfig(rebate_rate=0.05) if protection is None else
              PayoffConfig(rebate_rate=0.05, protection_type=ProtectionType.PARTIAL, protection_rate=protection))
    return KnockInTerminationSnowballOption(initial_price=100.0, strike=100.0, maturity=maturity, barrier_config=bc,
                                            accrual_config=AccrualConfig(is_annualized=False), payoff_config=payoff)


@pytest.mark.parametrize("market", list(MARKETS))
def test_mc_matches_the_path_reference(market):
    """AC1: every pinned ki_termination cell within 3 combined standard errors."""
    m = MARKETS[market]
    mc = mc_engine(num_paths=65536)
    price = mc.price(ki_termination(CONTRACT, m), env(m))
    check_mc(price, mc.get_last_std_error(), "ki_termination", market)


def test_mc_without_a_knock_in_barrier_is_the_plain_snowball():
    """AC2 (A5): no knock-in records, same seed: the plain snowball to 1e-12 relative."""
    bc = BarrierConfig(ko_barrier=103.0, ko_rate=0.18, ko_observation_type=ObservationType.DISCRETE,
                       ko_observation_schedule=barrier_config(CONTRACT, MARKET).ko_observation_schedule)
    n1 = product(barrier_config=bc)
    plain = SnowballOption(initial_price=100.0, strike=100.0, maturity=1.0, barrier_config=bc,
                           payoff_config=n1.payoff_config, accrual_config=AccrualConfig())
    a = mc_engine(num_paths=8192).price(n1, env(MARKET))
    b = mc_engine(num_paths=8192).price(plain, env(MARKET))
    assert a == pytest.approx(b, rel=1e-12, abs=0.0)


def test_mc_knock_in_at_the_valuation_instant_pays_the_settlement_discounted():
    """AC2: a knock-in record at t = 0 breached by the known spot ends the note on every path; its cash is paid at
    the record's own settlement."""
    p = _two_level(103.0, 75.0, (0.5, 1.0), (0.0, 0.5, 1.0), ki_settlement={0.0: 0.02})
    e = flat_env(70.0)
    price = mc_engine(num_paths=4096).price(p, e)
    expected = p.get_knock_in_settlement(70.0, e) * e.get_discount_factor(0.02)
    assert price == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("spot, outcome", [(70.0, "terminated"), (110.0, "knocked_out"), (90.0, "alive")])
def test_mc_expired_note_is_decided_on_the_spot(spot, outcome):
    """Zero time to maturity: the observations now are decided on the known spot, the knock-in terminating."""
    p = _two_level(103.0, 75.0, (0.0,), (0.0,), ki_settlement={0.0: 0.01})
    p.maturity = 0.0
    e = flat_env(spot)
    price = mc_engine(num_paths=64).price(p, e)
    if outcome == "terminated":
        expected = p.get_knock_in_settlement(spot, e) * e.get_discount_factor(0.01)
    elif outcome == "knocked_out":
        expected = float(p.get_ko_observation_profile(e)["payoffs"][0])
    else:
        expected = p.get_maturity_payoff_v0(spot, e)
    assert price == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_mc_same_instant_knock_out_and_knock_in_pays_the_knock_out():
    """AC2 / D12(c): knock-out level 60 under knock-in level 75 on two shared dates. At 0.5 the note either knocks
    out (S >= 60, a tie in [60, 75] included) or terminates on its knock-in close (S < 60): it never reaches 1.0.
    One integral over the first fixing."""
    from scipy import integrate
    from scipy.stats import norm

    times = (0.5, 1.0)
    p = _two_level(60.0, 75.0, times, times, protection=None)
    spot, rate, div, vol, t1 = 70.0, 0.03, 0.01, 0.25, 0.5
    e = flat_env(spot, rate, div, vol)
    ko_cash = float(p.get_ko_observation_profile(e)["payoffs"][0])
    mu, sd = math.log(spot) + (rate - div - 0.5 * vol * vol) * t1, vol * math.sqrt(t1)
    p_ko = norm.sf((math.log(60.0) - mu) / sd)
    ki_part, _ = integrate.quad(lambda x: p.get_knock_in_settlement(math.exp(x), e) * norm.pdf(x, mu, sd),
                                mu - 12.0 * sd, math.log(60.0), epsabs=1e-12, epsrel=1e-12)
    expected = math.exp(-rate * t1) * (ko_cash * p_ko + ki_part)
    mc = mc_engine(num_paths=200_000)
    price = mc.price(p, e)
    assert abs(price - expected) <= 4.0 * mc.get_last_std_error()


def test_mc_parallel_batches_price_the_termination():
    """The Dask batch route prices through the same kernel: it agrees with the serial route statistically."""
    m = MARKETS["1y_flat"]
    serial = mc_engine(num_paths=16384)
    batched = mc_engine(seed=29, num_paths=16384, use_dask=True, num_batches=2)
    a = serial.price(ki_termination(CONTRACT, m), env(m))
    b = batched.price(ki_termination(CONTRACT, m), env(m))
    se = math.hypot(serial.get_last_std_error(), batched.get_last_std_error())
    assert abs(a - b) <= 4.0 * se


def test_mc_routes_without_a_termination_kernel_are_not_implemented():
    """RQMC (direct and session spec) and cash-leg folding are not built for this product: refused loudly, never
    priced as a plain snowball."""
    p, e = ki_termination(CONTRACT, MARKET), env(MARKET)
    rqmc = SnowballMCEngine(params=MCParams(seed=3, num_paths=1024), method=MonteCarloMethod.RANDOMIZED_QUASI)
    with pytest.raises(NotImplementedError):
        rqmc.price(p, e)
    with pytest.raises(NotImplementedError):
        rqmc.build_rqmc_session_spec(p, e)
    with pytest.raises(NotImplementedError):
        mc_engine(num_paths=256).price_folded(p, e, SimpleNamespace(is_empty=False))


# ---------------------------------------------------------------------------------------------------------------------
# MC event statistics (AC3, A1)
def _stats(engine_factory=lambda: mc_engine(seed=5, num_paths=16384), market="1y_flat"):
    m = MARKETS[market]
    p, e = ki_termination(CONTRACT, m), env(m)
    stats = engine_factory().calculate_event_stats(p, e)
    return stats, engine_factory().price(p, e), p, e


def test_mc_event_statistics_pv_is_the_price_and_the_family_is_ki_termination():
    stats, price, _, _ = _stats()
    assert stats.pv == price
    assert stats.product_family == "ki_termination"
    assert not stats.rebased


def test_mc_event_statistics_partition_and_reconcile():
    stats, _, _, _ = _stats()
    assert abs(stats.probability_residual) <= 1e-12
    assert abs(stats.reconciliation_error) <= 1e-9 * abs(stats.pv)
    assert stats.ledger.total_discounted_cash == pytest.approx(stats.total_discounted_cash, rel=1e-12)


def test_mc_event_statistics_termination_rows_are_the_knock_in_settlement():
    stats, _, p, e = _stats()
    term, row = stats.termination, stats.ki_settlement
    records = p.resolve_ki_settlements(e)
    assert term.size == len(records)
    assert set(term.event) == {"ki_settlement"}
    assert term.times.tolist() == [r.observation_time for r in records]
    assert term.payment_times.tolist() == [r.settlement_time for r in records]
    assert float(term.probability.sum()) == pytest.approx(row.probability, rel=1e-12)
    assert float(term.discounted_cash.sum()) == pytest.approx(row.discounted_cash, rel=1e-12)
    assert float(term.cash_to_pay.sum()) == pytest.approx(row.cash_to_pay, rel=1e-12)
    assert row.time == records[-1].observation_time and row.payment_time == records[-1].settlement_time
    assert row.probability > 0.05
    # a knock-in ends the note: knocked in before any knock-out IS terminated
    assert stats.knock_in.probability == pytest.approx(row.probability, rel=1e-12)
    assert np.all(np.diff(term.survival) <= 1e-15)


def test_mc_event_statistics_expected_lifetime_uses_the_knock_in_time():
    stats, _, _, _ = _stats()
    obs, term = stats.observations, stats.termination
    expected = (float(np.sum(obs.probability * obs.times)) + stats.maturity.probability * stats.maturity.time
                + float(np.sum(term.probability * term.times)))
    assert stats.expected_lifetime == pytest.approx(expected, rel=1e-12)
    assert stats.expected_lifetime < float(np.sum(obs.probability * obs.times)) + (
        1.0 - float(obs.probability.sum())) * stats.maturity.time


def test_mc_event_statistics_on_parallel_batches_carry_standard_errors():
    stats, price, _, _ = _stats(lambda: mc_engine(seed=5, num_paths=16384, use_dask=True, num_batches=4))
    assert stats.pv == price
    assert stats.standard_errors is not None
    assert abs(stats.probability_residual) <= 1e-12


def test_mc_event_statistics_without_a_knock_in_barrier():
    bc = BarrierConfig(ko_barrier=103.0, ko_rate=0.18, ko_observation_type=ObservationType.DISCRETE,
                       ko_observation_schedule=barrier_config(CONTRACT, MARKET).ko_observation_schedule)
    stats = mc_engine(num_paths=4096).calculate_event_stats(product(barrier_config=bc), env(MARKET))
    assert stats.product_family == "ki_termination"
    assert stats.termination.size == 0 and stats.ki_settlement.probability == 0.0
    assert abs(stats.probability_residual) <= 1e-12


def test_event_statistics_shape_rules_for_the_termination_split():
    """A1: the termination table belongs to ki_termination without post_ki_offsets; elsewhere the REBASED rule."""
    stats = _stats(lambda: mc_engine(seed=5, num_paths=2048))[0]
    with pytest.raises(ValidationError, match="termination"):
        replace(stats, termination=None)
    with pytest.raises(ValidationError, match="REBASED"):
        replace(stats, product_family="snowball")


def test_mc_event_statistics_expired_note_is_none():
    p = _two_level(103.0, 75.0, (0.0,), (0.0,))
    p.maturity = 0.0
    assert mc_engine(num_paths=64).calculate_event_stats(p, flat_env(70.0)) is None


# =====================================================================================================================
# PDE engine (T4: AC1-AC3 PDE parts)
def pde():
    return PDEEngine()


def n1_solver():
    """The dispatched solver itself: a knock-in settlement lag is explicit event timing, which the solver declares
    (``settlement_support``) and the ``PDEEngine`` facade does not."""
    return KITerminationSnowballPDESolver()


def test_pde_engine_dispatches_the_termination_solver():
    assert type(pde()._get_solver(product())) is KITerminationSnowballPDESolver


@pytest.mark.parametrize("market", list(MARKETS))
def test_pde_matches_the_path_reference(market):
    """AC1: every pinned ki_termination cell within 3 reference standard errors + 3 bp, default PDEParams."""
    m = MARKETS[market]
    check_grid(pde().price(ki_termination(CONTRACT, m), env(m)), "ki_termination", market)


def test_pde_without_a_knock_in_barrier_is_the_plain_snowball():
    """AC2 (A5): no knock-in records: the plain snowball to 1e-12 relative."""
    bc = BarrierConfig(ko_barrier=103.0, ko_rate=0.18, ko_observation_type=ObservationType.DISCRETE,
                       ko_observation_schedule=barrier_config(CONTRACT, MARKET).ko_observation_schedule)
    n1 = product(barrier_config=bc)
    plain = SnowballOption(initial_price=100.0, strike=100.0, maturity=1.0, barrier_config=bc,
                           payoff_config=n1.payoff_config, accrual_config=AccrualConfig())
    assert pde().price(n1, env(MARKET)) == pytest.approx(pde().price(plain, env(MARKET)), rel=1e-12, abs=0.0)


def test_pde_knock_in_at_the_valuation_instant_pays_the_settlement_discounted():
    """AC2: a knock-in record at t = 0 breached by the known spot ends the note now; paid at its own settlement."""
    p = _two_level(103.0, 75.0, (0.5, 1.0), (0.0, 0.5, 1.0), ki_settlement={0.0: 0.02})
    e = flat_env(70.0)
    expected = p.get_knock_in_settlement(70.0, e) * e.get_discount_factor(0.02)
    assert n1_solver().price(p, e) == pytest.approx(expected, rel=1e-12, abs=0.0)
    greeks = n1_solver().calculate_greeks(p, e)
    # spot 70 is the floor reach (100 - 30): the settlement's kink, read on its flat side (delta 0); off the kink the
    # delta follows the settlement (test_greeks_of_a_note_terminated_at_valuation_follow_the_settlement)
    assert greeks["delta"] == 0.0 and greeks["gamma"] == 0.0


def test_pde_knock_in_record_at_valuation_not_breached_prices_the_live_note():
    """A knock-in record at t = 0 the spot does not breach decides nothing: the live note, below its principal."""
    p = _two_level(103.0, 75.0, (0.5, 1.0), (0.0, 0.5, 1.0))
    price = pde().price(p, flat_env(90.0))
    assert 70.0 < price < 110.0


@pytest.mark.parametrize("spot, outcome", [(70.0, "terminated"), (110.0, "knocked_out"), (90.0, "alive")])
def test_pde_expired_note_is_decided_on_the_spot(spot, outcome):
    p = _two_level(103.0, 75.0, (0.0,), (0.0,), ki_settlement={0.0: 0.01})
    p.maturity = 0.0
    e = flat_env(spot)
    if outcome == "terminated":
        expected = p.get_knock_in_settlement(spot, e) * e.get_discount_factor(0.01)
    elif outcome == "knocked_out":
        expected = float(p.get_ko_observation_profile(e)["payoffs"][0])
    else:
        expected = p.get_maturity_payoff_v0(spot, e)
    assert n1_solver().price(p, e) == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_pde_same_instant_knock_out_and_knock_in_pays_the_knock_out():
    """AC2 / D12(c): the MC test's semi-analytic case (knock-out level 60 under knock-in level 75 on 0.5 and 1.0).
    Were the knock-in to win the tie on [60, 75] the price would move by ~15."""
    from scipy import integrate
    from scipy.stats import norm

    p = _two_level(60.0, 75.0, (0.5, 1.0), (0.5, 1.0), protection=None)
    spot, rate, div, vol, t1 = 70.0, 0.03, 0.01, 0.25, 0.5
    e = flat_env(spot, rate, div, vol)
    ko_cash = float(p.get_ko_observation_profile(e)["payoffs"][0])
    mu, sd = math.log(spot) + (rate - div - 0.5 * vol * vol) * t1, vol * math.sqrt(t1)
    p_ko = norm.sf((math.log(60.0) - mu) / sd)
    ki_part, _ = integrate.quad(lambda x: p.get_knock_in_settlement(math.exp(x), e) * norm.pdf(x, mu, sd),
                                mu - 12.0 * sd, math.log(60.0), epsabs=1e-12, epsrel=1e-12)
    expected = math.exp(-rate * t1) * (ko_cash * p_ko + ki_part)
    assert pde().price(p, e) == pytest.approx(expected, abs=0.02)


def test_pde_facade_routes_the_termination_to_its_own_solver():
    """The plain snowball solvers are not refused (owner rule: no wrong-engine guards; the pairing is an open item);
    the PDE facade dispatches the product to the termination solver."""
    p, e = ki_termination(CONTRACT, MARKET), env(MARKET)
    assert PDEEngine().price(p, e) == pde().price(p, e)


def test_pde_cash_leg_folding_is_not_implemented():
    with pytest.raises(NotImplementedError):
        pde().price_folded(ki_termination(CONTRACT, MARKET), env(MARKET), SimpleNamespace(is_empty=False))


# ---------------------------------------------------------------------------------------------------------------------
# PDE event statistics (AC3, A1)
def _pde_stats(market="1y_flat"):
    m = MARKETS[market]
    p, e = ki_termination(CONTRACT, m), env(m)
    return pde().calculate_event_stats(p, e), pde().price(p, e), p, e


def test_pde_event_statistics_pv_is_the_price_and_the_family_is_ki_termination():
    stats, price, _, _ = _pde_stats()
    assert stats.pv == price
    assert stats.product_family == "ki_termination"
    assert not stats.rebased


def test_pde_event_statistics_partition_and_reconcile():
    """The probability residual is the march's discount on the unit columns, O(dt^2) (test_engine_invariants'
    "pde_1d" note): measured 1.0e-8 here at the default 4 steps a day (the plain snowball on the same reference
    contract: 1.2e-8), 4.0e-8 at 2 a day. The reconciliation is round-off: the termination split is read by the
    exact transpose of the march."""
    stats, _, p, e = _pde_stats()
    assert abs(stats.probability_residual) <= 3e-8
    assert abs(stats.reconciliation_error) <= 1e-12 * abs(stats.pv)
    assert stats.ledger.total_discounted_cash == pytest.approx(stats.total_discounted_cash, rel=1e-12)
    coarse = KITerminationSnowballPDESolver(PDEParams(grid=GridConfig(steps_per_day=2))).calculate_event_stats(p, e)
    assert abs(coarse.probability_residual) >= 3.0 * abs(stats.probability_residual)


def test_pde_event_statistics_termination_rows_are_the_knock_in_settlement():
    stats, _, p, e = _pde_stats()
    term, row = stats.termination, stats.ki_settlement
    records = p.resolve_ki_settlements(e)
    assert term.size == len(records)
    assert set(term.event) == {"ki_settlement"}
    assert term.times.tolist() == [r.observation_time for r in records]
    assert term.payment_times.tolist() == [r.settlement_time for r in records]
    assert float(term.probability.sum()) == pytest.approx(row.probability, rel=1e-12)
    assert float(term.discounted_cash.sum()) == pytest.approx(row.discounted_cash, rel=1e-12)
    assert float(term.cash_to_pay.sum()) == pytest.approx(row.cash_to_pay, rel=1e-12)
    assert row.time == records[-1].observation_time and row.payment_time == records[-1].settlement_time
    assert row.probability > 0.05
    assert stats.knock_in.probability == pytest.approx(row.probability, rel=1e-12)
    assert stats.ki_table.probability.tolist() == pytest.approx(term.probability.tolist(), rel=1e-12, abs=1e-15)
    assert np.all(np.diff(term.survival) <= 1e-12)
    # the termination cash is the knock-in settlement on the knock-in close: between the floor and the barrier
    paid = term.cash_to_pay[term.probability > 1e-6] / term.probability[term.probability > 1e-6]
    assert np.all((paid >= 70.0 - 1e-6) & (paid <= 75.0 + 1e-6))


def test_pde_event_statistics_expected_lifetime_uses_the_knock_in_time():
    stats, _, _, _ = _pde_stats()
    obs, term = stats.observations, stats.termination
    expected = (float(np.sum(obs.probability * obs.times)) + stats.maturity.probability * stats.maturity.time
                + float(np.sum(term.probability * term.times)))
    assert stats.expected_lifetime == pytest.approx(expected, rel=1e-12)


def test_pde_knock_in_probability_agrees_with_monte_carlo():
    """AC3: P(knock in before any knock-out) within 3 MC standard errors (pseudo-random, no antithetics)."""
    m = MARKETS["1y_flat"]
    p, e = ki_termination(CONTRACT, m), env(m)
    n = 131072
    mc = SnowballMCEngine(params=MCParams(seed=17, num_paths=n, use_qmc=False, use_antithetic=False))
    p_mc = mc.calculate_event_stats(p, e).knock_in.probability
    p_pde = pde().calculate_event_stats(p, e).knock_in.probability
    assert abs(p_pde - p_mc) <= 3.0 * math.sqrt(p_mc * (1.0 - p_mc) / n)


def test_pde_event_statistics_without_a_knock_in_barrier():
    bc = BarrierConfig(ko_barrier=103.0, ko_rate=0.18, ko_observation_type=ObservationType.DISCRETE,
                       ko_observation_schedule=barrier_config(CONTRACT, MARKET).ko_observation_schedule)
    p = product(barrier_config=bc)
    stats = pde().calculate_event_stats(p, env(MARKET))
    assert stats.product_family == "ki_termination"
    assert stats.termination.size == 0 and stats.ki_settlement.probability == 0.0
    assert stats.pv == pde().price(p, env(MARKET))
    assert abs(stats.probability_residual) <= 1e-8


def test_pde_event_statistics_terminated_at_valuation():
    p = _two_level(103.0, 75.0, (0.5, 1.0), (0.0, 0.5, 1.0), ki_settlement={0.0: 0.02})
    e = flat_env(70.0)
    stats = n1_solver().calculate_event_stats(p, e)
    assert stats.product_family == "ki_termination"
    assert stats.pv == n1_solver().price(p, e)
    assert stats.termination.probability.tolist() == [1.0, 0.0, 0.0]
    assert stats.ki_settlement.discounted_cash == pytest.approx(stats.pv, rel=1e-12)
    assert stats.knock_in.probability == 1.0
    assert abs(stats.probability_residual) <= 1e-15 and abs(stats.reconciliation_error) <= 1e-12 * stats.pv


def test_pde_event_statistics_knocked_out_at_valuation():
    p = _two_level(103.0, 75.0, (0.0, 0.5, 1.0), (0.0, 0.5, 1.0))
    e = flat_env(110.0)
    stats = pde().calculate_event_stats(p, e)
    assert stats.product_family == "ki_termination"
    assert stats.pv == pde().price(p, e)
    assert stats.observations.probability[0] == 1.0
    assert float(stats.termination.probability.sum()) == 0.0 and stats.knock_in.probability == 0.0
    assert abs(stats.probability_residual) <= 1e-15


# =====================================================================================================================
# QUAD V1 engine (T5: AC1-AC3 QUAD V1 parts)
# not a package export yet: the execution inventory classifies it with the desk integration (T13)
from quantark.asset.equity.engine.quad.v1.ki_termination import KITerminationSnowballQuadEngine  # noqa: E402
from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine  # noqa: E402
from quantark.asset.equity.param import QuadParams  # noqa: E402
from quantark.util.enum.engine_enums import KnockInMonitoringMode  # noqa: E402


def quad_v1():
    return KITerminationSnowballQuadEngine()


@pytest.mark.parametrize("market", list(MARKETS))
def test_quad_v1_matches_the_path_reference(market):
    """AC1: every pinned ki_termination cell within 3 reference standard errors + 3 bp, default QuadParams."""
    m = MARKETS[market]
    check_grid(quad_v1().price(ki_termination(CONTRACT, m), env(m)), "ki_termination", market)


def test_quad_v1_without_a_knock_in_barrier_is_the_plain_snowball():
    """AC2 (A5): no knock-in records: the plain snowball on the plain engine to 1e-12 relative."""
    bc = BarrierConfig(ko_barrier=103.0, ko_rate=0.18, ko_observation_type=ObservationType.DISCRETE,
                       ko_observation_schedule=barrier_config(CONTRACT, MARKET).ko_observation_schedule)
    n1 = product(barrier_config=bc)
    plain = SnowballOption(initial_price=100.0, strike=100.0, maturity=1.0, barrier_config=bc,
                           payoff_config=n1.payoff_config, accrual_config=AccrualConfig())
    assert quad_v1().price(n1, env(MARKET)) == pytest.approx(SnowballQuadEngine().price(plain, env(MARKET)),
                                                              rel=1e-12, abs=0.0)


def test_quad_v1_knock_in_at_the_valuation_instant_pays_the_settlement_discounted():
    """AC2: a knock-in record at t = 0 breached by the known spot ends the note now; paid at its own settlement."""
    p = _two_level(103.0, 75.0, (0.5, 1.0), (0.0, 0.5, 1.0), ki_settlement={0.0: 0.02})
    e = flat_env(70.0)
    expected = p.get_knock_in_settlement(70.0, e) * e.get_discount_factor(0.02)
    assert quad_v1().price(p, e) == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_quad_v1_knock_in_record_at_valuation_not_breached_prices_the_live_note():
    """A knock-in record at t = 0 the spot does not breach decides nothing: the live note, as on the PDE."""
    p = _two_level(103.0, 75.0, (0.5, 1.0), (0.0, 0.5, 1.0))
    e = flat_env(90.0)
    assert quad_v1().price(p, e) == pytest.approx(pde().price(p, e), abs=0.02)


@pytest.mark.parametrize("spot, outcome", [(70.0, "terminated"), (110.0, "knocked_out"), (90.0, "alive")])
def test_quad_v1_expired_note_is_decided_on_the_spot(spot, outcome):
    p = _two_level(103.0, 75.0, (0.0,), (0.0,), ki_settlement={0.0: 0.01})
    p.maturity = 0.0
    e = flat_env(spot)
    if outcome == "terminated":
        expected = p.get_knock_in_settlement(spot, e) * e.get_discount_factor(0.01)
    elif outcome == "knocked_out":
        expected = float(p.get_ko_observation_profile(e)["payoffs"][0])
    else:
        expected = p.get_maturity_payoff_v0(spot, e)
    assert quad_v1().price(p, e) == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_quad_v1_same_instant_knock_out_and_knock_in_pays_the_knock_out():
    """AC2 / D12(c): the MC test's semi-analytic case (knock-out level 60 under knock-in level 75 on 0.5 and 1.0).
    Were the knock-in to win the tie on [60, 75] the price would move by ~15."""
    from scipy import integrate
    from scipy.stats import norm

    p = _two_level(60.0, 75.0, (0.5, 1.0), (0.5, 1.0), protection=None)
    spot, rate, div, vol, t1 = 70.0, 0.03, 0.01, 0.25, 0.5
    e = flat_env(spot, rate, div, vol)
    ko_cash = float(p.get_ko_observation_profile(e)["payoffs"][0])
    mu, sd = math.log(spot) + (rate - div - 0.5 * vol * vol) * t1, vol * math.sqrt(t1)
    p_ko = norm.sf((math.log(60.0) - mu) / sd)
    ki_part, _ = integrate.quad(lambda x: p.get_knock_in_settlement(math.exp(x), e) * norm.pdf(x, mu, sd),
                                mu - 12.0 * sd, math.log(60.0), epsabs=1e-12, epsrel=1e-12)
    expected = math.exp(-rate * t1) * (ko_cash * p_ko + ki_part)
    assert quad_v1().price(p, e) == pytest.approx(expected, abs=0.02)


def test_quad_v1_plain_engine_is_not_refused():
    """Owner rule (no wrong-engine guards): the plain snowball engine prices the product as its own contract (an
    open item); the termination engine prices the termination."""
    p, e = ki_termination(CONTRACT, MARKET), env(MARKET)
    assert SnowballQuadEngine().price(p, e) != quad_v1().price(p, e)


def test_quad_v1_routes_without_a_termination_are_not_implemented():
    """Cash-leg folding, knock-in records sharing one instant, the BGK knock-in approximation and the stacked
    statistics route are not built for this product: refused loudly, never priced as a plain snowball."""
    p, e = ki_termination(CONTRACT, MARKET), env(MARKET)
    with pytest.raises(NotImplementedError):
        quad_v1().price_folded(p, e, SimpleNamespace(is_empty=False))
    same_instant = _two_level(103.0, 75.0, (0.5, 1.0), (0.5, 0.5, 1.0))
    with pytest.raises(NotImplementedError):
        quad_v1().price(same_instant, flat_env(90.0))
    bgk = KITerminationSnowballQuadEngine(QuadParams(ki_monitoring_mode=KnockInMonitoringMode.BGK_APPROXIMATION))
    with pytest.raises(NotImplementedError):
        bgk.price(p, e)
    stacked = quad_v1()
    stacked._v1_statistics_route = "stacked"
    with pytest.raises(NotImplementedError):
        stacked.calculate_event_stats(p, e)


def test_quad_v1_auto_converge_prices_and_reads_statistics_on_one_grid():
    p, e = ki_termination(CONTRACT, MARKET), env(MARKET)
    engine = KITerminationSnowballQuadEngine(QuadParams(auto_converge=True))
    price = engine.price(p, e)
    check_grid(price, "ki_termination", "1y_flat")
    stats = KITerminationSnowballQuadEngine(QuadParams(auto_converge=True)).calculate_event_stats(p, e)
    assert stats.pv == price
    assert abs(stats.reconciliation_error) <= 1e-11 * abs(stats.pv)


# ---------------------------------------------------------------------------------------------------------------------
# QUAD V1 event statistics (AC3, A1)
def _quad_v1_stats(market="1y_flat"):
    m = MARKETS[market]
    p, e = ki_termination(CONTRACT, m), env(m)
    return quad_v1().calculate_event_stats(p, e), quad_v1().price(p, e), p, e


def test_quad_v1_event_statistics_pv_is_the_price_and_the_family_is_ki_termination():
    stats, price, _, _ = _quad_v1_stats()
    assert stats.pv == price
    assert stats.product_family == "ki_termination"
    assert not stats.rebased


def test_quad_v1_event_statistics_partition_and_reconcile():
    """The split is read by the exact transpose of the march: partition and cash to round-off (measured residual
    1.9e-13, reconciliation 6.8e-15 relative)."""
    stats, _, _, _ = _quad_v1_stats()
    assert abs(stats.probability_residual) <= 1e-11
    assert abs(stats.reconciliation_error) <= 1e-11 * abs(stats.pv)
    assert stats.ledger.total_discounted_cash == pytest.approx(stats.total_discounted_cash, rel=1e-12)


def test_quad_v1_event_statistics_termination_rows_are_the_knock_in_settlement():
    stats, _, p, e = _quad_v1_stats()
    term, row = stats.termination, stats.ki_settlement
    records = p.resolve_ki_settlements(e)
    assert term.size == len(records)
    assert set(term.event) == {"ki_settlement"}
    assert term.times.tolist() == [r.observation_time for r in records]
    assert term.payment_times.tolist() == [r.settlement_time for r in records]
    assert float(term.probability.sum()) == pytest.approx(row.probability, rel=1e-12)
    assert float(term.discounted_cash.sum()) == pytest.approx(row.discounted_cash, rel=1e-12)
    assert float(term.cash_to_pay.sum()) == pytest.approx(row.cash_to_pay, rel=1e-12)
    assert row.time == records[-1].observation_time and row.payment_time == records[-1].settlement_time
    assert row.probability > 0.05
    assert stats.knock_in.probability == pytest.approx(row.probability, rel=1e-12)
    assert stats.ki_table.probability.tolist() == pytest.approx(term.probability.tolist(), rel=1e-12, abs=1e-15)
    assert np.all(np.diff(term.survival) <= 1e-12)
    # the termination cash is the knock-in settlement on the knock-in close: between the floor and the barrier
    paid = term.cash_to_pay[term.probability > 1e-6] / term.probability[term.probability > 1e-6]
    assert np.all((paid >= 70.0 - 1e-6) & (paid <= 75.0 + 1e-6))


def test_quad_v1_event_statistics_expected_lifetime_uses_the_knock_in_time():
    stats, _, _, _ = _quad_v1_stats()
    obs, term = stats.observations, stats.termination
    expected = (float(np.sum(obs.probability * obs.times)) + stats.maturity.probability * stats.maturity.time
                + float(np.sum(term.probability * term.times)))
    assert stats.expected_lifetime == pytest.approx(expected, rel=1e-12)


def test_quad_v1_knock_in_probability_agrees_with_monte_carlo_and_the_pde():
    """AC3: P(knock in before any knock-out) within 3 MC standard errors (pseudo-random, no antithetics), and the
    per-record termination split close to the PDE's (measured: probability 1.1e-6, discounted cash 8.0e-5 at
    most, per record)."""
    m = MARKETS["1y_flat"]
    p, e = ki_termination(CONTRACT, m), env(m)
    n = 131072
    mc = SnowballMCEngine(params=MCParams(seed=17, num_paths=n, use_qmc=False, use_antithetic=False))
    p_mc = mc.calculate_event_stats(p, e).knock_in.probability
    stats = quad_v1().calculate_event_stats(p, e)
    assert abs(stats.knock_in.probability - p_mc) <= 3.0 * math.sqrt(p_mc * (1.0 - p_mc) / n)
    by_pde = pde().calculate_event_stats(p, e).termination
    assert np.max(np.abs(stats.termination.probability - by_pde.probability)) <= 1e-5
    assert np.max(np.abs(stats.termination.discounted_cash - by_pde.discounted_cash)) <= 1e-3


def test_quad_v1_event_statistics_without_a_knock_in_barrier():
    bc = BarrierConfig(ko_barrier=103.0, ko_rate=0.18, ko_observation_type=ObservationType.DISCRETE,
                       ko_observation_schedule=barrier_config(CONTRACT, MARKET).ko_observation_schedule)
    p = product(barrier_config=bc)
    stats = quad_v1().calculate_event_stats(p, env(MARKET))
    assert stats.product_family == "ki_termination"
    assert stats.termination.size == 0 and stats.ki_settlement.probability == 0.0
    assert stats.pv == quad_v1().price(p, env(MARKET))
    assert abs(stats.probability_residual) <= 1e-11


def test_quad_v1_event_statistics_terminated_at_valuation():
    p = _two_level(103.0, 75.0, (0.5, 1.0), (0.0, 0.5, 1.0), ki_settlement={0.0: 0.02})
    e = flat_env(70.0)
    stats = quad_v1().calculate_event_stats(p, e)
    assert stats.product_family == "ki_termination"
    assert stats.pv == quad_v1().price(p, e)
    assert stats.termination.probability.tolist() == [1.0, 0.0, 0.0]
    assert stats.ki_settlement.discounted_cash == pytest.approx(stats.pv, rel=1e-12)
    assert stats.knock_in.probability == 1.0
    assert abs(stats.probability_residual) <= 1e-15 and abs(stats.reconciliation_error) <= 1e-12 * stats.pv


def test_quad_v1_event_statistics_knocked_out_at_valuation():
    p = _two_level(103.0, 75.0, (0.0, 0.5, 1.0), (0.0, 0.5, 1.0))
    e = flat_env(110.0)
    stats = quad_v1().calculate_event_stats(p, e)
    assert stats.product_family == "ki_termination"
    assert stats.pv == quad_v1().price(p, e)
    assert stats.observations.probability[0] == 1.0
    assert float(stats.termination.probability.sum()) == 0.0 and stats.knock_in.probability == 0.0
    assert abs(stats.probability_residual) <= 1e-15


def test_quad_v1_event_statistics_expired_note_is_none():
    p = _two_level(103.0, 75.0, (0.0,), (0.0,))
    p.maturity = 0.0
    assert quad_v1().calculate_event_stats(p, flat_env(70.0)) is None


# =====================================================================================================================
# QUAD V2 engine (T6: AC1-AC3 QUAD V2 parts)
from quantark.asset.equity.engine.quad.engine_switch import create_quad_v2_engine  # noqa: E402
from quantark.asset.equity.engine.quad.v2 import AutocallableQuadEngineV2, SnowballQuadEngineV2  # noqa: E402
# not a package export yet: the execution inventory classifies it with the desk integration (T13)
from quantark.asset.equity.engine.quad.v2.engine import KITerminationSnowballQuadEngineV2  # noqa: E402


def quad_v2():
    return KITerminationSnowballQuadEngineV2()


@pytest.mark.parametrize("market", list(MARKETS))
def test_quad_v2_matches_the_path_reference(market):
    """AC1: every pinned ki_termination cell within 3 reference standard errors + 3 bp, default QuadV2Params."""
    m = MARKETS[market]
    check_grid(quad_v2().price(ki_termination(CONTRACT, m), env(m)), "ki_termination", market)


def test_quad_v2_without_a_knock_in_barrier_is_the_plain_snowball():
    """AC2 (A5): no knock-in records: the plain snowball on the plain V2 engine to 1e-12 relative."""
    bc = BarrierConfig(ko_barrier=103.0, ko_rate=0.18, ko_observation_type=ObservationType.DISCRETE,
                       ko_observation_schedule=barrier_config(CONTRACT, MARKET).ko_observation_schedule)
    n1 = product(barrier_config=bc)
    plain = SnowballOption(initial_price=100.0, strike=100.0, maturity=1.0, barrier_config=bc,
                           payoff_config=n1.payoff_config, accrual_config=AccrualConfig())
    assert quad_v2().price(n1, env(MARKET)) == pytest.approx(SnowballQuadEngineV2().price(plain, env(MARKET)),
                                                              rel=1e-12, abs=0.0)


def test_quad_v2_knock_in_at_the_valuation_instant_pays_the_settlement_discounted():
    """AC2: a knock-in record at t = 0 breached by the known spot ends the note now (the product's decision); paid
    at its own settlement."""
    p = _two_level(103.0, 75.0, (0.5, 1.0), (0.0, 0.5, 1.0), ki_settlement={0.0: 0.02})
    e = flat_env(70.0)
    decision = p.decide_observations_at_valuation(70.0, e)
    assert decision.terminated_at_knock_in
    expected = decision.settlement_amount * e.get_discount_factor(decision.ki_record.settlement_time)
    assert quad_v2().price(p, e) == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_quad_v2_knock_in_record_at_valuation_not_breached_prices_the_live_note():
    """A knock-in record at t = 0 the spot does not breach decides nothing: the live note, as on the PDE."""
    p = _two_level(103.0, 75.0, (0.5, 1.0), (0.0, 0.5, 1.0))
    e = flat_env(90.0)
    assert quad_v2().price(p, e) == pytest.approx(pde().price(p, e), abs=0.02)


@pytest.mark.parametrize("spot, outcome", [(70.0, "terminated"), (110.0, "knocked_out"), (90.0, "alive")])
def test_quad_v2_expired_note_is_decided_on_the_spot(spot, outcome):
    p = _two_level(103.0, 75.0, (0.0,), (0.0,), ki_settlement={0.0: 0.01})
    p.maturity = 0.0
    e = flat_env(spot)
    if outcome == "terminated":
        expected = p.get_knock_in_settlement(spot, e) * e.get_discount_factor(0.01)
    elif outcome == "knocked_out":
        expected = float(p.get_ko_observation_profile(e)["payoffs"][0])
    else:
        expected = p.get_maturity_payoff_v0(spot, e)
    assert quad_v2().price(p, e) == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_quad_v2_same_instant_knock_out_and_knock_in_pays_the_knock_out():
    """AC2 / D12(c): the MC test's semi-analytic case (knock-out level 60 under knock-in level 75 on 0.5 and 1.0).
    Were the knock-in to win the tie on [60, 75] the price would move by ~15."""
    from scipy import integrate
    from scipy.stats import norm

    p = _two_level(60.0, 75.0, (0.5, 1.0), (0.5, 1.0), protection=None)
    spot, rate, div, vol, t1 = 70.0, 0.03, 0.01, 0.25, 0.5
    e = flat_env(spot, rate, div, vol)
    ko_cash = float(p.get_ko_observation_profile(e)["payoffs"][0])
    mu, sd = math.log(spot) + (rate - div - 0.5 * vol * vol) * t1, vol * math.sqrt(t1)
    p_ko = norm.sf((math.log(60.0) - mu) / sd)
    ki_part, _ = integrate.quad(lambda x: p.get_knock_in_settlement(math.exp(x), e) * norm.pdf(x, mu, sd),
                                mu - 12.0 * sd, math.log(60.0), epsabs=1e-12, epsrel=1e-12)
    expected = math.exp(-rate * t1) * (ko_cash * p_ko + ki_part)
    assert quad_v2().price(p, e) == pytest.approx(expected, abs=0.02)


def test_quad_v2_termination_settlement_lag_is_discounted_from_the_record():
    """D9: a knock-in record's own settlement time discounts its termination cash: a lag of 0.1 moves the price by
    the termination cash times (1 - DF(0.1)) at a flat rate."""
    times = (0.25, 0.5, 0.75, 1.0)
    e = flat_env(90.0)
    on_record = _two_level(103.0, 75.0, (0.5, 1.0), times)
    lagged = _two_level(103.0, 75.0, (0.5, 1.0), times, ki_settlement={t: t + 0.1 for t in times})
    a, b = quad_v2().price(on_record, e), quad_v2().price(lagged, e)
    stats = quad_v2().calculate_event_stats(on_record, e)
    expected_move = float(stats.termination.discounted_cash.sum()) * (1.0 - math.exp(-0.03 * 0.1))
    assert a - b == pytest.approx(expected_move, rel=1e-9)


def test_quad_v2_compiles_the_termination_whichever_v2_engine_is_called():
    """The compiler dispatches on the product: the generic V2 engine prices the termination as its own engine does;
    the exact-type Snowball V2 engine keeps its pre-existing exact-type rule, and the switch builds the termination
    engine."""
    p, e = ki_termination(CONTRACT, MARKET), env(MARKET)
    assert AutocallableQuadEngineV2().price(p, e) == quad_v2().price(p, e)
    assert type(create_quad_v2_engine(p, None)) is KITerminationSnowballQuadEngineV2
    with pytest.raises(ValidationError, match="requires SnowballOption"):
        SnowballQuadEngineV2().price(p, e)


def test_quad_v2_routes_without_a_termination_are_not_implemented():
    """Cash-leg folding and knock-in records sharing one instant are not built for this product: refused loudly,
    never priced as a plain snowball."""
    p, e = ki_termination(CONTRACT, MARKET), env(MARKET)
    with pytest.raises(NotImplementedError):
        quad_v2().price_folded(p, e, SimpleNamespace(is_empty=False))
    same_instant = _two_level(103.0, 75.0, (0.5, 1.0), (0.5, 0.5, 1.0))
    with pytest.raises(NotImplementedError):
        quad_v2().price(same_instant, flat_env(90.0))


# ---------------------------------------------------------------------------------------------------------------------
# QUAD V2 event statistics (AC3, A1)
def _quad_v2_stats(market="1y_flat"):
    m = MARKETS[market]
    p, e = ki_termination(CONTRACT, m), env(m)
    return quad_v2().calculate_event_stats(p, e), quad_v2().price(p, e), p, e


def test_quad_v2_event_statistics_pv_is_the_price_and_the_family_is_ki_termination():
    stats, price, _, _ = _quad_v2_stats()
    assert stats.pv == price
    assert stats.product_family == "ki_termination"
    assert not stats.rebased


def test_quad_v2_event_statistics_partition_and_reconcile():
    """The per-record split is the forward pass of the recursion: partition and cash to round-off (measured residual
    2.4e-15, reconciliation 1.0e-15 relative), and its totals are the backward termination channels (measured
    5e-16 probability, 4e-14 cash)."""
    stats, _, p, e = _quad_v2_stats()
    assert abs(stats.probability_residual) <= 1e-11
    assert abs(stats.reconciliation_error) <= 1e-11 * abs(stats.pv)
    assert stats.ledger.total_discounted_cash == pytest.approx(stats.total_discounted_cash, rel=1e-12)
    backward = quad_v2()._context(p, e, components="events").evaluate([e.spot])["components"]
    assert stats.ki_settlement.probability == pytest.approx(backward["ki_termination_probability"][0], abs=1e-12)
    assert stats.ki_settlement.discounted_cash == pytest.approx(backward["ki_termination_cash"][0], rel=1e-12)


def test_quad_v2_event_statistics_termination_rows_are_the_knock_in_settlement():
    stats, _, p, e = _quad_v2_stats()
    term, row = stats.termination, stats.ki_settlement
    records = p.resolve_ki_settlements(e)
    assert term.size == len(records)
    assert set(term.event) == {"ki_settlement"}
    assert term.times.tolist() == [r.observation_time for r in records]
    assert term.payment_times.tolist() == [r.settlement_time for r in records]
    assert float(term.probability.sum()) == pytest.approx(row.probability, rel=1e-12)
    assert float(term.discounted_cash.sum()) == pytest.approx(row.discounted_cash, rel=1e-12)
    assert float(term.cash_to_pay.sum()) == pytest.approx(row.cash_to_pay, rel=1e-12)
    assert row.time == records[-1].observation_time and row.payment_time == records[-1].settlement_time
    assert row.probability > 0.05
    assert stats.knock_in.probability == pytest.approx(row.probability, rel=1e-12)
    assert stats.ki_table.probability.tolist() == pytest.approx(term.probability.tolist(), rel=1e-12, abs=1e-15)
    assert np.all(np.diff(term.survival) <= 1e-12)
    # the termination cash is the knock-in settlement on the knock-in close: between the floor and the barrier
    paid = term.cash_to_pay[term.probability > 1e-6] / term.probability[term.probability > 1e-6]
    assert np.all((paid >= 70.0 - 1e-6) & (paid <= 75.0 + 1e-6))


def test_quad_v2_event_statistics_expected_lifetime_uses_the_knock_in_time():
    stats, _, _, _ = _quad_v2_stats()
    obs, term = stats.observations, stats.termination
    expected = (float(np.sum(obs.probability * obs.times)) + stats.maturity.probability * stats.maturity.time
                + float(np.sum(term.probability * term.times)))
    assert stats.expected_lifetime == pytest.approx(expected, rel=1e-12)


def test_quad_v2_knock_in_probability_agrees_with_monte_carlo_the_pde_and_quad_v1():
    """AC3: P(knock in before any knock-out) within 3 MC standard errors (pseudo-random, no antithetics), and the
    per-record termination split close to the PDE's and QUAD V1's."""
    m = MARKETS["1y_flat"]
    p, e = ki_termination(CONTRACT, m), env(m)
    n = 131072
    mc = SnowballMCEngine(params=MCParams(seed=17, num_paths=n, use_qmc=False, use_antithetic=False))
    p_mc = mc.calculate_event_stats(p, e).knock_in.probability
    stats = quad_v2().calculate_event_stats(p, e)
    assert abs(stats.knock_in.probability - p_mc) <= 3.0 * math.sqrt(p_mc * (1.0 - p_mc) / n)
    for other in (pde().calculate_event_stats(p, e).termination, quad_v1().calculate_event_stats(p, e).termination):
        assert np.max(np.abs(stats.termination.probability - other.probability)) <= 1e-5
        assert np.max(np.abs(stats.termination.discounted_cash - other.discounted_cash)) <= 1e-3


def test_quad_v2_event_statistics_without_a_knock_in_barrier():
    bc = BarrierConfig(ko_barrier=103.0, ko_rate=0.18, ko_observation_type=ObservationType.DISCRETE,
                       ko_observation_schedule=barrier_config(CONTRACT, MARKET).ko_observation_schedule)
    p = product(barrier_config=bc)
    stats = quad_v2().calculate_event_stats(p, env(MARKET))
    assert stats.product_family == "ki_termination"
    assert stats.termination.size == 0 and stats.ki_settlement.probability == 0.0
    assert stats.pv == quad_v2().price(p, env(MARKET))
    assert abs(stats.probability_residual) <= 1e-11


def test_quad_v2_event_statistics_terminated_at_valuation():
    p = _two_level(103.0, 75.0, (0.5, 1.0), (0.0, 0.5, 1.0), ki_settlement={0.0: 0.02})
    e = flat_env(70.0)
    stats = quad_v2().calculate_event_stats(p, e)
    assert stats.product_family == "ki_termination"
    assert stats.pv == quad_v2().price(p, e)
    assert stats.termination.probability.tolist() == [1.0, 0.0, 0.0]
    assert stats.ki_settlement.discounted_cash == pytest.approx(stats.pv, rel=1e-12)
    assert stats.knock_in.probability == 1.0 and stats.knock_in.expected_time == 0.0
    assert abs(stats.probability_residual) <= 1e-15 and abs(stats.reconciliation_error) <= 1e-12 * stats.pv


def test_quad_v2_event_statistics_knocked_out_at_valuation():
    p = _two_level(103.0, 75.0, (0.0, 0.5, 1.0), (0.0, 0.5, 1.0))
    e = flat_env(110.0)
    stats = quad_v2().calculate_event_stats(p, e)
    assert stats.product_family == "ki_termination"
    assert stats.pv == quad_v2().price(p, e)
    assert stats.observations.probability[0] == 1.0
    assert float(stats.termination.probability.sum()) == 0.0 and stats.knock_in.probability == 0.0
    assert abs(stats.probability_residual) <= 1e-15


# =====================================================================================================================
# observations.survival on every engine (CP1): a knock-in termination ends the note, so it leaves the survival
from autocall_reference_builders import schedule as reference_schedule  # noqa: E402

SURVIVAL_ENGINES = {
    "mc": lambda: SnowballMCEngine(params=MCParams(seed=17, num_paths=131072, use_qmc=False, use_antithetic=False)),
    "pde": n1_solver, "quad_v1": quad_v1, "quad_v2": quad_v2,
}


def _probe_note():
    """Knock-in records at 0, 0.5 and 1.0 (level 75), knock-outs at 0.5 and 1.0 (level 103): both knock-out rows
    share their instant with a knock-in record."""
    bc = BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                       ko_observation_schedule=reference_schedule((0.5, 1.0), (103.0, 103.0)), ki_barrier=75.0,
                       ki_observation_type=ObservationType.DISCRETE,
                       ki_observation_schedule=reference_schedule((0.0, 0.5, 1.0), (75.0, 75.0, 75.0)))
    return KnockInTerminationSnowballOption(
        initial_price=100.0, strike=100.0, maturity=1.0, barrier_config=bc,
        accrual_config=AccrualConfig(is_annualized=False),
        payoff_config=PayoffConfig(rebate_rate=0.05, protection_type=ProtectionType.PARTIAL, protection_rate=0.3))


def _survival_identity(stats):
    """P(alive after each knock-out row) = 1 - Σ knock-outs to the row - Σ terminations at or before its instant (a
    termination at the row's own instant counts: the knock-out wins the instant, the knock-in ends the rest)."""
    obs, term = stats.observations, stats.termination
    terminated = np.array([term.probability[term.times <= t + 1e-12].sum() for t in obs.times])
    return 1.0 - np.cumsum(obs.probability) - terminated


def _shared_instant_survival(stats):
    """``(observation survival, termination survival)`` at every knock-out row sharing an instant with a record."""
    obs, term = stats.observations, stats.termination
    pairs = [(i, int(np.argmin(np.abs(term.times - t)))) for i, t in enumerate(obs.times)
             if np.min(np.abs(term.times - t)) <= 1e-12]
    return np.array([obs.survival[i] for i, _ in pairs]), np.array([term.survival[k] for _, k in pairs])


@pytest.mark.parametrize("engine", list(SURVIVAL_ENGINES))
def test_observation_survival_excludes_the_knock_in_termination(engine):
    """On the reference contract (a knock-in record on every knock-out date) and on the probe note: the survival
    after each knock-out row is 1 - Σ knock-outs - Σ terminations to that instant, and equals the termination
    table's own survival at every shared instant (round-off: each engine reads both from one set of numbers)."""
    for p, e in ((ki_termination(CONTRACT, MARKET), env(MARKET)), (_probe_note(), flat_env(90.0))):
        stats = SURVIVAL_ENGINES[engine]().calculate_event_stats(p, e)
        assert stats.observations.survival == pytest.approx(_survival_identity(stats), rel=0, abs=1e-12)
        on_obs, on_term = _shared_instant_survival(stats)
        assert on_obs.size == stats.observations.size
        assert on_obs == pytest.approx(on_term, rel=0, abs=1e-12)


def test_observation_survival_on_the_probe_agrees_across_engines():
    """The probe (knock-in records at 0, 0.5, 1.0, spot 90): after the 0.5 row the note is alive with probability
    ~0.628, not the knock-out-only ~0.787. MC (pseudo-random, independent paths) within 3 binomial standard errors
    of each grid engine; the grid engines within 1e-3 of the PDE (their discretisations: measured 1e-4)."""
    p, e = _probe_note(), flat_env(90.0)
    survival = {name: make().calculate_event_stats(p, e).observations.survival
                for name, make in SURVIVAL_ENGINES.items()}
    n = 131072
    mc = survival.pop("mc")
    for name, grid in survival.items():
        assert grid[0] == pytest.approx(0.628, abs=2e-3), name
        assert np.all(np.abs(mc - grid) <= 3.0 * np.sqrt(grid * (1.0 - grid) / n)), name
        assert np.all(np.abs(grid - survival["pde"]) <= 1e-3), name


@pytest.mark.parametrize("engine", list(SURVIVAL_ENGINES))
def test_observation_survival_of_a_note_terminated_at_valuation_is_zero(engine):
    p = _two_level(103.0, 75.0, (0.5, 1.0), (0.0, 0.5, 1.0), ki_settlement={0.0: 0.02})
    stats = SURVIVAL_ENGINES[engine]().calculate_event_stats(p, flat_env(70.0))
    assert stats.termination.probability.tolist() == [1.0, 0.0, 0.0]
    assert stats.observations.survival.tolist() == [0.0, 0.0]


# =====================================================================================================================
# delta / gamma of a note decided at the valuation instant: a termination follows its settlement g(S) DF(settlement)
# (the spot IS the knock-in close), a knock-out pays fixed cash
from quantark.asset.equity.product.option.snowball_config import AirbagConfig  # noqa: E402
from quantark.asset.equity.riskmeasures import GreeksCalculator  # noqa: E402
from quantark.util.enum import GreeksCalculationMode  # noqa: E402

DECIDED_NOW_ENGINES = {
    "mc": lambda: SnowballMCEngine(params=MCParams(seed=7, num_paths=4096, use_qmc=False, use_antithetic=True)),
    "pde": n1_solver, "quad_v1": quad_v1, "quad_v2": quad_v2,
}
#: participation 0.8, strike 100, floor 30 %: the settlement is 100 + 0.8 (S - 100) on (62.5, 100), 70 below 62.5
PARTICIPATION = 0.8
FLOOR_REACH = 100.0 - 30.0 / PARTICIPATION


def _decided_now(*, ko_now=False, expiring=False):
    """Knock-in 80 at t = 0 (paid at 0.02) and quarterly; knock-out 103 quarterly (and at t = 0 with ``ko_now``).
    ``expiring``: the same note aged to its maturity instant, both legs observed at t = 0 only."""
    later = () if expiring else (0.25, 0.5, 0.75, 1.0)
    ko_times = ((0.0,) if ko_now or expiring else ()) + later
    bc = BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                       ko_observation_schedule=_records(103.0, ko_times), ki_barrier=80.0,
                       ki_observation_type=ObservationType.DISCRETE,
                       ki_observation_schedule=_records(80.0, (0.0,) + later, {0.0: 0.02}))
    p = KnockInTerminationSnowballOption(
        initial_price=100.0, strike=100.0, maturity=1.0, barrier_config=bc,
        payoff_config=PayoffConfig(protection_type=ProtectionType.PARTIAL, protection_rate=0.3,
                                   participation_rate=PARTICIPATION))
    if expiring:
        p.maturity = 0.0
    return p


def _decided_now_greeks(engine, mode, p, e):
    return GreeksCalculator(greeks_mode=mode).calculate(product=p, pricing_env=e, engine=DECIDED_NOW_ENGINES[engine](),
                                                        greeks=["delta", "gamma"])


@pytest.mark.parametrize("spot, slope", [(72.0, PARTICIPATION), (55.0, 0.0)])
@pytest.mark.parametrize("expiring", [False, True], ids=["alive", "expiring"])
@pytest.mark.parametrize("mode", [GreeksCalculationMode.AUTO, GreeksCalculationMode.BUMP])
@pytest.mark.parametrize("engine", list(DECIDED_NOW_ENGINES))
def test_greeks_of_a_note_terminated_at_valuation_follow_the_settlement(engine, mode, expiring, spot, slope):
    """A knock-in at t = 0 on the spot settles g(S) at 0.02: delta = g'(S) DF(0.02) exactly (0.8 in the participation
    region, 0 on the floor), gamma 0. The 1 % central bump stays inside one affine piece and below the knock-in level,
    so BUMP reads the same derivative to round-off; AUTO is the engine's own readout (the PDE's) or the bump."""
    p, e = _decided_now(expiring=expiring), flat_env(spot)
    assert p.decide_observations_at_valuation(spot, e).terminated_at_knock_in
    want = slope * float(e.get_discount_factor(0.02))
    greeks = _decided_now_greeks(engine, mode, p, e)
    assert greeks["delta"] == pytest.approx(want, rel=0.0, abs=1e-8)
    assert greeks["gamma"] == pytest.approx(0.0, rel=0.0, abs=1e-8)


@pytest.mark.parametrize("spot", [72.0, 55.0])
@pytest.mark.parametrize("expiring", [False, True], ids=["alive", "expiring"])
def test_pde_engine_greeks_of_a_note_terminated_at_valuation_are_the_discounted_settlement_slope(expiring, spot):
    """The solver's own readout to round-off: g'(S) from the product's settlement arithmetic, discounted as the price."""
    p, e = _decided_now(expiring=expiring), flat_env(spot)
    greeks = n1_solver().calculate_greeks(p, e)
    df = float(e.get_discount_factor(0.02))
    assert greeks["price"] == p.get_knock_in_settlement(spot, e) * df
    assert greeks["delta"] == pytest.approx(p.get_knock_in_settlement_delta(spot, e) * df, rel=1e-15, abs=0.0)
    assert greeks["gamma"] == 0.0


@pytest.mark.parametrize("spot", [FLOOR_REACH, 100.0 * 0.8])
def test_pde_delta_of_a_termination_on_a_settlement_kink_is_the_flat_side(spot):
    """On the floor reach the settlement has a kink: the PDE reads the flat side (0), the intrinsic-delta convention
    of its expired payoffs (``BasePDESolver._intrinsic_delta``: strict inequalities)."""
    p, e = _decided_now(), flat_env(spot)
    if spot == FLOOR_REACH:
        assert n1_solver().calculate_greeks(p, e)["delta"] == 0.0
    else:   # the knock-in level itself: inside the participation region, the record breached (S <= level)
        assert n1_solver().calculate_greeks(p, e)["delta"] == pytest.approx(
            PARTICIPATION * float(e.get_discount_factor(0.02)), rel=1e-15, abs=0.0)


@pytest.mark.parametrize("mode", [GreeksCalculationMode.AUTO, GreeksCalculationMode.BUMP])
@pytest.mark.parametrize("engine", list(DECIDED_NOW_ENGINES))
def test_greeks_of_a_note_knocked_out_at_valuation_are_zero(engine, mode):
    """A knock-out at t = 0 (spot 110, level 103; the 1 % bump stays above it) pays fixed cash: delta and gamma 0."""
    p, e = _decided_now(ko_now=True), flat_env(110.0)
    assert p.decide_observations_at_valuation(110.0, e).knocked_out
    greeks = _decided_now_greeks(engine, mode, p, e)
    assert greeks["delta"] == pytest.approx(0.0, rel=0.0, abs=1e-12)
    assert greeks["gamma"] == pytest.approx(0.0, rel=0.0, abs=1e-12)


def _settlement_variants():
    ki = _decided_now().barrier_config
    base = dict(initial_price=100.0, strike=100.0, maturity=1.0, barrier_config=ki)
    return {
        "partial": KnockInTerminationSnowballOption(**base, payoff_config=PayoffConfig(
            protection_type=ProtectionType.PARTIAL, protection_rate=0.3, participation_rate=0.8)),
        "no_floor": KnockInTerminationSnowballOption(**base, payoff_config=PayoffConfig(participation_rate=1.3)),
        "full": KnockInTerminationSnowballOption(**base, payoff_config=PayoffConfig(protection_type=ProtectionType.FULL)),
        "no_principal_multiplier": KnockInTerminationSnowballOption(
            **base, contract_multiplier=3.0, payoff_config=PayoffConfig(
                include_principal=False, protection_type=ProtectionType.PARTIAL, protection_rate=0.25)),
        "airbag": KnockInTerminationSnowballOption(
            **base, airbag_config=AirbagConfig(airbag_barrier=60.0, airbag_participation_rate=0.5, airbag_strike=90.0),
            payoff_config=PayoffConfig(protection_type=ProtectionType.PARTIAL, protection_rate=0.4)),
        "annualized": KnockInTerminationSnowballOption(
            **base, accrual_config=AccrualConfig(is_annualized_ki=True), payoff_config=PayoffConfig(
                protection_type=ProtectionType.PARTIAL, protection_rate=0.3, participation_rate=0.9)),
    }


@pytest.mark.parametrize("variant", list(_settlement_variants()))
def test_knock_in_settlement_delta_is_the_slope_of_the_settlement(variant):
    """``get_knock_in_settlement_delta`` against the central chord of ``get_knock_in_settlement`` (piecewise affine:
    exact to round-off) on every spot whose chord stays inside one piece; the kinks themselves read the flat side."""
    p, e = _settlement_variants()[variant], flat_env(100.0)
    h = 1e-4
    checked = 0
    for s in np.linspace(1.0, 130.0, 1291):
        lo, mid, hi = (p.get_knock_in_settlement(x, e) for x in (s - h, s, s + h))
        if abs((hi - mid) - (mid - lo)) > 1e-9:   # the chord straddles a kink or a jump
            continue
        assert p.get_knock_in_settlement_delta(s, e) == pytest.approx((hi - lo) / (2 * h), rel=1e-6, abs=1e-8), s
        checked += 1
    assert checked > 1200
    assert p.get_knock_in_settlement_delta(100.0, e) == 0.0


def test_knock_in_settlement_delta_on_the_floor_reach_is_the_flat_side():
    p, e = _decided_now(), flat_env(100.0)
    assert p.get_knock_in_settlement_delta(FLOOR_REACH, e) == 0.0
    assert p.get_knock_in_settlement_delta(np.nextafter(FLOOR_REACH, 100.0), e) == PARTICIPATION
