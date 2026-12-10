"""KnockInTerminationSnowballOption: a knock-in ends the note and settles on the knock-in close (spec 2026-12-10 N1).

Product contract (T2); the engine tests (AC1-AC3) follow in the engine sections below.
"""
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from autocall_path_reference import CONTRACTS, MARKETS  # noqa: E402
from autocall_reference_builders import barrier_config, env, ki_termination, snowball  # noqa: E402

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
