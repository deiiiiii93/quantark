"""KnockOutResetSnowballOption with a separate reset trigger (spec 2026-12-10 N4, D11/D12, A6/A17).

The trigger is observed on the knock-in records at its own level(s), at or above each record's knock-in level, so a
knock-in is always a trigger: three states, pre-trigger, triggered and knocked in. Schedule 2 is in force FROM the
trigger observation, that observation included; a schedule-1 knock-out at the same instant wins. A triggered,
never-knocked-in note pays ``post_trigger_rebate_rate`` at the first-schedule terminal settlement.

Product section (T7); the engine sections (AC4) follow.
"""
import copy
import hashlib
import json
import math
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

TEST_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TEST_ROOT))
sys.path.insert(0, str(TEST_ROOT / "data"))

from autocall_path_reference import CONTRACTS, MARKETS, S0  # noqa: E402
from autocall_reference_builders import (VALUATION_DATE, barrier_config, env, ki_times, ko_reset_trigger,  # noqa: E402
                                         ko_times, schedule)
from capture_five_products_guard import products as guard_products  # noqa: E402
from golden_compare import close  # noqa: E402

from quantark.asset.equity.engine.pde.ko_reset_snowball_pde_solver import KOResetSnowballPDESolver  # noqa: E402
from quantark.asset.equity.product.option.ko_reset_snowball_option import (  # noqa: E402
    LIFECYCLE_TRIGGERED, KnockOutResetSnowballOption)
from quantark.asset.equity.product.option.observation_schedule import (ObservationRecord,  # noqa: E402
                                                                       ObservationSchedule)
from quantark.asset.equity.product.option.snowball_config import (AccrualConfig, BarrierConfig,  # noqa: E402
                                                                  PayoffConfig)
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote  # noqa: E402
from quantark.priceenv import PricingEnvironment  # noqa: E402
from quantark.util.enum import PostKOScheduleMode  # noqa: E402
from quantark.util.enum.option_enums import ObservationType  # noqa: E402
from quantark.util.exceptions import ValidationError  # noqa: E402

CONTRACT = CONTRACTS["conditional"]
MARKET = MARKETS["1y_flat"]
GUARD_PINS = json.loads((TEST_ROOT / "data" / "five_products_bitwise_guard.json").read_text())

#: sha256 digests of the guard's default KO-reset (``capture_five_products_guard.products()["ko_reset"]``), captured on
#: base 9cc01ca8 before this change: ``json.dumps(cache_key())``, ``repr(cache_key())`` and ``repr(product)``, plain,
#: knocked in at valuation, and with ``first_schedule_settlement_time=1.0``.
BASE_DIGESTS = {
    "default": ("a7d4e6adadf9fc8c29a3aca9315b504953233bfe82a0ef18f1d10a7fe681c680",
                "fdfd48480534e426112bd0d11353e45f41eba17fc90a89aed6acc516eaf50d8e",
                "c09fc263a5e36643f1958fe7276b64ad4e6840125becb5987348371e1f7eb597"),
    "knocked_in": ("75d0ef96464e52ef2f7523ea4e1a9659119b7e9577ee69d3da176cf030c1b0df",
                   "6dc56813aa799629817251b4b51769a3bff43a6b98a13beb6a633d56acd6cb90",
                   "c09fc263a5e36643f1958fe7276b64ad4e6840125becb5987348371e1f7eb597"),
    "fsst": ("1fa2e95ef0c2624a5825f0a056a42232fdbeef8e0454a487cc076f3af788d6b3",
             "c954718d79ed7241557305ffb257f902f0b24111882bc2382952617e9a4eb1d2",
             "c09fc263a5e36643f1958fe7276b64ad4e6840125becb5987348371e1f7eb597"),
}
NEW_KEYS = ("reset_trigger_barrier", "post_trigger_rebate_rate", "triggered_at_valuation")


def conditional(**over):
    return ko_reset_trigger(CONTRACT, MARKET, **over)


def _digests(product):
    sha = lambda text: hashlib.sha256(text.encode()).hexdigest()  # noqa: E731
    return sha(json.dumps(product.cache_key())), sha(repr(product.cache_key())), sha(repr(product))


def _guard_variant(**extra):
    """The guard's KO-reset with extra constructor arguments (the same terms ``products()`` books)."""
    base = guard_products()["ko_reset"]
    return KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, maturity=1.0, barrier_config=base.barrier_config,
        post_barrier_config=base.post_barrier_config, payoff_config=base.payoff_config,
        accrual_config=AccrualConfig(), **extra)


# ---------------------------------------------------------------------------------------------------------------------
# the reference builder
def test_builder_books_the_conditional_contract():
    p = conditional()
    pricing_env = env(MARKET)
    assert p.has_reset_trigger and not p.is_triggered_at_valuation
    assert p.post_ko_mode is PostKOScheduleMode.ABSOLUTE
    assert p.resolve_reset_trigger_levels(pricing_env) == [85.0] * len(ki_times(MARKET))
    assert [r.observation_time for r in p.resolve_ki_observations(pricing_env)] == ki_times(MARKET)
    assert p.effective_post_trigger_rebate_rate == 0.08
    assert conditional(triggered_at_valuation=True).is_triggered_at_valuation
    assert ko_reset_trigger(CONTRACTS["conditional_triggered"], MARKET).is_triggered_at_valuation


def test_builder_schedule_two_pays_the_conditional_coupon_per_annum():
    """Schedule 2's knock-out on date k pays principal + S0 * 0.08 * t_k, the reference's cash."""
    p = conditional()
    pricing_env = env(MARKET)
    profile = p.get_post_ko_observation_profile(pricing_env)
    assert profile["barriers"] == [100.0] * len(ko_times(MARKET))
    for t, rate, record in zip(profile["observation_times"], profile["rates"], profile["records"]):
        assert p._ko_cash(t, rate, record, pricing_env) == pytest.approx(S0 + S0 * 0.08 * t, rel=1e-12)


# ---------------------------------------------------------------------------------------------------------------------
# validation (D11, A6)
def _continuous_ki():
    bc = barrier_config(CONTRACT, MARKET)
    return replace(bc, ki_observation_type=ObservationType.CONTINUOUS, ki_continuous=True,
                   ki_observation_schedule=None)


def _schedule_two_ends_later():
    times = ko_times(MARKET) + [(MARKET.days + 21) / 252.0]
    post = schedule(times, [100.0] * len(times))
    return dict(maturity=times[-1], post_barrier_config=BarrierConfig(
        ko_barrier=[100.0] * len(times), ko_rate=0.08, ko_observation_type=ObservationType.DISCRETE,
        ko_observation_schedule=post))


REFUSED = {
    "rebased": (dict(post_ko_mode=PostKOScheduleMode.REBASED), "ABSOLUTE"),
    "schedule_two_ends_later": (_schedule_two_ends_later(), "last observation"),
    "disable_ko_after_ki": (dict(barrier_config=replace(barrier_config(CONTRACT, MARKET), disable_ko_after_ki=True)),
                            "disable_ko_after_ki"),
    "continuous_ki": (dict(barrier_config=_continuous_ki()), "discrete"),
    "ki_continuous_flag": (dict(barrier_config=replace(barrier_config(CONTRACT, MARKET), ki_continuous=True)),
                           "discrete"),
    "reverse": (dict(is_reverse=True), "reverse"),
    "trigger_below_ki": (dict(reset_trigger_barrier=74.0), "below"),
    "one_record_below_ki": (dict(reset_trigger_barrier=[85.0] * 100 + [74.0] + [85.0] * 151), "below"),
    "wrong_length": (dict(reset_trigger_barrier=[85.0] * 251), "one level per knock-in record"),
    "trigger_at_min_ko": (dict(reset_trigger_barrier=103.0), "knock-out"),
    "trigger_above_min_ko": (dict(reset_trigger_barrier=[85.0] * 251 + [110.0]), "knock-out"),
    "nan_trigger": (dict(reset_trigger_barrier=math.nan), "finite"),
    "nan_post_rebate": (dict(post_trigger_rebate_rate=math.nan), "finite"),
    "call_rebate": (dict(payoff_config=PayoffConfig(rebate_rate=0.18, include_principal=True,
                                                    call_rebate_enabled=True, call_strike=100.0)), "call"),
    "no_knock_in": (dict(barrier_config=barrier_config(replace(CONTRACT, ki_barrier=None), MARKET)), "knock-in"),
    "post_rebate_without_trigger": (dict(reset_trigger_barrier=None), "post_trigger_rebate_rate"),
    "triggered_without_trigger": (dict(reset_trigger_barrier=None, post_trigger_rebate_rate=None,
                                       triggered_at_valuation=True), "triggered_at_valuation"),
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_refused_at_construction(case):
    over, match = REFUSED[case]
    with pytest.raises(ValidationError, match=match):
        conditional(**over)


def test_the_same_contracts_without_a_trigger_are_valid():
    """Each refusal is the trigger's: the plain KO-reset on the same terms is a valid contract (the trigger-specific
    cases only)."""
    for case in ("schedule_two_ends_later", "disable_ko_after_ki", "ki_continuous_flag"):
        over, _ = REFUSED[case]
        conditional(**over, reset_trigger_barrier=None, post_trigger_rebate_rate=None)


@pytest.mark.parametrize("level", [75.0, [75.0] * 252, [75.0 + (i % 20) for i in range(252)]])
def test_trigger_at_or_above_each_knock_in_level_is_accepted(level):
    p = conditional(reset_trigger_barrier=level)
    expected = [75.0] * 252 if not isinstance(level, list) else [float(x) for x in level]
    assert p.resolve_reset_trigger_levels(env(MARKET)) == expected


def test_trigger_compares_with_each_records_own_knock_in_level():
    """Per-record knock-in levels: a trigger list at or above each record's level is valid, one entry under its own
    record's level is refused even when it is above another record's."""
    bc = barrier_config(CONTRACT, MARKET)
    times = ki_times(MARKET)
    levels = [70.0 if i % 2 else 80.0 for i in range(len(times))]
    bc = replace(bc, ki_barrier=levels, ki_observation_schedule=schedule(times, levels))
    conditional(barrier_config=bc, reset_trigger_barrier=[80.0] * len(times))
    with pytest.raises(ValidationError, match="below"):
        conditional(barrier_config=bc, reset_trigger_barrier=[75.0] * len(times))


def test_triggered_setter_refuses_a_contract_without_a_trigger():
    p = conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None)
    with pytest.raises(ValidationError, match="triggered_at_valuation"):
        p.triggered_at_valuation = True
    p.triggered_at_valuation = False
    assert not p.is_triggered_at_valuation


# ---------------------------------------------------------------------------------------------------------------------
# defaults stay bitwise (D11 last bullet, Contracts)
@pytest.mark.parametrize("variant, extra", [("default", {}), ("knocked_in", {"knocked_in_at_valuation": True}),
                                            ("fsst", {"first_schedule_settlement_time": 1.0})])
def test_default_cache_key_and_repr_match_base(variant, extra):
    assert _digests(_guard_variant(**extra)) == BASE_DIGESTS[variant]


def test_explicit_defaults_are_the_default_contract():
    plain = _guard_variant()
    explicit = _guard_variant(reset_trigger_barrier=None, post_trigger_rebate_rate=None, triggered_at_valuation=False)
    assert explicit.cache_key() == plain.cache_key() and explicit == plain
    assert list(vars(explicit)) == list(vars(plain))
    assert not any(name in vars(plain) for name in NEW_KEYS + (LIFECYCLE_TRIGGERED,))
    assert not plain.has_reset_trigger and not plain.is_triggered_at_valuation


def test_default_ko_reset_prices_the_base_guard_pin_on_pde():
    value = float(KOResetSnowballPDESolver().price(guard_products()["ko_reset"], env(MARKETS["1y_term"])))
    assert close(value, GUARD_PINS["ko_reset|pde"]), (value, GUARD_PINS["ko_reset|pde"])


def test_cache_key_names_each_new_field_only_when_set():
    plain = conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None)
    assert not any(name in plain.cache_key() for name in NEW_KEYS)
    key = conditional().cache_key()
    assert key["reset_trigger_barrier"] == 85.0 and key["post_trigger_rebate_rate"] == 0.08
    assert "triggered_at_valuation" not in key
    assert conditional(triggered_at_valuation=True).cache_key()["triggered_at_valuation"] is True
    assert "post_trigger_rebate_rate" not in conditional(post_trigger_rebate_rate=None).cache_key()
    keys = [json.dumps(p.cache_key()) for p in (plain, conditional(), conditional(reset_trigger_barrier=80.0),
                                                 conditional(post_trigger_rebate_rate=0.05),
                                                 conditional(triggered_at_valuation=True))]
    assert len(set(keys)) == len(keys)


def test_equality_copy_and_repr_carry_the_new_fields():
    p = conditional(triggered_at_valuation=True)
    for twin in (copy.copy(p), copy.deepcopy(p)):
        assert twin == p and twin.cache_key() == p.cache_key()
        assert twin.reset_trigger_barrier == 85.0 and twin.post_trigger_rebate_rate == 0.08
        assert twin.triggered_at_valuation and getattr(twin, LIFECYCLE_TRIGGERED) is True
    assert p != conditional() and conditional() != conditional(reset_trigger_barrier=80.0)
    assert conditional() != conditional(post_trigger_rebate_rate=0.05)
    text = repr(p)
    assert "reset_trigger_barrier=85.0" in text and "post_trigger_rebate_rate=0.08" in text
    assert "triggered_at_valuation=True" in text
    assert "triggered_at_valuation" not in repr(conditional())


# ---------------------------------------------------------------------------------------------------------------------
# post-trigger rebate (D11)
def test_post_trigger_maturity_payoff_pays_the_post_trigger_rebate():
    p = conditional()
    pricing_env = env(MARKET)
    tenor = p._resolve_pre_contract_tenor(pricing_env)
    assert tenor == pytest.approx(1.0, rel=1e-12)
    assert p.get_maturity_payoff_v0_triggered(90.0, pricing_env) == pytest.approx(S0 + S0 * 0.08 * tenor, rel=1e-15)
    assert p.get_maturity_payoff_v0(90.0, pricing_env) == pytest.approx(S0 + S0 * 0.18 * tenor, rel=1e-15)
    unset = conditional(post_trigger_rebate_rate=None)
    assert unset.effective_post_trigger_rebate_rate == 0.18
    assert unset.get_maturity_payoff_v0_triggered(90.0, pricing_env) == unset.get_maturity_payoff_v0(90.0, pricing_env)


def test_post_trigger_rebate_equal_to_the_rebate_is_bitwise_the_v0_payoff():
    p = conditional(post_trigger_rebate_rate=0.18)
    pricing_env = env(MARKET)
    assert p.get_maturity_payoff_v0_triggered(90.0, pricing_env) == p.get_maturity_payoff_v0(90.0, pricing_env)


# ---------------------------------------------------------------------------------------------------------------------
# decide at valuation (D12)
NOW_AND_LATER = (0.0, 0.5, 1.0)


def _sched(level, times=NOW_AND_LATER):
    return ObservationSchedule(records=[ObservationRecord(observation_time=t, barrier=level) for t in times])


def small(trigger=85.0, post_ko=98.0, **kw):
    """Knock-out 103 (15 on schedule 1), knock-in 75, schedule 2 at ``post_ko`` (3), all observed now, at 0.5 and 1."""
    return KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, maturity=1.0,
        barrier_config=BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                                     ko_observation_schedule=_sched(103.0), ki_barrier=75.0,
                                     ki_observation_type=ObservationType.DISCRETE, ki_observation_schedule=_sched(75.0)),
        post_barrier_config=BarrierConfig(ko_barrier=post_ko, ko_rate=0.03, ko_observation_type=ObservationType.DISCRETE,
                                          ko_observation_schedule=_sched(post_ko)),
        accrual_config=AccrualConfig(is_annualized=False),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=False), reset_trigger_barrier=trigger, **kw)


def flat_env(spot=90.0):
    return PricingEnvironment(rate_curve=FlatRateCurve(0.03), valuation_date=VALUATION_DATE, spot_quote=SpotQuote(spot),
                              vol_surface=FlatVolSurface(0.25), div_yield=FlatDividendYield(0.01))


def _decide(product, spot, **state):
    return product.decide_observations_at_valuation(spot, flat_env(spot), **state)


def test_a_trigger_only_breach_at_valuation_triggers():
    d = _decide(small(), 80.0)
    assert (d.knocked_out, d.knocked_in, d.triggered) == (False, False, True)


def test_nothing_breached_at_valuation():
    d = _decide(small(), 90.0)
    assert (d.knocked_out, d.knocked_in, d.triggered) == (False, False, False)


def test_a_knock_in_at_valuation_triggers():
    d = _decide(small(), 70.0)
    assert (d.knocked_out, d.knocked_in, d.triggered) == (False, True, True)


def test_a_schedule_one_knock_out_wins_the_instant():
    """D12a: the schedule-1 knock-out is decided first (a trigger level is below every schedule-1 knock-out level,
    so one spot never breaches both; the instant also holds a trigger, a knock-in and a schedule-2 record)."""
    d = _decide(small(), 104.0)
    assert (d.knocked_out, d.knocked_in, d.triggered, d.ko_regime) == (True, False, False, "pre")
    assert d.ko_record.payoff == pytest.approx(15.0)


def test_schedule_two_is_in_force_from_the_trigger_observation_included():
    """D12b: a fresh trigger puts schedule 2 in force at its own instant: a schedule-2 level at or below the trigger
    knocks out on the same spot."""
    d = _decide(small(post_ko=80.0), 82.0)
    assert (d.knocked_out, d.knocked_in, d.triggered, d.ko_regime) == (True, False, True, "post")
    assert d.ko_record.payoff == pytest.approx(3.0)
    d = _decide(small(post_ko=80.0), 90.0)
    assert (d.knocked_out, d.triggered) == (False, False)


@pytest.mark.parametrize("spot, expected", [
    (104.0, (True, False, True, "post")),     # schedule 1 is no longer in force: its 103 does not knock out
    (99.0, (True, False, True, "post")),
    (90.0, (False, False, True, None)),
    (70.0, (False, True, True, None)),
])
def test_a_carried_trigger_tests_schedule_two(spot, expected):
    for product, state in ((small(triggered_at_valuation=True), {}), (small(), {"triggered": True})):
        d = _decide(product, spot, **state)
        assert (d.knocked_out, d.knocked_in, d.triggered, d.ko_regime) == expected
        if d.knocked_out:
            assert d.ko_record.payoff == pytest.approx(3.0)


def test_a_carried_knock_in_is_triggered():
    d = _decide(small(), 90.0, knocked_in=True)
    assert (d.knocked_out, d.knocked_in, d.triggered) == (False, True, True)
    p = small(knocked_in_at_valuation=True)
    assert p.is_triggered_at_valuation and not p.triggered_at_valuation


def test_explicit_triggered_false_overrides_the_product_flag():
    d = _decide(small(triggered_at_valuation=True), 104.0, triggered=False)
    assert (d.knocked_out, d.ko_regime, d.triggered) == (True, "pre", False)


def test_without_a_trigger_triggered_is_the_knock_in():
    plain = small(trigger=None)
    for spot, ki in ((80.0, False), (70.0, True)):
        d = _decide(plain, spot)
        assert (d.knocked_in, d.triggered) == (ki, ki)


# ---------------------------------------------------------------------------------------------------------------------
# ageing (time_shift)
def test_time_shift_trims_per_record_triggers_and_carries_the_triggered_state():
    levels = [75.0 + (i % 7) for i in range(252)]
    p = conditional(reset_trigger_barrier=levels, triggered_at_valuation=True)
    pricing_env = env(MARKET)
    days = 5
    p.time_shift(days / 252.0, VALUATION_DATE + timedelta(days=days), pricing_env)
    ki_left = len(p.barrier_config.ki_observation_schedule.records)
    assert ki_left == 252 - days
    assert p.reset_trigger_barrier == levels[-ki_left:]
    assert p.resolve_reset_trigger_levels(pricing_env) == levels[-ki_left:]
    assert p.triggered_at_valuation and p.is_triggered_at_valuation and p.post_trigger_rebate_rate == 0.08
    assert p.cache_key()["triggered_at_valuation"] is True


def test_time_shift_keeps_a_scalar_trigger_and_an_untriggered_state():
    p = conditional()
    p.time_shift(30 / 252.0, VALUATION_DATE + timedelta(days=30), env(MARKET))
    assert p.reset_trigger_barrier == 85.0 and not p.is_triggered_at_valuation
    assert LIFECYCLE_TRIGGERED not in vars(p)


def test_time_shift_keep_landing_keeps_the_landing_record_aligned():
    levels = [75.0 + (i % 7) for i in range(252)]
    p = conditional(reset_trigger_barrier=levels)
    pricing_env = env(MARKET)
    p.time_shift(5 / 252.0, VALUATION_DATE + timedelta(days=5), pricing_env, keep_landing=True)
    ki = p.resolve_ki_observations(pricing_env)
    assert ki[0].observation_time == 0.0
    assert p.resolve_reset_trigger_levels(pricing_env) == levels[4:]
