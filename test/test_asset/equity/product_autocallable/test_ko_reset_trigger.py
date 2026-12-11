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
from datetime import datetime, timedelta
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


# =====================================================================================================================
# MC engine (T8: AC4 Monte Carlo parts, A5, A16)
import numpy as np  # noqa: E402

from autocall_path_reference import check_mc  # noqa: E402
from autocall_reference_builders import ko_schedule  # noqa: E402

from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine  # noqa: E402
from quantark.asset.equity.param import MCParams  # noqa: E402
from quantark.asset.equity.product.option.snowball_option import SnowballOption  # noqa: E402
from quantark.util.enum import ProtectionType  # noqa: E402
from quantark.util.enum.engine_enums import MonteCarloMethod  # noqa: E402

REFERENCE_CELLS = (("conditional", "1y_flat"), ("conditional", "1y_term"), ("conditional", "2y_flat"),
                   ("conditional", "2y_term"), ("conditional_triggered", "1y_flat"))


def mc_engine(seed=11, num_paths=32768, **kw):
    return SnowballMCEngine(params=MCParams(seed=seed, num_paths=num_paths, use_qmc=False, use_antithetic=True), **kw)


@pytest.mark.parametrize("contract, market", REFERENCE_CELLS, ids=["|".join(c) for c in REFERENCE_CELLS])
def test_mc_matches_the_path_reference(contract, market):
    """AC4 (A3): every pinned conditional cell within 3 combined standard errors."""
    m = MARKETS[market]
    mc = mc_engine(num_paths=65536)
    price = mc.price(ko_reset_trigger(CONTRACTS[contract], m), env(m))
    check_mc(price, mc.get_last_std_error(), contract, market)


def test_mc_trigger_at_the_knock_in_level_is_the_untriggered_ko_reset():
    """AC4(a) (A5): a trigger equal to the knock-in barrier is the KO-reset without a trigger, same seed. (The
    post-trigger rebate is kept: no note is triggered without being knocked in, so it never pays.)"""
    triggered = conditional(reset_trigger_barrier=CONTRACT.ki_barrier)
    plain = conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None, triggered_at_valuation=False)
    assert triggered.has_reset_trigger and not plain.has_reset_trigger
    a = mc_engine(num_paths=16384).price(triggered, env(MARKET))
    b = mc_engine(num_paths=16384).price(plain, env(MARKET))
    assert a == pytest.approx(b, rel=1e-10, abs=0.0)


def test_mc_knocked_in_at_valuation_ignores_the_trigger():
    """A carried knock-in is a trigger: schedule 2 and V1, as the KO-reset without a trigger (same seed)."""
    triggered = conditional(knocked_in_at_valuation=True)
    plain = conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None, knocked_in_at_valuation=True)
    a = mc_engine(num_paths=8192).price(triggered, env(MARKET))
    b = mc_engine(num_paths=8192).price(plain, env(MARKET))
    assert a == pytest.approx(b, rel=1e-12, abs=0.0)


def _schedule_one_as_schedule_two():
    kos = ko_schedule(CONTRACT.ko_barrier, MARKET)
    return BarrierConfig(ko_barrier=[r.barrier for r in kos.records], ko_rate=CONTRACT.coupon,
                         ko_observation_type=ObservationType.DISCRETE, ko_observation_schedule=kos)


def test_mc_triggered_with_schedule_two_equal_to_schedule_one_is_the_plain_snowball():
    """AC4(c): already triggered, schedule 2 = schedule 1 and the post-trigger rebate = the rebate: the snowball
    (same seed; both grids hold the same nodes, so the paths are the same draws)."""
    p = conditional(triggered_at_valuation=True, post_barrier_config=_schedule_one_as_schedule_two(),
                    post_trigger_rebate_rate=CONTRACT.rebate)
    plain = SnowballOption(initial_price=S0, strike=CONTRACT.strike, maturity=1.0,
                           barrier_config=barrier_config(CONTRACT, MARKET), payoff_config=p.payoff_config,
                           accrual_config=AccrualConfig())
    a = mc_engine(num_paths=16384).price(p, env(MARKET))
    b = mc_engine(num_paths=16384).price(plain, env(MARKET))
    assert a == pytest.approx(b, rel=1e-10, abs=0.0)


def _one_instant(trigger=85.0, post_ko=80.0, post_rebate=0.02, at=(0.5,), maturity=0.5):
    """All schedules observed once, at ``at`` (the maturity): schedule 1 knocks out at 103 (pays 15), schedule 2 at
    ``post_ko`` (pays 3), the trigger at ``trigger``, the knock-in at 75 (FULL protection: the knocked-in note pays
    0); the rebate is 5, the post-trigger rebate ``post_rebate`` * 100. No principal."""
    return KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, maturity=maturity,
        barrier_config=BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                                     ko_observation_schedule=_sched(103.0, at), ki_barrier=75.0,
                                     ki_observation_type=ObservationType.DISCRETE,
                                     ki_observation_schedule=_sched(75.0, at)),
        post_barrier_config=BarrierConfig(ko_barrier=post_ko, ko_rate=0.03, ko_observation_type=ObservationType.DISCRETE,
                                          ko_observation_schedule=_sched(post_ko, at)),
        accrual_config=AccrualConfig(is_annualized=False),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=False, protection_type=ProtectionType.FULL),
        reset_trigger_barrier=trigger, post_trigger_rebate_rate=post_rebate)


def test_mc_same_instant_trigger_and_knock_outs_semi_analytic():
    """A16 / D12: one instant holds a schedule-1 knock-out (103), the trigger (85), a schedule-2 knock-out (80) and the
    knock-in (75). (i) S >= 103: the schedule-1 knock-out wins (15, not schedule 2's 3); (ii) 80 <= S <= 85: the
    trigger puts schedule 2 in force at its own observation, so its knock-out pays (3, not the post-trigger rebate 2);
    75 < S < 80 triggered and alive: 2; 85 < S < 103: the rebate 5; S <= 75 knocked in: 0. One lognormal fixing."""
    from scipy.stats import norm

    spot, rate, div, vol, t = 90.0, 0.03, 0.01, 0.25, 0.5
    e = flat_env(spot)
    p = _one_instant()
    mu, sd = math.log(spot) + (rate - div - 0.5 * vol * vol) * t, vol * math.sqrt(t)

    def cdf(level):
        return norm.cdf((math.log(level) - mu) / sd)

    expected = math.exp(-rate * t) * (
        15.0 * (1.0 - cdf(103.0)) + 5.0 * (cdf(103.0) - cdf(85.0)) + 3.0 * (cdf(85.0) - cdf(80.0))
        + 2.0 * (cdf(80.0) - cdf(75.0)))
    mc = mc_engine(num_paths=400_000)
    price = mc.price(p, e)
    se = mc.get_last_std_error()
    assert abs(price - expected) <= 3.0 * se, (price, expected, se)
    # the wrong tie rules move the value by many standard errors
    wrong_i = expected - math.exp(-rate * t) * 12.0 * (1.0 - cdf(103.0))   # schedule 2 at the schedule-1 instant
    wrong_ii = expected - math.exp(-rate * t) * 1.0 * (cdf(85.0) - cdf(80.0))   # schedule 2 not yet in force
    assert abs(price - wrong_i) > 6.0 * se and abs(price - wrong_ii) > 6.0 * se


@pytest.mark.parametrize("spot, cash", [(104.0, 15.0), (90.0, 5.0), (82.0, 3.0), (78.0, 2.0), (70.0, 0.0)],
                         ids=["ko_pre", "rebate", "ko_post", "triggered", "knocked_in"])
def test_mc_expired_note_is_decided_on_the_spot(spot, cash):
    """Zero time to maturity: the instant's observations decided on the known spot by the trigger rules."""
    p = _one_instant(at=(0.0,), maturity=1.0)
    p.maturity = 0.0
    price = mc_engine(num_paths=64).price(p, flat_env(spot))
    assert price == pytest.approx(cash, rel=1e-12, abs=1e-12)


def test_mc_parallel_and_rqmc_routes_price_the_trigger():
    """The Dask batch and adaptive RQMC routes run the same kernel: they agree with the serial route."""
    serial = mc_engine(num_paths=16384)
    batched = mc_engine(seed=29, num_paths=16384, use_dask=True, num_batches=2)
    p, e = conditional(), env(MARKET)
    a, b = serial.price(p, e), batched.price(p, e)
    assert abs(a - b) <= 4.0 * math.hypot(serial.get_last_std_error(), batched.get_last_std_error())
    rqmc = SnowballMCEngine(params=MCParams(seed=3, num_paths=4096), method=MonteCarloMethod.RANDOMIZED_QUASI)
    c = rqmc.price(p, e)
    assert abs(a - c) <= 4.0 * math.hypot(serial.get_last_std_error(), rqmc.get_last_std_error())


# ---------------------------------------------------------------------------------------------------------------------
# MC event statistics (D13)
def _stats(product=None, num_paths=16384, **kw):
    p, e = product or conditional(), env(MARKET)
    stats = mc_engine(seed=5, num_paths=num_paths, **kw).calculate_event_stats(p, e)
    return stats, mc_engine(seed=5, num_paths=num_paths, **kw).price(p, e)


def test_mc_event_statistics_family_pv_and_unavailable_trigger_probability():
    stats, price = _stats()
    assert stats.product_family == "ko_reset"
    assert stats.pv == price
    assert "trigger_probability" in stats.unavailable
    assert abs(stats.probability_residual) <= 1e-12
    assert abs(stats.reconciliation_error) <= 1e-9 * abs(stats.pv)


def test_mc_event_statistics_untriggered_ko_reset_reports_no_trigger_probability():
    plain = conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None, triggered_at_valuation=False)
    stats, _ = _stats(plain)
    assert "trigger_probability" not in stats.unavailable


def test_mc_event_statistics_switch_at_the_trigger():
    """The pre/post observation rows follow the trigger: schedule-2 knock-outs with no knock-in before them exist
    (a triggered note knocks out on 100 while above 75), and the knock-in table's survival leaves by them too: at its
    last row (the maturity, a knock-out there wins the tie) only the never-knocked-out, never-knocked-in mass is left."""
    stats, _ = _stats()
    obs = stats.observations
    post = np.array([tag == "post" for tag in obs.schedule])
    assert float(obs.probability[post].sum()) > 0.05
    # more schedule-2 knock-outs than knocked-in-then-out notes: most follow a trigger without a knock-in
    knocked_in_then_out = stats.knock_in.probability - stats.knock_in.probability_no_ko
    assert float(obs.probability[post].sum()) > 2.0 * knocked_in_then_out
    assert stats.ki_table.survival[-1] == pytest.approx(stats.maturity.probability, rel=1e-12, abs=1e-12)
    assert np.all(np.diff(stats.ki_table.survival) <= 1e-15)
    assert np.all(np.diff(obs.survival) <= 1e-15)


def test_mc_event_statistics_trigger_at_the_knock_in_level_is_the_untriggered_ko_reset():
    """AC4(a) on the statistics: the same outcome tables, same seed."""
    a, _ = _stats(conditional(reset_trigger_barrier=CONTRACT.ki_barrier), num_paths=8192)
    b, _ = _stats(conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None,
                              triggered_at_valuation=False), num_paths=8192)
    assert a.pv == pytest.approx(b.pv, rel=1e-10, abs=0.0)
    np.testing.assert_allclose(a.observations.probability, b.observations.probability, rtol=0, atol=1e-15)
    np.testing.assert_allclose(a.ki_table.survival, b.ki_table.survival, rtol=0, atol=1e-15)
    assert a.knock_in.probability == b.knock_in.probability
    assert a.maturity.probability == b.maturity.probability


def test_mc_event_statistics_already_triggered():
    stats, price = _stats(conditional(triggered_at_valuation=True))
    obs = stats.observations
    pre = np.array([tag == "pre" for tag in obs.schedule])
    assert stats.pv == price
    assert float(obs.probability[pre].sum()) == 0.0
    assert abs(stats.probability_residual) <= 1e-12
    assert "trigger_probability" in stats.unavailable


def test_mc_event_statistics_on_parallel_batches():
    stats, price = _stats(use_dask=True, num_batches=4)
    assert stats.pv == price
    assert stats.standard_errors is not None
    assert abs(stats.probability_residual) <= 1e-12


# =====================================================================================================================
# PDE engine (T9: AC4 PDE parts, A5, A16) -- the third surface: triggered, not knocked in, on schedule 2
from types import SimpleNamespace  # noqa: E402

from autocall_path_reference import check_grid  # noqa: E402

from quantark.asset.equity.engine.event_stats import TRIGGER_PROBABILITY_NOT_REPORTED  # noqa: E402
from quantark.asset.equity.engine.pde_engine import PDEEngine  # noqa: E402


def pde():
    return PDEEngine()


def test_pde_engine_dispatches_the_ko_reset_solver():
    """Same product class: the KO-reset solver prices the trigger (no new solver-map entry)."""
    assert type(pde()._get_solver(conditional())) is KOResetSnowballPDESolver


@pytest.mark.parametrize("contract, market", REFERENCE_CELLS, ids=["|".join(c) for c in REFERENCE_CELLS])
def test_pde_matches_the_path_reference(contract, market):
    """AC4 (A3): every pinned conditional cell within 3 reference standard errors + 3 bp, default PDEParams."""
    m = MARKETS[market]
    check_grid(pde().price(ko_reset_trigger(CONTRACTS[contract], m), env(m)), contract, market)


def test_pde_trigger_at_the_knock_in_level_is_the_untriggered_ko_reset():
    """AC4(a) (A5): a trigger equal to the knock-in barrier is the KO-reset without a trigger to 1e-10 relative: the
    knock-in record's transition is the plain knock-in, and the triggered surface is never entered."""
    triggered = conditional(reset_trigger_barrier=CONTRACT.ki_barrier)
    plain = conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None, triggered_at_valuation=False)
    a, b = pde().price(triggered, env(MARKET)), pde().price(plain, env(MARKET))
    assert a == pytest.approx(b, rel=1e-10, abs=0.0)


def test_pde_knocked_in_at_valuation_ignores_the_trigger():
    """A carried knock-in is a trigger: the knocked-in surface, as the KO-reset without a trigger."""
    triggered = conditional(knocked_in_at_valuation=True)
    plain = conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None, knocked_in_at_valuation=True)
    assert pde().price(triggered, env(MARKET)) == pytest.approx(pde().price(plain, env(MARKET)), rel=1e-12, abs=0.0)


def test_pde_triggered_with_schedule_two_equal_to_schedule_one_is_the_plain_snowball():
    """AC4(c): already triggered, schedule 2 = schedule 1 and the post-trigger rebate = the rebate: the triggered
    surface is the snowball's not-knocked-in surface on the same grid (the trigger level is not a grid price; both
    grids hold the same knock-out, knock-in and strike prices and nodes), so the plain snowball to 1e-10 relative."""
    p = conditional(triggered_at_valuation=True, post_barrier_config=_schedule_one_as_schedule_two(),
                    post_trigger_rebate_rate=CONTRACT.rebate)
    plain = SnowballOption(initial_price=S0, strike=CONTRACT.strike, maturity=1.0,
                           barrier_config=barrier_config(CONTRACT, MARKET), payoff_config=p.payoff_config,
                           accrual_config=AccrualConfig())
    assert pde().price(p, env(MARKET)) == pytest.approx(pde().price(plain, env(MARKET)), rel=1e-10, abs=0.0)


def _one_instant_expected(spot=90.0, rate=0.03, div=0.01, vol=0.25, t=0.5):
    """The MC tie test's closed form (A16): one lognormal fixing at ``t``."""
    from scipy.stats import norm

    mu, sd = math.log(spot) + (rate - div - 0.5 * vol * vol) * t, vol * math.sqrt(t)

    def cdf(level):
        return norm.cdf((math.log(level) - mu) / sd)

    df = math.exp(-rate * t)
    expected = df * (15.0 * (1.0 - cdf(103.0)) + 5.0 * (cdf(103.0) - cdf(85.0)) + 3.0 * (cdf(85.0) - cdf(80.0))
                     + 2.0 * (cdf(80.0) - cdf(75.0)))
    wrong_i = expected - df * 12.0 * (1.0 - cdf(103.0))      # schedule 2 at the schedule-1 instant
    wrong_ii = expected - df * 1.0 * (cdf(85.0) - cdf(80.0))  # schedule 2 not yet in force at the trigger
    return expected, wrong_i, wrong_ii


@pytest.mark.parametrize("maturity", [0.5, 1.0], ids=["instant_at_maturity", "instant_interior_staged"])
def test_pde_same_instant_trigger_and_knock_outs_semi_analytic(maturity):
    """A16 / D12 on the PDE: one instant holds the schedule-1 knock-out (103), the trigger (85), the schedule-2
    knock-out (80) and the knock-in (75). At the maturity instant (terminal events), and interior with the knocked-in
    note running on to 1.0 (FULL protection, no principal: it pays 0), so the not-knocked-in and triggered surfaces
    are staged at 0.5 -- the same value. Within 3 bp of notional; the wrong tie rules are > 0.1 away."""
    expected, wrong_i, wrong_ii = _one_instant_expected()
    price = pde().price(_one_instant(maturity=maturity), flat_env(90.0))
    assert abs(price - expected) <= 0.03, (price, expected)
    assert abs(price - wrong_i) > 0.1 and abs(price - wrong_ii) > 0.1


@pytest.mark.parametrize("spot, cash", [(104.0, 15.0), (90.0, 5.0), (82.0, 3.0), (78.0, 2.0), (70.0, 0.0)],
                         ids=["ko_pre", "rebate", "ko_post", "triggered", "knocked_in"])
def test_pde_expired_note_is_decided_on_the_spot(spot, cash):
    """Zero time to maturity: the instant's observations decided on the known spot by the trigger rules."""
    p = _one_instant(at=(0.0,), maturity=1.0)
    p.maturity = 0.0
    assert KOResetSnowballPDESolver().price(p, flat_env(spot)) == pytest.approx(cash, rel=1e-12, abs=1e-12)


def test_pde_trigger_decided_at_valuation_reads_the_triggered_surface():
    """A knock-in record at t = 0 whose trigger the spot breaches (not the knock-in) triggers the note now: the price
    is the triggered surface's, the very march the carried state reads (same grid, same surface). Far from the note
    whose trigger is its knock-in level (not triggered at 80)."""
    e = flat_env(80.0)
    fresh = pde().price(small(), e)
    carried = pde().price(small(triggered_at_valuation=True), e)
    assert fresh == pytest.approx(carried, rel=1e-12, abs=0.0)
    assert abs(fresh - pde().price(small(trigger=75.0), e)) > 0.1


def test_pde_knock_in_records_sharing_an_instant_are_not_implemented():
    """Two knock-in records at one env instant (0.16.0 zero-gap rule) with a trigger: not implemented on the PDE."""
    p = KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, maturity=1.0,
        barrier_config=BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                                     ko_observation_schedule=_sched(103.0, (0.5, 1.0)), ki_barrier=75.0,
                                     ki_observation_type=ObservationType.DISCRETE,
                                     ki_observation_schedule=_sched(75.0, (0.5, 0.5, 1.0))),
        post_barrier_config=BarrierConfig(ko_barrier=98.0, ko_rate=0.03, ko_observation_type=ObservationType.DISCRETE,
                                          ko_observation_schedule=_sched(98.0, (0.5, 1.0))),
        accrual_config=AccrualConfig(is_annualized=False),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=False), reset_trigger_barrier=85.0)
    with pytest.raises(NotImplementedError):
        KOResetSnowballPDESolver().price(p, flat_env(90.0))


def test_pde_cash_leg_folding_of_a_trigger_is_not_implemented():
    with pytest.raises(NotImplementedError):
        pde().price_folded(conditional(), env(MARKET), SimpleNamespace(is_empty=False))


def test_pde_value_and_life_surfaces_of_a_trigger_are_not_implemented():
    solver = KOResetSnowballPDESolver()
    with pytest.raises(NotImplementedError):
        solver.solve_life_surface(conditional(), env(MARKET), extra_times=(0.25,))
    with pytest.raises(NotImplementedError):
        solver.solve_value_surface(conditional(), env(MARKET), extra_times=(0.25,))


# ---------------------------------------------------------------------------------------------------------------------
# PDE event statistics (D13)
def _pde_stats(product=None, market=MARKET):
    p, e = product or conditional(), env(market)
    return pde().calculate_event_stats(p, e), pde().price(p, e)


def test_pde_event_statistics_family_pv_and_unavailable_trigger_probability():
    stats, price = _pde_stats()
    assert stats.product_family == "ko_reset"
    assert stats.pv == price
    assert stats.unavailable["trigger_probability"] == TRIGGER_PROBABILITY_NOT_REPORTED
    assert abs(stats.probability_residual) <= 1e-6
    assert abs(stats.reconciliation_error) <= 1e-8 * abs(stats.pv)


def test_pde_event_statistics_untriggered_ko_reset_reports_no_trigger_probability():
    stats, _ = _pde_stats(conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None,
                                      triggered_at_valuation=False))
    assert "trigger_probability" not in stats.unavailable
    assert stats.knock_in.probability is not None


def test_pde_event_statistics_knock_in_path_is_reported_unavailable_with_a_trigger():
    """The forward adjoint pass follows two surfaces; the trigger's third is not transposed (an open item): the
    knock-in path statistics are named in ``unavailable`` with the reason, never approximated."""
    stats, _ = _pde_stats()
    assert stats.knock_in.probability is None and stats.ki_table is None
    assert "third surface" in stats.unavailable["ki_table"]
    assert stats.knock_in.probability_no_ko == pytest.approx(stats.ki_settlement.probability, rel=1e-12)


def test_pde_event_statistics_switch_at_the_trigger():
    """The pre/post rows follow the trigger: schedule-2 knock-outs with no knock-in before them (a triggered note
    above 75 knocks out on 100) are most of the post mass -- the KO-reset without a trigger (post knock-outs only after
    a knock-in) has a fraction of it -- and the triggered never-knocked-in notes join the maturity row."""
    stats, _ = _pde_stats()
    plain, _ = _pde_stats(conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None,
                                      triggered_at_valuation=False))
    post = np.array([tag == "post" for tag in stats.observations.schedule])
    post_mass = float(stats.observations.probability[post].sum())
    plain_post = float(plain.observations.probability[post].sum())
    assert post_mass > 0.05 and post_mass > 2.0 * plain_post
    assert np.all(np.diff(stats.observations.survival) <= 1e-12)


def test_pde_event_statistics_trigger_at_the_knock_in_level_is_the_untriggered_ko_reset():
    """AC4(a) on the statistics: the same outcome tables."""
    a, _ = _pde_stats(conditional(reset_trigger_barrier=CONTRACT.ki_barrier))
    b, _ = _pde_stats(conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None,
                                  triggered_at_valuation=False))
    assert a.pv == pytest.approx(b.pv, rel=1e-10, abs=0.0)
    np.testing.assert_allclose(a.observations.probability, b.observations.probability, rtol=0, atol=1e-12)
    assert a.maturity.probability == pytest.approx(b.maturity.probability, rel=1e-10, abs=1e-14)
    assert a.ki_settlement.probability == pytest.approx(b.ki_settlement.probability, rel=1e-10, abs=1e-14)


def test_pde_event_statistics_already_triggered():
    stats, price = _pde_stats(conditional(triggered_at_valuation=True))
    obs = stats.observations
    pre = np.array([tag == "pre" for tag in obs.schedule])
    assert stats.pv == price
    assert abs(float(obs.probability[pre].sum())) <= 1e-12
    assert abs(stats.probability_residual) <= 1e-6
    assert "trigger_probability" in stats.unavailable


def test_pde_event_statistics_knocked_out_at_valuation_names_the_trigger_probability():
    p, e = small(), flat_env(104.0)
    stats = pde().calculate_event_stats(p, e)
    assert stats.product_family == "ko_reset" and stats.pv == pde().price(p, e)
    assert "trigger_probability" in stats.unavailable


def test_pde_event_statistics_agree_with_mc_within_three_standard_errors():
    """The outcome tables of conditional|1y_flat against the MC engine's: every observation row, each schedule's
    knock-out mass, the maturity (never knocked out, never knocked in: triggered or not) and the knocked-in settlement,
    within 3 binomial standard errors of the MC estimate (antithetic pairs counted as one draw: a bound, not an
    estimate) plus 2 bp of probability for the grid."""
    pde_stats, _ = _pde_stats()
    n = 65536
    mc_stats = mc_engine(seed=7, num_paths=n).calculate_event_stats(conditional(), env(MARKET))

    def check(a, b, what):
        se = math.sqrt(max(b * (1.0 - b), 1.0 / n) / (n / 2))
        assert abs(a - b) <= 3.0 * se + 2e-4, (what, a, b, se)

    po, mo = pde_stats.observations, mc_stats.observations
    assert list(po.schedule) == list(mo.schedule)
    np.testing.assert_allclose(po.times, mo.times, rtol=0, atol=1e-12)
    for k in range(len(po.probability)):
        check(float(po.probability[k]), float(mo.probability[k]), f"row {k} ({po.schedule[k]})")
    for tag in ("pre", "post"):
        sel = np.array([s == tag for s in po.schedule])
        check(float(po.probability[sel].sum()), float(mo.probability[sel].sum()), tag)
    check(pde_stats.maturity.probability, mc_stats.maturity.probability, "maturity")
    check(pde_stats.ki_settlement.probability, mc_stats.ki_settlement.probability, "ki_settlement")


# =====================================================================================================================
# QUAD V1 engine (T10: AC4 QUAD V1 parts, A5, A16) -- the triggered, not-knocked-in state as a third array
from quantark.asset.equity.engine.pde.core.statistics.ko_reset import TRIGGER_KNOCK_IN_PATH_UNAVAILABLE  # noqa: E402
from quantark.asset.equity.engine.quad.v1.ko_reset import KOResetSnowballQuadEngine  # noqa: E402
from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine  # noqa: E402


def quad():
    return KOResetSnowballQuadEngine()


@pytest.mark.parametrize("contract, market", REFERENCE_CELLS, ids=["|".join(c) for c in REFERENCE_CELLS])
def test_quad_v1_matches_the_path_reference(contract, market):
    """AC4 (A3): every pinned conditional cell within 3 reference standard errors + 3 bp, default QuadParams."""
    m = MARKETS[market]
    check_grid(quad().price(ko_reset_trigger(CONTRACTS[contract], m), env(m)), contract, market)


def test_quad_v1_trigger_at_the_knock_in_level_is_the_untriggered_ko_reset():
    """AC4(a) (A5): a trigger equal to the knock-in barrier is the KO-reset without a trigger to 1e-10 relative: each
    knock-in record's transition is the plain knock-in and the triggered state is never entered."""
    triggered = conditional(reset_trigger_barrier=CONTRACT.ki_barrier)
    plain = conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None, triggered_at_valuation=False)
    a, b = quad().price(triggered, env(MARKET)), quad().price(plain, env(MARKET))
    assert a == pytest.approx(b, rel=1e-10, abs=0.0)


def test_quad_v1_knocked_in_at_valuation_ignores_the_trigger():
    """A carried knock-in is a trigger: the knocked-in surface, as the KO-reset without a trigger."""
    triggered = conditional(knocked_in_at_valuation=True)
    plain = conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None, knocked_in_at_valuation=True)
    assert quad().price(triggered, env(MARKET)) == pytest.approx(quad().price(plain, env(MARKET)), rel=1e-12, abs=0.0)


def test_quad_v1_triggered_with_schedule_two_equal_to_schedule_one_is_the_plain_snowball():
    """AC4(c): already triggered, schedule 2 = schedule 1 and the post-trigger rebate = the rebate: the triggered state
    is the snowball's not-knocked-in surface on the same lattice (same barrier logs and alignment: the lattice is
    pinned to the schedule in force, schedule 2, whose levels are schedule 1's; the trigger level is not a lattice
    level), so the plain snowball on SnowballQuadEngine to 1e-10 relative."""
    p = conditional(triggered_at_valuation=True, post_barrier_config=_schedule_one_as_schedule_two(),
                    post_trigger_rebate_rate=CONTRACT.rebate)
    plain = SnowballOption(initial_price=S0, strike=CONTRACT.strike, maturity=1.0,
                           barrier_config=barrier_config(CONTRACT, MARKET), payoff_config=p.payoff_config,
                           accrual_config=AccrualConfig())
    a, b = quad().price(p, env(MARKET)), SnowballQuadEngine().price(plain, env(MARKET))
    assert a == pytest.approx(b, rel=1e-10, abs=0.0)


@pytest.mark.parametrize("maturity", [0.5, 1.0], ids=["instant_at_maturity", "instant_interior_staged"])
def test_quad_v1_same_instant_trigger_and_knock_outs_semi_analytic(maturity):
    """A16 / D12 on QUAD V1: one instant holds the schedule-1 knock-out (103), the trigger (85), the schedule-2
    knock-out (80) and the knock-in (75); at the maturity instant, and interior with the knocked-in note running on to
    1.0 (it pays 0), the not-knocked-in and triggered states seeded at 0.5. Within 3 bp of notional (the grid
    tolerance); the wrong tie rules are > 0.1 away."""
    expected, wrong_i, wrong_ii = _one_instant_expected()
    price = quad().price(_one_instant(maturity=maturity), flat_env(90.0))
    assert abs(price - expected) <= 0.03, (price, expected)
    assert abs(price - wrong_i) > 0.1 and abs(price - wrong_ii) > 0.1


@pytest.mark.parametrize("spot, cash", [(104.0, 15.0), (90.0, 5.0), (82.0, 3.0), (78.0, 2.0), (70.0, 0.0)],
                         ids=["ko_pre", "rebate", "ko_post", "triggered", "knocked_in"])
def test_quad_v1_expired_note_is_decided_on_the_spot(spot, cash):
    """Zero time to maturity: the instant's observations decided on the known spot by the trigger rules."""
    p = _one_instant(at=(0.0,), maturity=1.0)
    p.maturity = 0.0
    assert quad().price(p, flat_env(spot)) == pytest.approx(cash, rel=1e-12, abs=1e-12)


def test_quad_v1_trigger_decided_at_valuation_reads_the_triggered_state():
    """A knock-in record at t = 0 whose trigger the spot breaches (not the knock-in) triggers the note now: the price is
    the triggered state's, the very march the carried state reads. Far from the note whose trigger is its knock-in
    level (not triggered at 80)."""
    e = flat_env(80.0)
    fresh = quad().price(small(), e)
    carried = quad().price(small(triggered_at_valuation=True), e)
    assert fresh == pytest.approx(carried, rel=1e-12, abs=0.0)
    assert abs(fresh - quad().price(small(trigger=75.0), e)) > 0.1


def test_quad_v1_knock_in_records_sharing_an_instant_are_not_implemented():
    """Two knock-in records at one env instant (0.16.0 zero-gap rule) with a trigger: not implemented on QUAD V1."""
    p = KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, maturity=1.0,
        barrier_config=BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                                     ko_observation_schedule=_sched(103.0, (0.5, 1.0)), ki_barrier=75.0,
                                     ki_observation_type=ObservationType.DISCRETE,
                                     ki_observation_schedule=_sched(75.0, (0.5, 0.5, 1.0))),
        post_barrier_config=BarrierConfig(ko_barrier=98.0, ko_rate=0.03, ko_observation_type=ObservationType.DISCRETE,
                                          ko_observation_schedule=_sched(98.0, (0.5, 1.0))),
        accrual_config=AccrualConfig(is_annualized=False),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=False), reset_trigger_barrier=85.0)
    with pytest.raises(NotImplementedError):
        quad().price(p, flat_env(90.0))
    with pytest.raises(NotImplementedError):
        quad().calculate_event_stats(p, flat_env(90.0))


def _trigger_with_same_instant_pairs():
    """A dated note (US business days: 2025-07-04 sits on 07-03's env instant) with a trigger at 85: schedule 1 KO 103
    (15%) on 03-03 / 05-05 / 07-03 plus 07-04 stepped down to 100 (10%), schedule 2 KO 95 (3%) with 96 on 07-03 and
    94 on 07-04 -- one instant holding two schedule-1 records, the knock-in / trigger record and two schedule-2
    records -- knock-in 75; 5% rebate, 2% post-trigger rebate, no principal."""
    from test_asset.equity.engine_quad.test_same_instant_ko_quad import JUL3, JUL4, KOR_PRE, _kor_schedule

    pre = [(d, 103.0) for d in KOR_PRE] + [(JUL4, 100.0, 0.10)]
    post = [(d, 95.0) for d in KOR_PRE[:2]] + [(JUL3, 96.0), (JUL4, 94.0)]
    return KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, maturity=None, initial_date=datetime(2025, 1, 3),
        exercise_date=datetime(2026, 1, 5),
        barrier_config=BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                                     ko_observation_schedule=_kor_schedule(pre), ki_barrier=75.0,
                                     ki_observation_type=ObservationType.DISCRETE,
                                     ki_observation_schedule=_kor_schedule([(d, 75.0) for d in KOR_PRE])),
        post_barrier_config=BarrierConfig(ko_barrier=95.0, ko_rate=0.03, ko_observation_type=ObservationType.DISCRETE,
                                          ko_observation_schedule=_kor_schedule(post)),
        accrual_config=AccrualConfig(is_annualized=False),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=False), reset_trigger_barrier=85.0,
        post_trigger_rebate_rate=0.02)


def test_quad_v1_trigger_with_same_instant_knock_out_pairs():
    """D14 zero-gap instant with a trigger: each schedule's records as one unit around the trigger transition. QUAD V1
    within 0.01 of the PDE (measured 9e-4) and 3 SE of MC (200k paths); the statistics reconcile, pv == price."""
    from test_asset.equity.engine_quad.test_same_instant_ko_quad import env as dated_env

    p, e = _trigger_with_same_instant_pairs(), dated_env()
    engine = quad()
    value = engine.price(p, e)
    assert any(len(i.pre) == 2 and len(i.post) == 2 and len(i.ki) == 1 for i in engine._reset_instants(
        p, engine._schedule_records(p, e, p.barrier_config, 1.0),
        engine._schedule_records(p, e, p.post_barrier_config, 1.0), p.resolve_ki_observations(e)))
    assert abs(value - KOResetSnowballPDESolver().price(p, e)) <= 0.01
    mc = mc_engine(seed=7, num_paths=200_000)
    ref = mc.price(p, e)
    assert abs(value - ref) <= 3.0 * mc.get_last_std_error(), (value, ref, mc.get_last_std_error())
    stats = quad().calculate_event_stats(p, e)
    assert stats.pv == value
    assert abs(stats.probability_residual) <= 1e-9 and abs(stats.reconciliation_error) <= 1e-9


def test_quad_v1_nodal_events_price_the_trigger():
    """NODAL event weights (nested trigger / knock-in masks) price the pinned cell within the grid tolerance (measured
    0.022 below the reference); their statistics reconcile, pv == price."""
    from quantark.asset.equity.param import QuadParams
    from quantark.util.enum.engine_enums import EventProjectionMode

    engine = KOResetSnowballQuadEngine(params=QuadParams(event_projection=EventProjectionMode.NODAL))
    value = engine.price(conditional(), env(MARKET))
    check_grid(value, "conditional", "1y_flat")
    stats = KOResetSnowballQuadEngine(
        params=QuadParams(event_projection=EventProjectionMode.NODAL)).calculate_event_stats(conditional(), env(MARKET))
    assert stats.pv == value and abs(stats.probability_residual) <= 1e-9


def test_quad_v1_cash_leg_folding_of_a_trigger_is_not_implemented():
    with pytest.raises(NotImplementedError):
        quad().price_folded(conditional(), env(MARKET), SimpleNamespace(is_empty=False))


def test_quad_v1_recorded_backward_grids_of_a_trigger_are_not_implemented():
    """The exposure layer's recorded surfaces hold two states; the triggered third is not recorded (an open item)."""
    engine = quad()
    engine.record_backward_grids = True
    with pytest.raises(NotImplementedError):
        engine.price(conditional(), env(MARKET))


# ---------------------------------------------------------------------------------------------------------------------
# QUAD V1 event statistics (D13)
def _quad_stats(product=None, market=MARKET):
    p, e = product or conditional(), env(market)
    return quad().calculate_event_stats(p, e), quad().price(p, e)


def test_quad_v1_event_statistics_family_pv_and_unavailable_trigger_probability():
    stats, price = _quad_stats()
    assert stats.product_family == "ko_reset"
    assert stats.pv == price
    assert stats.unavailable["trigger_probability"] == TRIGGER_PROBABILITY_NOT_REPORTED
    assert abs(stats.probability_residual) <= 1e-9
    assert abs(stats.reconciliation_error) <= 1e-9 * abs(stats.pv)


def test_quad_v1_event_statistics_untriggered_ko_reset_reports_no_trigger_probability():
    stats, _ = _quad_stats(conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None,
                                       triggered_at_valuation=False))
    assert "trigger_probability" not in stats.unavailable
    assert stats.knock_in.probability is not None


def test_quad_v1_event_statistics_knock_in_path_is_reported_unavailable_with_a_trigger():
    """The forward adjoint pass follows two states; the trigger's third is not transposed (an open item): the knock-in
    path statistics are named in ``unavailable`` with the PDE's reason, never approximated."""
    stats, _ = _quad_stats()
    assert stats.knock_in.probability is None and stats.ki_table is None
    assert stats.unavailable["ki_table"] == TRIGGER_KNOCK_IN_PATH_UNAVAILABLE
    assert stats.knock_in.probability_no_ko == pytest.approx(stats.ki_settlement.probability, rel=1e-12)


def test_quad_v1_event_statistics_switch_at_the_trigger():
    """The pre/post rows follow the trigger: schedule-2 knock-outs with no knock-in before them are most of the post
    mass (the KO-reset without a trigger has a fraction of it); the observation survival never rises."""
    stats, _ = _quad_stats()
    plain, _ = _quad_stats(conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None,
                                       triggered_at_valuation=False))
    post = np.array([tag == "post" for tag in stats.observations.schedule])
    post_mass = float(stats.observations.probability[post].sum())
    plain_post = float(plain.observations.probability[post].sum())
    assert post_mass > 0.05 and post_mass > 2.0 * plain_post
    assert np.all(np.diff(stats.observations.survival) <= 1e-12)


def test_quad_v1_event_statistics_trigger_at_the_knock_in_level_is_the_untriggered_ko_reset():
    """AC4(a) on the statistics: the same outcome tables (the trigger's columns marched backward, the untriggered
    ones read off the forward pass: two exact transposes of one march, equal to round-off)."""
    a, _ = _quad_stats(conditional(reset_trigger_barrier=CONTRACT.ki_barrier))
    b, _ = _quad_stats(conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None,
                                   triggered_at_valuation=False))
    assert a.pv == pytest.approx(b.pv, rel=1e-10, abs=0.0)
    np.testing.assert_allclose(a.observations.probability, b.observations.probability, rtol=0, atol=1e-12)
    assert a.maturity.probability == pytest.approx(b.maturity.probability, rel=1e-10, abs=1e-14)
    assert a.ki_settlement.probability == pytest.approx(b.ki_settlement.probability, rel=1e-10, abs=1e-14)
    assert a.ki_settlement.discounted_cash == pytest.approx(b.ki_settlement.discounted_cash, rel=1e-10, abs=1e-12)


def test_quad_v1_event_statistics_already_triggered():
    stats, price = _quad_stats(conditional(triggered_at_valuation=True))
    obs = stats.observations
    pre = np.array([tag == "pre" for tag in obs.schedule])
    assert stats.pv == price
    assert abs(float(obs.probability[pre].sum())) <= 1e-12
    assert abs(stats.probability_residual) <= 1e-9
    assert "trigger_probability" in stats.unavailable


def test_quad_v1_event_statistics_knocked_out_at_valuation_names_the_trigger_probability():
    p, e = small(), flat_env(104.0)
    stats = quad().calculate_event_stats(p, e)
    assert stats.product_family == "ko_reset" and stats.pv == quad().price(p, e)
    assert "trigger_probability" in stats.unavailable


def test_quad_v1_event_statistics_knocked_in_at_valuation_names_the_trigger_probability():
    stats, price = _quad_stats(conditional(knocked_in_at_valuation=True))
    assert stats.pv == price and "trigger_probability" in stats.unavailable


def test_quad_v1_event_statistics_close_to_the_pde():
    """The outcome tables of conditional|1y_flat against the PDE's (T9): every observation row and its survival, each
    schedule's knock-out mass, the maturity (never knocked out, never knocked in: triggered or not) and the knocked-in
    settlement within 5e-4 of probability, their cash within 5e-4 x 120 (the redemption per unit is ~108). Measured:
    worst row 2.0e-4, maturity 1.4e-4 (cash 0.015), knocked-in settlement 4.2e-5 (cash 0.0033); prices 0.003 apart."""
    q, _ = _quad_stats()
    p, _ = _pde_stats()
    assert list(q.observations.schedule) == list(p.observations.schedule)
    np.testing.assert_allclose(q.observations.times, p.observations.times, rtol=0, atol=1e-12)
    np.testing.assert_allclose(q.observations.probability, p.observations.probability, rtol=0, atol=5e-4)
    np.testing.assert_allclose(q.observations.survival, p.observations.survival, rtol=0, atol=5e-4)
    for tag in ("pre", "post"):
        sel = np.array([s == tag for s in q.observations.schedule])
        assert abs(float(q.observations.probability[sel].sum()) - float(p.observations.probability[sel].sum())) <= 5e-4
    assert q.maturity.probability == pytest.approx(p.maturity.probability, abs=5e-4)
    assert q.ki_settlement.probability == pytest.approx(p.ki_settlement.probability, abs=5e-4)
    assert q.maturity.discounted_cash == pytest.approx(p.maturity.discounted_cash, abs=0.06)
    assert q.ki_settlement.discounted_cash == pytest.approx(p.ki_settlement.discounted_cash, abs=0.06)


# =====================================================================================================================
# QUAD V2 engine (T11: AC4 QUAD V2 parts, A5, A16) -- the triggered, not-knocked-in note as a third compiled state
from quantark.asset.equity.engine.quad.v2.adapters import compile_contract  # noqa: E402
from quantark.asset.equity.engine.quad.v2.engine import (AutocallableQuadEngineV2,  # noqa: E402
                                                         KOResetSnowballQuadEngineV2, SnowballQuadEngineV2)
from quantark.asset.equity.param import QuadV2Params  # noqa: E402


def quad_v2():
    return KOResetSnowballQuadEngineV2()


@pytest.mark.parametrize("contract, market", REFERENCE_CELLS, ids=["|".join(c) for c in REFERENCE_CELLS])
def test_quad_v2_matches_the_path_reference(contract, market):
    """AC4 (A3): every pinned conditional cell within 3 reference standard errors + 3 bp, default QuadV2Params."""
    m = MARKETS[market]
    check_grid(quad_v2().price(ko_reset_trigger(CONTRACTS[contract], m), env(m)), contract, market)


def test_quad_v2_compiles_three_states_only_with_a_trigger():
    """The untriggered KO-reset compiles its two states as before; the trigger adds the triggered state between the
    pre-trigger and the knocked-in one, and its level is a break of every knock-in record's event."""
    e, params = env(MARKET), QuadV2Params()
    plain = compile_contract(conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None), e, params)
    assert plain.state_names == ("alive:0", "ki:0") and plain.ki_pairs == ((0, 1),)
    assert "not_knocked_in_states" not in plain.metadata
    c = compile_contract(conditional(), e, params)
    assert c.state_names == ("alive:0", "alive:triggered", "ki:0") and c.initial_state == 0
    assert c.metadata["not_knocked_in_states"] == 2
    ki = set(ki_times(MARKET))
    trigger = math.log(85.0)
    assert all(any(abs(b - trigger) <= 1e-14 for b in ev.breaks) for ev in c.events if ev.time in ki)
    assert compile_contract(conditional(triggered_at_valuation=True), e, params).initial_state == 1
    assert compile_contract(conditional(knocked_in_at_valuation=True), e, params).initial_state == 2


def test_quad_v2_generic_engine_prices_the_trigger_as_the_ko_reset_engine():
    p, e = conditional(), env(MARKET)
    assert AutocallableQuadEngineV2().price(p, e) == quad_v2().price(p, e)


def test_quad_v2_trigger_at_the_knock_in_level_is_the_untriggered_ko_reset():
    """AC4(a) (A5): a trigger equal to the knock-in barrier is the KO-reset without a trigger to 1e-10 relative: the
    triggered state is compiled but no region enters it (the trigger break is the knock-in break)."""
    triggered = conditional(reset_trigger_barrier=CONTRACT.ki_barrier)
    plain = conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None, triggered_at_valuation=False)
    a, b = quad_v2().price(triggered, env(MARKET)), quad_v2().price(plain, env(MARKET))
    assert a == pytest.approx(b, rel=1e-10, abs=0.0)


def test_quad_v2_knocked_in_at_valuation_ignores_the_trigger():
    """A carried knock-in is a trigger: the knocked-in state, as the KO-reset without a trigger."""
    triggered = conditional(knocked_in_at_valuation=True)
    plain = conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None, knocked_in_at_valuation=True)
    a, b = quad_v2().price(triggered, env(MARKET)), quad_v2().price(plain, env(MARKET))
    assert a == pytest.approx(b, rel=1e-12, abs=0.0)


def test_quad_v2_triggered_with_schedule_two_equal_to_schedule_one_is_the_plain_snowball():
    """AC4(c): already triggered, schedule 2 = schedule 1 and the post-trigger rebate = the rebate: the triggered state
    is the snowball's not-knocked-in state on the same mesh (the mesh does not read the contract's levels), so the
    plain snowball on SnowballQuadEngineV2 to 1e-10 relative."""
    p = conditional(triggered_at_valuation=True, post_barrier_config=_schedule_one_as_schedule_two(),
                    post_trigger_rebate_rate=CONTRACT.rebate)
    plain = SnowballOption(initial_price=S0, strike=CONTRACT.strike, maturity=1.0,
                           barrier_config=barrier_config(CONTRACT, MARKET), payoff_config=p.payoff_config,
                           accrual_config=AccrualConfig())
    a, b = quad_v2().price(p, env(MARKET)), SnowballQuadEngineV2().price(plain, env(MARKET))
    assert a == pytest.approx(b, rel=1e-10, abs=0.0)


@pytest.mark.parametrize("maturity", [0.5, 1.0], ids=["instant_at_maturity", "instant_interior"])
def test_quad_v2_same_instant_trigger_and_knock_outs_semi_analytic(maturity):
    """A16 / D12 on QUAD V2: one instant holds the schedule-1 knock-out (103), the trigger (85), the schedule-2
    knock-out (80) and the knock-in (75); at the maturity instant, and interior with the knocked-in note running on to
    1.0 (it pays 0). Within 3 bp of notional (the grid tolerance); the wrong tie rules are > 0.1 away."""
    expected, wrong_i, wrong_ii = _one_instant_expected()
    price = quad_v2().price(_one_instant(maturity=maturity), flat_env(90.0))
    assert abs(price - expected) <= 0.03, (price, expected)
    assert abs(price - wrong_i) > 0.1 and abs(price - wrong_ii) > 0.1


@pytest.mark.parametrize("spot, cash", [(104.0, 15.0), (90.0, 5.0), (82.0, 3.0), (78.0, 2.0), (70.0, 0.0)],
                         ids=["ko_pre", "rebate", "ko_post", "triggered", "knocked_in"])
def test_quad_v2_expired_note_is_decided_on_the_spot(spot, cash):
    """Zero time to maturity: the instant's observations decided on the known spot by the trigger rules."""
    p = _one_instant(at=(0.0,), maturity=1.0)
    p.maturity = 0.0
    assert quad_v2().price(p, flat_env(spot)) == pytest.approx(cash, rel=1e-12, abs=1e-12)


def test_quad_v2_trigger_decided_at_valuation_reads_the_triggered_state():
    """A knock-in record at t = 0 whose trigger the spot breaches (not the knock-in) triggers the note now: the price is
    the triggered state's, the state the carried flag starts in. Far from the note whose trigger is its knock-in level
    (not triggered at 80)."""
    e = flat_env(80.0)
    fresh = quad_v2().price(small(), e)
    carried = quad_v2().price(small(triggered_at_valuation=True), e)
    assert fresh == pytest.approx(carried, rel=1e-12, abs=0.0)
    assert abs(fresh - quad_v2().price(small(trigger=75.0), e)) > 0.1


def test_quad_v2_knock_in_records_sharing_an_instant_are_not_implemented():
    """Two knock-in records at one env instant (0.16.0 zero-gap rule) with a trigger: not implemented on QUAD V2."""
    p = KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, maturity=1.0,
        barrier_config=BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                                     ko_observation_schedule=_sched(103.0, (0.5, 1.0)), ki_barrier=75.0,
                                     ki_observation_type=ObservationType.DISCRETE,
                                     ki_observation_schedule=_sched(75.0, (0.5, 0.5, 1.0))),
        post_barrier_config=BarrierConfig(ko_barrier=98.0, ko_rate=0.03, ko_observation_type=ObservationType.DISCRETE,
                                          ko_observation_schedule=_sched(98.0, (0.5, 1.0))),
        accrual_config=AccrualConfig(is_annualized=False),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=False), reset_trigger_barrier=85.0)
    with pytest.raises(NotImplementedError):
        quad_v2().price(p, flat_env(90.0))
    with pytest.raises(NotImplementedError):
        quad_v2().calculate_event_stats(p, flat_env(90.0))


def test_quad_v2_same_instant_knock_out_pairs_keep_the_ko_reset_refusal():
    """QUAD V2 refuses a KO-reset whose schedule holds two knock-out records on one env instant (pre-existing,
    trigger or not): the trigger contract keeps the very refusal of its untriggered twin."""
    from test_asset.equity.engine_quad.test_same_instant_ko_quad import env as dated_env

    p, e = _trigger_with_same_instant_pairs(), dated_env()
    twin = KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, maturity=None, initial_date=p.initial_date, exercise_date=p.exercise_date,
        barrier_config=p.barrier_config, post_barrier_config=p.post_barrier_config, accrual_config=p.accrual_config,
        payoff_config=p.payoff_config)
    for product in (p, twin):
        with pytest.raises(ValidationError, match="share a canonical time"):
            quad_v2().price(product, e)


def test_quad_v2_cash_leg_folding_of_a_trigger_is_not_implemented():
    with pytest.raises(NotImplementedError):
        quad_v2().price_folded(conditional(), env(MARKET), SimpleNamespace(is_empty=False))


def test_quad_v2_close_to_quad_v1_and_the_pde():
    """The pinned cell against QUAD V1 and the PDE (T9/T10): within 0.01 of each (measured in the T11 report)."""
    p, e = conditional(), env(MARKET)
    value = quad_v2().price(p, e)
    assert abs(value - quad().price(p, e)) <= 0.01
    assert abs(value - pde().price(p, e)) <= 0.01


# ---------------------------------------------------------------------------------------------------------------------
# QUAD V2 event statistics (D13)
def _v2_stats(product=None, market=MARKET):
    p, e = product or conditional(), env(market)
    return quad_v2().calculate_event_stats(p, e), quad_v2().price(p, e)


def test_quad_v2_event_statistics_family_pv_and_unavailable_trigger_probability():
    stats, price = _v2_stats()
    assert stats.product_family == "ko_reset"
    assert stats.pv == price
    assert stats.unavailable["trigger_probability"] == TRIGGER_PROBABILITY_NOT_REPORTED
    assert abs(stats.probability_residual) <= 1e-9
    assert abs(stats.reconciliation_error) <= 1e-9 * abs(stats.pv)


def test_quad_v2_event_statistics_untriggered_ko_reset_reports_no_trigger_probability():
    stats, _ = _v2_stats(conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None,
                                     triggered_at_valuation=False))
    assert "trigger_probability" not in stats.unavailable
    assert stats.knock_in.probability is not None


def test_quad_v2_event_statistics_knock_in_path_from_the_three_state_forward_pass():
    """The forward pass follows the three note states (pre-trigger and triggered are the not-knocked-in states): the
    knock-in path statistics are reported, a move into the triggered state is not a knock-in, and the knock-in table's
    survival at its last row (the first schedule's last fixing) is the never-knocked-out, never-knocked-in mass."""
    stats, _ = _v2_stats()
    assert stats.knock_in.probability is not None and stats.ki_table is not None
    assert "ki_table" not in stats.unavailable
    assert stats.knock_in.probability >= stats.knock_in.probability_no_ko - 1e-12
    assert stats.ki_table.survival[-1] == pytest.approx(stats.maturity.probability, rel=1e-9, abs=1e-12)
    assert np.all(np.diff(stats.ki_table.survival) <= 1e-12)


def test_quad_v2_event_statistics_switch_at_the_trigger():
    """The pre/post rows follow the trigger: schedule-2 knock-outs with no knock-in before them are most of the post
    mass (the KO-reset without a trigger has a fraction of it); the observation survival never rises."""
    stats, _ = _v2_stats()
    plain, _ = _v2_stats(conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None,
                                     triggered_at_valuation=False))
    post = np.array([tag == "post" for tag in stats.observations.schedule])
    post_mass = float(stats.observations.probability[post].sum())
    plain_post = float(plain.observations.probability[post].sum())
    assert post_mass > 0.05 and post_mass > 2.0 * plain_post
    assert np.all(np.diff(stats.observations.survival) <= 1e-12)
    knocked_in_then_out = stats.knock_in.probability - stats.knock_in.probability_no_ko
    assert post_mass > 2.0 * knocked_in_then_out


def test_quad_v2_event_statistics_trigger_at_the_knock_in_level_is_the_untriggered_ko_reset():
    """AC4(a) on the statistics: the same outcome tables and knock-in path statistics."""
    a, _ = _v2_stats(conditional(reset_trigger_barrier=CONTRACT.ki_barrier))
    b, _ = _v2_stats(conditional(reset_trigger_barrier=None, post_trigger_rebate_rate=None,
                                 triggered_at_valuation=False))
    assert a.pv == pytest.approx(b.pv, rel=1e-10, abs=0.0)
    np.testing.assert_allclose(a.observations.probability, b.observations.probability, rtol=0, atol=1e-12)
    assert a.maturity.probability == pytest.approx(b.maturity.probability, rel=1e-10, abs=1e-14)
    assert a.ki_settlement.probability == pytest.approx(b.ki_settlement.probability, rel=1e-10, abs=1e-14)
    assert a.ki_settlement.discounted_cash == pytest.approx(b.ki_settlement.discounted_cash, rel=1e-10, abs=1e-12)
    assert a.knock_in.probability == pytest.approx(b.knock_in.probability, rel=1e-10, abs=1e-14)
    np.testing.assert_allclose(a.ki_table.probability, b.ki_table.probability, rtol=0, atol=1e-12)


def test_quad_v2_event_statistics_already_triggered():
    stats, price = _v2_stats(conditional(triggered_at_valuation=True))
    obs = stats.observations
    pre = np.array([tag == "pre" for tag in obs.schedule])
    assert stats.pv == price
    assert abs(float(obs.probability[pre].sum())) <= 1e-12
    assert abs(stats.probability_residual) <= 1e-9
    assert "trigger_probability" in stats.unavailable
    assert stats.knock_in.probability is not None and stats.knock_in.probability > 0.0


def test_quad_v2_event_statistics_trigger_decided_at_valuation_is_not_a_knock_in():
    """A trigger-only breach at a record at t = 0 moves the note to the triggered state: the knock-in path statistics
    run forward from there (not knocked in now), as for the carried trigger."""
    e = flat_env(80.0)
    fresh = quad_v2().calculate_event_stats(small(), e)
    carried = quad_v2().calculate_event_stats(small(triggered_at_valuation=True), e)
    assert fresh.knock_in.probability is not None and fresh.knock_in.probability < 1.0
    assert fresh.knock_in.probability == pytest.approx(carried.knock_in.probability, rel=1e-9, abs=1e-12)


def test_quad_v2_event_statistics_knocked_out_at_valuation_names_the_trigger_probability():
    p, e = small(), flat_env(104.0)
    stats = quad_v2().calculate_event_stats(p, e)
    assert stats.product_family == "ko_reset" and stats.pv == quad_v2().price(p, e)
    assert "trigger_probability" in stats.unavailable


def test_quad_v2_event_statistics_knocked_in_at_valuation_names_the_trigger_probability():
    stats, price = _v2_stats(conditional(knocked_in_at_valuation=True))
    assert stats.pv == price and "trigger_probability" in stats.unavailable
    assert stats.knock_in.probability == 1.0


def test_quad_v2_event_statistics_close_to_quad_v1_and_the_pde():
    """The outcome tables of conditional|1y_flat against QUAD V1's and the PDE's (T9/T10): every observation row and
    its survival, each schedule's knock-out mass, the maturity (never knocked out, never knocked in: triggered or not)
    and the knocked-in settlement within 5e-4 of probability, their cash within 0.06 (5e-4 x ~120 redemption per
    unit). Measured gaps in the T11 report."""
    v2, _ = _v2_stats()
    for other, _ in (_quad_stats(), _pde_stats()):
        assert list(v2.observations.schedule) == list(other.observations.schedule)
        np.testing.assert_allclose(v2.observations.times, other.observations.times, rtol=0, atol=1e-12)
        np.testing.assert_allclose(v2.observations.probability, other.observations.probability, rtol=0, atol=5e-4)
        np.testing.assert_allclose(v2.observations.survival, other.observations.survival, rtol=0, atol=5e-4)
        for tag in ("pre", "post"):
            sel = np.array([s == tag for s in v2.observations.schedule])
            assert abs(float(v2.observations.probability[sel].sum())
                       - float(other.observations.probability[sel].sum())) <= 5e-4
        assert v2.maturity.probability == pytest.approx(other.maturity.probability, abs=5e-4)
        assert v2.ki_settlement.probability == pytest.approx(other.ki_settlement.probability, abs=5e-4)
        assert v2.maturity.discounted_cash == pytest.approx(other.maturity.discounted_cash, abs=0.06)
        assert v2.ki_settlement.discounted_cash == pytest.approx(other.ki_settlement.discounted_cash, abs=0.06)


def test_quad_v2_event_statistics_knock_in_agrees_with_mc():
    """P(knock in before any knock-out) and the cumulative knock-in table against the MC engine's (the PDE and QUAD V1
    report them unavailable with a trigger): within 3 binomial standard errors of the MC estimate (antithetic pairs
    counted as one draw: a bound, not an estimate) plus 2 bp of probability."""
    v2, _ = _v2_stats()
    n = 65536
    mc = mc_engine(seed=7, num_paths=n).calculate_event_stats(conditional(), env(MARKET))

    def check(a, b, what):
        se = math.sqrt(max(b * (1.0 - b), 1.0 / n) / (n / 2))
        assert abs(a - b) <= 3.0 * se + 2e-4, (what, a, b, se)

    check(v2.knock_in.probability, mc.knock_in.probability, "knock_in")
    np.testing.assert_allclose(v2.ki_table.times, mc.ki_table.times, rtol=0, atol=1e-12)
    cum_v2, cum_mc = np.cumsum(v2.ki_table.probability), np.cumsum(mc.ki_table.probability)
    for k in range(0, len(cum_v2), 21):
        check(float(cum_v2[k]), float(cum_mc[k]), f"cumulative knock-in to row {k}")
