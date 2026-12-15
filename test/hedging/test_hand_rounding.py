"""Whole-hand round-down, the delta limit and the next-quarter roll policy (spec 2026-12-15 C1-C3)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quantark.hedging import NextQuarterRollPolicy
from quantark.hedging.futures_risk import FuturesBucket
from quantark.hedging.strategy import (
    FuturesBucketHedgeStrategy,
    HandLeg,
    ProportionalFuturesDeltaHedgeStrategy,
    hands_within_limit,
    round_down_hands,
)
from quantark.util.exceptions import ValidationError


def _net(product_delta, legs, hands):
    return product_delta + sum(hands[leg.contract] * leg.hand_delta for leg in legs)


def _neutral_book(rng):
    """A random signed book whose ideal legs neutralise the product delta exactly."""
    n = int(rng.integers(1, 5))
    hand = rng.uniform(170.0, 210.0, n)
    ideal = rng.normal(0.0, 1.0, n) * rng.choice([0.5, 5.0, 60.0])
    legs = tuple(HandLeg(f"C{i}", float(hand[i]), float(ideal[i])) for i in range(n))
    return -float(np.dot(hand, ideal)), legs


class TestRoundDown:
    def test_single_leg_is_truncated_toward_zero(self):
        for ideal in (12.9, -12.9, 0.4, -0.4, 7.0, -7.0):
            out = round_down_hands(-ideal * 200.0, (HandLeg("A", 200.0, ideal),))
            assert out == {"A": float(math.trunc(ideal))}

    def test_a_target_whole_up_to_float_noise_is_kept(self):
        assert round_down_hands(-600.0, (HandLeg("A", 200.0, 3.0 - 1e-13),)) == {"A": 3.0}

    def test_discarded_fractions_are_given_back_largest_first(self):
        legs = (HandLeg("A", 200.0, 2.6), HandLeg("B", 200.0, 5.9), HandLeg("C", 200.0, 20.7))
        # 29.2 hands needed, 27 after truncation: the two largest fractions get a hand, the third would over-hedge
        assert round_down_hands(-29.2 * 200.0, legs) == {"A": 2.0, "B": 6.0, "C": 21.0}

    def test_a_truncated_opposite_leg_never_leaves_the_book_over_hedged(self):
        legs = (HandLeg("A", 200.0, -2.6), HandLeg("B", 200.0, 30.4))
        out = round_down_hands(-27.8 * 200.0, legs)         # plain truncation holds 30 - 2 = 28 > 27.8
        assert out == {"A": -3.0, "B": 30.0}

    def test_random_books_stay_on_the_under_hedged_side_and_cannot_take_another_hand(self):
        rng = np.random.default_rng(7)
        for _ in range(2000):
            delta, legs = _neutral_book(rng)
            out = round_down_hands(delta, legs)
            net = _net(delta, legs, out)
            side = math.copysign(1.0, delta)
            assert all(v == int(v) for v in out.values())
            assert all(abs(out[g.contract] - g.ideal) < 1.0 + 1e-9 for g in legs)
            assert net * side >= -1e-7
            for g in legs:                                  # no discarded hedge-side fraction still fits
                if (g.ideal - out[g.contract]) * -side > 1e-9:
                    assert (net - side * g.hand_delta) * side < 1e-7

    def test_mirrored_book_gives_mirrored_hands(self):
        rng = np.random.default_rng(11)
        for _ in range(200):
            delta, legs = _neutral_book(rng)
            mirrored = tuple(HandLeg(g.contract, g.hand_delta, -g.ideal) for g in legs)
            flipped = round_down_hands(-delta, mirrored)
            assert {c: -v for c, v in flipped.items()} == round_down_hands(delta, legs)

    def test_bad_legs_are_refused(self):
        with pytest.raises(ValidationError):
            HandLeg("A", 0.0, 1.0)
        with pytest.raises(ValidationError):
            HandLeg("A", 200.0, float("nan"))
        with pytest.raises(ValidationError):
            round_down_hands(1.0, ())
        with pytest.raises(ValidationError):
            round_down_hands(1.0, (HandLeg("A", 200.0, 1.0), HandLeg("A", 200.0, 1.0)))


class TestDeltaLimit:
    LEG = (HandLeg("A", 200.0, 100.0),)

    def test_inside_the_limit_the_holding_is_kept(self):
        for held in (95.0, 97.0, 100.0, 105.0):
            assert hands_within_limit(-20000.0, self.LEG, {"A": held}, 0.05) == {"A": held}

    def test_a_breach_trades_back_to_the_edge_only(self):
        assert hands_within_limit(-20000.0, self.LEG, {"A": 80.0}, 0.05) == {"A": 95.0}
        assert hands_within_limit(-20000.0, self.LEG, {"A": 130.0}, 0.05) == {"A": 105.0}
        assert hands_within_limit(-20000.0, self.LEG, {}, 0.05) == {"A": 95.0}

    def test_a_limit_below_one_hand_falls_back_to_the_round_down_plan(self):
        leg = (HandLeg("A", 200.0, 2.6),)
        assert hands_within_limit(-520.0, leg, {"A": 0.0}, 0.05) == {"A": 2.0}

    def test_zero_product_delta_closes_the_legs(self):
        assert hands_within_limit(0.0, (HandLeg("A", 200.0, 0.0),), {"A": 4.0}, 0.05) == {"A": 0.0}

    def test_random_books(self):
        rng = np.random.default_rng(3)
        stayed = traded = planned = 0
        for _ in range(3000):
            delta, legs = _neutral_book(rng)
            plan = round_down_hands(delta, legs)
            held = {g.contract: float(round(g.ideal + rng.normal(0.0, 3.0))) for g in legs}
            limit = 0.05 * abs(delta)
            out = hands_within_limit(delta, legs, held, 0.05)
            if abs(_net(delta, legs, held)) <= limit:
                assert out == held
                stayed += 1
                continue
            if abs(_net(delta, legs, out)) > limit * (1 + 1e-9):
                assert out == plan
                planned += 1
                continue
            traded += 1
            if out == plan:
                continue
            direction = -math.copysign(1.0, _net(delta, legs, held))
            for g in legs:
                step = out[g.contract] - held[g.contract]
                assert step * direction >= 0                 # every hand reduces the breach
                assert (plan[g.contract] - out[g.contract]) * direction >= 0 or step == 0   # never past the plan
            # minimal: some traded leg, one hand less traded, is outside the limit again
            assert any(abs(_net(delta, legs, out) - direction * g.hand_delta) > limit
                       for g in legs if out[g.contract] != held[g.contract])
        assert stayed > 50 and traded > 50 and planned > 50


def _buckets():
    expiry = pd.Timestamp("2026-06-19").to_pydatetime()
    return (
        FuturesBucket(contract="N", expiry_date=expiry, tenor_years=0.1, price=99.0, multiplier=200.0,
                      bucket_currency=-260.0),
        FuturesBucket(contract="F", expiry_date=expiry, tenor_years=0.5, price=95.0, multiplier=200.0,
                      bucket_currency=-5200.0),
    )


class TestStrategies:
    def _single(self, **kw):
        return ProportionalFuturesDeltaHedgeStrategy(rounding="down", **kw)

    def _size(self, strategy, delta=-1000.0, **kw):
        return strategy.target_contracts(product_delta=delta, product_quantity=1.0, futures_multiplier=200.0,
                                         spot=100.0, futures_price=95.0, **kw)

    def test_single_leg_rounds_down(self):
        assert self._size(self._single()) == 5.0             # 5.26
        assert self._size(self._single(), delta=1000.0) == -5.0
        assert self._size(ProportionalFuturesDeltaHedgeStrategy(), delta=-1150.0) == 6.0   # default still nearest

    def test_single_leg_limit(self):
        strategy = self._single(delta_limit=0.05)
        assert self._size(strategy, delta=-19000.0, current_contracts=97.0) == 97.0
        assert self._size(strategy, delta=-19000.0, current_contracts=80.0) == 95.0
        with pytest.raises(ValidationError, match="current_contracts"):
            self._size(strategy)

    def test_bucket_round_down_and_limit(self):
        plain = FuturesBucketHedgeStrategy(rounding="down")
        plan = plain.target_legs(buckets=_buckets(), delta_q=-5300.0, spot=100.0)
        net = -5300.0 + sum(plan.rounded[c] * 200.0 * p / 100.0 for c, p in (("N", 99.0), ("F", 95.0)))
        assert -199.0 < net <= 1e-9
        limited = FuturesBucketHedgeStrategy(rounding="down", delta_limit=0.05)
        held = dict(plan.rounded)
        kept = limited.target_legs(buckets=_buckets(), delta_q=-5200.0, spot=100.0, held_contracts=held)
        assert kept.rounded == held
        moved = limited.target_legs(buckets=_buckets(), delta_q=-5300.0, spot=100.0,
                                    held_contracts={"F": 10.0, "OLD": 7.0})
        assert moved.rounded["OLD"] == 0.0 and moved.retired_contracts == ("OLD",)
        assert abs(-5300.0 + moved.rounded["N"] * 198.0 + moved.rounded["F"] * 190.0) <= 265.0
        with pytest.raises(ValidationError, match="quantities"):
            limited.target_legs(buckets=_buckets(), delta_q=-5300.0, spot=100.0, held_contracts=("F",))

    @pytest.mark.parametrize("cls", [ProportionalFuturesDeltaHedgeStrategy, FuturesBucketHedgeStrategy])
    def test_invalid_combinations(self, cls):
        for bad in (dict(rounding="up"), dict(delta_limit=0.05), dict(rounding="down", delta_limit=0.0),
                    dict(rounding="down", delta_limit=1.0), dict(rounding="down", delta_limit=float("nan")),
                    dict(rounding="down", round_contracts=False), dict(rounding="down", hedge_ratio=0.5),
                    dict(rounding="down", delta_threshold=1.0)):
            with pytest.raises(ValidationError):
                cls(**bad)
        assert "rounding" not in cls().get_parameters() and "delta_limit" not in cls().get_parameters()
        twin = cls(**cls(rounding="down", delta_limit=0.05).get_parameters())
        assert twin.rounding == "down" and twin.delta_limit == 0.05

    def test_a_changed_curve_moves_to_the_whole_plan(self):
        strategy = FuturesBucketHedgeStrategy(rounding="down", delta_limit=0.05)
        legs = dict(buckets=_buckets(), delta_q=-5300.0, spot=100.0, held_contracts={"F": 28.0})
        assert strategy.target_legs(**legs).rounded == {"N": 0.0, "F": 28.0}
        plan = FuturesBucketHedgeStrategy(rounding="down").target_legs(**legs).rounded
        assert strategy.target_legs(**legs, rebalance_to_plan=True).rounded == plan != {"N": 0.0, "F": 28.0}

    def test_the_nodes_objective_is_refused_with_round_down(self):
        with pytest.raises(ValidationError, match="spot-neutral"):
            FuturesBucketHedgeStrategy(objective="nodes", rounding="down")

    def test_target_delta_is_refused_with_round_down(self):
        with pytest.raises(ValidationError):
            ProportionalFuturesDeltaHedgeStrategy(rounding="down", target_delta=5.0)

    def test_callers_that_would_ignore_the_options_refuse_them(self):
        from quantark.backtest.simulation.hedge import target_contracts_vector
        from quantark.workstation.screens.hedge.contract import HedgeContract

        with pytest.raises(ValidationError):
            HedgeContract(underlying="X", contract="Y", multiplier=200.0, strategy=self._single())
        with pytest.raises(ValidationError, match="rounding"):
            target_contracts_vector(self._single(), np.array([-1000.0]), 200.0)


def test_next_quarter_policy_holds_the_longest_listed_contract():
    def chain(*contracts):
        return pd.DataFrame([{"contract": c, "expiry_date": pd.Timestamp(e), "futures_price": 1.0, "multiplier": 200.0}
                             for c, e in contracts])

    policy = NextQuarterRollPolicy()
    apr = chain(("IM2504", "2025-04-18"), ("IM2505", "2025-05-16"), ("IM2506", "2025-06-20"), ("IM2509", "2025-09-19"))
    assert policy.select_contract(apr, pd.Timestamp("2025-04-18"))["contract"] == "IM2509"
    # 2025-04-21: IM2504 is gone and IM2512 lists, so the held IM2509 is no longer the next quarter
    later = chain(("IM2505", "2025-05-16"), ("IM2506", "2025-06-20"), ("IM2509", "2025-09-19"), ("IM2512", "2025-12-19"))
    assert policy.select_contract(later, pd.Timestamp("2025-04-21"), "IM2509")["contract"] == "IM2512"
    with pytest.raises(ValidationError):
        policy.select_contract(chain(("IM2504", "2025-04-18")), pd.Timestamp("2025-04-18"))
