"""Whole-hand plans for a futures hedge: round down, or keep the holding inside a delta limit.

Both functions are pure. Deltas are currency per index point and signed as the desk holds them, so a short
autocallable has a negative product delta and a long futures hedge. One hand of a leg contributes
``hand_delta = multiplier * futures_price / spot``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence

from quantark.util.exceptions import ValidationError
from quantark.util.numerical import Tolerance

__all__ = ["HandLeg", "ROUNDING_MODES", "check_rounding_policy", "hands_within_limit", "round_down_hands"]

#: "nearest" rounds each leg on its own; "down" is ``round_down_hands``.
ROUNDING_MODES = ("nearest", "down")


@dataclass(frozen=True)
class HandLeg:
    """One futures leg of a hedge plan.

    Args:
        contract: the contract code.
        hand_delta: spot delta of one hand, ``multiplier * futures_price / spot`` (positive).
        ideal: the fractional signed holding the hedge wants.
    """

    contract: str
    hand_delta: float
    ideal: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.hand_delta) or self.hand_delta <= 0.0:
            raise ValidationError(f"hand_delta must be finite and positive, got {self.hand_delta!r}")
        if not math.isfinite(self.ideal):
            raise ValidationError(f"ideal must be finite, got {self.ideal!r}")


def check_rounding_policy(
    *, rounding: str, delta_limit: Optional[float], round_contracts: bool, hedge_ratio: float,
    delta_threshold: float, target_delta: float = 0.0,
) -> None:
    """Refuse a rounding policy whose settings contradict each other.

    ``rounding="down"`` sizes a full delta-neutral hedge, so a hedge ratio, a lot band, a target delta or fractional
    contracts have no meaning with it. ``delta_limit`` trades toward that plan and therefore needs it.

    Raises:
        ValidationError: an unknown rounding, a limit outside (0, 1), or a contradictory combination.
    """
    if rounding not in ROUNDING_MODES:
        raise ValidationError(f"rounding must be one of {ROUNDING_MODES}, got {rounding!r}")
    if delta_limit is not None:
        if not math.isfinite(delta_limit) or not 0.0 < delta_limit < 1.0:
            raise ValidationError(f"delta_limit must be a fraction between 0 and 1, got {delta_limit!r}")
        if rounding != "down":
            raise ValidationError("delta_limit requires rounding='down'")
    if rounding == "down" and not (
        round_contracts and hedge_ratio == 1.0 and delta_threshold == 0.0 and target_delta == 0.0
    ):
        raise ValidationError(
            "rounding='down' requires round_contracts=True, hedge_ratio=1, delta_threshold=0 and target_delta=0"
        )


def _check_legs(product_delta: float, legs: Sequence[HandLeg]) -> None:
    if not math.isfinite(product_delta):
        raise ValidationError("product_delta must be finite")
    if not legs:
        raise ValidationError("at least one futures leg is required")
    if len({leg.contract for leg in legs}) != len(legs):
        raise ValidationError("futures legs must name distinct contracts")


def _whole_toward_zero(hands: float) -> float:
    nearest = round(hands)
    return float(nearest if abs(hands - nearest) <= Tolerance.RELATIVE * max(1.0, abs(hands)) else math.trunc(hands))


def round_down_hands(product_delta: float, legs: Sequence[HandLeg]) -> Dict[str, float]:
    """Whole hands that never over-hedge ``product_delta``.

    Every leg is truncated toward zero. Several truncated legs can leave several hands open, so whole hands then go
    back to the legs with the largest discarded fraction while the book stays on the under-hedged side. One leg is
    therefore plain truncation.
    """
    _check_legs(product_delta, legs)
    hands = {leg.contract: _whole_toward_zero(leg.ideal) for leg in legs}
    if product_delta == 0.0:
        return hands
    side = math.copysign(1.0, product_delta)
    slack = Tolerance.RELATIVE * (abs(product_delta) + sum(abs(leg.ideal) * leg.hand_delta for leg in legs))
    open_delta = side * (product_delta + sum(hands[leg.contract] * leg.hand_delta for leg in legs))
    discarded = sorted(legs, key=lambda leg: -abs(leg.ideal - hands[leg.contract]))     # stable: ties keep leg order
    fractions = {leg.contract: leg.ideal - hands[leg.contract] for leg in legs}
    for leg in discarded:                           # truncating an opposite-sign leg can over-hedge: undo that first
        if open_delta >= -slack:
            break
        if fractions[leg.contract] * side > Tolerance.RELATIVE:
            hands[leg.contract] += side
            open_delta += leg.hand_delta
    for leg in discarded:
        if fractions[leg.contract] * side < -Tolerance.RELATIVE and open_delta - leg.hand_delta >= -slack:
            hands[leg.contract] -= side
            open_delta -= leg.hand_delta
    return hands


def hands_within_limit(
    product_delta: float, legs: Sequence[HandLeg], held: Mapping[str, float], limit_fraction: float,
) -> Dict[str, float]:
    """The holding after a delta-limit check.

    While the net delta is within ``limit_fraction * |product_delta|`` the holding is returned unchanged. Outside, it
    moves one hand at a time toward ``round_down_hands``, largest gap first and only with hands that reduce the
    breach, and stops at the first holding inside the limit. With no such hand left, or a limit narrower than one
    hand, the round-down plan itself is returned.

    Args:
        product_delta: signed delta of the hedged book.
        legs: the tradable legs.
        held: signed hands held now; a missing leg is flat. Every name must be one of ``legs``.
        limit_fraction: the limit as a fraction of ``|product_delta|``.
    """
    _check_legs(product_delta, legs)
    if not math.isfinite(limit_fraction) or limit_fraction < 0.0:
        raise ValidationError(f"limit_fraction must be finite and non-negative, got {limit_fraction!r}")
    unknown = sorted(set(held) - {leg.contract for leg in legs})
    if unknown:
        raise ValidationError(f"held contracts are not hedge legs: {unknown}")
    hands = {leg.contract: float(held.get(leg.contract, 0.0)) for leg in legs}
    limit = (limit_fraction + Tolerance.RELATIVE) * abs(product_delta)
    net = product_delta + sum(hands[leg.contract] * leg.hand_delta for leg in legs)
    if abs(net) <= limit:
        return hands
    plan = round_down_hands(product_delta, legs)
    toward = -math.copysign(1.0, net)
    while True:
        gaps = [(toward * (plan[leg.contract] - hands[leg.contract]), leg) for leg in legs]
        gap, leg = max(gaps, key=lambda item: item[0])
        if gap <= Tolerance.RELATIVE:
            return plan
        step = toward * min(1.0, gap)
        hands[leg.contract] += step
        net += step * leg.hand_delta
        if abs(net) <= limit:
            return hands
        if net * toward > 0.0:
            return plan
