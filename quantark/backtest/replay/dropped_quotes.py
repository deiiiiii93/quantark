"""Hedge legs in contracts whose quote was left out of the day's futures curve.

Such a leg is kept and not traded: the curve has no point for it. It still hedges, or works against the hedge, so the
other legs are planned as if it sat in the nearest contract the curve kept, at the same currency delta, and that
amount then comes off their plan with its sign. The strategy sees the true book, whatever its objective, hedge ratio or
delta limit, and the book's total delta is the planned one.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence

from quantark.util.numerical import Tolerance

#: the ``reason`` of a day without an order in a kept leg
QUOTE_DROPPED = "quote_dropped"


@dataclass(frozen=True)
class KeptLeg:
    """A held leg whose quote was left out: signed hands, maturity in years, futures price, multiplier."""

    quantity: float
    maturity: float
    price: float
    multiplier: float

    @property
    def currency(self) -> float:
        """Signed ``quantity * price * multiplier``."""
        return self.quantity * self.price * self.multiplier


@dataclass(frozen=True)
class HandRule:
    """How a kept leg's amount becomes hands of another contract.

    ``side``: +1 when the book's hedge is long futures, -1 when short. ``whole``: whole hands; ``down``: rounded so that
    the book is never over-hedged (the ``rounding="down"`` contract), else to the nearest.
    """

    side: float
    whole: bool = False
    down: bool = False

    def hands(self, amount: float) -> float:
        if not self.whole:
            return float(amount)
        if not self.down:
            return float(round(amount))
        helps = amount * self.side > 0.0
        nearest = round(amount)
        if abs(amount - nearest) <= Tolerance.RELATIVE * max(1.0, abs(amount)):
            return float(nearest)
        # what already hedges counts in full, what works against the hedge only as far as whole hands go
        return math.copysign(float(math.ceil(abs(amount)) if helps else math.floor(abs(amount))), amount)


def _by_distance(buckets: Sequence[Any], maturity: float) -> List[Any]:
    return sorted(buckets, key=lambda b: abs(float(b.tenor_years) - maturity))


def counted_holdings(
    held: Mapping[str, float], kept: Mapping[str, KeptLeg], buckets: Sequence[Any], rule: HandRule,
) -> Dict[str, float]:
    """``held`` with every kept leg counted in the nearest of ``buckets`` instead."""
    out = {c: float(q) for c, q in held.items() if c not in kept}
    for leg in kept.values():
        nearest = _by_distance(buckets, leg.maturity)[0]
        out[nearest.contract] = (out.get(nearest.contract, 0.0)
                                 + rule.hands(leg.currency / (nearest.price * nearest.multiplier)))
    return out


def net_of_kept_legs(
    plan: Mapping[str, float], held: Mapping[str, float], kept: Mapping[str, KeptLeg], buckets: Sequence[Any],
    rule: HandRule,
) -> Dict[str, float]:
    """``plan``, made for :func:`counted_holdings`, less the kept legs: the holdings to trade to.

    * A plan equal to the counted holdings is no trade: the actual holdings come back.
    * A kept leg that works against the hedge adds to the nearest contract's plan.
    * One that hedges reduces the nearest contract's plan, then the next one's. No plan is taken past zero, or past
      what is already held on the other side, so keeping a leg opens no opposite position. A kept leg larger than all
      of them leaves the rest over-hedged for the day.
    """
    out = {c: float(q) for c, q in plan.items()}
    if not kept:
        return out
    counted = counted_holdings(held, kept, buckets, rule)
    if all(abs(q - counted.get(c, 0.0)) <= Tolerance.RELATIVE * max(1.0, abs(q)) for c, q in out.items()):
        return {c: float(held.get(c, 0.0)) for c in out}
    # legs against the hedge first: what they add is there for the legs that hedge to reduce
    for leg in sorted(kept.values(), key=lambda leg: leg.currency * rule.side > 0.0):
        order = _by_distance(buckets, leg.maturity)
        first = order[0]
        amount = rule.hands(leg.currency / (first.price * first.multiplier))
        if amount * rule.side <= 0.0:
            out[first.contract] = out.get(first.contract, 0.0) - amount
            continue
        for bucket, following in zip(order, [*order[1:], None]):
            here, own = out.get(bucket.contract, 0.0), float(held.get(bucket.contract, 0.0))
            # in the direction of the hedge: what is left after the reduction, not past zero or an opposite holding
            floor = min(0.0, own * rule.side, here * rule.side)
            after = max((here - amount) * rule.side, floor) * rule.side
            out[bucket.contract] = after
            over = amount - (here - after)
            if following is None or abs(over) <= Tolerance.RELATIVE * abs(amount):
                break
            amount = rule.hands(over * bucket.price * bucket.multiplier / (following.price * following.multiplier))
    return out
