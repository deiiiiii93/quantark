"""Hedge legs in contracts whose quote was left out of the day's futures curve.

Such a leg is kept and not traded: the curve has no point for it. It still hedges, so the other legs are planned as if
it sat in the nearest contract the curve kept, at the same currency delta, and that amount then comes off their plan.
The strategy sees the true book, whatever its objective, hedge ratio or delta limit.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

from quantark.util.numerical import Tolerance

#: the ``reason`` of a day without an order in a kept leg
QUOTE_DROPPED = "quote_dropped"
#: ``contract -> (quantity, maturity in years, price, multiplier)`` of the kept legs
KeptLegs = Mapping[str, Tuple[float, float, float, float]]


def _by_distance(buckets: Sequence[Any], maturity: float) -> List[Any]:
    return sorted(buckets, key=lambda b: abs(float(b.tenor_years) - maturity))


def _hands(value: float, whole: bool) -> float:
    return float(round(value)) if whole else float(value)


def counted_holdings(
    held: Mapping[str, float], kept: KeptLegs, buckets: Sequence[Any], *, whole: bool,
) -> Dict[str, float]:
    """``held`` with every kept leg counted in the nearest of ``buckets`` instead, in whole hands when ``whole``."""
    out = {c: float(q) for c, q in held.items() if c not in kept}
    for quantity, maturity, price, multiplier in kept.values():
        nearest = _by_distance(buckets, maturity)[0]
        hands = _hands(quantity * price * multiplier / (nearest.price * nearest.multiplier), whole)
        out[nearest.contract] = out.get(nearest.contract, 0.0) + hands
    return out


def net_of_kept_legs(
    plan: Mapping[str, float], kept: KeptLegs, buckets: Sequence[Any], *, whole: bool,
) -> Dict[str, float]:
    """``plan`` less what the kept legs already hedge.

    The nearest contract's plan is reduced first, then the next one's. A plan is never taken past zero, and one on the
    other side of the market is left alone, so keeping a leg opens no opposite position. A kept leg larger than all of
    them leaves the rest over-hedged for the day.
    """
    out = {c: float(q) for c, q in plan.items()}
    for quantity, maturity, price, multiplier in kept.values():
        left = quantity * price * multiplier                          # signed currency delta still to place
        for bucket in _by_distance(buckets, maturity):
            size = bucket.price * bucket.multiplier
            here = out.get(bucket.contract, 0.0)
            if abs(left) <= Tolerance.RELATIVE * abs(quantity * price * multiplier) or here * left <= 0.0:
                continue
            hands = _hands(left / size, whole)
            taken = hands if abs(hands) < abs(here) else here
            out[bucket.contract] = here - taken
            left = 0.0 if taken == hands else left - taken * size
    return out
