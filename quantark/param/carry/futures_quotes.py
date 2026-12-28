"""Which futures quotes a carry curve may use.

A quote whose implied dividend yield ``q = r(T) - ln(F / S) / T`` exceeds 100 % a year says nothing about carry: a
few days before expiry a basis of 3 % is already that much. Every futures curve builder records such a quote and
leaves it out. The decision belongs to the market's own quotes: a scenario of a curve keeps the quotes the curve has,
so that no bump moves one in or out between the two legs of a difference.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from quantark.util.exceptions import ValidationError

logger = logging.getLogger(__name__)

#: the largest ``|q|`` a curve takes from a futures quote (``DividendCurve``'s own bound)
MAX_IMPLIED_YIELD = 1.0


@dataclass(frozen=True)
class DroppedFuturesQuote:
    """A futures quote left out of a curve, and why: ``implied_yield`` beyond ``MAX_IMPLIED_YIELD``."""

    contract: str
    maturity: float
    price: float
    spot: float
    implied_yield: float


def admitted_quotes(
    contracts: Sequence[str], maturities: Sequence[float], prices: Sequence[float], *, spot: float, rate_curve,
) -> Tuple[List[int], Tuple[DroppedFuturesQuote, ...]]:
    """``(positions of the quotes a curve may use, the others recorded)``; one warning when any is dropped."""
    kept, dropped = [], []
    for i, (contract, t, price) in enumerate(zip(contracts, maturities, prices)):
        q = float(rate_curve.get_rate(t)) - math.log(price / spot) / t
        # the bound as DividendCurve applies it: exactly 100 % is a yield it accepts
        if abs(q) > MAX_IMPLIED_YIELD:
            dropped.append(DroppedFuturesQuote(str(contract), float(t), float(price), float(spot), q))
        else:
            kept.append(i)
    if dropped:
        logger.warning(
            "left out of the futures curve, implied dividend yield beyond %.0f%%: %s", 100.0 * MAX_IMPLIED_YIELD,
            ", ".join(f"{d.contract} ({100.0 * d.implied_yield:.1f}%, {365.0 * d.maturity:.0f} days, "
                      f"price {d.price:g}, spot {d.spot:g})" for d in dropped))
    return kept, tuple(dropped)


def require_some_left(kept: Sequence, dropped: Sequence[DroppedFuturesQuote]) -> None:
    """``ValidationError`` when every quote was dropped."""
    if dropped and not kept:
        raise ValidationError(
            "no futures quote is left for the curve: every implied dividend yield is beyond "
            f"{MAX_IMPLIED_YIELD:.0%} ({', '.join(d.contract for d in dropped)})")
