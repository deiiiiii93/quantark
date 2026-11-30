"""The term-structure dividend rule shared by the replay engine, the
q term-structure study and the simulated-path backtest.

One function, so a ``dividend_source`` / ``futures_curve_extrapolation``
pair means the same object wherever a chain is turned into the pricer's
dividend input.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

from quantark.asset.equity.market import IndexFuturesCurve, IndexFuturesQuote
from quantark.param.carry import CarryCurve
from quantark.util.exceptions import ValidationError

EXTRAPOLATIONS = ("flat_q", "flat_forward_carry", "surface_forward_carry")


def term_dividend_yield(
    quotes: Sequence[IndexFuturesQuote],
    *,
    spot: float,
    rate_curve: Any,
    extrapolation: str,
    underlying: str = "index",
    artifact: Optional[Any] = None,
):
    """Carry object for the ``futures_curve`` source from eligible quotes (carry input: a ``CarryCurve`` the
    environment derives q from with its own rate curve, params redesign 0.19.0 A16).

    ``surface_forward_carry``: the chain in log-forward space continued past
    its last node with ``artifact.implied_q_pillars``' forward carry.  One
    quote is the flat one-node limit of the other two conventions;
    ``flat_forward_carry`` continues the last segment's forward carry;
    ``flat_q`` holds the endpoint zero yield.  No quotes, an unknown
    convention or a missing artifact fail closed.
    """
    if extrapolation not in EXTRAPOLATIONS:
        raise ValidationError(
            f"futures_curve_extrapolation must be one of {EXTRAPOLATIONS}, got {extrapolation!r}"
        )
    if not quotes:
        raise ValidationError("term_dividend_yield needs at least one eligible futures quote")
    if extrapolation == "surface_forward_carry":
        if artifact is None:
            raise ValidationError("'surface_forward_carry' requires an artifact with implied_q_pillars")
        from quantark.backtest.replay.product_replay import surface_tail_carry_yield

        return surface_tail_carry_yield(
            spot=float(spot),
            forward_nodes=[(q.maturity, q.price) for q in quotes],
            artifact=artifact,
            rate_curve=rate_curve,
        )
    if len(quotes) == 1:
        # the one-node limit of both conventions: the flat carry ln(F/S)/T at every tenor
        q = quotes[0]
        return CarryCurve([(float(q.maturity), math.log(q.price / float(spot)))])
    curve = IndexFuturesCurve(underlying=underlying or "index", spot=float(spot), quotes=list(quotes))
    if extrapolation == "flat_forward_carry":
        return CarryCurve.from_index_futures(curve, rate_curve)
    return curve.to_dividend_yield_curve(rate_curve)
