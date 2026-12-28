"""The term-structure dividend rule shared by the replay engine, the
q term-structure study and the simulated-path backtest.

One function, so a ``dividend_source`` / ``futures_curve_extrapolation``
pair means the same object wherever a chain is turned into the pricer's
dividend input.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple

from quantark.asset.equity.market import IndexFuturesCurve, IndexFuturesQuote
from quantark.asset.equity.market.index_futures_curve import futures_q_curve, split_futures_quotes
from quantark.param.carry import CarryCurve, futures_quote_carry
from quantark.param.carry.futures_quotes import require_some_left
from quantark.param.curve.interpolation import CurveInterpolation
from quantark.util.exceptions import ValidationError

#: The conventions whose curve beyond the last future comes from the day's option forwards (an artifact).
_OPTION_TAILS = {"surface_forward_carry": "last_segment", "surface_long_slope_carry": "long_slope",
                 "surface_slope_only_carry": "slope_only"}
SURFACE_EXTRAPOLATIONS = tuple(_OPTION_TAILS)
EXTRAPOLATIONS = ("flat_q", "flat_forward_carry", *SURFACE_EXTRAPOLATIONS, "flat_q_log_linear")

#: The one convention whose tail can be anchored.
ANCHORED_EXTRAPOLATION = "flat_q_log_linear"


def require_anchorable(extrapolation: str) -> None:
    """``ValidationError`` unless ``extrapolation`` can carry a tail anchor."""
    if extrapolation != ANCHORED_EXTRAPOLATION:
        raise ValidationError(f"a tail anchor needs {ANCHORED_EXTRAPOLATION!r}, got {extrapolation!r}")


def _implied_q(quote: IndexFuturesQuote, spot: float, rate_curve: Any) -> float:
    """``q = r(T) - ln(F/S) / T`` (the arithmetic of ``IndexFuturesCurve.implied_yields``)."""
    return rate_curve.get_rate(quote.maturity) - math.log(quote.price / spot) / quote.maturity


def tail_anchor_at(
    quotes: Sequence[IndexFuturesQuote], *, spot: float, rate_curve: Any, horizon: float
) -> Tuple[float, float]:
    """``(horizon, zero q of the last quote)``: the tail anchor of THESE quotes, ``horizon`` in years."""
    if not quotes:
        raise ValidationError("a tail anchor needs at least one futures quote")
    horizon, last = float(horizon), quotes[-1]
    if not math.isfinite(horizon) or horizon <= last.maturity:
        raise ValidationError(
            f"the tail anchor must be finite and beyond the last future ({last.maturity}), got {horizon!r}")
    return horizon, float(_implied_q(last, float(spot), rate_curve))


def term_dividend_yield(
    quotes: Sequence[IndexFuturesQuote],
    *,
    spot: float,
    rate_curve: Any,
    extrapolation: str,
    underlying: str = "index",
    artifact: Optional[Any] = None,
    tail_anchor: Optional[Tuple[float, float]] = None,
    drop_out_of_range: bool = True,
):
    """Carry object for the ``futures_curve`` source from eligible quotes (params redesign 0.19.0: carry input --
    the q curves built at ``rate_curve`` are held as ``carry_invariant(rate_curve, futures_built=True)``, bitwise
    the 0.18 q curves under that rate; ``flat_forward_carry`` is the log-linear ``CarryCurve`` of the chain).

    ``surface_forward_carry``: the chain in log-forward space continued past
    its last node with ``artifact.implied_q_pillars``' forward carry.
    ``surface_long_slope_carry``: the same curve up to the last option pillar;
    beyond it, the average forward carry from the last-but-one future to that
    pillar (two quotes at least; no pillar past the chain gives
    ``flat_forward_carry``).  ``surface_slope_only_carry``: the futures chain,
    then that same average forward carry straight from the last future; the
    option forwards set the slope and are not on the curve.  One
    quote is the flat one-node limit of the other conventions;
    ``flat_forward_carry`` continues the last segment's forward carry;
    ``flat_q`` holds the endpoint zero yield and is linear in zero q between
    nodes; ``flat_q_log_linear`` holds the same endpoint zero yield but keeps
    the FORWARD q flat between nodes.  No quotes, an unknown convention or a
    missing artifact fail closed.

    ``tail_anchor`` (``flat_q_log_linear`` only, see :func:`tail_anchor_at`)
    is a ``(time, zero_q)`` pillar beyond the last quote that a scenario does
    not move.  Anchored at these quotes' own last zero q it changes nothing;
    on bumped quotes the bump of the last zero q fades to zero at the anchor.

    ``drop_out_of_range``: quotes whose implied dividend yield is beyond 100 % are left out first, with a warning
    (``split_futures_quotes``).  ``False`` for quotes that were already decided: a scenario keeps its quotes, and
    its bump may pass the bound.
    """
    if extrapolation not in EXTRAPOLATIONS:
        raise ValidationError(
            f"futures_curve_extrapolation must be one of {EXTRAPOLATIONS}, got {extrapolation!r}"
        )
    if tail_anchor is not None:
        require_anchorable(extrapolation)
    if not quotes:
        raise ValidationError("term_dividend_yield needs at least one eligible futures quote")
    if drop_out_of_range:
        quotes, dropped = split_futures_quotes(quotes, spot=float(spot), rate_curve=rate_curve)
        require_some_left(quotes, dropped)
    else:
        dropped = ()
    bound = 1.0 if drop_out_of_range else None
    if extrapolation in SURFACE_EXTRAPOLATIONS:
        if artifact is None:
            raise ValidationError(f"{extrapolation!r} requires an artifact with implied_q_pillars")
        from quantark.backtest.replay.product_replay import surface_tail_carry_yield

        return surface_tail_carry_yield(
            spot=float(spot),
            forward_nodes=[(q.maturity, q.price) for q in quotes],
            artifact=artifact,
            rate_curve=rate_curve,
            tail=_OPTION_TAILS[extrapolation],
        )
    if len(quotes) == 1 and tail_anchor is not None:
        return futures_q_curve([quotes[0].maturity], [_implied_q(quotes[0], float(spot), rate_curve)], rate_curve,
                               interpolation=CurveInterpolation.LOG_LINEAR_DF, tail_anchor=tail_anchor, bound=bound)
    if len(quotes) == 1:
        # the one-node limit of these conventions: the flat q at that node, held as carry at the build rate
        q = quotes[0]
        return futures_quote_carry(spot=spot, maturity=q.maturity, price=q.price, rate_curve=rate_curve, bound=bound)
    curve = IndexFuturesCurve(underlying=underlying or "index", spot=float(spot), quotes=list(quotes),
                              dropped_quotes=dropped)
    if extrapolation == "flat_forward_carry":
        return CarryCurve.from_index_futures(curve, rate_curve)
    if extrapolation == "flat_q_log_linear":
        return curve.to_dividend_yield_curve(
            rate_curve, interpolation=CurveInterpolation.LOG_LINEAR_DF, tail_anchor=tail_anchor)
    return curve.to_dividend_yield_curve(rate_curve)
