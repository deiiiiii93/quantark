"""
Index futures marks as an implied dividend/carry curve.

Continuous-compounding inversion of F = S * exp((r - q) * T):

    q(T_i) = r(T_i) - ln(F_i / S) / T_i

Observed basis is intentionally folded into implied carry (tradable futures
risk). By default interpolation between nodes is linear in nodal q ("linear_q")
and extrapolation outside [T_first, T_last] is flat in nodal q (the default
``DividendCurve`` menu). ``to_dividend_yield_curve(interpolation=LOG_LINEAR_DF)``
keeps the flat-q tail and makes the forward q flat between nodes instead.

Params redesign 0.19.0 (owner ruling 10, T5 controller ruling): the curve is the
q ``DividendCurve`` built at ``rate_curve``, wrapped as
``.carry_invariant(rate_curve, futures_built=True)``. Under that rate its dividend view is
``q(T) + 0.0`` -- the pre-0.19.0 curve, bitwise, between pillars and beyond the
last contract; under any other rate ``q(T) + (r(T) - r_build(T))``, i.e. the
forwards are held (a rate bump is pure discounting).
"""
import math
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Optional, Sequence, Tuple

from quantark.param.carry import Carry, DividendCurve, futures_quote_carry
from quantark.param.carry.futures_quotes import DroppedFuturesQuote, admitted_quotes, require_some_left
from quantark.param.curve.interpolation import CurveInterpolation
from quantark.param.node_roles import NodeRole
from quantark.param.rrf.rate_curve import RateCurve
from quantark.util.enum import FuturesCarryRiskMode
from quantark.util.exceptions import ValidationError


@dataclass(frozen=True)
class IndexFuturesQuote:
    contract: str
    maturity: float
    price: float
    multiplier: float
    beta: float = 1.0
    expiry_date: Optional[datetime] = None

    def __post_init__(self) -> None:
        if not self.contract:
            raise ValidationError("contract must be non-empty")
        if self.maturity <= 0.0:
            raise ValidationError("maturity must be positive")
        if self.price <= 0.0:
            raise ValidationError("price must be positive")
        if self.multiplier <= 0.0:
            raise ValidationError("multiplier must be positive")
        if self.beta != 1.0:
            raise ValidationError(
                "beta must be 1.0 (cross-hedge beta is not supported in v1; "
                "dPV/dF_i already carries the hedge relationship)"
            )


def split_futures_quotes(
    quotes: Sequence[IndexFuturesQuote], *, spot: float, rate_curve: RateCurve
) -> Tuple[Tuple[IndexFuturesQuote, ...], Tuple[DroppedFuturesQuote, ...]]:
    """``(the quotes a curve may use, the recorded others)``: a quote whose implied dividend yield under
    ``rate_curve`` is beyond 100 % is left out, with one warning per call that drops any."""
    quotes = tuple(quotes)
    kept, dropped = admitted_quotes(
        [q.contract for q in quotes], [q.maturity for q in quotes], [q.price for q in quotes],
        spot=float(spot), rate_curve=rate_curve)
    return tuple(quotes[i] for i in kept), dropped


def hedge_hands(delta_bucket: float, delta_per_hand: float) -> float:
    """Fractional hedge hands: -delta_bucket / delta_per_hand. No rounding."""
    if delta_per_hand <= 0.0:
        raise ValidationError("delta_per_hand must be positive")
    return -delta_bucket / delta_per_hand


def bump_term_yield_node(term_div, node_index: int, bump: float):
    """A copy of a term dividend curve with the q node ``node_index`` raised by ``bump``: the params pillar
    operation on a ``DividendCurve`` (the node yield) or on a futures-built carry-invariant curve (the q node of
    its inner curve, re-wrapped on the same build rate) -- bitwise the pre-0.19.0 node bump either way."""
    if node_index == 0 and getattr(term_div, "futures_built", False) and not hasattr(term_div, "times"):
        return term_div.adjusted(float(bump))   # one futures quote: its flat yield is the only node
    try:
        pillars = list(term_div.times)
    except AttributeError:
        raise ValidationError(
            f"bump_term_yield_node needs a term dividend curve with pillar times, got {type(term_div).__name__}"
        ) from None
    if not 0 <= node_index < len(pillars):
        raise ValidationError(
            f"node_index {node_index} out of range for {len(pillars)} nodes"
        )
    return term_div.pillar_bumped(pillars[node_index], float(bump))


def futures_q_curve(
    times: Sequence[float],
    yields: Sequence[float],
    rate_curve: RateCurve,
    *,
    interpolation: CurveInterpolation = CurveInterpolation.LINEAR_ZERO,
    tail_anchor: Optional[Tuple[float, float]] = None,
    bound: Optional[float] = 1.0,
) -> Carry:
    """The q ``DividendCurve`` through futures nodes, its last zero q held beyond them, carry-invariant at
    ``rate_curve``.

    ``interpolation``: ``LINEAR_ZERO`` (zero q linear between nodes) or ``LOG_LINEAR_DF`` (forward q flat between
    nodes). ``tail_anchor``: an extra ``(time, zero_q)`` pillar beyond the last node (``LOG_LINEAR_DF`` only). It is
    tagged ``EXTRAPOLATED``, so node-based risk does not report it as a listed contract. ``bound``: the curve's bound
    on ``|q|``; ``None`` for a scenario of a market curve.
    """
    if interpolation not in (CurveInterpolation.LINEAR_ZERO, CurveInterpolation.LOG_LINEAR_DF):
        raise ValidationError(f"a futures q curve interpolates LINEAR_ZERO or LOG_LINEAR_DF, got {interpolation!r}")
    times, yields = list(times), list(yields)
    metadata = {}
    if tail_anchor is not None:
        if interpolation is not CurveInterpolation.LOG_LINEAR_DF:
            raise ValidationError("a tail anchor needs LOG_LINEAR_DF interpolation")
        if len(tail_anchor) != 2 or not all(math.isfinite(float(x)) for x in tail_anchor):
            raise ValidationError(f"tail_anchor must be a finite (time, zero_q) pair, got {tail_anchor!r}")
        anchor_time, anchor_q = (float(x) for x in tail_anchor)
        if anchor_time <= times[-1]:
            raise ValidationError(f"the tail anchor ({anchor_time}) must lie beyond the last future ({times[-1]})")
        metadata = {
            "node_roles": (NodeRole.CALIBRATED,) * len(times) + (NodeRole.EXTRAPOLATED,),
            "last_observable_tenor": float(times[-1]),
        }
        times.append(anchor_time)
        yields.append(anchor_q)
    return DividendCurve(times=times, yields=yields, interpolation=interpolation, bound=bound, **metadata).carry_invariant(
        rate_curve, futures_built=True)


@dataclass(frozen=True)
class IndexFuturesCurve:
    underlying: str
    spot: float
    quotes: Sequence[IndexFuturesQuote]
    mode: FuturesCarryRiskMode = FuturesCarryRiskMode.IMPLIED_FUTURES_CARRY
    interpolation: str = "linear_q"
    #: the quotes :meth:`admitted` left out; ``None`` until it has decided
    dropped_quotes: Optional[Tuple[DroppedFuturesQuote, ...]] = field(default=None, compare=False)

    def __post_init__(self) -> None:
        # snapshot the quotes: a frozen curve must not be mutable through the
        # caller's original list after validation
        object.__setattr__(self, "quotes", tuple(self.quotes))
        if not self.underlying:
            raise ValidationError("underlying must be non-empty")
        if self.spot <= 0.0:
            raise ValidationError("spot must be positive")
        if len(self.quotes) < 2 and not (self.quotes and self.dropped_quotes):
            raise ValidationError(
                "at least 2 futures quotes are required "
                "(the term carry curve needs >= 2 nodes; single-tenor "
                "markets are out of scope in v1)"
            )
        contracts = [q.contract for q in self.quotes]
        if len(set(contracts)) != len(contracts):
            raise ValidationError("futures contracts must be unique")
        maturities = [q.maturity for q in self.quotes]
        if any(
            maturities[i] >= maturities[i + 1] for i in range(len(maturities) - 1)
        ):
            raise ValidationError("quotes must have strictly increasing maturities")
        if self.interpolation != "linear_q":
            raise ValidationError(
                f"unsupported interpolation: {self.interpolation!r} "
                "(only 'linear_q' in v1)"
            )
        if not isinstance(self.mode, FuturesCarryRiskMode):
            raise ValidationError("mode must be a FuturesCarryRiskMode")

    def get_quote(self, contract: str) -> IndexFuturesQuote:
        for quote in self.quotes:
            if quote.contract == contract:
                return quote
        raise ValidationError(f"unknown futures contract: {contract!r}")

    def admitted(self, rate_curve: RateCurve) -> "IndexFuturesCurve":
        """This curve on the quotes whose implied dividend yield under ``rate_curve`` is within 100 %, the others
        recorded in ``dropped_quotes``. Decided once: the result, and every bump of it, keeps its quotes. One
        quote may be left (a flat dividend yield); none raises ``ValidationError``."""
        if self.dropped_quotes is not None:
            return self
        kept, dropped = split_futures_quotes(self.quotes, spot=self.spot, rate_curve=rate_curve)
        require_some_left(kept, dropped)
        return replace(self, quotes=kept, dropped_quotes=dropped)

    def implied_yields(self, rate_curve: RateCurve) -> list:
        """q(T_i) = r(T_i) - ln(F_i / S) / T_i for each quote, in order."""
        return [
            rate_curve.get_rate(q.maturity)
            - math.log(q.price / self.spot) / q.maturity
            for q in self.quotes
        ]

    def to_dividend_yield_curve(
        self,
        rate_curve: RateCurve,
        *,
        interpolation: CurveInterpolation = CurveInterpolation.LINEAR_ZERO,
        tail_anchor: Optional[Tuple[float, float]] = None,
    ) -> Carry:
        """The futures-implied carry for ``PricingEnvironment.div_yield``: the q ``DividendCurve`` of
        :meth:`implied_yields` at ``rate_curve``, held as ``.carry_invariant(rate_curve, futures_built=True)`` --
        by default bitwise the pre-0.19.0 q curve under ``rate_curve``; the forwards are held under any other rate.

        ``interpolation`` (this argument, not the ``interpolation`` field) and ``tail_anchor``: see
        :func:`futures_q_curve`. Quotes beyond 100 % are left out first (:meth:`admitted`); one quote left gives
        its flat yield."""
        curve = self.admitted(rate_curve)
        # quotes decided before this call: a scenario of a market curve, whose bump may pass the bound
        bound = 1.0 if self.dropped_quotes is None else None
        if len(curve.quotes) == 1 and tail_anchor is None:
            (only,) = curve.quotes
            return futures_quote_carry(
                spot=curve.spot, maturity=only.maturity, price=only.price, rate_curve=rate_curve, bound=bound)
        return futures_q_curve(
            [q.maturity for q in curve.quotes], curve.implied_yields(rate_curve), rate_curve,
            interpolation=interpolation, tail_anchor=tail_anchor, bound=bound,
        )

    def bump_contract(self, contract: str, price_bump: float) -> "IndexFuturesCurve":
        quote = self.get_quote(contract)
        bumped_price = quote.price + price_bump
        if bumped_price <= 0.0:
            raise ValidationError(
                f"bumped price must be positive for {contract}: "
                f"{quote.price} + {price_bump} = {bumped_price}"
            )
        new_quotes = tuple(
            replace(q, price=bumped_price) if q.contract == contract else q
            for q in self.quotes
        )
        return replace(self, quotes=new_quotes)

    def delta_per_hand(self, contract: str) -> float:
        """PnL per hand per futures index point = multiplier (beta == 1.0)."""
        return self.get_quote(contract).multiplier
