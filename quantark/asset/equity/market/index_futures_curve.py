"""
Index futures marks as an implied dividend/carry curve.

Continuous-compounding inversion of F = S * exp((r - q) * T):

    q(T_i) = r(T_i) - ln(F_i / S) / T_i

Observed basis is intentionally folded into implied carry (tradable futures
risk). Interpolation between nodes is linear in nodal q ("linear_q");
extrapolation outside [T_first, T_last] is flat in nodal q (the default
``DividendCurve`` menu).

Params redesign 0.19.0 (owner ruling 10, T5 controller ruling): the curve is the
q ``DividendCurve`` built at ``rate_curve``, wrapped as
``.carry_invariant(rate_curve, futures_built=True)``. Under that rate its dividend view is
``q(T) + 0.0`` -- the pre-0.19.0 curve, bitwise, between pillars and beyond the
last contract; under any other rate ``q(T) + (r(T) - r_build(T))``, i.e. the
forwards are held (a rate bump is pure discounting).
"""
import math
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Optional, Sequence

from quantark.param.carry import Carry, DividendCurve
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


def hedge_hands(delta_bucket: float, delta_per_hand: float) -> float:
    """Fractional hedge hands: -delta_bucket / delta_per_hand. No rounding."""
    if delta_per_hand <= 0.0:
        raise ValidationError("delta_per_hand must be positive")
    return -delta_bucket / delta_per_hand


def bump_term_yield_node(term_div, node_index: int, bump: float):
    """A copy of a term dividend curve with the q node ``node_index`` raised by ``bump``: the params pillar
    operation on a ``DividendCurve`` (the node yield) or on a futures-built carry-invariant curve (the q node of
    its inner curve, re-wrapped on the same build rate) -- bitwise the pre-0.19.0 node bump either way."""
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


@dataclass(frozen=True)
class IndexFuturesCurve:
    underlying: str
    spot: float
    quotes: Sequence[IndexFuturesQuote]
    mode: FuturesCarryRiskMode = FuturesCarryRiskMode.IMPLIED_FUTURES_CARRY
    interpolation: str = "linear_q"

    def __post_init__(self) -> None:
        # snapshot the quotes: a frozen curve must not be mutable through the
        # caller's original list after validation
        object.__setattr__(self, "quotes", tuple(self.quotes))
        if not self.underlying:
            raise ValidationError("underlying must be non-empty")
        if self.spot <= 0.0:
            raise ValidationError("spot must be positive")
        if len(self.quotes) < 2:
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

    def implied_yields(self, rate_curve: RateCurve) -> list:
        """q(T_i) = r(T_i) - ln(F_i / S) / T_i for each quote, in order."""
        return [
            rate_curve.get_rate(q.maturity)
            - math.log(q.price / self.spot) / q.maturity
            for q in self.quotes
        ]

    def to_dividend_yield_curve(self, rate_curve: RateCurve) -> Carry:
        """The futures-implied carry for ``PricingEnvironment.div_yield``: the q ``DividendCurve`` of
        :meth:`implied_yields` at ``rate_curve``, held as ``.carry_invariant(rate_curve, futures_built=True)`` --
        bitwise the pre-0.19.0 q curve under ``rate_curve``; the forwards are held under any other rate."""
        return DividendCurve(
            times=[q.maturity for q in self.quotes],
            yields=self.implied_yields(rate_curve),
        ).carry_invariant(rate_curve, futures_built=True)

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
