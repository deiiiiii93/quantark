"""
Index futures marks as an implied dividend/carry curve.

Continuous-compounding inversion of F = S * exp((r - q) * T):

    q(T_i) = r(T_i) - ln(F_i / S) / T_i

Observed basis is intentionally folded into implied carry (tradable futures
risk). Params redesign 0.19.0 (A16, owner ruling 10): the curve the futures
build is CARRY input -- a ``CarryCurve`` quoted in the carry yields
``b_i = ln(F_i / S) / T_i``, linear in nodal b between nodes and flat in nodal
b outside [T_first, T_last] -- so a rate bump holds the forwards, and q between
pillars on a non-flat rate curve is ``r(T) - b(T)`` (sanctioned move 2; the
``"linear_q"`` label names the v1 interpolation slot).
"""
import math
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Optional, Sequence

from quantark.param.carry import CarryCurve, DividendCurve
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
    """A copy of a term carry curve with the DIVIDEND yield at one pillar raised by ``bump``: the params pillar
    operation (``DividendCurve``: the node yield; ``CarryCurve``: ``B_i - bump * T_i`` in its input space)."""
    if isinstance(term_div, DividendCurve):
        pillars = list(term_div.times)
    elif isinstance(term_div, CarryCurve):
        pillars = list(term_div.tenors)
    else:
        raise ValidationError(
            f"bump_term_yield_node needs a DividendCurve or a CarryCurve, got {type(term_div).__name__}"
        )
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

    def carry_yields(self) -> list:
        """b(T_i) = ln(F_i / S) / T_i for each quote, in order (the market carry the futures quote)."""
        return [math.log(q.price / self.spot) / q.maturity for q in self.quotes]

    def to_dividend_yield_curve(self, rate_curve: Optional[RateCurve] = None) -> CarryCurve:
        """The futures-implied carry curve for ``PricingEnvironment.div_yield`` (carry input, A16):
        ``CarryCurve.from_yields`` on :meth:`carry_yields` (linear in b, flat b beyond the nodes). The dividend
        view ``q(T) = r(T) - b(T)`` is derived from the environment's rate curve at pricing time, so
        ``rate_curve`` is not read (kept for call-site compatibility)."""
        return CarryCurve.from_yields(
            times=[q.maturity for q in self.quotes],
            yields=self.carry_yields(),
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
