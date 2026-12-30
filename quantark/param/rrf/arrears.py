"""Convexity of a term rate that is fixed at the end of its coupon's accrual period.

A term index ``L`` covering ``[T, T + τ]`` is a martingale under the measure of the bond maturing at ``T + τ``, so the
projected forward ``F`` is its fair value for a coupon paid there. A coupon reset in arrears is paid at ``T_p`` near the
fixing ``T`` instead. With simple interest between the two dates, ``P(T, T_p)/P(T, T + τ) = 1 + δL`` for
``δ = T + τ − T_p``, and

    E^{T_p}[L] = (F + δ·E[L²]) / (1 + δF)

under the end-of-period measure, where ``E[L²]`` is ``F²·exp(σ²T)`` for a lognormal vol and ``F² + σ²T`` for a normal
one. The formula is exact when the coupon is paid at the fixing date.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from numbers import Real
from typing import Union

from quantark.param.vol import BlackImpliedVolSurface
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_valid_number


class RateVolType(Enum):
    """How a rate volatility reads: relative to the rate (Black) or in absolute rate units (Bachelier)."""

    LOGNORMAL = "lognormal"
    NORMAL = "normal"


class ArrearsConvexityWarning(UserWarning):
    """An in-arrears term-rate leg was projected without a vol, hence without its convexity adjustment."""


#: ``update_forward_rates`` says this once per call on a leg it cannot adjust
MISSING_ARREARS_VOL = (
    "{index} is reset in arrears and projected without its convexity adjustment, because the engine has no rate "
    "volatility: pass vol=... (about 0.4 / 1.9 / 4.3 bp of rate at 1 / 5 / 10 years for a one-year index at 20 % vol)"
)


@dataclass(frozen=True)
class ArrearsConvexity:
    """The rate vol of in-arrears coupons: a number for every fixing, or a surface read at the forward."""

    vol: Union[float, BlackImpliedVolSurface]
    vol_type: RateVolType = RateVolType.LOGNORMAL

    def __post_init__(self):
        if not isinstance(self.vol_type, RateVolType):
            raise ValidationError(f"vol_type must be a RateVolType, got {self.vol_type!r}")
        if isinstance(self.vol, BlackImpliedVolSurface):
            return
        number = isinstance(self.vol, Real) and not isinstance(self.vol, bool)
        if not number or not is_valid_number(self.vol) or self.vol < 0.0:
            raise ValidationError(f"vol must be a non-negative number or a BlackImpliedVolSurface, got {self.vol!r}")

    def adjusted_rate(self, forward: float, t_fix: float, t_end: float, t_pay: float) -> float:
        """Expected fixing, for payment at ``t_pay``, of the index over ``[t_fix, t_end]`` projected at ``forward``.

        Times are years from the valuation date; a window that has started (``t_fix <= 0``) has no vol left.
        """
        if t_fix <= 0.0:
            return forward
        if self.vol_type is RateVolType.LOGNORMAL and forward <= 0.0:
            raise ValidationError(
                f"a lognormal vol cannot adjust the in-arrears forward {forward!r}: use a normal vol "
                "(vol_type=RateVolType.NORMAL) where forwards are zero or negative"
            )
        vol = self.vol
        sigma = float(vol.get_vol(forward, t_fix, forward) if isinstance(vol, BlackImpliedVolSurface) else vol)
        variance = sigma * sigma * t_fix
        excess = variance if self.vol_type is RateVolType.NORMAL else forward * forward * math.expm1(variance)
        delta = t_end - t_pay
        return forward + delta * excess / (1.0 + delta * forward)


__all__ = ["ArrearsConvexity", "ArrearsConvexityWarning", "MISSING_ARREARS_VOL", "RateVolType"]
