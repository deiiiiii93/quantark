"""A rate curve seen ``dt`` years later (spec 0.19.0 C3 ``rolled`` / D14 / A13).

Returned only by :meth:`RateCurve.rolled`; there is no native pillar form of a rolled curve, so the composite
lives in params and declares its own capabilities. The arithmetic is exactly the one of the intraday
0.18 roll wrapper it replaces (so that migration is bitwise):

    DF'(t)      = DF(t + dt) / DF(dt)            (denominator 1 when dt <= 0)
    r'(t)       = -ln DF'(t) / t                 for t > 0
    r'(t <= 0)  = -ln DF'(1 s) / 1 s             the one-second instantaneous forward at the roll date
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from math import isfinite, log
from typing import Optional, Tuple

import numpy as np

from quantark.param.capabilities import CumulativeLaw
from quantark.param.rrf.rate_curve import RateCurve, plain_shift_df, plain_shift_rate
from quantark.util.exceptions import ValidationError

#: Width of the forward used for a zero-time query on a rolled curve: one calendar second
#: (identical to the 0.18 intraday roll width, 1 / ``quantark.intraday.timestamp.SECONDS_PER_YEAR``; params does
#: not import intraday).
_INSTANT = 1.0 / (365.0 * 86400.0)


def _translated(knots: Tuple[float, ...], dt: float) -> Tuple[float, ...]:
    """Knots of the inner seen ``dt`` later: moved back by ``dt``, the ones at or behind the roll date dropped."""
    return tuple(float(t) - float(dt) for t in knots if float(t) - float(dt) > 0.0)


@dataclass(frozen=True)
class RolledRateCurve(RateCurve):
    """``inner`` seen ``dt`` years later, with an optional post-roll ``zero_shift`` (the
    0.18 parallel-shift wrapper arithmetic, set by :meth:`adjusted`).

    Scalar times return ``float``; array times are evaluated element-wise through the scalar formula,
    so an array result equals the scalar calls bitwise.
    """

    inner: RateCurve
    dt: float
    zero_shift: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.inner, RateCurve):
            raise ValidationError(f"inner must be a RateCurve, got {type(self.inner).__name__}")
        if not isfinite(float(self.dt)) or not isfinite(float(self.zero_shift)):
            raise ValidationError("dt and zero_shift must be finite")

    # ----------------------------------------------------------------- RateCurve API

    def get_discount_factor(self, time_to_maturity):  # type: ignore[override]
        """``DF(t + dt) / DF(dt)`` (times ``exp(-zero_shift * t)`` when shifted)."""
        return self._elementwise(time_to_maturity, self._df)

    def get_rate(self, time_to_maturity):  # type: ignore[override]
        """``-ln DF'(t) / t``; at ``t <= 0`` the one-second instantaneous forward."""
        return self._elementwise(time_to_maturity, self._rate)

    # ----------------------------------------------------------------- operations

    def parallel_shifted(self, shift: float) -> "RolledRateCurve":
        """The inner's zero rates moved by ``shift`` (a parallel shift of the rolled curve too)."""
        return RolledRateCurve(self.inner.parallel_shifted(shift), self.dt, self.zero_shift)

    def adjusted(self, shift: float = 0.0) -> "RolledRateCurve":
        """This curve with ``shift`` added to ``zero_shift`` (shifts accumulate)."""
        return dataclasses.replace(self, zero_shift=self.zero_shift + float(shift))

    # ----------------------------------------------------------------- capabilities

    def knots(self) -> Tuple[float, ...]:
        """The inner's knots moved back by ``dt``; those at or before the roll date are dropped."""
        return _translated(self.inner.knots(), self.dt)

    def log_discount_law(self) -> Optional[CumulativeLaw]:
        """The inner's law with translated knots (same degree); ``None`` if the inner declares none."""
        if type(self) is not RolledRateCurve:
            return None
        base = self.inner.log_discount_law()
        if base is None:
            return None
        return CumulativeLaw(_translated(base.knots, self.dt), base.degree)

    # ----------------------------------------------------------------- internals

    def _df_dt(self) -> float:
        return float(self.inner.get_discount_factor(self.dt)) if self.dt > 0.0 else 1.0

    def _rolled_df(self, t: float) -> float:
        return float(self.inner.get_discount_factor(float(t) + self.dt)) / self._df_dt()

    def _rolled_rate(self, t: float) -> float:
        t = float(t)
        if t <= 0.0:
            return -log(self._rolled_df(_INSTANT)) / _INSTANT
        return -log(self._rolled_df(t)) / t

    def _df(self, t: float) -> float:
        if self.zero_shift == 0.0:
            return self._rolled_df(t)
        return plain_shift_df(self._rolled_df, self.zero_shift, t)

    def _rate(self, t: float) -> float:
        if self.zero_shift == 0.0:
            return self._rolled_rate(t)
        return plain_shift_rate(self._rolled_rate, self._rolled_df, self.zero_shift, t)

    @staticmethod
    def _elementwise(time_to_maturity, fn):
        if np.ndim(time_to_maturity) == 0:
            return float(fn(float(time_to_maturity)))
        arr = np.asarray(time_to_maturity, dtype=float)
        out = np.array([fn(float(x)) for x in arr.reshape(-1)], dtype=float)
        return out.reshape(arr.shape)
