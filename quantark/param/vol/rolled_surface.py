"""A vol surface seen ``dt`` later on its own time axis (spec 0.19.0 C3 ``rolled`` / D14 / A13).

Returned only by ``rolled(dt)`` on a params vol object; there is no native form of a rolled surface, so the
composite lives in params and declares its own capabilities. The arithmetic is exactly the one of intraday's
0.18 trading-time roll wrapper it replaces (so that migration is bitwise)::

    w(u)        = sigma_inner(K, u)^2 u           (0 for u <= 0)
    sigma'(u)   = sqrt(max(w(u + dt) - w(dt), 0) / u)
    u <= 0      -> u = one calendar second
    w(u + dt) - w(dt) < -1e-12 raises NumericalError (calendar arbitrage in the inner surface)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite, sqrt
from typing import ClassVar, Optional, Tuple

from quantark.param.capabilities import CumulativeLaw
from quantark.param.vol.vol_surface import (
    BlackImpliedVolSurface,
    FlatVolSurface,
    TermVolSurface,
    _apply_iv,
    _iv_repr_suffix,
    _knots_of,
    _law_of,
    _validated_iv_fields,
)
from quantark.util.exceptions import NumericalError, ValidationError

#: Width of a zero-time query on a rolled surface: one calendar second (identical to
#: the 0.18 intraday roll width, 1 / ``quantark.intraday.timestamp.SECONDS_PER_YEAR``; params does not import intraday).
_INSTANT = 1.0 / (365.0 * 86400.0)
_CALENDAR_ARBITRAGE_TOL = 1e-12


def is_vol_family(surface) -> bool:
    """True for a params vol object: a ``BlackImpliedVolSurface``, an ``SVIVolSurface`` or a sticky view."""
    from quantark.param.vol.sticky import _StickyMoneynessView
    from quantark.param.vol.svi.svi_surface import SVIVolSurface

    return isinstance(surface, (BlackImpliedVolSurface, SVIVolSurface, _StickyMoneynessView))


def _translated(knots: Tuple[float, ...], dt: float) -> Tuple[float, ...]:
    """Knots of the inner seen ``dt`` later: moved back by ``dt``, the ones at or behind the roll date dropped."""
    return tuple(float(t) - float(dt) for t in knots if float(t) - float(dt) > 0.0)


@dataclass(frozen=True)
class RolledVolSurface(BlackImpliedVolSurface):
    """``inner`` seen ``dt`` later (total variance preserving), with the A1 adjustment fields.

    ``is_smile`` is the inner's. ``parallel_shifted`` shifts the inner (intraday's rule) while the fields are
    identity; ``scaled`` has no native form (``adjusted(scale=...)``).
    """

    inner: object
    dt: float
    iv_scale: float = 1.0
    iv_shift: float = 0.0
    is_smile: bool = field(init=False, default=False)

    _has_iv_fields: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if not is_vol_family(self.inner):
            raise ValidationError(f"inner must be a params vol surface, got {type(self.inner).__name__}")
        if not isfinite(float(self.dt)):
            raise ValidationError(f"dt must be finite, got {self.dt}")
        scale, shift = _validated_iv_fields(self.iv_scale, self.iv_shift)
        object.__setattr__(self, "iv_scale", scale)
        object.__setattr__(self, "iv_shift", shift)
        object.__setattr__(self, "is_smile", bool(getattr(self.inner, "is_smile", False)))

    def _w(self, strike: float, u: float, spot: float) -> float:
        if u <= 0.0:
            return 0.0
        v = float(self.inner.get_vol(strike, u, spot))
        return v * v * u

    def get_vol(self, strike: float, time_to_maturity: float, spot: float) -> float:
        """``sqrt(max(w(u + dt) - w(dt), 0) / u)``; ``u <= 0`` reads the one-second forward."""
        u = float(time_to_maturity)
        if u <= 0.0:
            u = _INSTANT
        forward = self._w(strike, u + self.dt, spot) - self._w(strike, self.dt, spot)
        if forward < -_CALENDAR_ARBITRAGE_TOL:
            raise NumericalError(
                f"negative forward variance {forward!r} after the roll: calendar arbitrage in the inner surface"
            )
        vol = sqrt(max(forward, 0.0) / u)
        if self.iv_scale == 1.0 and self.iv_shift == 0.0:
            return vol
        return _apply_iv(vol, self.iv_scale, self.iv_shift)

    def parallel_shifted(self, shift: float) -> "RolledVolSurface":
        """The inner shifted, then rolled (intraday's rule); with adjustment fields, ``adjusted(shift=shift)``."""
        if self.iv_scale == 1.0 and self.iv_shift == 0.0:
            return RolledVolSurface(self.inner.parallel_shifted(shift), self.dt)
        return self.adjusted(shift=shift)

    # ------------------------------------------------------------------ capabilities (C6 / A3)

    def _model_deterministic_variance(self) -> bool:
        # intraday's 0.18 roll wrapper's quad_v2_deterministic_variance (a flat / term-structure inner, or a
        # nested roll), widened in 0.19.1 (follow-ups T6) to T9's rule: an adjusted inner keeps its model's
        # determinism, so the inner's own ``deterministic_variance()`` answers (a roll of a deterministic vol is
        # strike-independent and deterministic in time).
        inner = self.inner
        if type(inner) in (FlatVolSurface, TermVolSurface, RolledVolSurface):
            return bool(inner.deterministic_variance())
        return False

    def _model_knots(self) -> Tuple[float, ...]:
        return _translated(_knots_of(self.inner), self.dt)

    def _model_total_variance_law(self) -> Optional[CumulativeLaw]:
        if type(self) is not RolledVolSurface:
            return None
        base = _law_of(self.inner)
        if base is None:
            return None
        return CumulativeLaw(_translated(base.knots, self.dt), base.degree)

    def __repr__(self) -> str:
        return f"RolledVolSurface({self.inner!r}, dt={self.dt!r}{_iv_repr_suffix(self)})"
