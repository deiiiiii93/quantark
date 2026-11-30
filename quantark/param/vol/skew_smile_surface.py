"""Skew / smile scenario surface (spec 0.19.0 C3 ``with_skew_smile`` / D14).

Returned only by ``with_skew_smile(skew, smile)`` on a params vol object. The arithmetic is exactly the
report's scenario surface it replaces (so that migration is bitwise)::

    m       = safe_log(K / S)
    sigma'  = sigma(K, T, S) + skew * m + smile * m^2        (positive-checked)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from quantark.param.vol.vol_surface import (
    BlackImpliedVolSurface,
    _apply_iv,
    _iv_repr_suffix,
    _validated_iv_fields,
)
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import safe_log, validate_positive


@dataclass(frozen=True)
class SkewSmileVolSurface(BlackImpliedVolSurface):
    """``base`` plus a log-moneyness skew and smile (``is_smile`` True), with the A1 adjustment fields.

    No native shift / scale: ``parallel_shifted`` and ``scaled`` set the fields. Capabilities: not
    deterministic, no knots, no law (spec C6).
    """

    is_smile: ClassVar[bool] = True

    base: object
    skew: float = 0.0
    smile: float = 0.0
    iv_scale: float = 1.0
    iv_shift: float = 0.0

    _has_iv_fields: ClassVar[bool] = True

    def __post_init__(self) -> None:
        from quantark.param.vol.rolled_surface import is_vol_family

        if not is_vol_family(self.base):
            raise ValidationError(f"base must be a params vol surface, got {type(self.base).__name__}")
        scale, shift = _validated_iv_fields(self.iv_scale, self.iv_shift)
        object.__setattr__(self, "iv_scale", scale)
        object.__setattr__(self, "iv_shift", shift)

    def get_vol(self, strike: float, time_to_maturity: float, spot: float) -> float:
        """``base + skew * m + smile * m^2`` with ``m = safe_log(K / S)``."""
        base_vol = float(self.base.get_vol(strike, time_to_maturity, spot))
        moneyness = safe_log(float(strike) / float(spot))
        bumped = base_vol + float(self.skew) * moneyness + float(self.smile) * (
            moneyness * moneyness
        )
        validate_positive(bumped, name="volatility")
        if self.iv_scale == 1.0 and self.iv_shift == 0.0:
            return bumped
        return _apply_iv(bumped, self.iv_scale, self.iv_shift)

    def parallel_shifted(self, shift: float) -> "SkewSmileVolSurface":
        """No native form: ``adjusted(shift=shift)`` (the shift wrapper's arithmetic)."""
        return self.adjusted(shift=shift)

    def __repr__(self) -> str:
        return (f"SkewSmileVolSurface(skew={self.skew!r}, smile={self.smile!r}, base={self.base!r}"
                f"{_iv_repr_suffix(self)})")
