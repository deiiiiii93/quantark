"""Term-structure wrappers for bucketed risk analysis.

Params redesign 0.19.0: the report's scale and skew / smile wrappers are params operations now
(``adjusted(scale=...)`` / ``with_skew_smile``); the two bucketed window steps stay here, ported in place onto the
params bases (A14), until the bucketed-greeks task replaces them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar, List

import numpy as np

from quantark.param.carry import Carry, CarryInput
from quantark.param.carry.base import elementwise, rate_values, require_rate
from quantark.param.vol import VolatilitySurface
from quantark.param.vol.vol_surface import _apply_iv, _iv_repr_suffix, _validated_iv_fields
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import validate_positive


def _check_carry_bound(q: float) -> float:
    """Enforce the signed-carry policy bound |q| <= 1.0 on bumped outputs.

    Matches the DividendCurve node bound so a valid base plus a
    valid bump cannot produce a yield outside the library-wide sanity range.
    """
    if not math.isfinite(q) or abs(q) > 1.0:
        raise ValidationError(
            f"bumped dividend yield magnitude must be <= 1.0, got {q}"
        )
    return q


@dataclass(frozen=True)
class TenorBucket:
    label: str
    start: float
    end: float


def default_tenor_buckets(maturity: float) -> List[TenorBucket]:
    if maturity <= 0:
        raise ValidationError(f"maturity must be positive, got {maturity}")

    edges = [
        ("1M", 1.0 / 12.0),
        ("3M", 0.25),
        ("6M", 0.50),
        ("1Y", 1.00),
    ]
    buckets: List[TenorBucket] = []
    prev = 0.0
    for label, edge in edges:
        if maturity <= prev:
            break
        end = min(edge, maturity)
        buckets.append(TenorBucket(label=label, start=prev, end=end))
        prev = end

    if maturity > prev:
        buckets.append(TenorBucket(label="1Y+", start=prev, end=maturity))

    return buckets


@dataclass(frozen=True)
class BucketedVolSurface(VolatilitySurface):
    """The implied-vol window step of bucketed vega: ``base`` raised by ``bump`` on ``(bucket_start, bucket_end]``.

    Params redesign 0.19.0 (A14): ported in place onto the params vol base -- it carries the A1 adjustment fields
    (``iv_scale`` / ``iv_shift``, identity by default, applied after the step), so ``parallel_shifted`` /
    ``adjusted`` / ``scaled`` are native with the arithmetic of the removed 0.18 shift / scale wrappers around it.
    Temporary: deleted by the bucketed-greeks task.
    """

    base: VolatilitySurface
    bucket_start: float
    bucket_end: float
    bump: float
    iv_scale: float = 1.0
    iv_shift: float = 0.0

    _has_iv_fields: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if self.bucket_start < 0:
            raise ValidationError("bucket_start must be non-negative")
        if self.bucket_end <= self.bucket_start:
            raise ValidationError("bucket_end must be > bucket_start")
        scale, shift = _validated_iv_fields(self.iv_scale, self.iv_shift)
        object.__setattr__(self, "iv_scale", scale)
        object.__setattr__(self, "iv_shift", shift)

    def get_vol(self, strike: float, time_to_maturity: float, spot: float) -> float:
        base_vol = float(self.base.get_vol(strike, time_to_maturity, spot))
        if self.bucket_start < time_to_maturity <= self.bucket_end:
            bumped = base_vol + float(self.bump)
            validate_positive(bumped, name="volatility")
            vol = bumped
        else:
            vol = base_vol
        if self.iv_scale == 1.0 and self.iv_shift == 0.0:
            return vol
        return _apply_iv(vol, self.iv_scale, self.iv_shift)

    def __repr__(self) -> str:
        return (f"BucketedVolSurface(base={self.base!r}, bucket_start={self.bucket_start!r}, "
                f"bucket_end={self.bucket_end!r}, bump={self.bump!r}{_iv_repr_suffix(self)})")


@dataclass(frozen=True)
class BucketedDividendYield(Carry):
    """The implied-dividend window step of bucketed rho-q: the base's dividend view raised by ``bump`` on
    ``(bucket_start, bucket_end]`` (bounded by ``|q| <= 1``).

    Params redesign 0.19.0 (A14): ported in place onto the ``Carry`` base -- the same window-step arithmetic on the
    dividend view -- so bucketed rho-q stays bitwise; temporary, deleted by the bucketed-greeks task. The base is
    read under the rate curve passed in (the environment's), so a carry-input base keeps its input kind.
    """

    base: Carry
    bucket_start: float
    bucket_end: float
    bump: float
    q_shift: float = 0.0

    def __post_init__(self) -> None:
        if self.bucket_start < 0:
            raise ValidationError("bucket_start must be non-negative")
        if self.bucket_end <= self.bucket_start:
            raise ValidationError("bucket_end must be > bucket_start")
        if not math.isfinite(float(self.bump)) or abs(float(self.bump)) > 1.0:
            raise ValidationError(
                f"bump must be finite with magnitude <= 1.0, got {self.bump}"
            )

    @property
    def input_kind(self) -> CarryInput:
        return self.base.input_kind

    def _step(self, time_to_maturity: float, rate_curve) -> float:
        base_yield = float(self.base.dividend_yield(time_to_maturity, rate_curve))
        if self.bucket_start < time_to_maturity <= self.bucket_end:
            return _check_carry_bound(base_yield + float(self.bump))
        return base_yield

    def _dividend_view(self, time_to_maturity, rate_curve):
        return elementwise(time_to_maturity, lambda t: self._step(t, rate_curve))

    def _carry_view(self, time_to_maturity, rate_curve):
        rate = require_rate(rate_curve, "the carry view of a bucketed carry-input object")
        q = self._dividend_view(time_to_maturity, rate_curve)
        if np.ndim(time_to_maturity) == 0:
            return float(rate.get_rate(float(time_to_maturity))) - q
        return rate_values(rate, np.asarray(time_to_maturity, dtype=float)) - q
