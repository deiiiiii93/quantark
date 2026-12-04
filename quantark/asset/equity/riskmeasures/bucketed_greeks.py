"""Contracts for consolidated equity bucketed Greek results."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Mapping, Optional, Tuple

from quantark.util.exceptions import ValidationError
from quantark.volmodels.risk import (
    HestonCalibrationSpec,
    MarketVegaRequest,
    ModelRiskRequest,
    SlvCalibrationSpec,
)


@dataclass(frozen=True)
class TenorBucket:
    """A tenor window ``(start, end]`` of a bucketed vega / rho-q request (spec 0.19.0 C7: a request helper,
    not a market class). Under ``BucketedBumpShape.PILLAR`` its ``end`` is a pillar; under ``FORWARD_BUCKET`` the
    forward over the window is bumped."""

    label: str
    start: float
    end: float


def default_tenor_buckets(maturity: float) -> List[TenorBucket]:
    """The default buckets of a product maturing at ``maturity``: 1M, 3M, 6M, 1Y (each cut at the maturity) and
    ``1Y+`` up to the maturity beyond one year."""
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


class BucketedBumpShape(Enum):
    """How ``VOL_TENOR_VEGA`` and ``CARRY_RHOQ`` bump the market (spec 0.19.0 C7 / D9).

    PILLAR (default): one pillar at a time -- the hedge instrument; the pillar greeks sum to the parallel greek to
        first order. A market with pillars bumps its own (term vol / dividend curve nodes, carry-curve nodes
        ``B_i - h T_i``, grid maturity rows); a flat market, a ``None`` dividend or explicit ``tenor_buckets``
        take pillars at the bucket ends, and the base and the bumped legs both price on that pillar form (D10).
    FORWARD_BUCKET: the forward vol / forward dividend over each bucket ``(start, end]`` raised by the bump
        (A9); exact only where the scheme is linear in the cumulative quantity, refused elsewhere (D11).
    """

    PILLAR = "pillar"
    FORWARD_BUCKET = "forward_bucket"


class BucketedGreekCoordinate(Enum):
    FUTURES_DELTA = "futures_delta"
    RATE_KEYRATE = "rate_keyrate"
    CARRY_RHOQ = "carry_rhoq"
    VOL_TENOR_VEGA = "vol_tenor_vega"
    MARKET_IV_VEGA = "market_iv_vega"
    MODEL_ARTIFACT = "model_artifact"


class BucketedGreekDifferenceMode(Enum):
    COORDINATE_DEFAULT = "coordinate_default"
    CENTRAL = "central"
    ONE_SIDED_UP = "one_sided_up"


class RateKeyrateConvention(Enum):
    """What a zero-rate pillar bump holds fixed.

    CARRY_INVARIANT: the forward F(0,T) is held, the dividend yield is re-derived
        pointwise, so the bump is pure discounting (desk default, spec WP3.3).
    DIVIDEND_HELD: the dividend yield is held, so the forward moves with the rate;
        this is the sensitivity a rate-curve replacement with q fixed measures
        (the PnL-explain factor model; patch spec 2026-09-03 §6).
    """

    CARRY_INVARIANT = "carry_invariant"
    DIVIDEND_HELD = "dividend_held"


@dataclass(frozen=True)
class BucketedGreeksRequest:
    coordinates: Optional[Tuple[BucketedGreekCoordinate, ...]] = None
    difference_mode: BucketedGreekDifferenceMode = (
        BucketedGreekDifferenceMode.COORDINATE_DEFAULT
    )
    difference_mode_overrides: Mapping[
        BucketedGreekCoordinate, BucketedGreekDifferenceMode
    ] = field(default_factory=dict)
    futures_curve: Optional[object] = None
    futures_price_bump: float = 1.0
    carry_bump: Optional[float] = None
    rate_bump: Optional[float] = None
    vol_bump: float = 0.01
    tenor_buckets: Optional[Tuple[TenorBucket, ...]] = None
    futures_carry_mode: Optional[object] = None
    market_vega_request: Optional[MarketVegaRequest] = None
    model_risk_request: Optional[ModelRiskRequest] = None
    heston_calibration_spec: Optional[HestonCalibrationSpec] = None
    slv_calibration_spec: Optional[SlvCalibrationSpec] = None
    allow_partial: bool = False
    # appended after allow_partial so positional construction keeps its slots
    rate_keyrate_convention: RateKeyrateConvention = RateKeyrateConvention.CARRY_INVARIANT
    # appended last (0.19.0, C7): the bump shape of VOL_TENOR_VEGA and CARRY_RHOQ
    bump_shape: BucketedBumpShape = BucketedBumpShape.PILLAR

    def __post_init__(self) -> None:
        if not isinstance(self.rate_keyrate_convention, RateKeyrateConvention):
            raise ValidationError(
                "rate_keyrate_convention must be a RateKeyrateConvention"
            )
        if not isinstance(self.bump_shape, BucketedBumpShape):
            raise ValidationError("bump_shape must be a BucketedBumpShape")
        if self.coordinates is not None:
            coordinates = tuple(self.coordinates)
            if len(coordinates) == 0:
                raise ValidationError("coordinates must be non-empty when provided")
            if not all(
                isinstance(coord, BucketedGreekCoordinate) for coord in coordinates
            ):
                raise ValidationError(
                    "coordinates must contain BucketedGreekCoordinate values"
                )
            object.__setattr__(self, "coordinates", coordinates)

        if not isinstance(self.difference_mode, BucketedGreekDifferenceMode):
            raise ValidationError(
                "difference_mode must be a BucketedGreekDifferenceMode"
            )

        overrides = dict(self.difference_mode_overrides)
        if not all(isinstance(key, BucketedGreekCoordinate) for key in overrides):
            raise ValidationError(
                "difference_mode_overrides keys must be BucketedGreekCoordinate values"
            )
        if not all(
            isinstance(value, BucketedGreekDifferenceMode)
            for value in overrides.values()
        ):
            raise ValidationError(
                "difference_mode_overrides values must be BucketedGreekDifferenceMode values"
            )
        object.__setattr__(self, "difference_mode_overrides", overrides)

        self._validate_positive_bump("futures_price_bump", self.futures_price_bump)
        self._validate_positive_bump("vol_bump", self.vol_bump)
        if self.carry_bump is not None:
            self._validate_positive_bump("carry_bump", self.carry_bump)

        if self.tenor_buckets is not None:
            tenor_buckets = tuple(self.tenor_buckets)
            if len(tenor_buckets) == 0:
                raise ValidationError("tenor_buckets must be non-empty when provided")
            if not all(isinstance(bucket, TenorBucket) for bucket in tenor_buckets):
                raise ValidationError(
                    "tenor_buckets must contain TenorBucket values"
                )
            if self.bump_shape is BucketedBumpShape.PILLAR:
                self._validate_pillar_partition(tenor_buckets)
            object.__setattr__(self, "tenor_buckets", tenor_buckets)

    @staticmethod
    def _validate_pillar_partition(buckets: Tuple[TenorBucket, ...]) -> None:
        """Under PILLAR explicit buckets partition the pillars: each ``(start, end]`` non-empty, in increasing order,
        no two overlapping (gaps allowed)."""
        prev_end = None
        for b in buckets:
            if not (math.isfinite(float(b.start)) and math.isfinite(float(b.end))) or float(b.end) <= float(b.start):
                raise ValidationError(f"tenor_buckets: bucket {b.label!r} needs start < end, got ({b.start}, {b.end}]")
            if prev_end is not None and float(b.start) < prev_end:
                raise ValidationError(
                    f"tenor_buckets must be ordered and non-overlapping under PILLAR (they partition the pillars); "
                    f"bucket {b.label!r} starts at {b.start} before the previous end {prev_end}"
                )
            prev_end = float(b.end)

    @staticmethod
    def _validate_positive_bump(name: str, value: float) -> None:
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValidationError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class BucketedGreekPoint:
    coordinate: BucketedGreekCoordinate
    name: str
    reported: Optional[float]
    derivative: Optional[float]
    pnl: Optional[float]
    bump_size: float
    convention_scale: float
    base_price: float
    up_price: Optional[float] = None
    down_price: Optional[float] = None
    difference_mode: str = BucketedGreekDifferenceMode.ONE_SIDED_UP.value
    status: str = "ok"
    bucket: Optional[str] = None
    contract: Optional[str] = None
    maturity: Optional[float] = None
    future_price: Optional[float] = None
    delta_per_hand: Optional[float] = None
    hedge_hands: Optional[float] = None
    extrapolated_tail: Optional[bool] = None
    model: Optional[str] = None
    unit: str = "price"
    error: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.coordinate, BucketedGreekCoordinate):
            raise ValidationError("coordinate must be a BucketedGreekCoordinate")
        if not self.name:
            raise ValidationError("name must be non-empty")
        if self.status not in {"ok", "failed"}:
            raise ValidationError("status must be 'ok' or 'failed'")
        if isinstance(self.difference_mode, BucketedGreekDifferenceMode):
            object.__setattr__(self, "difference_mode", self.difference_mode.value)
        elif not isinstance(self.difference_mode, str):
            raise ValidationError("difference_mode must be a string")
        if self.difference_mode not in {
            mode.value for mode in BucketedGreekDifferenceMode
        } | {"one_sided_down"}:
            raise ValidationError("difference_mode is not supported")

        self._validate_finite("bump_size", self.bump_size)
        self._validate_finite("convention_scale", self.convention_scale)
        self._validate_finite("base_price", self.base_price)
        if float(self.bump_size) <= 0.0:
            raise ValidationError("bump_size must be positive")
        if float(self.convention_scale) <= 0.0:
            raise ValidationError("convention_scale must be positive")
        if self.maturity is not None:
            self._validate_finite("maturity", self.maturity)
        for name in (
            "up_price",
            "down_price",
            "future_price",
            "delta_per_hand",
            "hedge_hands",
        ):
            value = getattr(self, name)
            if value is not None:
                self._validate_finite(name, value)
        if self.extrapolated_tail is not None and not isinstance(
            self.extrapolated_tail, bool
        ):
            raise ValidationError("extrapolated_tail must be a bool")

        if self.status == "ok":
            for name in ("reported", "derivative", "pnl"):
                value = getattr(self, name)
                if value is None:
                    raise ValidationError(f"{name} is required for ok points")
                self._validate_finite(name, value)
        else:
            if not self.error:
                raise ValidationError("error is required for failed points")
            for name in ("reported", "derivative", "pnl"):
                value = getattr(self, name)
                if value is not None:
                    self._validate_finite(name, value)

        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict:
        return {
            "coordinate": self.coordinate.value,
            "name": self.name,
            "reported": self.reported,
            "derivative": self.derivative,
            "pnl": self.pnl,
            "bump_size": self.bump_size,
            "convention_scale": self.convention_scale,
            "base_price": self.base_price,
            "up_price": self.up_price,
            "down_price": self.down_price,
            "difference_mode": self.difference_mode,
            "status": self.status,
            "bucket": self.bucket,
            "contract": self.contract,
            "maturity": self.maturity,
            "future_price": self.future_price,
            "delta_per_hand": self.delta_per_hand,
            "hedge_hands": self.hedge_hands,
            "extrapolated_tail": self.extrapolated_tail,
            "model": self.model,
            "unit": self.unit,
            "error": self.error,
            "metadata": dict(self.metadata),
        }

    @staticmethod
    def _validate_finite(name: str, value: float) -> None:
        if not math.isfinite(float(value)):
            raise ValidationError(f"{name} must be finite")

    @classmethod
    def failed(
        cls,
        *,
        coordinate: BucketedGreekCoordinate,
        name: str,
        bump_size: float,
        base_price: float,
        error: str,
        convention_scale: float = 1.0,
        bucket: Optional[str] = None,
        maturity: Optional[float] = None,
        difference_mode: str = BucketedGreekDifferenceMode.ONE_SIDED_UP.value,
        up_price: Optional[float] = None,
        down_price: Optional[float] = None,
        unit: str = "price",
        model: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> "BucketedGreekPoint":
        return cls(
            coordinate=coordinate,
            name=name,
            reported=None,
            derivative=None,
            pnl=None,
            bump_size=bump_size,
            convention_scale=convention_scale,
            base_price=base_price,
            up_price=up_price,
            down_price=down_price,
            status="failed",
            bucket=bucket,
            maturity=maturity,
            difference_mode=difference_mode,
            unit=unit,
            model=model,
            error=error,
            metadata=metadata or {},
        )


@dataclass(frozen=True)
class BucketedGreeksResult:
    points: Tuple[BucketedGreekPoint, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        points = tuple(self.points)
        if not all(isinstance(point, BucketedGreekPoint) for point in points):
            raise ValidationError(
                "points must contain BucketedGreekPoint values"
            )
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def successful_points(self) -> Tuple[BucketedGreekPoint, ...]:
        return tuple(point for point in self.points if point.status == "ok")

    @property
    def failed_points(self) -> Tuple[BucketedGreekPoint, ...]:
        return tuple(point for point in self.points if point.status == "failed")

    def by_coordinate(
        self, coordinate: BucketedGreekCoordinate
    ) -> Tuple[BucketedGreekPoint, ...]:
        return tuple(point for point in self.points if point.coordinate is coordinate)

    def to_dict(self) -> dict:
        return {
            "points": [point.to_dict() for point in self.points],
            "metadata": dict(self.metadata),
        }
