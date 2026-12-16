"""
Data models for RFQ quote solving.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional, Sequence, Tuple

from quantark.asset.equity.engine.base_engine import BaseEngine
from quantark.cashleg import CashLeg
from quantark.portfolio.equity.position import EquityPosition
from quantark.priceenv import PricingEnvironment
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_close, is_valid_number, is_zero


class RFQInputMode(Enum):
    """Supported RFQ request input modes."""

    OBJECT = "object"
    TERMSHEET = "termsheet"
    POSITION = "position"


class RFQTargetLabel(Enum):
    """Target labels supported by the RFQ solver."""

    PRICE = "price"
    PREMIUM = "premium"
    REOFFER = "reoffer"


class RFQTargetBasis(Enum):
    """What an RFQ target is a value of. ``V`` is the position's trade value (``EquityPosition.get_trade_value``):
    signed quantity times product price, plus the cash legs, seen from the holder.

    ``TRADE_VALUE``: ``V`` itself, in cash for the whole trade. ``PER_UNIT``: ``V / quantity`` with the signed
    quantity, so without legs it is the product's price whichever side the holder is on. ``NOTIONAL_FRACTION``:
    ``V / |notional|``, so a holder's gain is positive on either side.
    """

    TRADE_VALUE = "trade"
    PER_UNIT = "unit"
    NOTIONAL_FRACTION = "notional"


class RFQQuoteStatus(Enum):
    """RFQ quote lifecycle status for v1."""

    SUCCESS = "success"


@dataclass(frozen=True)
class RFQUnknownSpec:
    """Describe the single unknown value to solve for."""

    field_path: str
    lower_bound: float
    upper_bound: float
    initial_guess: Optional[float] = None
    display_label: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.field_path:
            raise ValidationError("field_path is required")
        if self.lower_bound >= self.upper_bound:
            raise ValidationError(
                "lower_bound must be strictly less than upper_bound"
            )
        if self.initial_guess is not None:
            if not (self.lower_bound <= self.initial_guess <= self.upper_bound):
                raise ValidationError(
                    "initial_guess must lie within [lower_bound, upper_bound]"
                )


@dataclass(frozen=True)
class RFQTarget:
    """Explicit target objective: ``value`` read in ``basis`` (default: the trade value, in cash)."""

    label: RFQTargetLabel
    value: float
    basis: RFQTargetBasis = RFQTargetBasis.TRADE_VALUE

    def __post_init__(self) -> None:
        if not isinstance(self.label, RFQTargetLabel):
            raise ValidationError(f"Invalid RFQ target label: {self.label}")
        if not isinstance(self.basis, RFQTargetBasis):
            raise ValidationError(f"Invalid RFQ target basis: {self.basis!r}")


@dataclass(frozen=True)
class RFQObjectInput:
    """Object-based RFQ input path: one unit of a product, without cash legs."""

    product: Any
    pricing_env: PricingEnvironment
    engine: BaseEngine

    def __post_init__(self) -> None:
        if self.product is None:
            raise ValidationError("product is required for object RFQ input")
        if self.pricing_env is None:
            raise ValidationError("pricing_env is required for object RFQ input")
        if self.engine is None:
            raise ValidationError("engine is required for object RFQ input")


@dataclass(frozen=True)
class RFQPositionInput:
    """Position-based RFQ input: a product with its signed quantity, engine and cash legs.

    The legs follow the ``EquityPosition`` contract: absolute cash for the whole trade, in the holder's direction,
    never scaled by the quantity. The position is not changed by a quote.
    """

    position: EquityPosition
    pricing_env: PricingEnvironment

    def __post_init__(self) -> None:
        if not isinstance(self.position, EquityPosition):
            raise ValidationError(
                f"position must be an EquityPosition, got {type(self.position).__name__}"
            )
        if self.pricing_env is None:
            raise ValidationError("pricing_env is required for position RFQ input")


@dataclass(frozen=True)
class RFQEngineSpec:
    """Term-sheet engine selection."""

    engine_name: str
    params_type: Optional[str] = None
    params_kwargs: Dict[str, Any] = field(default_factory=dict)
    method: Optional[Any] = None
    engine_kwargs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.engine_name:
            raise ValidationError("engine_name is required in engine_spec")


@dataclass(frozen=True)
class RFQTermsheetInput:
    """Term-sheet RFQ input path.

    ``quantity`` is signed (negative: the holder is short the product). ``cash_legs`` are absolute cash for the whole
    trade in the holder's direction, with times from the product's ``initial_date`` when the valuation date is
    later, else from the valuation date.
    """

    product_type: str
    product_kwargs: Dict[str, Any]
    market_kwargs: Dict[str, Any]
    engine_spec: RFQEngineSpec
    quantity: float = 1.0
    cash_legs: Sequence[CashLeg] = ()

    def __post_init__(self) -> None:
        if not self.product_type:
            raise ValidationError("product_type is required for term-sheet RFQ input")
        if self.product_kwargs is None:
            raise ValidationError("product_kwargs is required for term-sheet RFQ input")
        if self.market_kwargs is None:
            raise ValidationError("market_kwargs is required for term-sheet RFQ input")
        if self.engine_spec is None:
            raise ValidationError("engine_spec is required for term-sheet RFQ input")
        if not is_valid_number(self.quantity) or is_zero(self.quantity):
            raise ValidationError(f"quantity must be a finite, non-zero number, got {self.quantity!r}")
        object.__setattr__(self, "cash_legs", tuple(self.cash_legs))
        for leg in self.cash_legs:
            if not isinstance(leg, CashLeg):
                raise ValidationError(f"cash_legs must hold CashLeg objects, got {type(leg).__name__}")


@dataclass(frozen=True)
class RFQRequest:
    """Canonical RFQ request: one input, the one its ``input_mode`` names."""

    input_mode: RFQInputMode
    unknown: RFQUnknownSpec
    target: RFQTarget
    object_input: Optional[RFQObjectInput] = None
    termsheet_input: Optional[RFQTermsheetInput] = None
    valid_until: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    position_input: Optional[RFQPositionInput] = None

    def __post_init__(self) -> None:
        if not isinstance(self.input_mode, RFQInputMode):
            raise ValidationError(f"Invalid RFQ input mode: {self.input_mode}")
        if self.unknown is None:
            raise ValidationError("unknown is required")
        if self.target is None:
            raise ValidationError("target is required")

        inputs = {
            RFQInputMode.OBJECT: "object_input",
            RFQInputMode.TERMSHEET: "termsheet_input",
            RFQInputMode.POSITION: "position_input",
        }
        mode = self.input_mode.name
        if getattr(self, inputs[self.input_mode]) is None:
            raise ValidationError(f"{inputs[self.input_mode]} is required when input_mode={mode}")
        for other, name in inputs.items():
            if other is not self.input_mode and getattr(self, name) is not None:
                raise ValidationError(f"{name} must not be supplied when input_mode={mode}")


@dataclass(frozen=True)
class RFQLegValue:
    """One cash leg's share of a quote: ``value`` is its signed PV for the holder; ``direction`` is ``"receive"``
    or ``"pay"``."""

    name: Optional[str]
    leg_id: str
    leg_type: str
    direction: str
    value: float

    def to_dict(self) -> Dict[str, Any]:
        """Plain data."""
        return {"name": self.name, "leg_id": self.leg_id, "leg_type": self.leg_type, "direction": self.direction,
                "value": self.value}


#: The smallest miss per unit that means anything, as a fraction of one unit's notional: a QUAD price carries rounding
#: noise of about 1e-12 of it.
UNIT_PRECISION = 1e-11


def unit_tolerance(unit_notional: float, floor: float = 1e-8) -> float:
    """The miss in cash per unit that counts as on target: ``floor``, or ``UNIT_PRECISION`` of the notional of a unit so
    large (a whole note booked as one unit) that its value is not computed to ``floor``."""
    return max(floor, UNIT_PRECISION * abs(unit_notional))


@dataclass(frozen=True)
class RFQQuote:
    """Successful RFQ quote response.

    ``target_value``, ``achieved_price`` and ``residual`` are in ``target_basis``. ``trade_value`` is the position's
    ``get_trade_value`` at the solved value: ``product_value`` (signed quantity times price) plus ``leg_values``;
    those two are None when the position's own folding mode gives no breakdown. ``notional`` (unsigned) and
    ``unit_residual`` (the miss in cash per unit, which the solver converges on) are None on a plain request: one
    unit, no legs, a trade-value target.
    """

    quote_id: str
    quoted_at: datetime
    status: RFQQuoteStatus
    field_path: str
    field_label: str
    solved_value: float
    target_label: RFQTargetLabel
    target_value: float
    achieved_price: float
    residual: float
    engine_summary: Dict[str, Any]
    request_summary: Dict[str, Any]
    valid_until: Optional[datetime] = None
    target_basis: RFQTargetBasis = RFQTargetBasis.TRADE_VALUE
    quantity: float = 1.0
    notional: Optional[float] = None
    trade_value: Optional[float] = None
    product_value: Optional[float] = None
    leg_values: Optional[Tuple[RFQLegValue, ...]] = None
    unit_residual: Optional[float] = None

    def __post_init__(self) -> None:
        if not self.quote_id:
            raise ValidationError("quote_id is required")
        if not isinstance(self.status, RFQQuoteStatus):
            raise ValidationError(f"Invalid RFQ quote status: {self.status}")
        if not isinstance(self.target_label, RFQTargetLabel):
            raise ValidationError(f"Invalid RFQ target label: {self.target_label}")

    @property
    def converged(self) -> bool:
        """Whether the solved price matches the target within tight tolerance (per unit for a sized trade)."""
        if self.unit_residual is not None:
            assert self.notional is not None
            return is_close(self.unit_residual, 0.0, abs_tol=unit_tolerance(self.notional / self.quantity))
        return is_close(self.achieved_price, self.target_value, abs_tol=1e-8)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize quote payload for reporting and tests."""
        return {
            "quote_id": self.quote_id,
            "quoted_at": self.quoted_at.isoformat(),
            "status": self.status.value,
            "field_path": self.field_path,
            "field_label": self.field_label,
            "solved_value": self.solved_value,
            "target_label": self.target_label.value,
            "target_value": self.target_value,
            "achieved_price": self.achieved_price,
            "residual": self.residual,
            "engine_summary": dict(self.engine_summary),
            "request_summary": dict(self.request_summary),
            "valid_until": (
                self.valid_until.isoformat() if self.valid_until is not None else None
            ),
            "target_basis": self.target_basis.value,
            "quantity": self.quantity,
            "notional": self.notional,
            "trade_value": self.trade_value,
            "product_value": self.product_value,
            "leg_values": (
                None if self.leg_values is None else [leg.to_dict() for leg in self.leg_values]
            ),
            "unit_residual": self.unit_residual,
        }
