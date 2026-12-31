"""Trade data model for SA-CCR calculations.

Reference: Basel Committee SA-CCR document, paragraphs 155-159.

Conventions:
- Times (``start_date`` S, ``end_date`` E, ``maturity`` M, ``exercise_date`` T)
  are year-fractions (floats). ``maturity`` is floored at 10 business days
  (``10/250``).
- All monetary values are in a single reporting currency (no FX conversion).
- A BASIS trade names its two risk factors in ``basis_pair`` and is LONG the first
  against the second; its supervisory factor comes from the trade's own rating, index
  flag or commodity type. FX has no basis transactions: a two-currency float/float swap
  is a regular FX trade (paragraph 162, footnote 14).
- A VOLATILITY trade's ``notional`` is the adjusted notional the caller supplies, as for
  every trade: for an equity or commodity volatility or variance trade that is the
  referenced volatility (or variance) times the contractual notional.
- ``currency`` (IR) is a hedging-set key only. ``currency_pair`` (FX) is in the
  ``"CCY1/CCY2"`` format and gives the direction too: LONG is long CCY1 against CCY2, so
  long EUR/USD offsets long USD/EUR. State all options on one pair the same way round.
"""

import re
from dataclasses import dataclass
from typing import Optional, Tuple

from quantark.saccr.models.enums import (
    AssetClass,
    Position,
    CreditRating,
    IndexGrade,
    CommodityHedgingSet,
    CommodityType,
    TransactionType,
)
from quantark.util.enum.option_enums import OptionType
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import validate_positive, is_valid_number

#: Minimum maturity: 10 business days, assuming 250 business days per year.
MIN_MATURITY = 10 / 250

_CCY_PAIR_RE = re.compile(r"^[A-Z]{3}/[A-Z]{3}$")


@dataclass
class SACCRTrade:
    """A derivative trade for SA-CCR calculation (paragraphs 155-159)."""

    # Required fields
    trade_id: str
    asset_class: AssetClass
    notional: float
    market_value: float

    # Time parameters (year-fractions)
    maturity: float = 1.0  # M_i
    start_date: float = 0.0  # S_i
    end_date: float = 1.0  # E_i

    # Currency (IR and FX hedging-set keys)
    currency: Optional[str] = None
    currency_pair: Optional[str] = None

    # Credit / Equity
    reference_entity: Optional[str] = None
    is_index: bool = False
    credit_rating: Optional[CreditRating] = None
    index_grade: Optional[IndexGrade] = None

    # Commodity
    commodity_hedging_set: Optional[CommodityHedgingSet] = None
    commodity_type: Optional[CommodityType] = None

    # Option parameters
    is_option: bool = False
    option_type: Optional[OptionType] = None
    underlying_price: Optional[float] = None
    strike_price: Optional[float] = None
    exercise_date: Optional[float] = None

    # CDO tranche
    is_cdo_tranche: bool = False
    attachment_point: Optional[float] = None
    detachment_point: Optional[float] = None

    # Position
    position: Position = Position.LONG

    # Transaction type (paragraphs 162-163)
    transaction_type: TransactionType = TransactionType.REGULAR
    # BASIS only: the two risk factors, e.g. ("SOFR-3M", "SOFR-OIS") or ("BRENT", "HENRY-HUB").
    # LONG means long the first factor against the second.
    basis_pair: Optional[Tuple[str, str]] = None

    def __post_init__(self):
        """Validate trade parameters (raises :class:`ValidationError`)."""
        # Enum-type validation: invalid enums otherwise silently default to another
        # meaning (e.g. an unknown asset class is dropped during aggregation).
        if not isinstance(self.asset_class, AssetClass):
            raise ValidationError(f"asset_class must be an AssetClass, got {self.asset_class!r}")
        if not isinstance(self.position, Position):
            raise ValidationError(f"position must be a Position, got {self.position!r}")
        if not isinstance(self.transaction_type, TransactionType):
            raise ValidationError(
                f"transaction_type must be a TransactionType, got {self.transaction_type!r}")
        # bool discriminators must be real booleans (truthy strings/ints would
        # otherwise flip supervisory-factor selection).
        if not isinstance(self.is_index, bool):
            raise ValidationError(f"is_index must be a bool, got {self.is_index!r}")
        if not isinstance(self.is_option, bool):
            raise ValidationError(f"is_option must be a bool, got {self.is_option!r}")
        if not isinstance(self.is_cdo_tranche, bool):
            raise ValidationError(
                f"is_cdo_tranche must be a bool, got {self.is_cdo_tranche!r}")
        self._validate_basis_pair()

        validate_positive(self.notional, "notional")

        # Maturity must be a valid, non-negative number BEFORE the regulatory floor,
        # so a negative/invalid maturity is not masked by the 10-business-day floor.
        # (isinstance guard first: is_valid_number raises TypeError on non-numerics.)
        if (isinstance(self.maturity, bool)
                or not isinstance(self.maturity, (int, float))
                or not is_valid_number(self.maturity)):
            raise ValidationError(f"maturity must be a finite number, got {self.maturity!r}")
        if self.maturity < 0:
            raise ValidationError(f"maturity must be non-negative, got {self.maturity}")
        if self.maturity < MIN_MATURITY:
            self.maturity = MIN_MATURITY

        if self.start_date < 0:
            raise ValidationError(f"start_date must be non-negative, got {self.start_date}")
        if self.end_date < self.start_date:
            raise ValidationError(
                f"end_date ({self.end_date}) must be >= start_date ({self.start_date})")

        # Asset-class-specific requirements.
        if self.asset_class == AssetClass.INTEREST_RATE:
            if not self.currency:
                raise ValidationError("IR trades require currency")

        elif self.asset_class == AssetClass.FX:
            if not self.currency_pair:
                raise ValidationError("FX trades require currency_pair")
            if not _CCY_PAIR_RE.match(self.currency_pair):
                raise ValidationError(
                    f"currency_pair must be canonical 'CCY1/CCY2', got {self.currency_pair!r}")

        elif self.asset_class == AssetClass.CREDIT:
            if not self.reference_entity:
                raise ValidationError("Credit trades require reference_entity")
            if self.is_index:
                if not self.index_grade:
                    raise ValidationError("Credit index trades require index_grade")
                if not isinstance(self.index_grade, IndexGrade):
                    raise ValidationError(
                        f"index_grade must be an IndexGrade, got {self.index_grade!r}")
            else:
                if not self.credit_rating:
                    raise ValidationError("Single-name credit trades require credit_rating")
                if not isinstance(self.credit_rating, CreditRating):
                    raise ValidationError(
                        f"credit_rating must be a CreditRating, got {self.credit_rating!r}")

        elif self.asset_class == AssetClass.EQUITY:
            if not self.reference_entity:
                raise ValidationError("Equity trades require reference_entity")

        elif self.asset_class == AssetClass.COMMODITY:
            if not self.commodity_type:
                raise ValidationError("Commodity trades require commodity_type")
            if not isinstance(self.commodity_type, CommodityType):
                raise ValidationError(
                    f"commodity_type must be a CommodityType, got {self.commodity_type!r}")
            if (self.commodity_hedging_set is not None
                    and not isinstance(self.commodity_hedging_set, CommodityHedgingSet)):
                raise ValidationError(
                    "commodity_hedging_set must be a CommodityHedgingSet, "
                    f"got {self.commodity_hedging_set!r}")

        # Option parameters.
        if self.is_option:
            if self.option_type is None:
                raise ValidationError("Options require option_type")
            if not isinstance(self.option_type, OptionType):
                raise ValidationError(
                    f"option_type must be an OptionType, got {self.option_type!r}")
            if self.underlying_price is None:
                raise ValidationError("Options require underlying_price")
            if self.strike_price is None:
                raise ValidationError("Options require strike_price")
            if self.exercise_date is None:
                raise ValidationError("Options require exercise_date")

        # CDO tranche parameters.
        if self.is_cdo_tranche:
            if self.attachment_point is None or self.detachment_point is None:
                raise ValidationError(
                    "CDO tranches require attachment and detachment points")

    def _validate_basis_pair(self) -> None:
        """A BASIS trade names two distinct risk factors, any other trade none (paragraph 162)."""
        if self.transaction_type != TransactionType.BASIS:
            if self.basis_pair is not None:
                raise ValidationError(
                    f"basis_pair is for BASIS trades only, got {self.basis_pair!r} on "
                    f"{self.transaction_type.name}")
            return
        if self.asset_class == AssetClass.FX:
            raise ValidationError(
                "FX has no basis transactions: a swap between two currencies is a REGULAR FX trade "
                "(paragraph 162, footnote 14)")
        pair = self.basis_pair
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or not all(isinstance(f, str) and f.strip() for f in pair)):
            raise ValidationError(
                f"BASIS trades require basis_pair, two risk-factor names, got {pair!r}")
        first, second = (f.strip().upper() for f in pair)
        if first == second:
            raise ValidationError(f"basis_pair must name two different risk factors, got {pair!r}")
        self.basis_pair = (first, second)
