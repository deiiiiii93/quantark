"""
Analytical pricing engine for Forward Rate Agreements (FRA).

Pricing formula:
    FRA NPV = N * dcf * (L - K) / (1 + L * dcf) * df(T_settle)

where:
    N     = notional
    dcf   = day count fraction for the accrual period
    L     = forward rate for the accrual period, or the stored fixing once the rate has fixed
    K     = agreed FRA rate (fixed rate)
    df(T) = discount factor to settlement date

The settlement amount is discounted to the settlement date (accrual start),
then further discounted to the valuation date.

For a buyer (receiver of floating):
    - Positive NPV when forward rate > fixed rate
    - Negative NPV when forward rate < fixed rate
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from quantark.asset.rate.product.fra import ForwardRateAgreement
from quantark.priceenv import PricingEnvironment
from quantark.param.rrf import RateCurve
from quantark.param.rrf.projection import simple_forward_rate
from quantark.util.exceptions import ValidationError, MarketDataError
from quantark.util.numerical import safe_divide

from .units import BASIS_POINT


@dataclass
class FRAPricingResults:
    """
    Results container for FRA pricing.

    Attributes:
        npv: Net present value of the FRA (from buyer's perspective)
        forward_rate: Implied forward rate for the accrual period
        settlement_amount: Undiscounted settlement amount at settlement date
        settlement_pv: Settlement amount discounted to valuation date
        day_count_fraction: Day count fraction for the accrual period
        dv01: Dollar value of 1 basis point parallel shift
        par_rate: Forward rate (fair FRA rate that makes NPV = 0)
    """

    npv: float
    forward_rate: float
    settlement_amount: float
    settlement_pv: float
    day_count_fraction: float
    dv01: Optional[float] = None
    par_rate: Optional[float] = None


class FRAEngine:
    """
    Analytical pricing engine for Forward Rate Agreements.

    Uses the standard FRA settlement formula with discounted cashflows.
    The engine supports single-curve pricing (same curve for discounting
    and forward rate projection) or dual-curve pricing with a separate
    projection curve.
    """

    def __init__(
        self,
        pricing_env: PricingEnvironment,
        projection_curve: Optional[RateCurve] = None,
    ):
        """
        Initialize the FRA engine.

        Args:
            pricing_env: Pricing environment with discount curve
            projection_curve: Optional separate curve for forward rate projection.
                             If None, uses the discount curve from pricing_env.
        """
        if pricing_env is None:
            raise ValidationError("Pricing environment is required")

        if pricing_env.rate_curve is None:
            raise MarketDataError("Rate curve is required for FRA pricing")

        self.pricing_env = pricing_env
        self.projection_curve = projection_curve or pricing_env.rate_curve

    def price(
        self,
        fra: ForwardRateAgreement,
        valuation_date: Optional[datetime] = None,
    ) -> float:
        """
        Calculate the NPV of a FRA (from buyer's perspective).

        The buyer pays fixed and receives floating. Positive NPV means
        the forward rate exceeds the fixed rate.

        Args:
            fra: Forward Rate Agreement to price
            valuation_date: Valuation date (default: pricing env date)

        Returns:
            Net present value
        """
        if valuation_date is None:
            valuation_date = self.pricing_env.valuation_date

        if fra.is_expired(valuation_date):
            return 0.0

        # Calculate forward rate for the accrual period
        forward_rate = self._get_forward_rate(fra, valuation_date)

        # Day count fraction for the accrual period
        dcf = fra.day_count_fraction()

        # Settlement amount (at settlement date, discounted within period)
        # FRA settlement = N * dcf * (L - K) / (1 + L * dcf)
        rate_diff = forward_rate - fra.fixed_rate
        denominator = 1.0 + forward_rate * dcf
        settlement_amount = safe_divide(
            fra.notional * dcf * rate_diff, denominator, fallback=0.0
        )

        # Discount from settlement date to valuation date
        t_settle = fra.time_to_settlement(valuation_date)
        df = self.pricing_env.get_discount_factor(t_settle)

        return settlement_amount * df

    def forward_rate(
        self,
        fra: ForwardRateAgreement,
        valuation_date: Optional[datetime] = None,
    ) -> float:
        """
        Calculate the implied forward rate for the FRA period.

        Args:
            fra: Forward Rate Agreement
            valuation_date: Valuation date

        Returns:
            Forward rate for the accrual period
        """
        if valuation_date is None:
            valuation_date = self.pricing_env.valuation_date

        return self._get_forward_rate(fra, valuation_date)

    def par_rate(
        self,
        fra: ForwardRateAgreement,
        valuation_date: Optional[datetime] = None,
    ) -> float:
        """
        Calculate the par (fair) FRA rate.

        The par rate is the forward rate — the fixed rate that makes NPV = 0.

        Args:
            fra: Forward Rate Agreement
            valuation_date: Valuation date

        Returns:
            Par FRA rate
        """
        return self.forward_rate(fra, valuation_date)

    def dv01(
        self,
        fra: ForwardRateAgreement,
        valuation_date: Optional[datetime] = None,
        bump_size: float = 0.0001,
    ) -> float:
        """
        Calculate DV01 (dollar value of 1 basis point).

        Uses central difference: DV01 = (P_down - P_up) / (2 * bump) * 1bp

        Args:
            fra: Forward Rate Agreement
            valuation_date: Valuation date
            bump_size: Bump size (default: 1bp)

        Returns:
            DV01: the value gained when rates fall by one basis point, whatever ``bump_size``
        """
        if valuation_date is None:
            valuation_date = self.pricing_env.valuation_date

        original_curve = self.pricing_env.rate_curve
        original_projection = self.projection_curve

        try:
            # parallel shift of BOTH curves (shape preserved; a flat curve stays flat)
            self.pricing_env.rate_curve = original_curve.parallel_shifted(bump_size)
            self.projection_curve = original_projection.parallel_shifted(bump_size)
            npv_up = self.price(fra, valuation_date)

            self.pricing_env.rate_curve = original_curve.parallel_shifted(-bump_size)
            self.projection_curve = original_projection.parallel_shifted(-bump_size)
            npv_down = self.price(fra, valuation_date)
        finally:
            self.pricing_env.rate_curve = original_curve
            self.projection_curve = original_projection

        return (npv_down - npv_up) / (2 * bump_size) * BASIS_POINT

    def full_analysis(
        self,
        fra: ForwardRateAgreement,
        valuation_date: Optional[datetime] = None,
    ) -> FRAPricingResults:
        """
        Perform full analysis of a FRA.

        Args:
            fra: Forward Rate Agreement
            valuation_date: Valuation date

        Returns:
            FRAPricingResults with all metrics
        """
        if valuation_date is None:
            valuation_date = self.pricing_env.valuation_date

        fwd = self._get_forward_rate(fra, valuation_date)
        dcf = fra.day_count_fraction()

        # Settlement calculation
        rate_diff = fwd - fra.fixed_rate
        denominator = 1.0 + fwd * dcf
        settlement_amount = safe_divide(
            fra.notional * dcf * rate_diff, denominator, fallback=0.0
        )

        t_settle = fra.time_to_settlement(valuation_date)
        df = self.pricing_env.get_discount_factor(t_settle)
        settlement_pv = settlement_amount * df

        npv = settlement_pv if not fra.is_expired(valuation_date) else 0.0

        return FRAPricingResults(
            npv=npv,
            forward_rate=fwd,
            settlement_amount=settlement_amount,
            settlement_pv=settlement_pv,
            day_count_fraction=dcf,
            dv01=self.dv01(fra, valuation_date),
            par_rate=fwd,
        )

    def _get_forward_rate(
        self, fra: ForwardRateAgreement, valuation_date: datetime
    ) -> float:
        """
        The reference rate of the FRA: its stored fixing once known, else the forward.

        The simple forward on the projection curve over the accrual period in the
        FRA's own day-count basis — the rate the settlement formula
        ``N·dcf·(L − K)/(1 + L·dcf)`` expects. A FRA whose accrual has already
        started is projected from the valuation date over the remaining window
        (``simple_forward_rate``'s ``t_start < 0`` branch). From the fixing date on,
        the rate in the FRA's fixing store is used instead; without one stored, the
        projection stands.

        Args:
            fra: Forward Rate Agreement
            valuation_date: Valuation date

        Returns:
            Fixed rate, or simple forward rate
        """
        fixing = fra.get_fixing(valuation_date)
        if fixing is not None:
            return fixing
        t1 = (fra.accrual_start - valuation_date).days / 365.0
        t2 = (fra.accrual_end - valuation_date).days / 365.0
        return simple_forward_rate(self.projection_curve, t1, t2, fra.day_count_fraction())

    def __repr__(self):
        return (
            f"FRAEngine(valuation_date="
            f"{self.pricing_env.valuation_date.date()})"
        )
