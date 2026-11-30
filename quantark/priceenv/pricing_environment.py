"""
Pricing environment that bundles all market data.
"""

from dataclasses import dataclass
from typing import Optional
from datetime import datetime

import numpy as np

from quantark.param import SpotQuote, VolatilitySurface, RateCurve, Carry
from quantark.util.exceptions import MarketDataError, ValidationError
from quantark.util.calendar import Calendar, DayCountConvention
from quantark.util.calendar.business_calendar import BusinessDayConvention
from quantark.util.numerical import safe_sqrt
from quantark.priceenv.curve_quoting import CurveQuotingBasis


@dataclass
class PricingEnvironment:
    """
    Pricing environment containing all market data required for pricing.

    This class bundles together all market parameters needed for derivative pricing:
    spot price, volatility surface, risk-free rate curve, and dividend yield.

    For bond pricing, only rate_curve and valuation_date are required.
    For equity derivatives, spot_quote and vol_surface are also required.

    Attributes:
        rate_curve: Risk-free rate curve (required)
        valuation_date: Date of valuation (required)
        spot_quote: Current spot price of the underlying (optional, required for equity)
        vol_surface: Volatility surface (optional, required for equity derivatives)
        div_yield: The carry object (a params ``Carry``: dividend input -- ``FlatDividendYield`` /
            ``DividendCurve`` -- or carry input -- ``FlatCarryYield`` / ``CarryCurve``; optional, ``None`` reads a
            zero dividend). The other view is derived from THIS environment's ``rate_curve`` at call time
            (``get_div_yield`` / ``get_basis_yield``), so a rate bump holds a dividend-input object's q and a
            carry-input object's forward (params redesign 0.19.0, D5/D6). There is no separate basis field.
            ``rate_curve`` and ``div_yield`` must sit on one clock anchor (checked on every assignment): to move an
            environment onto curves anchored elsewhere, swap BOTH together with
            ``dataclasses.replace(env, rate_curve=..., div_yield=...)`` -- assigning them one at a time fails the
            check on the first assignment, while the other field still holds the old anchor.
        day_count_convention: Convention for calculating year fractions
            (default: CALENDAR_DAYS). Honored ONLY by date-based product
            resolution (BaseEquityOption.get_maturity,
            ObservationRecord.resolve_time); products constructed with float
            maturities/observation times bypass it entirely — their clock is
            whatever the caller used. BUSINESS_DAYS requires ``calendar``
            and validates any TradingClock-wrapped curves against
            ``bus_days_in_year`` (see docs/trading-clock.md).
        bus_days_in_year: Number of business days per year for business day convention (default: 252)
        calendar: Optional business day calendar (used when day_count_convention is BUSINESS_DAYS)
        holiday_time_adjustment: Where a date that is a holiday of ``calendar`` sits on the BUSINESS_DAYS clock
            (default PRECEDING: at the previous business day's time, which is plain business-day counting;
            FOLLOWING: at the next business day's time; MODIFIED_* as for payment dates). Contract dates never
            move; only their model time does. Ignored under every other convention. UNADJUSTED is refused: on a
            business-day clock a holiday has no time of its own. Read by ``quantark.priceenv.date_axis`` (in
            0.14.0 only DCN times use it).
        rate_curve_quoting / div_yield_quoting: How ``rate_curve`` / ``div_yield`` are quoted
            (``CurveQuotingBasis``; default None = undeclared). On ``BUSINESS_DAYS``
            every time is a trading-year fraction: ``CALENDAR_YEAR`` makes the environment wrap the curve onto its
            trading clock (``TradingClockRateCurve`` / ``TradingClockDividendYield``,
            needs ``trading_clock_horizon``; the field then holds the wrapper; a carry-input object under the
            dividend wrapper reads the calendar inner of the rate wrapper on the same map, spec A2), ``TRADING_YEAR`` reads it as is, and
            an undeclared native curve is refused unless it is exactly zero. On any other convention
            ``CALENDAR_YEAR`` reads the curve as is and ``TRADING_YEAR`` is refused. See docs/trading-clock.md.
        trading_clock_horizon: End of the trading clock the environment wraps CALENDAR_YEAR curves onto; strictly
            after the last date priced (last date + 1 day is safe). Needed only when a curve is wrapped.
            Reassigning ``valuation_date`` re-anchors the wrapped curves at the new date on the same horizon; an
            undeclared hand-wrapped cash curve, and a TradingClockVolSurface, is re-anchored on its own map's
            horizon, at construction too.
    """

    rate_curve: RateCurve
    valuation_date: datetime
    spot_quote: Optional[SpotQuote] = None
    vol_surface: Optional[VolatilitySurface] = None
    div_yield: Optional[Carry] = None
    day_count_convention: DayCountConvention = DayCountConvention.CALENDAR_DAYS
    bus_days_in_year: int = 252
    calendar: Optional[Calendar] = None
    holiday_time_adjustment: BusinessDayConvention = BusinessDayConvention.PRECEDING
    rate_curve_quoting: Optional[CurveQuotingBasis] = None
    div_yield_quoting: Optional[CurveQuotingBasis] = None
    trading_clock_horizon: Optional[datetime] = None

    def __setattr__(self, name, value):
        # Market fields hold params family objects only (params redesign 0.19.0, D18 / A18): checked here, so the
        # dataclass __init__ (and ``dataclasses.replace``) and any later assignment are covered alike; deepcopy and
        # pickling restore ``__dict__`` directly and never land here.
        if name in _MARKET_FIELDS:
            _check_market_field(name, value, self.__dict__.get("_clock_ready", False))
            if name in ("rate_curve", "div_yield") and self.__dict__.get("_clock_ready", False):
                rate = value if name == "rate_curve" else self.rate_curve
                div = value if name == "div_yield" else self.div_yield
                _check_carry_anchor(rate, div)
        # After construction, a new valuation date moves every trading-clock wrapper -- cash curves and the vol
        # surface -- with it (spec D13, owner rulings D7, D19);
        # the dataclass __init__ assigns fields before ``_clock_ready`` exists, so construction never lands here.
        if name != "valuation_date" or not self.__dict__.get("_clock_ready", False):
            object.__setattr__(self, name, value)
            return
        from quantark.priceenv.clock_validation import re_anchor_clock_wrappers
        previous = self.valuation_date
        object.__setattr__(self, name, value)
        try:
            re_anchor_clock_wrappers(self)
        except Exception:
            object.__setattr__(self, name, previous)  # a refused move leaves the environment as it was
            raise

    def __post_init__(self):
        """Validate pricing environment."""
        if self.rate_curve is None:
            raise MarketDataError("Rate curve is required")
        if self.valuation_date is None:
            raise MarketDataError("Valuation date is required")
        if self.bus_days_in_year <= 0:
            raise MarketDataError(
                f"Business days per year must be positive, got {self.bus_days_in_year}"
            )
        if not isinstance(self.holiday_time_adjustment, BusinessDayConvention):
            raise MarketDataError(
                "holiday_time_adjustment must be a BusinessDayConvention, "
                f"got {self.holiday_time_adjustment!r}"
            )
        if self.holiday_time_adjustment is BusinessDayConvention.UNADJUSTED:
            raise MarketDataError(
                "holiday_time_adjustment=UNADJUSTED is not a placement: on a business-day clock a holiday "
                "has no time of its own (use PRECEDING or FOLLOWING)"
            )
        _check_carry_anchor(self.rate_curve, self.div_yield)
        for name in ("rate_curve_quoting", "div_yield_quoting"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, CurveQuotingBasis):
                raise MarketDataError(f"{name} must be a CurveQuotingBasis or None, got {value!r}")
        from quantark.priceenv.clock_validation import (
            resolve_cash_curve_quoting,
            validate_trading_clock_configuration,
        )
        resolve_cash_curve_quoting(self)
        if self.day_count_convention == DayCountConvention.BUSINESS_DAYS:
            validate_trading_clock_configuration(self)
        object.__setattr__(self, "_clock_ready", True)

    @property
    def spot(self) -> float:
        """
        Get current spot price.

        Raises:
            MarketDataError: If spot quote is not available
        """
        if self.spot_quote is None:
            raise MarketDataError(
                "Spot quote not available in this pricing environment"
            )
        return self.spot_quote.spot

    def get_vol(self, strike: float, time_to_maturity: float) -> float:
        """
        Get volatility for given strike and maturity.

        Args:
            strike: Strike price
            time_to_maturity: Time to maturity in years

        Returns:
            Implied volatility

        Raises:
            MarketDataError: If volatility surface is not available
        """
        if self.vol_surface is None:
            raise MarketDataError(
                "Volatility surface not available in this pricing environment"
            )
        if self.spot_quote is None:
            raise MarketDataError(
                "Spot quote not available in this pricing environment"
            )
        return self.vol_surface.get_vol(strike, time_to_maturity, self.spot)

    def get_step_volatility(
        self, strike: float, t_start: float, t_end: float
    ) -> float:
        """
        Get effective volatility for a time step from implied vol term structure.

        Uses total variance difference:
            sigma_step = sqrt((w(t_end) - w(t_start)) / (t_end - t_start))
        where:
            w(t) = sigma_imp(strike, t)^2 * t

        Args:
            strike: Reference strike for volatility lookup (often spot)
            t_start: Start time in years from valuation
            t_end: End time in years from valuation

        Returns:
            Effective step volatility (annualized)
        """
        dt = t_end - t_start
        if dt <= 0:
            return self.get_vol(strike, max(t_end, 0.001))

        vol_end = self.get_vol(strike, t_end)
        w_end = vol_end * vol_end * t_end

        if t_start <= 0:
            w_start = 0.0
        else:
            vol_start = self.get_vol(strike, t_start)
            w_start = vol_start * vol_start * t_start

        var_step = max(0.0, w_end - w_start)
        return safe_sqrt(var_step / dt)

    def get_rate(self, time_to_maturity: float) -> float:
        """
        Get risk-free rate for given maturity.

        Args:
            time_to_maturity: Time to maturity in years

        Returns:
            Risk-free rate
        """
        return self.rate_curve.get_rate(time_to_maturity)

    def get_discount_factor(self, time_to_maturity: float) -> float:
        """
        Get discount factor for given maturity.

        Args:
            time_to_maturity: Time to maturity in years

        Returns:
            Discount factor
        """
        return self.rate_curve.get_discount_factor(time_to_maturity)

    def get_div_yield(self, time_to_maturity):
        """
        Dividend yield q(T): ``div_yield.dividend_yield(T, rate_curve)`` -- a carry-input object derives it from
        this environment's rate curve.

        Args:
            time_to_maturity: Time to maturity in years (scalar or ndarray)

        Returns:
            Dividend yield (0 if not specified)
        """
        if self.div_yield is None:
            return 0.0
        return self.div_yield.dividend_yield(time_to_maturity, self.rate_curve)

    def get_basis_yield(self, time_to_maturity):
        """
        Carry (futures basis) yield b(T) = r(T) - q(T): ``div_yield.carry_yield(T, rate_curve)``; with no carry
        object it is ``r(T) - 0`` (params redesign 0.19.0, A18).

        Args:
            time_to_maturity: Time to maturity in years (scalar or ndarray)

        Returns:
            Carry yield ``ln(F/S)/T`` in continuous compounding
        """
        if self.div_yield is not None:
            return self.div_yield.carry_yield(time_to_maturity, self.rate_curve)
        if np.ndim(time_to_maturity) == 0:
            return float(self.rate_curve.get_rate(float(time_to_maturity))) - 0.0
        from quantark.param.carry.base import rate_values

        return rate_values(self.rate_curve, np.asarray(time_to_maturity, dtype=float)) - 0.0

    def __repr__(self):
        parts = [f"valuation_date={self.valuation_date.date()}"]

        if self.spot_quote is not None:
            parts.append(f"spot={self.spot:.2f}")

        parts.append(f"rate={self.rate_curve.get_rate(1.0):.2%}")

        if self.vol_surface is not None and self.spot_quote is not None:
            parts.append(
                f"vol={self.vol_surface.get_vol(self.spot, 1.0, self.spot):.2%}"
            )

        return f"PricingEnvironment({', '.join(parts)})"


#: The market fields D18 checks, with the family a value must belong to.
_MARKET_FIELDS = ("rate_curve", "div_yield", "vol_surface", "spot_quote")
_VOL_TYPES = None


def _vol_types():
    """The accepted vol types (A18): ``BlackImpliedVolSurface`` subclasses, ``SVIVolSurface`` and the
    sticky-moneyness view (imported lazily: the SVI module pulls the calibration stack)."""
    global _VOL_TYPES
    if _VOL_TYPES is None:
        from quantark.param.vol.sticky import _StickyMoneynessView
        from quantark.param.vol.svi.svi_surface import SVIVolSurface
        from quantark.param.vol.vol_surface import BlackImpliedVolSurface

        _VOL_TYPES = (BlackImpliedVolSurface, SVIVolSurface, _StickyMoneynessView)
    return _VOL_TYPES


def _check_market_field(name: str, value, constructed: bool) -> None:
    """D18: a market field holds a params family object (or ``None`` where optional); ``ValidationError``
    otherwise. ``rate_curve=None`` keeps its ``MarketDataError`` ("Rate curve is required")."""
    if name == "rate_curve":
        if value is None:
            if constructed:
                raise MarketDataError("Rate curve is required")
            return  # __post_init__ raises the required-field error
        family, expected = (RateCurve,), "a params RateCurve"
    elif value is None:
        return
    elif name == "div_yield":
        family, expected = (Carry,), "a params Carry (FlatDividendYield, DividendCurve, FlatCarryYield, CarryCurve)"
    elif name == "vol_surface":
        family, expected = _vol_types(), "a params vol surface (BlackImpliedVolSurface, SVIVolSurface)"
    else:
        family, expected = (SpotQuote,), "a SpotQuote"
    if not isinstance(value, family):
        raise ValidationError(
            f"PricingEnvironment.{name} must be {expected}, got {type(value).__name__}; market inputs come "
            "from quantark.param only"
        )


def _unclocked(curve):
    """The calendar curve behind a trading-clock wrapper (one level), else the curve itself."""
    if curve is not None and getattr(curve, "time_map", None) is not None and hasattr(curve, "inner"):
        return curve.inner
    return curve


def _check_carry_anchor(rate_curve, div_yield) -> None:
    """Two curves carrying different non-None ``valuation_date`` anchors never combine (the anchor check of the
    removed carry-curve dividend view, now owned by the environment that pairs them; spec A18)."""
    div, rate = _unclocked(div_yield), _unclocked(rate_curve)
    anchor = getattr(div, "valuation_date", None)
    other = getattr(rate, "valuation_date", None)
    if anchor is not None and other is not None and other != anchor:
        raise ValidationError(
            f"carry curve anchored at {anchor:%Y-%m-%d} but the rate curve at {other:%Y-%m-%d}: one clock per run"
        )
