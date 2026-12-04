"""Bumped pricing environments and finite-difference helpers.

Bodies moved verbatim from GreeksCalculator (R1a pure code motion); the
facade keeps same-named private methods as one-line delegates.
"""

from copy import deepcopy
from datetime import datetime, timedelta
from typing import Optional, Tuple

from quantark.asset.equity.engine.base_engine import BaseEngine
from quantark.asset.equity.product.base_equity_product import BaseEquityProduct
from quantark.priceenv import PricingEnvironment
from quantark.util.calendar import DayCountConvention, calculate_year_fraction
from quantark.util.exceptions import ValidationError


def ensure_base_price(
    product: BaseEquityProduct,
    pricing_env: PricingEnvironment,
    engine: BaseEngine,
    base_price: Optional[float],
) -> float:
    """Return base price, computing it if needed."""
    return (
        base_price if base_price is not None else engine.price(product, pricing_env)
    )


def resolve_bump_engine(
    product: BaseEquityProduct,
    pricing_env: PricingEnvironment,
    engine: BaseEngine,
) -> BaseEngine:
    """Return the engine context used for numerical bump repricing."""
    create_context = getattr(engine, "create_bump_context", None)
    if not callable(create_context):
        return engine
    bump_engine = create_context(product, pricing_env)
    return bump_engine if bump_engine is not None else engine


def calculate_sensitivity(
    base_price: float,
    price_up: float,
    price_down: Optional[float] = None,
    bump: float = 1.0,
    scale: float = 1.0,
    mode: str = "central",
) -> float:
    """Generic finite-difference sensitivity helper."""
    if mode == "central":
        if price_down is None:
            raise ValidationError("central mode requires price_down")
        return (price_up - price_down) / (2.0 * scale * bump)
    if mode == "second_order":
        if price_down is None:
            raise ValidationError("second_order mode requires price_down")
        return (price_up - 2.0 * base_price + price_down) / (
            scale * bump
        ) ** 2
    if mode == "one_sided":
        return price_up - base_price
    raise ValidationError(f"Unknown sensitivity mode: {mode}")


def spot_bumped_prices(
    product: BaseEquityProduct,
    pricing_env: PricingEnvironment,
    engine: BaseEngine,
    bump: float,
    base_price: Optional[float] = None,
    reuse: Optional[Tuple[float, float]] = None,
) -> Tuple[float, float, float]:
    """
    Compute base, up, and down spot bump prices, optionally reusing bumps.
    """
    base_price = ensure_base_price(product, pricing_env, engine, base_price)
    if reuse is not None:
        price_up_spot, price_down_spot = reuse
    else:
        env_up = deepcopy(pricing_env)
        env_up.spot_quote.spot *= 1 + bump
        price_up_spot = engine.price(product, env_up)

        env_down = deepcopy(pricing_env)
        env_down.spot_quote.spot *= 1 - bump
        price_down_spot = engine.price(product, env_down)

    return base_price, price_up_spot, price_down_spot


def build_vol_bumped_env(
    pricing_env: PricingEnvironment,
    product: BaseEquityProduct,
    current_vol: float,
    vol_bump: float,
    *,
    direction: float,
) -> PricingEnvironment:
    """Parallel-shift the vol surface by ``direction * vol_bump``; the SHAPE
    (term structure, smile, grid type) is preserved via ``parallel_shifted``.
    ``current_vol`` gates the bump (the legacy check that a stressed vol must
    stay positive) and must be read in the UNIT the shift moves, i.e. through
    ``bump_unit_vol`` — on a clock-wrapped surface that is sigma_td, not the
    sigma_cal ``pricing_env.get_vol`` returns."""
    new_vol = current_vol + direction * vol_bump
    if new_vol <= 0:
        raise ValidationError(
            f"Stressed volatility must be positive, got {new_vol}"
        )

    env = deepcopy(pricing_env)
    env.vol_surface = shift_vol_surface(env.vol_surface, direction * vol_bump)
    return env


def bump_unit_vol(
    pricing_env: PricingEnvironment, strike: float, time_to_maturity: float
) -> float:
    """The vol level in the UNIT ``shift_vol_surface`` moves.

    Off the trading clock that is the environment's own (K, T) vol, bitwise.
    On a ``TradingClockVolSurface`` the bump moves the trading-quoted inner
    (sigma_td) while ``pricing_env.get_vol`` returns the calendar-axis
    ``sigma_cal = sigma_td * sqrt(tau_td/tau_cal)``; one week over the 2026
    Spring Festival block has a ratio of 0.21, so a gate or a central/one-sided
    fallback reading sigma_cal would judge the bump against a level it never
    touches.

    On a ``CalendarQuotedVolSurface`` (a calendar quote on the trading axis)
    the bump moves the calendar-quoted inner: the unit vol is the inner's
    sigma_cal at the calendar time the date-knot map gives the trading tenor.

    The wrappers are recognised by ``is_clock_wrapped`` and the calendar-quoted one by its declared
    ``requires_business_days`` (spec 0.19.0 A15: no class test on the clock wrappers).
    """
    from quantark.priceenv.clock_validation import is_clock_wrapped

    surface = pricing_env.vol_surface
    if not is_clock_wrapped(surface):
        return pricing_env.get_vol(strike, time_to_maturity)
    if getattr(surface, "requires_business_days", False):     # a calendar-quoted inner on the trading axis
        tau_cal = surface.to_inner_time(float(time_to_maturity))
        return float(surface.inner.get_vol(float(strike), tau_cal, float(pricing_env.spot)))
    tau_td = float(surface.time_map.to_trading(float(time_to_maturity)))
    if tau_td <= 0.0:
        return 0.0          # pure-holiday horizon: no variance accrues, get_vol is 0.0 too
    return float(surface.inner.get_vol(float(strike), tau_td, float(pricing_env.spot)))


def shift_vol_surface(surface, shift: float):
    """``surface.parallel_shifted(shift)`` for the BlackImpliedVolSurface
    hierarchy (flat stays flat with the legacy floats, a grid stays a grid);
    any other params vol object (SVIVolSurface, a sticky-moneyness view) takes
    the post-interpolation shift ``adjusted(shift=shift)``: ``get_vol`` reads
    base + shift, the arithmetic of the 0.18 shift wrapper this built (spec
    0.19.0 A1; a sticky view carries the shift itself, after its re-anchored
    read, whatever its base -- a clock-wrapped one included)."""
    from quantark.param.vol import BlackImpliedVolSurface

    if isinstance(surface, BlackImpliedVolSurface):
        return surface.parallel_shifted(shift)
    return surface.adjusted(shift=shift)


def build_div_bumped_env(
    pricing_env: PricingEnvironment,
    product: BaseEquityProduct,
    current_div: float,
    div_bump: float,
    *,
    direction: float,
) -> PricingEnvironment:
    """Parallel-shift the dividend yield by ``direction * div_bump``; the term
    SHAPE is preserved via ``parallel_shifted``. ``current_div`` is kept for
    signature symmetry with the vol helper (the shift needs no level)."""
    env = deepcopy(pricing_env)
    if env.div_yield is None:
        # a created dividend is a calendar-year quote: placed per the environment's declaration (0.16.0)
        from quantark.priceenv.clock_validation import place_created_cash_curve

        place_created_cash_curve(env, "div_yield", shift_dividend_yield(None, direction * div_bump))
        return env
    env.div_yield = shift_dividend_yield(env.div_yield, direction * div_bump)
    return env


def shift_dividend_yield(div_yield, shift: float):
    """``div_yield.parallel_shifted(shift)`` (a params ``Carry``: native where the class shifts natively, the
    ``q_shift`` field otherwise); ``None`` (PricingEnvironment reads it as a zero yield) becomes the flat
    constant ``FlatDividendYield(0.0 + shift)``."""
    from quantark.param.carry import Carry, FlatDividendYield
    from quantark.util.exceptions import ValidationError

    if div_yield is None:
        return FlatDividendYield(0.0 + shift)
    if not isinstance(div_yield, Carry):
        raise ValidationError(f"div_yield must be a params Carry, got {type(div_yield).__name__}")
    return div_yield.parallel_shifted(shift)


def build_rate_bumped_env(
    pricing_env: PricingEnvironment,
    rate_bump: float,
    *,
    direction: float,
) -> PricingEnvironment:
    """Parallel-shift the rate curve by ``direction * rate_bump``
    (continuously compounded, per CALENDAR year).

    Delegates to ``RateCurve.parallel_shifted``: a flat curve stays flat
    (``FlatRateCurve(rate + shift)``, the legacy formula, bitwise), any other
    curve keeps its SHAPE (``FlatRateCurve(r(T) + bump)`` differs from the base
    by ``r(T) - r(t) + bump`` at every ``t < T`` and measures a curve reshaping
    of hundreds of bp, not a 1bp rate move), and a TradingClock wrapper
    re-exposes the shifted calendar-quoted inner through the same time map.
    """
    env = deepcopy(pricing_env)
    env.rate_curve = env.rate_curve.parallel_shifted(direction * rate_bump)
    return env


def advance_theta_bump(
    pricing_env: PricingEnvironment,
    time_bump_days: int,
    time_bump_mode: str,
) -> Tuple[datetime, float, str]:
    """Advance the theta valuation date and return date, year fraction, mode."""
    mode = resolve_theta_bump_mode(pricing_env, time_bump_mode)
    if mode == "calendar_days":
        bumped_date = pricing_env.valuation_date + timedelta(days=time_bump_days)
    else:
        calendar = getattr(pricing_env, "calendar", None)
        if calendar is None or not hasattr(calendar, "add_business_days"):
            raise ValidationError(
                "time_bump_mode='business_days' requires pricing_env.calendar "
                "with add_business_days()"
            )
        bumped_date = calendar.add_business_days(
            pricing_env.valuation_date, time_bump_days
        )

    time_bump = calculate_year_fraction(
        pricing_env.valuation_date,
        bumped_date,
        pricing_env.day_count_convention,
        pricing_env.bus_days_in_year,
        calendar=getattr(pricing_env, "calendar", None),
    )
    return bumped_date, time_bump, mode


def time_days_per_year(
    pricing_env: PricingEnvironment, clock: Optional[str], time_bump_mode: str
) -> float:
    """Days-per-year divisor of a per-day time greek under a clock.

    ``"1d"`` is one calendar day (365), ``"1td"`` one trading day (the
    env's ``bus_days_in_year``); a bare name (``None``) follows the resolved
    theta bump mode, so a BUSINESS_DAYS env with a calendar reports per
    trading day and every other env per calendar day.
    """
    if clock == "1d":
        return 365.0
    if clock == "1td":
        return float(pricing_env.bus_days_in_year)
    if clock is not None:
        raise ValidationError(f"Unknown clock qualifier: {clock}")
    if resolve_theta_bump_mode(pricing_env, time_bump_mode) == "business_days":
        return float(pricing_env.bus_days_in_year)
    return 365.0


def resolve_theta_bump_mode(
    pricing_env: PricingEnvironment, time_bump_mode: str
) -> str:
    """Resolve auto theta mode against the pricing environment."""
    mode = time_bump_mode.lower()
    if mode not in {"auto", "calendar_days", "business_days"}:
        raise ValidationError(
            "time_bump_mode must be one of 'auto', 'calendar_days', "
            f"or 'business_days', got {time_bump_mode!r}"
        )
    if mode != "auto":
        return mode

    if (
        pricing_env.day_count_convention == DayCountConvention.BUSINESS_DAYS
        and getattr(pricing_env, "calendar", None) is not None
    ):
        return "business_days"
    return "calendar_days"
