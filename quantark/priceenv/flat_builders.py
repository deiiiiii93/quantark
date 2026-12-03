"""Canonical flat-curve builders (spec WP3.4).

The Q1 constants are a rate, a yield, and a vol; the Q2 curve coordinates
are D(0,T) = exp(-r*T), B(T) = (r - q)*T, and V(T) = sigma^2*T. Never set
B = q or V = sigma. Times are ACT/365F.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional, Sequence

from quantark.param.carry.carry_curve import CarryCurve


def build_flat_curves(r: float, q: float, sigma: float, tenors: Sequence[float]):
    """(rate_curve, carry_curve, vol_surface) with the canonical flat mapping."""
    from quantark.param.curve import CurveInterpolation, ZeroCurve
    from quantark.param.extrapolation import RateExtrapolation
    from quantark.param.vol.vol_surface import TermVolSurface

    tenors = [float(t) for t in tenors]
    rate_curve = ZeroCurve([(t, float(r)) for t in tenors], CurveInterpolation.LINEAR_ZERO,
                           RateExtrapolation.FLAT_ZERO_RATE)
    carry_curve = CarryCurve([(t, (float(r) - float(q)) * t) for t in tenors])
    vol_surface = TermVolSurface(
        times=tenors, vols=[float(sigma)] * len(tenors)
    )
    return rate_curve, carry_curve, vol_surface


def build_flat_env(
    r: float,
    q: float,
    sigma: float,
    spot: float,
    tenors: Sequence[float],
    valuation_date: Optional[datetime] = None,
):
    """PricingEnvironment on flat term-structure curves. The carry curve (carry input: a rate bump holds the
    forward) IS ``div_yield``; ``env.carry_curve`` is the same object (kept for readers of the attribute)."""
    from quantark.param import SpotQuote
    from quantark.priceenv import PricingEnvironment
    from quantark.util.calendar import DayCountConvention

    rate_curve, carry_curve, vol_surface = build_flat_curves(r, q, sigma, tenors)
    env = PricingEnvironment(
        spot_quote=SpotQuote(spot=float(spot)),
        vol_surface=vol_surface,
        rate_curve=rate_curve,
        div_yield=carry_curve,
        valuation_date=valuation_date,
        day_count_convention=DayCountConvention.ACT_365,
    )
    env.carry_curve = carry_curve
    return env
