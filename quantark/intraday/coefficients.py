"""Where the resolved context's market coefficients may change, and whether that is provable.

Two intraday claims need this. A closed-form first-passage formula is exact only
if ln S has a constant drift per unit variance up to expiry; a LOCAL theta is a
derivative only inside one piece of the coefficients. Both are statements about
whole INTERVALS, and no amount of pointwise sampling establishes either: a curve
evaluated at two ends says nothing about the law between them.

So every family this module admits declares two things: the instants where its
law may change, and the polynomial DEGREE of its cumulative quantity between
them -- total variance against calendar time, -ln DF, the cumulative dividend
carry q(t) t. A flat coefficient means that cumulative quantity is c * t. A
polynomial of degree d equals c * t on a piece iff it matches at d + 1 points of
it, so sampling at every declared break (plus the midpoint of every piece whose
law is quadratic; the origin matches for free, since every cumulative quantity
is zero there) is then a proof rather than a spot check. A family that declares
neither is INADMISSIBLE -- the caller refuses instead of guessing, because a
wrapper or an interpolation this module has not seen can bend the coefficient
anywhere between two matching samples.

The declarations are asked of params (``quantark.param.capabilities``: ``total_variance_law``,
``log_discount_law``, ``dividend_law``; spec 0.19.0 C6); this module names no market class. It admits a
total-variance law only when affine between its breaks, and a carry law of degree at most two (the samples
below prove nothing beyond). What params declares today (A3), with its laws between breaks:

* ``FlatVolSurface``: w(u) = sigma^2 u, one piece, no break.
* ``TermVolSurface`` (default menu): total variance is linearly interpolated between
  its pillars and the vol is held flat outside them (so the two outer pieces are
  w = v^2 u through the origin). Breaks: every pillar.
* ``FlatRateCurve`` / ``FlatDividendYield``: constant, degree 1.
* ``ZeroCurve(LOG_LINEAR_DF, FLAT_ZERO_RATE)``: ln DF is linear between pillars and extrapolates at the
  end pillars' zero rates -- degree 1. Breaks: every pillar.
* ``ZeroCurve(LOG_LINEAR_DF, FLAT_FORWARD_RATE)`` (the default and the bootstrappers' output): ln DF is linear
  between pillars and continues the last discrete forward beyond them -- degree 1. Breaks: every pillar.
* ``ZeroCurve(LINEAR_ZERO, FLAT_ZERO_RATE)``: the ZERO RATE is linear between pillars, so -ln DF = r(t) t
  is quadratic -- degree 2. Equal zero rates at the two ends of a piece do NOT make
  the forward flat across it (pillars (0, 1%) and (T, 10%) have one piece whose
  zero rate is 5.5% at T/2); its midpoint is sampled as well (review 2026-09-16
  R2). Breaks: every pillar.
* ``DividendCurve`` (default menu): the yield is linearly interpolated and flat
  outside, so q(t) t is quadratic -- degree 2. Breaks: every pillar.
* ``DividendCurve(LOG_LINEAR_DF, any tail)``: q(t) t is linear between pillars and beyond the last one -- degree 1
  (the forward-bucket rho-q form). ``CarryCurve(LOG_LINEAR_DF, any tail)``: its node breaks with its rate's,
  degree 1, over a rate declaring degree 1.
* The parallel-shift fields (``zero_shift``, ``q_shift``) add a constant to the rate or yield, i.e. a linear
  term to the cumulative quantity: same breaks, same degree -- with one exception:
  ``iv_shift`` shifts sigma, and (sigma(u) + s)^2 u is affine in u
  only when sigma is already constant. A shifted TERM surface is inadmissible.
* The frozen-market roll (``quantark.intraday.roll``: ``RateCurve.rolled``, ``Carry.rolled`` and the vol
  ``rolled``) translates the inner family: the rolled surface has w'(u) = w(u + du) -
  w(du), the rolled rate and carry the cumulative carry C'(t) = C(t + s) - C(s). Each is the inner law restricted to the later window,
  so it keeps the inner degree and the inner breaks moved back by the roll. A
  local theta reprices exactly these (review 2026-09-16 R6).
* Merged 0.19.0 classes declare what the class they replace declared (``ZeroCurve`` with
  ``FLAT_ZERO_RATE``: log-linear degree 1, linear-zero degree 2; a log-linear ``CarryCurve`` with a flat- or
  zero-forward tail: its node breaks with its rate's, degree 1, over a flat or log-linear rate).

Deliberately NOT admitted: ``ZeroCurve(CUBIC_ZERO, FLAT_ZERO_RATE)`` (equal pillar values do not
make a spline flat between them), ``GridVolSurface`` and every smile surface
(no single barrier volatility exists), and anything unrecognized -- including a
subclass of an admitted family, which may override its interpolation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class CoefficientBreaks:
    """Calendar taus in ``(0, t_end)`` where a coefficient's law may change."""

    variance: Tuple[float, ...]         # dW/dtau may change here (clock segments and volatility pillars)
    carry: Tuple[float, ...]            # the zero rate or the dividend yield may change here
    curve: Tuple[float, ...]            # the CURVE pillars alone, without the clock's own segment boundaries
    qualified: bool
    reason: str                         # why not, when ``qualified`` is False
    #: Per carry coefficient: its own pillars inside the window, and the polynomial degree of its cumulative
    #: quantity (-ln DF, resp. q(t) t) between them. Total variance is affine between variance breaks for every
    #: admitted family, so it needs no degree.
    rate: Tuple[float, ...] = ()
    rate_degree: int = 1
    div: Tuple[float, ...] = ()
    div_degree: int = 1

    @property
    def all_taus(self) -> Tuple[float, ...]:
        return tuple(sorted(set(self.variance) | set(self.carry)))


def _inside(taus, t_end: float) -> Tuple[float, ...]:
    return tuple(sorted({float(t) for t in taus if 0.0 < float(t) < float(t_end)}))


def _vol_pillars_in_trading_time(surface) -> Optional[Tuple[float, ...]]:
    """Maturities (on the surface's own axis) where its total-variance law changes, or None.

    Asked of params (``total_variance_law``). Only an affine law between pillars (degree <= 1) is admitted: the
    variance rate is compared piece by piece, which proves nothing for a curved total variance.
    """
    from quantark.param.capabilities import total_variance_law

    law = total_variance_law(surface)
    if law is None or law.degree > 1:
        return None
    return tuple(float(t) for t in law.knots)


def _carry_law(law) -> Optional[Tuple[Tuple[float, ...], int]]:
    # a cumulative carry is sampled at d + 1 <= 3 points per piece (ends + midpoint): degree 2 at most
    if law is None or law.degree > 2:
        return None
    return tuple(float(t) for t in law.knots), int(law.degree)


def _rate_law(curve) -> Optional[Tuple[Tuple[float, ...], int]]:
    """(breaks, degree of -ln DF between them) of a rate curve, or None when it declares no law (params)."""
    from quantark.param.capabilities import log_discount_law

    return _carry_law(log_discount_law(curve))


def _div_law(div, rate_curve=None) -> Optional[Tuple[Tuple[float, ...], int]]:
    """(breaks, degree of q(t) t between them) of a dividend yield under ``rate_curve``, or None when it declares
    no law (params; ``None`` is no dividend)."""
    from quantark.param.capabilities import dividend_law

    return _carry_law(dividend_law(div, rate_curve))


def _calendar_of_trading(time_map, u: float) -> Optional[float]:
    """Smallest calendar tau whose variance clock reads ``u``.

    NOT ``IntradayTimeMap.to_calendar``: that is the CARRY map, which collapses a
    zero-weight plateau onto its end, so it would place a volatility pillar after
    the lunch break that the pillar actually falls inside. The variance rate
    changes where the clock first reaches ``u``, which is where the surface starts
    quoting the next piece.
    """
    for segment in time_map.segments:
        if segment.u_end < u or segment.u_end == segment.u_start:
            continue                    # already passed, or a plateau that accrues nothing
        span = segment.u_end - segment.u_start
        frac = min(max((u - segment.u_start) / span, 0.0), 1.0)
        return float(segment.tau_start + frac * (segment.tau_end - segment.tau_start))
    return None


def coefficient_breaks(ctx, t_end: float) -> CoefficientBreaks:
    """Every calendar tau in ``(0, t_end)`` where a coefficient of ``ctx`` may change its law.

    The variance breaks are the clock's own segment boundaries (the slope
    du/dtau changes there) UNION the volatility surface's pillars mapped back
    onto the calendar axis. The carry breaks are the rate and dividend pillars,
    which are already quoted on the calendar axis in intraday mode.
    """
    from quantark.priceenv.clock_validation import is_clock_wrapped

    env, time_map = ctx.pricing_env, ctx.time_map
    clock = _inside([s.tau_end for s in time_map.segments] + [s.tau_start for s in time_map.segments], t_end)

    def inadmissible(reason):
        # The clock's own segments are always known; only the CURVE law is in doubt,
        # so a caller that just needs somewhere safe to stop still gets the segments.
        return CoefficientBreaks(clock, clock, (), False, reason)

    surface = env.vol_surface
    # the trading-quoted inner of the clock wrapper; a calendar-quoted wrapper (it requires the BUSINESS_DAYS axis)
    # is not unwrapped: its inner pillars are calendar times
    inner = (surface.inner if is_clock_wrapped(surface) and not getattr(surface, "requires_business_days", False)
             else surface)
    pillars_u = _vol_pillars_in_trading_time(inner)
    if pillars_u is None:
        return inadmissible(f"{type(inner).__name__} does not declare where its total-variance law changes, "
                           "so a constant variance rate cannot be established between samples")
    rate_law = _rate_law(env.rate_curve)
    if rate_law is None:
        return inadmissible(f"{type(env.rate_curve).__name__} does not declare where its forward rate changes, "
                           "so a flat forward cannot be established between samples")
    div_law = _div_law(env.div_yield, env.rate_curve)
    if div_law is None:
        return inadmissible(f"{type(env.div_yield).__name__} does not declare where its yield changes, "
                           "so a flat carry cannot be established between samples")
    (rate_taus, rate_degree), (div_taus, div_degree) = rate_law, div_law
    horizon_u = float(time_map.to_trading(float(t_end)))
    vol_taus = [tau for tau in (_calendar_of_trading(time_map, float(u))
                                for u in pillars_u if 0.0 < float(u) <= horizon_u) if tau is not None]
    return CoefficientBreaks(variance=_inside(list(clock) + vol_taus, t_end),
                             carry=_inside(list(clock) + list(rate_taus) + list(div_taus), t_end),
                             curve=_inside(vol_taus + list(rate_taus) + list(div_taus), t_end),
                             qualified=True, reason="", rate=_inside(rate_taus, t_end), rate_degree=rate_degree,
                             div=_inside(div_taus, t_end), div_degree=div_degree)
