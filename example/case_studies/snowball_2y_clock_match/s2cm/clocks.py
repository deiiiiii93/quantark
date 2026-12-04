"""The two clocks and the daily fair match (spec D1-D3).

From valuation day ``d`` to a date ``x``:

- calendar fraction ``t_cal = (x - d).days / 365``;
- trading fraction ``t_td = #SSE trading days in (d, x] / 244``.

Both equal the engine time the arm's ``PricingEnvironment`` gives ``x`` (ACT/365 for
**cal**, BUSINESS_DAYS / PRECEDING for **td**) whenever ``d`` is a trading day.

The match fixes three totals to the final fixing ``M``:
``W = sigma_src^2 * t_td(M)``, ``R = r_src * t_cal(M)``, ``Q = q_src * t_cal(M)``
(vol is quoted per trading year, cash per calendar year) and gives each arm the flat
scalars ``sigma_a = sqrt(W / T_a)``, ``r_a = R / T_a``, ``q_a = Q / T_a``.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import List, Sequence, Union

from quantark.param import ContinuousDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import CurveQuotingBasis, PricingEnvironment
from quantark.priceenv.date_axis import env_time
from quantark.util.calendar import DayCountConvention
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_zero, safe_exp, safe_sqrt

from . import ARMS, CAL_YEAR, SSE, TD_YEAR, SourceQuotes

__all__ = [
    "SourceQuotes", "Totals", "ArmInputs", "as_datetime", "t_cal", "t_td", "clock_time", "totals",
    "match", "make_env", "futures_dfds", "variance_profile", "TRADING_DAYS",
]

Day = Union[date, datetime]


def as_datetime(x: Day) -> datetime:
    """Midnight ``datetime`` of a date (a datetime is truncated to its day)."""
    return datetime(x.year, x.month, x.day)


def _trading_days() -> tuple:
    start, end = datetime(2023, 1, 1), datetime(2029, 12, 31)
    out, d = [], start
    while d <= end:
        if SSE.is_business_day(d):
            out.append(d)
        d += timedelta(days=1)
    return tuple(out)


#: Every SSE trading day 2023-2029, sorted (one pass over ``SSE``).
TRADING_DAYS = _trading_days()


def t_cal(d: Day, x: Day) -> float:
    """ACT/365 fraction from ``d`` to ``x``."""
    return (as_datetime(x) - as_datetime(d)).days / CAL_YEAR


def t_td(d: Day, x: Day) -> float:
    """SSE trading days in ``(d, x]`` over 244 (signed: negative when ``x < d``)."""
    lo, hi = as_datetime(d), as_datetime(x)
    for v in (lo, hi):
        if not TRADING_DAYS[0] <= v <= TRADING_DAYS[-1]:
            raise ValidationError(f"{v:%Y-%m-%d} is outside the study's SSE calendar range")
    return (bisect_right(TRADING_DAYS, hi) - bisect_right(TRADING_DAYS, lo)) / TD_YEAR


def next_trading_day(d: Day) -> date:
    """The first SSE trading day strictly after ``d``."""
    i = bisect_right(TRADING_DAYS, as_datetime(d))
    if i == len(TRADING_DAYS):
        raise ValidationError(f"{d} is past the study's SSE calendar range")
    return TRADING_DAYS[i].date()


def clock_time(arm: str, d: Day, x: Day) -> float:
    """The arm's own fraction from ``d`` to ``x``."""
    if arm == "cal":
        return t_cal(d, x)
    if arm == "td":
        return t_td(d, x)
    raise ValidationError(f"arm must be one of {ARMS}, got {arm!r}")


@dataclass(frozen=True)
class Totals:
    """Total variance ``W``, total rate ``R`` and total dividend carry ``Q`` to the final fixing."""

    W: float
    R: float
    Q: float


@dataclass(frozen=True)
class ArmInputs:
    """One arm's flat scalars, each quoted per year of the arm's clock."""

    arm: str
    vol: float
    q: float
    r: float


def totals(quotes: SourceQuotes, d: Day, maturity: Day) -> Totals:
    """Totals to ``maturity`` from the source quotes (vol per trading year, cash per calendar year)."""
    tt, tc = t_td(d, maturity), t_cal(d, maturity)
    return Totals(W=quotes.vol * quotes.vol * tt, R=quotes.r * tc, Q=quotes.q * tc)


def match(tot: Totals, arm: str, d: Day, maturity: Day) -> ArmInputs:
    """The arm's flat scalars that reproduce ``tot`` at ``maturity``.

    The arm that shares the source quote's clock gets the quote back exactly: the
    ``totals`` product is undone by the same fraction.
    """
    T = clock_time(arm, d, maturity)
    if not T > 0.0:
        raise ValidationError(f"no remaining life on the {arm} clock from {as_datetime(d):%Y-%m-%d} "
                              f"to {as_datetime(maturity):%Y-%m-%d}")
    return ArmInputs(arm=arm, vol=float(safe_sqrt(tot.W / T)), q=float(tot.Q / T), r=float(tot.R / T))


def make_env(arm: str, inputs: ArmInputs, d: Day, spot: float) -> PricingEnvironment:
    """The arm's environment on valuation day ``d`` (spec D1)."""
    if inputs.arm != arm:
        raise ValidationError(f"inputs are for the {inputs.arm} arm, not {arm}")
    if arm == "cal":
        return PricingEnvironment(
            valuation_date=as_datetime(d),
            spot_quote=SpotQuote(spot=float(spot)),
            rate_curve=FlatRateCurve(inputs.r),
            div_yield=ContinuousDividendYield(inputs.q),
            vol_surface=FlatVolSurface(volatility=inputs.vol),
        )
    if arm == "td":
        return PricingEnvironment(
            valuation_date=as_datetime(d),
            spot_quote=SpotQuote(spot=float(spot)),
            rate_curve=FlatRateCurve(inputs.r),
            div_yield=ContinuousDividendYield(inputs.q),
            vol_surface=FlatVolSurface(volatility=inputs.vol),
            day_count_convention=DayCountConvention.BUSINESS_DAYS,
            bus_days_in_year=int(TD_YEAR),
            calendar=SSE,
            rate_curve_quoting=CurveQuotingBasis.TRADING_YEAR,
            div_yield_quoting=CurveQuotingBasis.TRADING_YEAR,
        )
    raise ValidationError(f"arm must be one of {ARMS}, got {arm!r}")


def futures_dfds(arm: str, inputs: ArmInputs, d: Day, expiry: Day) -> float:
    """Model ``dF/dS = exp((r_a - q_a) * T_a(expiry))`` of an IM future on the arm's clock (spec D9)."""
    return float(safe_exp((inputs.r - inputs.q) * clock_time(arm, d, expiry)))


def day_type(prev: Day, cur: Day) -> str:
    """The step from close ``prev`` to close ``cur`` (spec D12).

    ``regular``: one calendar day; ``weekend``: Friday to Monday; ``holiday``: anything else.
    """
    gap = (as_datetime(cur) - as_datetime(prev)).days
    if gap == 1:
        return "regular"
    if gap == 3 and as_datetime(prev).weekday() == 4:
        return "weekend"
    if gap < 1:
        raise ValidationError(f"a step must move forward: {prev} -> {cur}")
    return "holiday"


def variance_profile(env: PricingEnvironment, dates: Sequence[Day]) -> List[float]:
    """Cumulative variance ``sigma(t)^2 * t`` at each date's own env time (AC3)."""
    spot = float(env.spot_quote.spot)
    out = []
    for x in dates:
        t = env_time(env, as_datetime(x))
        out.append(0.0 if is_zero(t) else float(env.get_vol(spot, t)) ** 2 * t)
    return out
