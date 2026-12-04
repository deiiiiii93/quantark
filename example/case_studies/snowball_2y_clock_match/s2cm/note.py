"""The dated note (spec D6): terms, product, per-arm lifecycle, coupon solve.

Term sheet, re-struck at each inception: strike = KO reference = inception close;
KO 100% on the month anniversaries 3..24 rolled FOLLOWING on SSE (the last is the
maturity); KI 75% discrete on every SSE trading day in (inception, maturity];
coupon = KO coupon = rebate, ACT/365 contract accrual; principal excluded; one unit
= ``NOTIONAL`` (``contract_multiplier = NOTIONAL / S0``).

Values are HOLDER-side (the engine prices the long note). The desk is short.
"""

from __future__ import annotations

import calendar as _calendar
from dataclasses import dataclass
from datetime import date, datetime
from typing import Tuple

from quantark.util.calendar.business_calendar import BusinessDayConvention
from quantark.util.exceptions import ValidationError

from . import SSE
from .clocks import TRADING_DAYS, as_datetime

KO_PCT = 1.00
KI_PCT = 0.75
LOCKOUT_MONTHS = 3
MATURITY_MONTHS = 24


def add_months(d: date, months: int) -> date:
    """Same day-of-month ``months`` later, clipped to the month end."""
    y, m = divmod(d.month - 1 + months, 12)
    year, month = d.year + y, m + 1
    return date(year, month, min(d.day, _calendar.monthrange(year, month)[1]))


def _following(d: date) -> date:
    return SSE.adjust_date(as_datetime(d), BusinessDayConvention.FOLLOWING).date()


@dataclass(frozen=True)
class Terms:
    """The 2Y schedule on the SSE calendar (dates)."""

    inception: date
    maturity: date
    ko_dates: Tuple[date, ...]
    ki_dates: Tuple[date, ...]


def build_terms(inception: date) -> Terms:
    """KO on month anniversaries 3..24 rolled FOLLOWING (last = maturity); KI every trading day after inception."""
    if not SSE.is_business_day(as_datetime(inception)):
        raise ValidationError(f"inception {inception} is not an SSE trading day")
    maturity = _following(add_months(inception, MATURITY_MONTHS))
    ko = sorted({_following(add_months(inception, m)) for m in range(LOCKOUT_MONTHS, MATURITY_MONTHS + 1)})
    if ko[-1] != maturity:
        raise ValidationError("the last KO observation must be the maturity date")
    lo, hi = as_datetime(inception), as_datetime(maturity)
    ki = tuple(x.date() for x in TRADING_DAYS if lo < x <= hi)
    return Terms(inception=inception, maturity=maturity, ko_dates=tuple(ko), ki_dates=ki)


def to_dt(d: date) -> datetime:
    return as_datetime(d)
