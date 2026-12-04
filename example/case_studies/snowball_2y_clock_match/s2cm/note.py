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
from bisect import bisect_left
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Optional, Tuple

import pandas as pd

from quantark.asset.equity.engine.settlement_support import pending_receivable_pv
from quantark.asset.equity.lifecycle.autocallable import AutocallableLifecycleTracker
from quantark.asset.equity.product.option.observation_schedule import ObservationRecord, ObservationSchedule
from quantark.asset.equity.product.option.snowball_config import BarrierConfig, PayoffConfig
from quantark.asset.equity.product.option.snowball_option import SnowballOption
from quantark.util.calendar import DayCountConvention
from quantark.util.enum import ObservationType
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_zero

from . import NOTIONAL, SSE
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
    """First SSE trading day on or after ``d``.

    Not ``SSE.adjust_date(..., FOLLOWING)``: that search gives up after 10 days, and a
    Spring Festival close (e.g. Fri 2024-02-09 -> Mon 2024-02-19) is longer.
    """
    i = bisect_left(TRADING_DAYS, as_datetime(d))
    if i == len(TRADING_DAYS):
        raise ValidationError(f"{d} is past the study's SSE calendar range")
    return TRADING_DAYS[i].date()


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


# ---------------------------------------------------------------------------
# Product
# ---------------------------------------------------------------------------


def build_note(coupon: float, s0: float, terms: Terms):
    """The dated standard snowball struck at ``s0`` (one unit = ``NOTIONAL``)."""

    ko, ki, c = KO_PCT * s0, KI_PCT * s0, float(coupon)
    return SnowballOption(
        initial_price=s0,
        strike=s0,
        initial_date=to_dt(terms.inception),
        exercise_date=to_dt(terms.maturity),
        maturity_date=to_dt(terms.maturity),
        contract_multiplier=NOTIONAL / s0,
        barrier_config=BarrierConfig(
            ko_barrier=ko,
            ko_rate=c,
            ko_observation_type=ObservationType.DISCRETE,
            ko_observation_schedule=ObservationSchedule(records=[
                ObservationRecord(observation_date=to_dt(d), settlement_date=to_dt(d), barrier=ko, return_rate=c)
                for d in terms.ko_dates
            ]),
            ki_barrier=ki,
            ki_continuous=False,
            ki_observation_type=ObservationType.DISCRETE,
            ki_observation_schedule=ObservationSchedule(records=[
                ObservationRecord(observation_date=to_dt(d), barrier=ki) for d in terms.ki_dates
            ]),
        ),
        payoff_config=PayoffConfig(rebate_rate=c, include_principal=False),
        annualization_day_count=DayCountConvention.ACT_365,
    )


# ---------------------------------------------------------------------------
# Lifecycle (one tracker per arm)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NoteDay:
    """One close of the note's life on one arm (holder side).

    ``cash``: ledger cash booked that day, paid TO the holder (> 0) or by the holder
    (< 0). ``product``: the aged pricing copy, ``None`` once dead (PV is then 0).
    """

    alive: bool
    cash: float
    knocked_in: bool
    end_reason: Optional[str]
    product: Any


class NoteLife:
    """A dated note's realised life on daily closes, on one arm's environments.

    Each close after inception: observe (KO / KI), settle a maturity due today, then
    the pricing copy (the replay engine's order). The inception close is the first
    valuation: no observation, ``initial=True``.
    """

    def __init__(self, product, inception: date) -> None:
        self.inception = inception
        self.tracker = AutocallableLifecycleTracker(
            product=product, quantity=1.0, start_date=pd.Timestamp(inception)
        )
        self._last_day: Optional[date] = None

    @property
    def lifecycle(self):
        """The tracker's state; pass it to the engine as ``lifecycle_state``."""
        return self.tracker.lifecycle

    def step(self, day: date, spot: float, env) -> NoteDay:
        if self._last_day is None:
            if day != self.inception:
                raise ValidationError(f"the first step must be the inception {self.inception}, got {day}")
        elif day <= self._last_day:
            raise ValidationError(f"steps must move forward: {day} after {self._last_day}")
        if not self.lifecycle.alive:
            raise ValidationError(f"{day}: the note ended on {self._last_day}; nothing to step")
        self._last_day = day
        ts = pd.Timestamp(day)
        if day == self.inception:
            product = self.tracker.product_for_pricing(ts, env, initial=True)
            return NoteDay(True, 0.0, bool(self.lifecycle.knocked_in), None, product)
        ledger = self.lifecycle.ledger
        n_before = len(ledger.cashflows)
        self.tracker.observe(ts, self.tracker.product_for_lifecycle(), env, float(spot))
        self.tracker.settle_maturity_if_due(ts, self.tracker.product_for_lifecycle(), env, float(spot))
        cash = float(sum(cf.amount for cf in ledger.cashflows[n_before:]))
        state = self.lifecycle
        if not state.alive:
            reason = "ko" if state.knocked_out else ("maturity" if state.matured else None)
            if reason is None:
                raise ValidationError(f"{day}: note dead without a KO or maturity")
            return NoteDay(False, cash, bool(state.knocked_in), reason, None)
        product = self.tracker.product_for_pricing(ts, env)
        return NoteDay(True, cash, bool(state.knocked_in), None, product)


def price(engine, note_day: NoteDay, env, lifecycle_state) -> float:
    """Ex-cash holder PV (spec D11): 0 for a dead note; refuses a pending (booked, unpaid) receivable."""
    if not note_day.alive:
        return 0.0
    pending = float(pending_receivable_pv(lifecycle_state, env))
    if not is_zero(pending):
        raise ValidationError(f"pending ledger PV {pending} on a live note: cash would be counted twice")
    return float(engine.price(note_day.product, env, lifecycle_state=lifecycle_state))


# ---------------------------------------------------------------------------
# Coupon
# ---------------------------------------------------------------------------

#: |PV| tolerance of the coupon solve, as a fraction of notional.
COUPON_PV_TOL_FRACTION = 1e-6
COUPON_PROBES = (0.05, 0.25)


def solve_coupon(terms: Terms, s0: float, env, engine) -> float:
    """Coupon with holder PV = 0 on ``env`` for a fresh note struck at ``s0``.

    PV is affine in the coupon (no trigger reads it): two probes, one root, one
    re-price check against ``COUPON_PV_TOL_FRACTION * NOTIONAL`` (fails closed).
    """
    def pv_at(c: float) -> float:
        return float(engine.price(build_note(c, s0, terms), env))

    c0, c1 = COUPON_PROBES
    v0, v1 = pv_at(c0), pv_at(c1)
    annuity = (v1 - v0) / (c1 - c0)
    if not annuity > 0.0:
        raise ValidationError(f"{terms.inception}: PV not increasing in the coupon (dPV/dc = {annuity})")
    coupon = c0 - v0 / annuity
    pv = pv_at(coupon)
    tol = COUPON_PV_TOL_FRACTION * NOTIONAL
    if abs(pv) > tol:
        raise ValidationError(f"{terms.inception}: coupon {coupon:.6f} re-prices to {pv:.4f} > tol {tol:.4f}")
    return float(coupon)
