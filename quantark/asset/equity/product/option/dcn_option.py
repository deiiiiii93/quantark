"""Digital Coupon Note (DCN) autocallable product (spec WP1.2).

Payoff semantics (problem §3.1): daily KI (sticky) gates all future fixed
coupons; monthly KO has priority over the fixed coupon on its date; loss leg
pays -(N/S0)·part·max(K_loss - S_T, 0) at the independent settlement_date.
Payment timing of every flow comes from :meth:`DCNOption.payment_dates` (W15):
the schedule's offset dates and ``settlement_date`` without a
``settlement_convention``, the convention's dates with one.
PV sign: direction_sign (+1 BUYER / -1 SELLER) applied uniformly to the PV
and every leg PV (mirrors the cashleg buyer-perspective sign convention).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Optional, Tuple

from quantark.asset.equity.settlement import (
    SettlementConvention,
    SettlementLagUnit,
    payment_date_by_convention,
)
from quantark.asset.equity.product.base_equity_product import BaseEquityProduct
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_valid_number, validate_positive

from .dcn_schedule import DCNSchedule, _assert_calendar_coverage
from .observation_schedule import in_theta_step, observed_not_before_valuation
from ..base_equity_product import ordered_step_events

_DAYS_PER_YEAR = 365.0  # ACT/365F fixed by the problem


class DCNDirection(Enum):
    """Trade side; PV is reported from the buyer's perspective times sign."""

    BUYER = 1
    SELLER = -1


@dataclass(frozen=True)
class DCNEventTimes:
    """Opt-in explicit model times of a DCN's dates (scenario-grid spec D16: the intraday twin).

    Default off: a ``DCNOption`` carries none, and every route places its dates on the pricing environment's date
    axis (``env_times`` from the schedule's valuation date, ``dcn_grid``), which normalises both ends to calendar
    dates. A product given these times (``DCNOption.with_event_times``) is placed by them instead, on the clock of the
    environment it is priced with: year fractions from that environment's valuation instant. The intraday route
    resolves every date to its fixing or payment instant and hands the solver the seconds-exact fractions; nothing
    else about the contract changes (cash amounts and accruals are contract data).

    ``ki_times`` align with ``schedule.daily_ki_dates``; ``coupon_payment_times`` / ``ko_payment_times`` with
    ``schedule.monthly`` (one per row, as ``DCNOption.payment_dates()``); ``loss_payment_time`` with the loss leg.
    """

    ki_times: Tuple[float, ...]
    coupon_payment_times: Tuple[float, ...]
    ko_payment_times: Tuple[float, ...]
    loss_payment_time: float

    def aligned(self) -> Tuple[float, ...]:
        """Every time in ``dcn_grid``'s date order: daily-KI dates, coupon payments, KO payments, the loss payment."""
        return (tuple(self.ki_times) + tuple(self.coupon_payment_times) + tuple(self.ko_payment_times)
                + (self.loss_payment_time,))


@dataclass(frozen=True)
class DCNPaymentDates:
    """Payment date of every DCN flow (contract C4).

    ``coupon_payment_dates`` / ``ko_payment_dates`` align with
    ``schedule.monthly`` (one entry per row, whether or not the row is
    coupon / KO eligible); ``loss_payment_date`` pays the loss leg determined
    at the final observation date.
    """

    coupon_payment_dates: Tuple[datetime, ...]
    ko_payment_dates: Tuple[datetime, ...]
    loss_payment_date: datetime


class DCNOption(BaseEquityProduct):
    """DCN product: instrument fields + derived absolute levels.

    Payoff evaluation stays engine-side (the path kernel in
    engine/mc/dcn_payoff.py and the PDE events in
    engine/pde/dcn_pde_solver.py); the BaseEquityProduct hooks below cover
    the repository-wide product contract (unified Greeks, dispatch).
    """

    #: Opt-in explicit model times (``with_event_times``); a class default, so a product without them carries no
    #: instance state for it.
    event_times: Optional[DCNEventTimes] = None

    def __init__(
        self,
        notional: float,
        initial_price: float,
        direction: DCNDirection,
        coupon_barrier_ratio: float,
        ko_barrier_ratio: float,
        ki_barrier_ratio: float,
        ki_put_strike_ratio: float,
        coupon_rate: float,
        ko_coupon_rate: float,
        participation: float,
        coupon_counted_days: int,
        coupon_days_denom: int,
        schedule: DCNSchedule,
        settlement_date: datetime,
        knocked_in_at_valuation: bool = False,
        settlement_convention: Optional[SettlementConvention] = None,
    ):
        self.notional = float(notional)
        self.initial_price = float(initial_price)
        self.direction = direction
        self.coupon_barrier_ratio = float(coupon_barrier_ratio)
        self.ko_barrier_ratio = float(ko_barrier_ratio)
        self.ki_barrier_ratio = float(ki_barrier_ratio)
        self.ki_put_strike_ratio = float(ki_put_strike_ratio)
        self.coupon_rate = float(coupon_rate)
        self.ko_coupon_rate = float(ko_coupon_rate)
        self.participation = float(participation)
        self.coupon_counted_days = int(coupon_counted_days)
        self.coupon_days_denom = int(coupon_days_denom)
        self.schedule = schedule
        self.settlement_date = settlement_date
        self.knocked_in_at_valuation = bool(knocked_in_at_valuation)
        self.settlement_convention = settlement_convention
        self.validate()

    # -- derived levels (ratios are the inputs; levels never independent) --
    @property
    def coupon_barrier(self) -> float:
        return self.coupon_barrier_ratio * self.initial_price

    @property
    def ko_barrier(self) -> float:
        return self.ko_barrier_ratio * self.initial_price

    @property
    def ki_barrier(self) -> float:
        return self.ki_barrier_ratio * self.initial_price

    @property
    def k_loss(self) -> float:
        return self.ki_put_strike_ratio * self.initial_price

    @property
    def accrual_per_period(self) -> float:
        # 30/360 by contract: deliberately NOT derived from actual obs dates
        return self.coupon_counted_days / float(self.coupon_days_denom)

    @property
    def direction_sign(self) -> float:
        return float(self.direction.value)

    # -- BaseEquityProduct contract -----------------------------------------
    def get_maturity(self, pricing_env=None) -> float:
        """Years from the schedule's valuation date to the final observation, on ``pricing_env``'s axis.

        ``pricing_env=None`` (env-less callers outside the library): the legacy ACT/365F value. Every library route
        passes its environment, so the maturity and the grid are on one clock.
        """
        s = self.schedule
        if self.event_times is not None:      # opt-in explicit times: the final observation's own (D16)
            return float(self.event_times.ki_times[s.daily_ki_dates.index(s.monthly[-1].observation_date)])
        if pricing_env is None:
            return (
                s.monthly[-1].observation_date - s.valuation_date
            ).days / _DAYS_PER_YEAR
        from quantark.priceenv.date_axis import env_time

        return env_time(pricing_env, s.monthly[-1].observation_date, anchor=s.valuation_date)

    def get_payoff(self, spot: float, knocked_in: bool = False) -> float:
        """Final-observation-date cashflow EXCLUDING coupons (signed).

        The DCN payoff is path-dependent; this hook returns only the
        terminal loss-leg amount for a given knocked-in state (the piece a
        terminal-spot payoff can express): 0 when never knocked in, else
        -(N/S0)*participation*max(K_loss - spot, 0), times direction_sign.
        Engines never call this — they use the path kernel.
        """
        if not knocked_in:
            return 0.0
        return (
            self.direction_sign
            * -(self.notional / self.initial_price)
            * self.participation
            * max(self.k_loss - float(spot), 0.0)
        )

    def theta_step_events(self, pricing_env, time_bump: float, bumped_date: datetime) -> Tuple[str, ...]:
        """``BaseEquityProduct.theta_step_events`` on the DCN's dates: a monthly row observed in (t0, t1] is a
        ``"ko_observation"`` and / or a ``"coupon_observation"`` by its flags; a coupon, knock-out or loss-leg payment
        (``payment_dates``) there is a ``"payment"`` when the row that fixes it is observed at or after t0. The daily
        knock-in dates change state without cash and are not events."""
        def in_step(date: datetime) -> bool:
            return in_theta_step(pricing_env, time_bump, bumped_date, date=date)

        def live(date: datetime) -> bool:
            return observed_not_before_valuation(pricing_env, date=date)

        rows = self.schedule.monthly
        payments = self.payment_dates()
        labels = []
        for row, coupon_pay, ko_pay in zip(rows, payments.coupon_payment_dates, payments.ko_payment_dates):
            if in_step(row.observation_date) and row.is_ko_obs:
                labels.append("ko_observation")
            if in_step(row.observation_date) and row.is_coupon_obs:
                labels.append("coupon_observation")
            if live(row.observation_date) and (
                (row.is_coupon_obs and in_step(coupon_pay)) or (row.is_ko_obs and in_step(ko_pay))
            ):
                labels.append("payment")
        if live(rows[-1].observation_date) and in_step(payments.loss_payment_date):
            labels.append("payment")
        return ordered_step_events(labels)

    def payment_dates(self) -> DCNPaymentDates:
        """The payment date of every flow: the single timing source (C4).

        Without a ``settlement_convention`` these are the schedule rows'
        offset-derived ``coupon_payment_date`` / ``ko_payment_date`` and
        ``settlement_date``. With one, the convention REPLACES them: coupon
        and KO pay ``payment_date_by_convention`` from the row's observation
        date, the loss leg from the final observation date, rolled on the
        convention's own calendar, else the schedule's. Pricing-environment
        independent.

        Raises:
            ValidationError: A ``YEAR_FRACTION`` convention (no dates), or a
                convention date past the calendar's holiday coverage.
        """
        rows = self.schedule.monthly
        convention = self.settlement_convention
        if convention is None:
            return DCNPaymentDates(
                coupon_payment_dates=tuple(m.coupon_payment_date for m in rows),
                ko_payment_dates=tuple(m.ko_payment_date for m in rows),
                loss_payment_date=self.settlement_date,
            )
        _refuse_year_fraction(convention)
        calendar = (
            convention.calendar
            if convention.calendar is not None
            else self.schedule.calendar
        )
        by_observation = tuple(
            payment_date_by_convention(convention, m.observation_date, calendar)
            for m in rows
        )
        loss = payment_date_by_convention(
            convention, rows[-1].observation_date, calendar
        )
        _assert_calendar_coverage(calendar, max(*by_observation, loss))
        return DCNPaymentDates(
            coupon_payment_dates=by_observation,
            ko_payment_dates=by_observation,
            loss_payment_date=loss,
        )

    def with_event_times(self, event_times: DCNEventTimes) -> "DCNOption":
        """A copy placed on ``event_times`` instead of the environment's date axis (``DCNEventTimes``, opt-in).

        Raises:
            ValidationError: a count that does not match the schedule, a non-finite time, or a date placed before
                the valuation instant.
        """
        from copy import deepcopy

        if not isinstance(event_times, DCNEventTimes):
            raise ValidationError(f"event_times must be DCNEventTimes, got {type(event_times).__name__}")
        s = self.schedule
        counts = (("daily-KI date", len(event_times.ki_times), len(s.daily_ki_dates)),
                  ("monthly coupon payment", len(event_times.coupon_payment_times), len(s.monthly)),
                  ("monthly KO payment", len(event_times.ko_payment_times), len(s.monthly)))
        for what, got, want in counts:
            if got != want:
                raise ValidationError(f"event_times carries {got} {what} times for {want} in the schedule")
        times = event_times.aligned()
        if not all(is_valid_number(t) for t in times):
            raise ValidationError("event_times must be finite")
        if any(float(t) < 0.0 for t in times):
            raise ValidationError("event_times place a DCN date before the valuation instant")
        twin = deepcopy(self)
        twin.event_times = DCNEventTimes(tuple(float(t) for t in event_times.ki_times),
                                         tuple(float(t) for t in event_times.coupon_payment_times),
                                         tuple(float(t) for t in event_times.ko_payment_times),
                                         float(event_times.loss_payment_time))
        return twin

    def validate(self) -> None:
        if (
            self.settlement_convention is not None
            and not isinstance(self.settlement_convention, SettlementConvention)
        ):
            raise ValidationError(
                "settlement_convention must be SettlementConvention or None"
            )
        if self.settlement_convention is not None:
            _refuse_year_fraction(self.settlement_convention)
        validate_positive(self.notional, "notional")
        validate_positive(self.initial_price, "initial_price")
        validate_positive(self.participation, "participation")
        validate_positive(self.ki_put_strike_ratio, "ki_put_strike_ratio")
        for name in ("coupon_barrier_ratio", "ko_barrier_ratio",
                     "ki_barrier_ratio"):
            validate_positive(getattr(self, name), name)
        if self.coupon_rate < 0 or self.ko_coupon_rate < 0:
            raise ValidationError("coupon rates must be >= 0")
        if self.coupon_counted_days <= 0 or self.coupon_days_denom <= 0:
            raise ValidationError("accrual day counts must be positive")
        if not (self.ki_barrier_ratio < self.coupon_barrier_ratio
                and self.ki_barrier_ratio < self.ko_barrier_ratio):
            raise ValidationError(
                "ki_barrier_ratio must be strictly below both the coupon "
                "and KO barrier ratios"
            )
        if not isinstance(self.direction, DCNDirection):
            raise ValidationError(f"invalid direction: {self.direction!r}")
        last_obs = self.schedule.monthly[-1].observation_date
        if self.settlement_date < last_obs:
            raise ValidationError(
                "loss-leg settlement_date before final observation date"
            )


def _refuse_year_fraction(convention: SettlementConvention) -> None:
    """A dated-only DCN (and its date ledger) needs payment DATES (W15, A2)."""
    if convention.lag_unit is SettlementLagUnit.YEAR_FRACTION:
        raise ValidationError(
            "DCN settlement_convention with a YEAR_FRACTION lag is not "
            "supported: a DCN pays on dates (use BUSINESS_DAYS or "
            "CALENDAR_DAYS)"
        )
