"""Multi-day cash-leg booking (spec 2026-10-23 portfolio-trade-value D11–D14).

A position's cash legs carry year fractions measured from the contract's clock origin (its ``initial_date``, else
the run's start date; the same origin point-in-time valuation rolls from, ``legs_seen_from``). Each run day ``d`` the
book rolls the ORIGINAL legs by ``τ_d = whole days / 365`` from that anchor (the frame lifecycle trackers, the float
roller and the ledger already use; no accumulated drift) and pays, once and at nominal, every flow the shared
landing predicate (:func:`quantark.cashleg.base.roll_payment_time`) says is no longer ahead.

While the position lives only flows that need no termination outcome pay: a ``DeterministicLeg`` amount and an
``AccrualLeg`` period paid on its own schedule (the note being alive, every past survival reference survived).
On termination every unpaid flow becomes a fixed receivable by an explicit rule per leg (:class:`RealizedOutcome`),
revalued each day until it pays. The rules are not ``leg.value`` on a degenerate distribution, where survival is 1
before the valuation instant; ahead of it they agree with ``leg.value`` on a complete probability-1 distribution,
whose survival also steps at the knock-out observation, for periods ending by the maturity determination.

Cases with no specified realized rule raise ``CapabilityError`` rather than guess (spec C6): a ``FixedPayoffLeg``
on knock-in, a ``NOTIONAL_MINUS_PAYOFF`` or ``COUPON``-basis ``AutocallableCashLeg``, an ``AT_KO`` accrual.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from datetime import date as _date
from datetime import datetime, timedelta
from enum import Enum
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from quantark.cashleg.accrual_leg import AccrualLeg, KOBehavior, PaymentConvention, SurvivalBasis
from quantark.cashleg.autocallable_leg import AccrualBasis, AutocallableCashLeg, PvFormula
from quantark.cashleg.base import CashLeg, roll_payment_time
from quantark.cashleg.base_amount import BaseAmountMode
from quantark.cashleg.deterministic_leg import DeterministicLeg
from quantark.cashleg.event_distribution import EventType, SurvivalAnchor
from quantark.cashleg.fixed_payoff_leg import FixedPayoffLeg, PaymentTrigger
from quantark.cashleg.leg_schedule import LegSchedule
from quantark.util.calendar import BusinessDayConvention, DayCountConvention
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import Tolerance, almost_equal, is_zero

DAYS_PER_YEAR = 365.0

#: (leg_id, flow index) — one flow of one leg
FlowKey = Tuple[str, int]
#: (key, signed nominal amount, payment time in the run frame)
Flow = Tuple[FlowKey, float, float]


def _day(value) -> _date:
    return value.date() if isinstance(value, datetime) or hasattr(value, "date") else value


def run_time(anchor, date) -> float:
    """Run-frame time of ``date``: whole days from ``anchor`` over 365 (time of day ignored)."""
    return (_day(date) - _day(anchor)).days / DAYS_PER_YEAR


class LegClock(Enum):
    """The origin a position's cash-leg times are measured from (user decision 2026-10-24).

    ``CONTRACT``: the contract's clock origin (``lifecycle_clock_origin``: the product's ``initial_date`` when set,
    else the valuation date); point-in-time valuation rolls the legs to the valuation date. ``VALUATION``: the
    valuation date itself — legs a multi-day run has already rolled to the day it values them.

    Both are calendar days / 365. ``ENVIRONMENT``: from the valuation date on the pricing environment's own clock,
    where the times of a dated note's observations sit (``legs_on_environment_clock``; the same numbers on a
    days / 365 environment valued at midnight). A multi-day run refuses it.
    """

    CONTRACT = "contract"
    VALUATION = "valuation"
    ENVIRONMENT = "environment"


def legs_seen_from(legs: Sequence[CashLeg], anchor, date) -> Tuple[CashLeg, ...]:
    """Legs whose times run from ``anchor``, seen on ``date`` before that day's close: rolled by
    ``τ = max(0, run_time(anchor, date))``, a flow paid strictly before ``date`` dropped (history), a flow due on
    ``date`` kept at 0. A ``date`` on or before ``anchor`` returns the legs themselves (the multi-day books' run-start
    roll and point-in-time valuation share this one function)."""
    tau = max(0.0, run_time(anchor, date))
    if tau == 0.0:
        return tuple(legs)
    rolled = (leg.time_shift(tau, keep_landing=True) for leg in legs)
    return tuple(leg for leg in rolled if leg is not None)


#: day counts on which a date's time is whole days / 365, the clock leg times are booked on
_BOOKING_DAY_COUNTS = (DayCountConvention.CALENDAR_DAYS, DayCountConvention.ACT_365)


def _knock_out_decided_today(product, pricing_env) -> bool:
    """Whether ``product`` has knock-out records dated today and counts all of them as past.

    The note's own rule (``active_record_indices``): a record dated before the valuation instant is past, one later
    today is still ahead. Theta keeps an observation landing on its bumped date by moving the record to that instant,
    so it is ahead here too. Phoenix coupons are observed on the knock-out records; a knock-out-reset note has two
    schedules. A product without such records (a DCN counts whole dates) decides nothing.
    """
    from quantark.asset.equity.product.option.observation_schedule import active_record_indices

    today, decided = _day(pricing_env.valuation_date), False
    for name in ("barrier_config", "post_barrier_config"):
        schedule = getattr(getattr(product, name, None), "ko_observation_schedule", None)
        if schedule is None:
            continue
        ahead = set(active_record_indices(schedule, pricing_env))
        for index, record in enumerate(schedule.records):
            if record.observation_date is not None and _day(record.observation_date) == today:
                if index in ahead:
                    return False
                decided = True
    return decided


def legs_on_environment_clock(legs: Sequence[CashLeg], product, pricing_env) -> Tuple[CashLeg, ...]:
    """Legs whose times are calendar days / 365 from the valuation date, placed where ``pricing_env`` puts those dates
    for the dated ``product`` (``note_times``, its observations' own rule), so a period start, end or payment keeps its
    side of every observation. Amounts and accrual fractions stay as booked. A time between two days is placed
    linearly between them. Each placed leg keeps the one it came from (``CashLeg.placed_from``), so a later day can
    place it again: inside the day today and tomorrow are both at 0, and a placed time no longer tells them apart.

    On a ``BUSINESS_DAYS`` clock a holiday has the time of a business day, which may be an observation's. The survival
    of a period that starts or ends on a holiday is therefore read halfway between the business days around it.

    An ``AutocallableCashLeg`` follows its note on an observation day: when the note counts today's knock-out as past
    (``_knock_out_decided_today``), the leg's entry for today goes too, so both value the same outcomes.

    The legs themselves are returned when the clocks are the same: days / 365, valued at midnight.
    """
    from quantark.asset.clock import note_times

    now = pricing_env.valuation_date
    today = datetime(now.year, now.month, now.day)
    if pricing_env.day_count_convention in _BOOKING_DAY_COUNTS and now == today:
        return tuple(legs)
    calendar = pricing_env.calendar
    trading = pricing_env.day_count_convention is DayCountConvention.BUSINESS_DAYS

    def times_of(days: List[datetime]) -> np.ndarray:
        return note_times(product, pricing_env, days)

    def references_of(days: List[datetime]) -> np.ndarray:
        if not trading:
            return times_of(days)
        before, after = (times_of([calendar.adjust_date(day, to) for day in days])
                         for to in (BusinessDayConvention.PRECEDING, BusinessDayConvention.FOLLOWING))
        return 0.5 * (before + after)

    def placed(times: np.ndarray, sit) -> np.ndarray:
        days = np.asarray(times, dtype=float) * DAYS_PER_YEAR
        whole = np.round(days)
        on_a_day = np.abs(days - whole) <= Tolerance.PROBABILITY
        whole = np.where(on_a_day, whole, np.floor(days))
        dates = [today + timedelta(days=int(d)) for d in whole]
        before = sit(dates)
        if np.all(on_a_day):
            return before
        after = sit([d + timedelta(days=1) for d in dates])
        return np.where(on_a_day, before, before + (days - whole) * (after - before))

    decided = _knock_out_decided_today(product, pricing_env)
    moved = []
    for leg in legs:
        ahead = leg.without_observations_at_zero() if decided and isinstance(leg, AutocallableCashLeg) else leg
        there = copy(ahead.with_times(lambda times: placed(times, times_of), lambda times: placed(times, references_of)))
        object.__setattr__(there, "placed_from", (leg, today))
        moved.append(there)
    return tuple(moved)


def contract_legs(legs: Sequence[CashLeg], clock: "LegClock", origin, date) -> Tuple[CashLeg, ...]:
    """Legs booked on ``clock`` as seen on ``date``, with their times counted from ``origin`` (a run's frame).

    Raises:
        CapabilityError: ``ENVIRONMENT`` legs, whose times are not calendar dates a run can book flows on.
    """
    if clock is LegClock.CONTRACT:
        return tuple(legs)
    if clock is LegClock.ENVIRONMENT:
        from quantark.execution.errors import CapabilityError

        raise CapabilityError("a multi-day run books cash-leg flows on their dates: give leg times in days / 365 "
                              "(LegClock.CONTRACT or VALUATION), not on the environment's clock")
    age = run_time(origin, date)
    return tuple(legs) if is_zero(age) else tuple(leg.with_times(lambda t: np.asarray(t, dtype=float) + age)
                                                  for leg in legs)


class OutcomeKind(Enum):
    """How the position ended."""

    KO = "ko"
    MATURITY = "maturity"
    #: a knock-in-termination snowball's knock-in ended the note (spec 2026-12-10 N1)
    KI_TERMINATION = "ki_termination"


@dataclass(frozen=True)
class RealizedOutcome:
    """The realized termination of a position, times in the run frame.

    ``event_time`` is the deciding observation (KO) and ``settlement_time`` its payment; ``maturity_settlement_time``
    is the contractual maturity settlement (where ``AT_MATURITY`` accruals and maturity-triggered payoffs pay).
    """

    kind: OutcomeKind
    event_time: float
    settlement_time: float
    maturity_settlement_time: float
    knocked_in: bool = False

    @classmethod
    def ko(cls, event_time: float, settlement_time: float, *, maturity_settlement_time: float) -> "RealizedOutcome":
        """Knocked out at the observation ``event_time``, its redemption paid at ``settlement_time``."""
        return cls(OutcomeKind.KO, float(event_time), float(settlement_time), float(maturity_settlement_time))

    @classmethod
    def maturity(cls, knocked_in: bool, settlement_time: float) -> "RealizedOutcome":
        """Reached maturity (knocked in or not), settled at ``settlement_time``."""
        t = float(settlement_time)
        return cls(OutcomeKind.MATURITY, t, t, t, bool(knocked_in))

    @classmethod
    def ki_termination(
        cls, event_time: float, settlement_time: float, *, maturity_settlement_time: float
    ) -> "RealizedOutcome":
        """A knock-in-termination snowball knocked in at the observation ``event_time`` and ended there, its knock-in
        settlement paid at ``settlement_time`` (spec 2026-12-10 D7/D9). It is the note's knocked-in settlement, so a
        leg reading the knocked-in branch settles with it (``knocked_in`` True)."""
        return cls(OutcomeKind.KI_TERMINATION, float(event_time), float(settlement_time),
                   float(maturity_settlement_time), True)


@dataclass(frozen=True)
class LegBookDay:
    """One run day: leg cash paid that day, the receivables' PV, and the live (rolled) legs."""

    paid_cash: float
    receivable_pv: float
    live_legs: Tuple[CashLeg, ...]


_SUPPORTED = (DeterministicLeg, AccrualLeg, FixedPayoffLeg, AutocallableCashLeg)


def _refusal(leg: CashLeg) -> Optional[str]:
    if type(leg) not in _SUPPORTED:
        return f"{type(leg).__name__} has no multi-day booking rule"
    if isinstance(leg, FixedPayoffLeg) and leg.trigger is PaymentTrigger.AT_KI:
        return "a FixedPayoffLeg on knock-in has no realized payment rule"
    if isinstance(leg, AutocallableCashLeg):
        if leg.pv_formula is not PvFormula.NORMAL:
            return "a NOTIONAL_MINUS_PAYOFF AutocallableCashLeg has no realized settlement rule for its notional"
        if leg.accrual_basis is not AccrualBasis.KO_MATURITY:
            return "a COUPON-basis AutocallableCashLeg reads realized coupon events the book does not track"
    if isinstance(leg, AccrualLeg) and leg.payment_convention is PaymentConvention.AT_KO:
        return "an AT_KO AccrualLeg has no specified realized payment time"
    if (isinstance(leg, AccrualLeg) and leg.payment_convention is PaymentConvention.AT_PERIOD_END
            and leg.ko_behavior is KOBehavior.TRUNCATE_AT_KO):
        s = leg.schedule
        refs = s.period_starts if leg.survival_basis is SurvivalBasis.ENTER_PERIOD else s.period_ends
        early = [i for i, (t, r) in enumerate(zip(s.payment_times, refs))
                 if float(t) < float(r) and not is_zero(float(t) - float(r))]
        if early:
            return (f"periods {early} pay before their survival reference; a later knock-out could not "
                    "reverse cash already paid")
    return None


def _pays_only_at_termination(leg: CashLeg) -> bool:
    if isinstance(leg, AccrualLeg):
        return leg.payment_convention is PaymentConvention.AT_MATURITY
    return isinstance(leg, (FixedPayoffLeg, AutocallableCashLeg))


def _snap_leg(leg: CashLeg, snap: Callable[[float], float]) -> CashLeg:
    """The leg with its own times snapped (the tracker's rule), amounts unchanged."""
    if isinstance(leg, DeterministicLeg):
        return replace(leg, payment_time=snap(leg.payment_time))
    if isinstance(leg, AccrualLeg):
        s = leg.schedule
        fractions = None if s.has_period_dates() else tuple(float(f) for f in leg.accrual_fractions())
        schedule = LegSchedule(
            period_starts=np.array([snap(float(t)) for t in s.period_starts]),
            period_ends=np.array([snap(float(t)) for t in s.period_ends]),
            payment_times=np.array([snap(float(t)) for t in s.payment_times]),
            period_start_dates=s.period_start_dates,
            period_end_dates=s.period_end_dates,
            payment_dates=s.payment_dates,
        )
        return replace(leg, schedule=schedule, fixed_fractions=fractions)
    if isinstance(leg, AutocallableCashLeg):
        return replace(
            leg,
            observation_schedule=tuple(snap(float(t)) for t in leg.observation_schedule),
            settlement_schedule=tuple(snap(float(t)) for t in leg.settlement_schedule),
            terminal_settlement_time=snap(float(leg.terminal_settlement_time)),
        )
    return leg


def _accrual_amounts(leg: AccrualLeg, unit_notional: float) -> np.ndarray:
    return leg.sign() * float(leg.rate) * float(leg.base.resolve(unit_notional)) * leg.accrual_fractions()


def _live_flows(leg: CashLeg, unit_notional: float) -> List[Tuple[int, float, float]]:
    """Flows payable while the position lives: ``(index, amount, payment time)``."""
    if isinstance(leg, DeterministicLeg):
        return [(0, leg.sign() * float(leg.amount), float(leg.payment_time))]
    if isinstance(leg, AccrualLeg) and leg.payment_convention is PaymentConvention.AT_PERIOD_END:
        amounts = _accrual_amounts(leg, unit_notional)
        return [(i, float(a), float(t)) for i, (a, t) in enumerate(zip(amounts, leg.schedule.payment_times))]
    return []


def _survives_ko(ref: float, outcome: "RealizedOutcome", *, paid_anchor: bool, entering: bool) -> bool:
    """Whether an accrual period whose survival reference is ``ref`` pays on a knock-out path.

    ``DETERMINATION`` (spec D29): the engine prices survival after the observation, so a reference ON the KO date
    did not survive. ``PAYMENT`` (spec D32): the note is alive until the knock-out's payment (``settlement_time``) and
    gone after it -- a period ending on or before the payment completes; a period starting at the payment does not
    enter."""
    if not paid_anchor:
        return ref < outcome.event_time and not is_zero(ref - outcome.event_time)
    on_payment = is_zero(ref - outcome.settlement_time)
    if entering:
        return ref < outcome.settlement_time and not on_payment
    return ref < outcome.settlement_time or on_payment


def _termination_flows(leg: CashLeg, outcome: RealizedOutcome, unit_notional: float) -> List[Tuple[int, float, float]]:
    """Every flow of ``leg`` under ``outcome``: ``(index, amount, payment time)``; flows that do not pay omitted."""
    ko = outcome.kind is OutcomeKind.KO
    # a knock-in termination ends the note early: truncating accruals stop there and its knocked-in settlement pays
    # at the termination's own settlement (spec 2026-12-10 N1)
    ended_at_ki = outcome.kind is OutcomeKind.KI_TERMINATION
    if isinstance(leg, DeterministicLeg):
        return _live_flows(leg, unit_notional)
    if isinstance(leg, AccrualLeg):
        s = leg.schedule
        refs = s.period_starts if leg.survival_basis is SurvivalBasis.ENTER_PERIOD else s.period_ends
        truncate = (ko or ended_at_ki) and leg.ko_behavior is KOBehavior.TRUNCATE_AT_KO
        flows = []
        paid_anchor = leg.survival_until is SurvivalAnchor.PAYMENT
        entering = leg.survival_basis is SurvivalBasis.ENTER_PERIOD
        for i, amount in enumerate(_accrual_amounts(leg, unit_notional)):
            # a knock-in termination leaves at its record as a knock-out does: the engines' observation tables drop
            # its mass at the record (the event route's survival, spec 2026-12-10 CP1)
            if truncate and not _survives_ko(float(refs[i]), outcome, paid_anchor=paid_anchor, entering=entering):
                continue
            pay = (outcome.maturity_settlement_time if leg.payment_convention is PaymentConvention.AT_MATURITY
                   else float(s.payment_times[i]))
            flows.append((i, float(amount), pay))
        return flows
    if isinstance(leg, FixedPayoffLeg):
        offset = float(leg.payment_offset_days) / DAYS_PER_YEAR
        amount = leg.sign() * float(leg.amount)
        if leg.trigger is PaymentTrigger.AT_KO:
            return [(0, amount, outcome.settlement_time + offset)] if ko else []
        if ko:
            return []
        wanted = {
            PaymentTrigger.AT_MATURITY_NO_KO: not outcome.knocked_in,
            PaymentTrigger.AT_MATURITY_WITH_KI: outcome.knocked_in,
            PaymentTrigger.AT_MATURITY_ANY: True,
        }[leg.trigger]
        pay = outcome.settlement_time if ended_at_ki else outcome.maturity_settlement_time
        return [(0, amount, pay + offset)] if wanted else []
    if isinstance(leg, AutocallableCashLeg):
        scale = leg.sign() * float(leg.notional) * float(leg.rate)
        if ko:
            obs = np.asarray(leg.observation_schedule, dtype=float)
            if obs.size == 0:
                return []
            k = int(np.argmin(np.abs(obs - outcome.event_time)))
            if abs(float(obs[k]) - outcome.event_time) > 0.5 / DAYS_PER_YEAR:
                from quantark.execution.errors import CapabilityError

                raise CapabilityError(
                    f"AutocallableCashLeg {leg.leg_id}: the knock-out at t={outcome.event_time:.6f} is not one of "
                    "its observations; align the leg to the note's schedule"
                )
            return [(k, scale * float(leg.accrual_factors[k]), float(leg.settlement_schedule[k]))]
        bucket = EventType.MATURITY_WITH_KI if outcome.knocked_in else EventType.MATURITY_NO_KO
        if bucket not in leg.terminal_events:
            return []
        # the knocked-in branch of a knock-in termination settles with the note, at its own settlement (the event
        # route's per-record MATURITY_WITH_KI rows)
        pay = outcome.settlement_time if ended_at_ki else float(leg.terminal_settlement_time)
        return [(len(leg.observation_schedule), scale * float(leg.terminal_accrual_factor), pay)]
    raise ValidationError(f"no termination rule for {type(leg).__name__}")


def refuse_floating_notional(legs: Sequence[CashLeg], product) -> None:
    """Refuse fraction-based accruals on a product whose notional floats with spot (spec C6, final review).

    The book resolves a leg's amounts against the unit notional once, at registration; the trade value resolves
    it on every valuation. They agree unless the notional comes from spot (no positive ``initial_price``) and an
    ``AccrualLeg`` scales with it.
    """
    from quantark.execution.errors import CapabilityError

    initial = getattr(product, "initial_price", None)
    if initial is not None and float(initial) > 0.0:
        return
    for leg in legs:
        if isinstance(leg, AccrualLeg) and leg.base.mode is not BaseAmountMode.ABSOLUTE:
            raise CapabilityError(
                f"multi-day cash-leg booking: AccrualLeg {leg.leg_id} scales with the position notional, which "
                f"this {type(product).__name__} takes from spot (no initial_price); booked and valued amounts "
                "would diverge - give the product an initial_price or the leg an ABSOLUTE base"
            )


class LegCashBook:
    """One position's cash legs through a multi-day run (spec 2026-10-23 D12).

    Args:
        legs: The position's cash legs, times in years from ``anchor_date``.
        unit_notional: The position's per-unit notional that fraction-based amounts resolve against.
        anchor_date: The legs' time origin: the contract's own clock origin (its ``initial_date`` when set, the
            lifecycle tracker's origin), else the run's start date (user ruling 2026-10-23).
        snap: The lifecycle tracker's time snap for a tracked position (D14), applied to every leg time.
        terminable: False for a position no lifecycle tracker ends; legs that pay only at termination are
            then refused.
        run_start: The run's start date when it is later than ``anchor_date`` (a trade replayed mid-life): flows
            paid strictly before it are history — neither booked nor valued; the run sees every later flow's
            time to payment from the run start.

    Raises:
        CapabilityError: A leg with no specified realized rule, or a termination-paying leg on a
            non-terminable position.
    """

    def __init__(
        self,
        legs: Sequence[CashLeg],
        unit_notional: float,
        anchor_date,
        *,
        snap: Optional[Callable[[float], float]] = None,
        terminable: bool = True,
        run_start=None,
    ):
        from quantark.execution.errors import CapabilityError

        for leg in legs:
            reason = _refusal(leg)
            if reason is None and not terminable and _pays_only_at_termination(leg):
                reason = (f"{type(leg).__name__} pays only when the note ends, and no lifecycle tracker ends "
                          "this position")
            if reason is not None:
                raise CapabilityError(f"multi-day cash-leg booking: {reason} (leg {leg.leg_id})")
        ids = [leg.leg_id for leg in legs]
        if len(set(ids)) != len(ids):
            raise ValidationError(f"cash-leg book: legs must have distinct leg_id values, got {ids}")
        self.legs: Tuple[CashLeg, ...] = tuple(_snap_leg(leg, snap) if snap else leg for leg in legs)
        self.unit_notional = float(unit_notional)
        self.anchor_date = anchor_date
        self.terminated = False
        #: the flows paid by the last ``roll`` / ``terminate`` call
        self.paid_today: List[Tuple[FlowKey, float]] = []
        self._paid: set = set()
        self._receivables: List[Flow] = []
        self._tau: Optional[float] = None
        #: flows paid before the run started (history: never booked)
        self.history: List[Tuple[FlowKey, float]] = []
        self.run_start_time = 0.0 if run_start is None else max(0.0, run_time(anchor_date, run_start))
        self._run_start = run_start
        if self.run_start_time > 0.0:
            for leg in self.legs:
                for i, amount, t in _live_flows(leg, self.unit_notional):
                    if roll_payment_time(t, self.run_start_time, keep_landing=True) is None:   # strictly before
                        self._paid.add((leg.leg_id, i))
                        self.history.append(((leg.leg_id, i), amount))

    @property
    def unpaid_receivables(self) -> float:
        """Nominal of the termination receivables not paid yet (0 before termination)."""
        return float(sum(a for key, a, _t in self._receivables if key not in self._paid))

    @property
    def settled(self) -> bool:
        """True once the position has ended and every termination receivable has paid."""
        return self.terminated and all(key in self._paid for key, _a, _t in self._receivables)

    def legs_at_run_start(self) -> Tuple[CashLeg, ...]:
        """The legs as the run's first (pre-close) valuation sees them: rolled to the run start, a flow due that
        day kept at 0 (it pays on the run's first close)."""
        if self.run_start_time == 0.0:
            rolled = (leg.time_shift(0.0, keep_landing=True) for leg in self.legs)
            return tuple(leg for leg in rolled if leg is not None)
        return legs_seen_from(self.legs, self.anchor_date, self._run_start)

    def _advance(self, date) -> float:
        tau = run_time(self.anchor_date, date)
        if self._tau is not None and tau < self._tau:
            raise ValidationError(f"cash-leg book cannot go back in time (τ {tau} after {self._tau})")
        self._tau = tau
        self.paid_today = []
        return tau

    def _pay(self, flows: Iterable[Flow], tau: float) -> float:
        paid = 0.0
        for key, amount, t in flows:
            if key not in self._paid and roll_payment_time(t, tau) is None:
                self._paid.add(key)
                self.paid_today.append((key, amount))
                paid += amount
        return paid

    def _receivable_pv(self, env, tau: float) -> float:
        return float(sum(a * env.get_discount_factor(t - tau)
                         for key, a, t in self._receivables if key not in self._paid))

    def roll(self, date, env) -> LegBookDay:
        """Advance to ``date``: pay the flows now due; the live legs rolled to it (none once terminated)."""
        tau = self._advance(date)
        if self.terminated:
            paid = self._pay(self._receivables, tau)
            return LegBookDay(paid, self._receivable_pv(env, tau), ())
        live = [((leg.leg_id, i), a, t) for leg in self.legs for i, a, t in _live_flows(leg, self.unit_notional)]
        paid = self._pay(live, tau)
        rolled = (leg.time_shift(tau) for leg in self.legs)
        return LegBookDay(paid, 0.0, tuple(leg for leg in rolled if leg is not None))

    def termination_flows(self, outcome: RealizedOutcome) -> List[Flow]:
        """The unpaid flows ``outcome`` makes payable, in the run frame (zero amounts omitted)."""
        flows = []
        for leg in self.legs:
            for i, amount, t in _termination_flows(leg, outcome, self.unit_notional):
                key = (leg.leg_id, i)
                if key not in self._paid and not almost_equal(amount, 0.0, tol=0.0):
                    flows.append((key, amount, t))
        return flows

    def terminate(self, outcome: RealizedOutcome, date, env) -> LegBookDay:
        """The position ended on ``date``: every unpaid flow becomes a receivable under ``outcome``; those already
        due pay today. Called instead of ``roll`` on that day, so a flow due today is decided once, by the outcome."""
        if self.terminated:
            raise ValidationError("cash-leg book already terminated")
        tau = self._advance(date)
        self._receivables = self.termination_flows(outcome)
        self.terminated = True
        paid = self._pay(self._receivables, tau)
        return LegBookDay(paid, self._receivable_pv(env, tau), ())
