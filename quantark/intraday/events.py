"""Contract events as timezone-aware instants.

The ORIGINAL product's own resolvers produce the contractual cash table
(Snowball/Phoenix: ``resolve_ko_observations``/``resolve_ki_observations`` on an
environment anchored at ``initial_date``, so nothing is filtered and every cash
amount uses the contract's day count). This module only attaches instants:
date-only records -> exchange close (or the contract's fixing time), explicit
``observation_timestamp`` -> as given, float schedules -> origin + tau.
Ordering is by instant (UTC) then kind priority — never by a float tolerance.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, time, timedelta
from enum import Enum
from typing import List, Optional, Tuple

from quantark.asset.equity.engine.settlement_support import (first_schedule_settlement, first_schedule_terminal_timing,
                                                              resolve_terminal_timing)
from quantark.intraday.session import TradingSessionCalendar
from quantark.intraday.timestamp import add_year_fraction, require_aware, to_utc
from quantark.priceenv import PricingEnvironment
from quantark.util.enum.option_enums import ObservationType
from quantark.util.exceptions import ValidationError


class EventKind(Enum):
    KO = "ko"
    KI = "ki"
    COUPON = "coupon"
    TERMINAL = "terminal"


#: Determination order of events sharing one instant.
KIND_PRIORITY = {EventKind.KI: 0, EventKind.KO: 1, EventKind.COUPON: 2, EventKind.TERMINAL: 3}


class EventPhase(Enum):
    """Whether an event exactly at the valuation instant is still undetermined (BEFORE) or history (AFTER)."""

    BEFORE = "before"
    AFTER = "after"

    @classmethod
    def parse(cls, value) -> "EventPhase":
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value))
        except ValueError:
            raise ValidationError("event_phase must be 'before' or 'after'") from None


@dataclass(frozen=True)
class ContractEvent:
    """One contractual determination: when, when paid, at which level, for how much cash."""

    event_id: str
    kind: EventKind
    index: int                    # position in the ORIGINAL schedule of that kind (KO index doubles as the Phoenix coupon index)
    timestamp: datetime           # aware determination instant
    payment_timestamp: datetime   # aware payment instant
    barrier: Optional[float]
    cash: Optional[float]         # contractual cash if determined in the money (KO redemption, coupon); None for KI/terminal
    date_only: bool               # resolved from a date by convention (True) or from an explicit timestamp (False)
    regime: str = ""              # KO-reset KO events: "pre" (before KI) or "post" (after KI); empty otherwise

    @staticmethod
    def make(kind, index, timestamp, payment_timestamp, barrier, cash, date_only, regime: str = "") -> "ContractEvent":
        require_aware(timestamp, "event timestamp")
        require_aware(payment_timestamp, "payment timestamp")
        if to_utc(payment_timestamp) < to_utc(timestamp):
            raise ValidationError(f"{kind.value}[{index}] pays before it is determined")
        label = f"{kind.value}_{regime}" if regime else kind.value
        return ContractEvent(f"{label}[{index}]@{timestamp.isoformat()}", kind, int(index), timestamp,
                             payment_timestamp, None if barrier is None else float(barrier),
                             None if cash is None else float(cash), bool(date_only), regime)


def monitoring_of(timeline: "ContractTimeline") -> str:
    """Which capability-matrix monitoring column this contract falls in.

    Lives here rather than in the service because the capability matrix and the
    offline studies read it too: discrete and continuous monitoring are different
    contracts, and a route's support for one says nothing about the other.
    """
    if timeline.continuous_ki_barrier is not None or timeline.continuous_barrier is not None:
        return "continuous"
    if all(e.kind is EventKind.TERMINAL for e in timeline.events):
        return "terminal"
    return "discrete"


def _order_key(e: ContractEvent):
    return (to_utc(e.timestamp), KIND_PRIORITY[e.kind], e.index)


@dataclass(frozen=True)
class ContinuousBarrier:
    """A single barrier monitored continuously (barrier options, one-touch / no-touch).

    ``hit_cash`` is what a hit fixes: the rebate of a knock-out or one-touch,
    0.0 for a no-touch, None for a knock-in (which switches to the vanilla).
    ``rebate`` is the never-hit amount of a knock-in paid at expiry.
    """

    level: float
    is_up: bool
    is_knock_out: bool
    pays_at_hit: bool
    rebate: float
    hit_cash: Optional[float]


@dataclass(frozen=True)
class ContractTimeline:
    """Every remaining-or-past event of one contract, ordered by (instant, kind priority)."""

    events: Tuple[ContractEvent, ...]
    initial_timestamp: Optional[datetime]
    contractual_tenor: float                # years, the ORIGINAL product's contract tenor
    continuous_ki_barrier: Optional[float]  # set when the product monitors KI continuously
    schedule_origin: Optional[datetime]     # for float-time products
    continuous_barrier: Optional[ContinuousBarrier] = None
    # KO-reset: the payment instant of a note that ends with its first schedule when an explicit payment governs it
    # (spec D33: the product's settlement date; ``first_schedule_settlement``), else None. The float-time twin carries
    # it as ``first_schedule_settlement_time`` (spec D34).
    first_schedule_payment: Optional[datetime] = None

    def __post_init__(self):
        object.__setattr__(self, "events", tuple(sorted(self.events, key=_order_key)))
        if sum(1 for e in self.events if e.kind is EventKind.TERMINAL) != 1:
            raise ValidationError("a contract timeline needs exactly one terminal event")
        ids = [e.event_id for e in self.events]
        if len(set(ids)) != len(ids):
            raise ValidationError("duplicate contract events at one instant of one kind")

    def terminal(self) -> ContractEvent:
        return next(e for e in self.events if e.kind is EventKind.TERMINAL)

    def due(self, ts: datetime, phase: EventPhase) -> Tuple[ContractEvent, ...]:
        """Events determined by ``ts``: strictly earlier, or exactly at ``ts`` under AFTER."""
        key = to_utc(ts, "ts")
        return tuple(e for e in self.events
                     if to_utc(e.timestamp) < key or (to_utc(e.timestamp) == key and phase is EventPhase.AFTER))

    def remaining(self, ts: datetime, phase: EventPhase) -> Tuple[ContractEvent, ...]:
        """Events still undetermined at ``ts``: strictly later, or exactly at ``ts`` under BEFORE."""
        key = to_utc(ts, "ts")
        return tuple(e for e in self.events
                     if to_utc(e.timestamp) > key or (to_utc(e.timestamp) == key and phase is EventPhase.BEFORE))

    def at(self, ts: datetime) -> Tuple[ContractEvent, ...]:
        key = to_utc(ts, "ts")
        return tuple(e for e in self.events if to_utc(e.timestamp) == key)

    def by_id(self, event_id: str) -> ContractEvent:
        for e in self.events:
            if e.event_id == event_id:
                return e
        raise ValidationError(f"unknown event id {event_id!r}")


# ---------------------------------------------------------------------------
def _schedule_env(product, template_env: PricingEnvironment) -> PricingEnvironment:
    """Naive environment anchored at the contract's inception (dates) or as-is (floats).

    Only the product's own resolvers read it, to produce the contractual cash
    table; nothing from the template's market enters the timeline. Without an
    ``initial_date`` the anchor must still precede every contract date (a
    same-day date-only expiry is midnight, before any intraday valuation).
    """
    initial = getattr(product, "initial_date", None)
    if initial is not None:
        anchor = initial
    else:
        dates = _contract_dates(product)
        if dates and hasattr(product, "barrier_config"):
            raise ValidationError("dated autocallables need initial_date in intraday mode: it anchors the "
                                  "contractual accrual, which must not move with the valuation timestamp")
        anchor = min(dates) - timedelta(days=1) if dates else template_env.valuation_date.replace(tzinfo=None)
    return PricingEnvironment(rate_curve=template_env.rate_curve, valuation_date=anchor,
                              spot_quote=template_env.spot_quote, vol_surface=template_env.vol_surface,
                              div_yield=template_env.div_yield)


def _contract_dates(product) -> List[datetime]:
    dates = [getattr(product, name, None) for name in ("exercise_date", "maturity_date", "settlement_date")]
    bc = getattr(product, "barrier_config", None)
    schedules = [getattr(bc, name, None) for name in ("ko_observation_schedule", "ki_observation_schedule")]
    schedules.append(getattr(product, "observation_schedule", None))
    for schedule in schedules:
        if schedule is not None:
            dates.extend(r.observation_date for r in schedule.records)
    return [d for d in dates if d is not None]


def _instant(cal: TradingSessionCalendar, *, timestamp, dt, tau, origin, fixing_time, what):
    """(determination instant, date_only) for one record."""
    if timestamp is not None:
        return require_aware(timestamp, f"{what} timestamp"), False
    if dt is not None:
        d = dt.date()
        if not cal.is_trading_day(d):
            raise ValidationError(f"{what} date {d} is not a trading day on {cal.name}; "
                                  "supply an explicit observation_timestamp")
        if fixing_time is not None:
            return cal.localize(d, fixing_time), True
        return cal.close_at(d), True
    if tau is None:
        raise ValidationError(f"{what} has neither a date nor a time")
    if origin is None:
        raise ValidationError("float schedules need schedule_origin in intraday mode")
    return add_year_fraction(origin, float(tau)), True


def _payment(cal: TradingSessionCalendar, *, timestamp, dt, tau, origin, fallback):
    """Payment instant; ``fallback`` is the determination instant (pay at determination)."""
    if timestamp is not None:
        return require_aware(timestamp, "payment timestamp")
    if dt is not None:
        # A date-only payment is deemed made at the calendar's payment time, but
        # never before its own determination (e.g. a fixing after the close).
        deemed = cal.payment_at(dt.date())
        return fallback if to_utc(deemed) < to_utc(fallback) else deemed
    if tau is not None:
        if origin is None:
            raise ValidationError("float schedules need schedule_origin in intraday mode")
        return add_year_fraction(origin, float(tau))
    return fallback


def _ki_is_continuous(product) -> bool:
    bc = product.barrier_config
    return bool(bc.ki_continuous or bc.ki_observation_type == ObservationType.CONTINUOUS)


def phoenix_coupon_fractions(product, ko_times: List[float]) -> List[float]:
    """Contractual per-period coupon fractions over the FULL KO schedule, from each record's accrual period
    (accrual time spec §6): the product's and QUAD V2's answer. ``ko_times`` is unused, kept for callers."""
    n = len(product.barrier_config.ko_observation_schedule.records)
    return [float(product.coupon_period_fraction(i)) for i in range(n)]


def ko_reset_records(product, config, env):
    """(resolved record, source record, rate, contractual cash) of one KO-reset schedule, as QUAD V2 composes it."""
    resolved, rates, sources = product._resolve_ko_schedule(config, env)
    principal = product.initial_price * product.contract_multiplier if product.payoff_config.include_principal else 0.0
    out = []
    for rec, rate, src in zip(resolved, rates, sources):
        accrual = product.compute_ko_accrual_factor(rec.observation_time, src, env)
        cash = product.initial_price * product.contract_multiplier * float(rate) * float(accrual) + principal
        out.append((rec, src, float(rate), float(cash)))
    return out


def _ko_reset_events(product, cal, env, origin, fixing_time):
    from quantark.execution.errors import CapabilityError
    from quantark.util.enum.option_enums import PostKOScheduleMode
    if product.post_ko_mode is not PostKOScheduleMode.ABSOLUTE:
        raise CapabilityError("relative-to-hit (REBASED) KO reset schedules are not in the intraday inventory: the post-KI "
                              "schedule would depend on the unknown hit instant")
    terminal = _terminal_event(product, cal, env, origin, fixing_time)
    events = [terminal]
    expiry = product.accrual_config.coupon_pay_type.name == "EXPIRY"
    # an explicit payment (a settlement date) pays the note that ends with schedule 1 (spec D33); the twin carries it
    governed = first_schedule_settlement(product, env).settlement_date_governs
    first_payment = None
    for regime, config in (("pre", product.barrier_config), ("post", product.post_barrier_config)):
        schedule = config.ko_observation_schedule
        records = ko_reset_records(product, config, env)
        if schedule is None or len(records) != len(schedule.records):
            raise ValidationError(f"schedule env must keep every {regime}-KI KO record active (anchor at initial_date)")
        if regime == "pre" and (expiry or governed):
            first_payment = _first_schedule_payment(product, cal, env, origin, fixing_time, records)
        # EXPIRY pay: a knock-out is paid with the note it ends -- schedule 1's (spec D30, D33) for a pre-KI one,
        # the product terminal's for a post-KI one
        note_end = first_payment if expiry and regime == "pre" else terminal.payment_timestamp
        for i, (rec, src, _rate, cash) in enumerate(records):
            ts, date_only = _instant(cal, timestamp=src.observation_timestamp, dt=rec.observation_date,
                                     tau=rec.observation_time, origin=origin, fixing_time=fixing_time, what=f"ko_{regime}[{i}]")
            if expiry:
                pay = max(note_end, ts, key=to_utc)
            else:
                pay = _payment(cal, timestamp=src.settlement_timestamp, dt=rec.settlement_date, tau=rec.settlement_time,
                               origin=origin, fallback=ts)
            events.append(ContractEvent.make(EventKind.KO, i, ts, pay, rec.barrier, cash, date_only, regime))
    continuous = None
    if product.has_ki_barrier:
        if _ki_is_continuous(product):
            continuous = float(product.barrier_config.ki_barrier)
        else:
            ki_src = list(product.barrier_config.ki_observation_schedule.records)
            ki_res = product.resolve_ki_observations(env)
            if len(ki_res) != len(ki_src):      # a passed record is not resolved (W11): positions would shift
                raise ValidationError("schedule env must keep every KI record active (anchor at initial_date)")
            for i, rec in enumerate(ki_res):
                ts, date_only = _instant(cal, timestamp=ki_src[i].observation_timestamp, dt=rec.observation_date,
                                         tau=rec.observation_time, origin=origin, fixing_time=fixing_time, what=f"ki[{i}]")
                events.append(ContractEvent.make(EventKind.KI, i, ts, ts, rec.barrier, None, date_only))
    return events, continuous, (first_payment if governed else None)


def _first_schedule_payment(product, cal, env, origin, fixing_time, records) -> datetime:
    """When a KO-reset note that ends with schedule 1 is paid: determined at schedule 1's last record, paid on the
    explicit settlement date when booked, else by the settlement convention (``first_schedule_terminal_timing``, spec
    D33) -- the payment the lifecycle tracker books for V0 and Monte Carlo settles it at."""
    rec, src, _rate, _cash = max(records, key=lambda r: float(r[0].observation_time))
    ts, _ = _instant(cal, timestamp=src.observation_timestamp, dt=rec.observation_date, tau=rec.observation_time,
                     origin=origin, fixing_time=fixing_time, what="ko_pre[last]")
    timing = (first_schedule_terminal_timing(product, env, determination_date=rec.observation_date)
              if rec.observation_date is not None
              else first_schedule_terminal_timing(product, env, determination_time=float(rec.observation_time)))
    payment_date = getattr(timing, "payment_date", None)
    return _payment(cal, timestamp=None, dt=payment_date,
                    tau=None if payment_date is not None else timing.payment_time, origin=origin, fallback=ts)


def _terminal_event(product, cal, env, origin, fixing_time) -> ContractEvent:
    timing = resolve_terminal_timing(product, env)
    exercise = getattr(product, "exercise_date", None)
    ts, date_only = _instant(cal, timestamp=None, dt=exercise,
                             tau=None if exercise is not None else product.get_maturity(env),
                             origin=origin, fixing_time=fixing_time, what="terminal")
    payment_date = getattr(timing, "payment_date", None)
    pay = _payment(cal, timestamp=None, dt=payment_date,
                   tau=None if payment_date is not None else timing.payment_time, origin=origin, fallback=ts)
    return ContractEvent.make(EventKind.TERMINAL, 0, ts, pay, None, None, date_only)


def _autocallable_events(product, cal, env, origin, fixing_time, with_coupons: bool, *, ki_settles: bool = False):
    """``ki_settles``: a knock-in-termination snowball -- each knock-in event pays at its record's settlement (the
    note's knock-in settlement, spec 2026-12-10 D9), not at its observation."""
    ko_sched = product.barrier_config.ko_observation_schedule
    if ko_sched is None:
        raise ValidationError("intraday autocallables need a KO ObservationSchedule")
    ko_src = list(ko_sched.records)
    ko_res = product.resolve_ko_observations(env)
    if len(ko_src) != len(ko_res):
        raise ValidationError("schedule env must keep every KO record active (anchor at initial_date)")
    events = []
    coupon_cash = None
    if with_coupons:
        fractions = phoenix_coupon_fractions(product, [rec.observation_time for rec in ko_res])
        coupon_cash = [float(product.get_coupon_payoff(i, year_fraction=f)) for i, f in enumerate(fractions)]
    for i, rec in enumerate(ko_res):
        src = ko_src[i]
        ts, date_only = _instant(cal, timestamp=src.observation_timestamp, dt=rec.observation_date,
                                 tau=rec.observation_time, origin=origin, fixing_time=fixing_time, what=f"ko[{i}]")
        pay = _payment(cal, timestamp=src.settlement_timestamp, dt=rec.settlement_date,
                       tau=rec.settlement_time, origin=origin, fallback=ts)
        events.append(ContractEvent.make(EventKind.KO, i, ts, pay, rec.barrier, rec.payoff, date_only))
        if with_coupons:
            events.append(ContractEvent.make(EventKind.COUPON, i, ts, pay, product.get_coupon_barrier_at(i),
                                             coupon_cash[i], date_only))
    continuous = None
    if product.has_ki_barrier:
        if _ki_is_continuous(product):
            kb = product.barrier_config.ki_barrier
            if isinstance(kb, (list, tuple)):
                raise ValidationError("continuous KI needs a scalar barrier in intraday mode")
            continuous = float(kb)
        else:
            ki_sched = product.barrier_config.ki_observation_schedule
            ki_src = list(ki_sched.records) if ki_sched is not None else None
            ki_res = product.resolve_ki_settlements(env) if ki_settles else product.resolve_ki_observations(env)
            if ki_src is not None and len(ki_res) != len(ki_src):   # a passed record is not resolved (W11)
                raise ValidationError("schedule env must keep every KI record active (anchor at initial_date)")
            for i, rec in enumerate(ki_res):
                src = ki_src[i] if ki_src is not None else None
                ts, date_only = _instant(cal, timestamp=getattr(src, "observation_timestamp", None),
                                         dt=rec.observation_date, tau=rec.observation_time, origin=origin,
                                         fixing_time=fixing_time, what=f"ki[{i}]")
                pay = ts
                if ki_settles:
                    pay = _payment(cal, timestamp=getattr(src, "settlement_timestamp", None), dt=rec.settlement_date,
                                   tau=rec.settlement_time, origin=origin, fallback=ts)
                events.append(ContractEvent.make(EventKind.KI, i, ts, pay, rec.barrier, None, date_only))
    events.append(_terminal_event(product, cal, env, origin, fixing_time))
    return events, continuous


def barrier_terms(product) -> ContinuousBarrier:
    """What a hit of this single-barrier product means (engine semantics: rebates carry no multiplier)."""
    from quantark.asset.equity.product.option.one_touch_option import OneTouchOption
    if isinstance(product, OneTouchOption):
        return ContinuousBarrier(level=float(product.barrier), is_up=bool(product.is_up_barrier), is_knock_out=True,
                                 pays_at_hit=bool(product.payment_at_hit), rebate=float(product.rebate),
                                 hit_cash=float(product.get_payoff(float(product.barrier), touched=True)))
    knock_out = bool(product.is_knock_out)
    return ContinuousBarrier(level=float(product.barrier), is_up=bool(product.is_up_barrier), is_knock_out=knock_out,
                             pays_at_hit=bool(product.pay_at_hit), rebate=float(product.rebate),
                             hit_cash=float(product.rebate) if knock_out else None)


def _barrier_events(product, cal, env, origin, fixing_time):
    from quantark.asset.equity.product.option.one_touch_option import OneTouchOption
    terms = barrier_terms(product)
    terminal = _terminal_event(product, cal, env, origin, fixing_time)
    events = [terminal]
    obs = product.observation_type
    if obs == ObservationType.CONTINUOUS:
        return events, terms
    if obs == ObservationType.EXPIRY:
        return events, None
    schedule = product.observation_schedule
    if schedule is None or not schedule.records:
        raise ValidationError("discrete barrier monitoring needs an ObservationSchedule")
    no_touch = isinstance(product, OneTouchOption) and product.is_no_touch
    resolved = schedule.resolve(pricing_env=env, default_barrier=terms.level,
                                default_payoff=0.0 if no_touch else float(terms.hit_cash or 0.0),
                                require_single=True, product=product)
    kind = EventKind.KO if terms.is_knock_out else EventKind.KI
    for i, (src, rec) in enumerate(zip(schedule.records, resolved)):
        ts, date_only = _instant(cal, timestamp=src.observation_timestamp, dt=rec.observation_date, tau=rec.observation_time,
                                 origin=origin, fixing_time=fixing_time, what=f"{kind.value}[{i}]")
        if terms.pays_at_hit:
            pay = _payment(cal, timestamp=src.settlement_timestamp, dt=rec.settlement_date, tau=rec.settlement_time,
                           origin=origin, fallback=ts)
        else:
            pay = max(terminal.payment_timestamp, ts, key=to_utc)
        cash = (0.0 if no_touch else float(rec.payoff)) if kind is EventKind.KO else None
        events.append(ContractEvent.make(kind, i, ts, pay, rec.barrier, cash, date_only))
    return events, None


def dcn_contract(product):
    """The booked DCN's whole contract: a copy whose schedule is rebuilt from inception (every monthly row and daily-KI
    date), whatever valuation date or post-close view the booking's schedule carries. The contract is its schedule
    spec; the booking's ``knocked_in_at_valuation`` is kept (it seeds a reconstruction without a checkpoint)."""
    if product.event_times is not None:
        raise ValidationError("intraday mode takes the dated DCN contract, not a twin placed on explicit event times")
    spec = product.schedule.spec
    contract = deepcopy(product)
    contract.schedule = replace(spec, valuation_date=spec.initial_date).build(product.schedule.calendar)
    return contract


def dcn_row_cash(contract) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """(coupon cash, knock-out cash) per monthly row, SIGNED by ``direction_sign``: the run tracker's arithmetic
    (``DCNLifecycleTracker._decide`` with quantity 1), so a replayed or checkpointed ledger reconciles bit for bit."""
    from quantark.asset.equity.product.option.dcn_grid import dcn_row_accruals
    acc_c, acc_k = dcn_row_accruals(contract)
    sign, part, notional = float(contract.direction_sign), contract.participation, contract.notional
    coupon = tuple(sign * (part * contract.coupon_rate * float(a) * notional) for a in acc_c)
    ko = tuple(sign * (part * contract.ko_coupon_rate * float(a) * notional) for a in acc_k)
    return coupon, ko


def dcn_instant(cal: TradingSessionCalendar, d: datetime, fixing_time, what: str) -> datetime:
    """The fixing instant of a DCN schedule date: its close (or the contract's fixing time) on the session calendar.

    A DCN schedule carries dates only. A date without a session on the session calendar has no fixing instant: the
    run tracker's gap rule (a date the RUN skips is decided at the previous run spot) is a run convention, not a
    fixing, so it is refused rather than invented."""
    from quantark.execution.errors import CapabilityError
    if not cal.is_trading_day(d.date()):
        raise CapabilityError(f"DCN {what} date {d.date()} has no session on {cal.name}: a DCN schedule carries dates "
                              "only, so it has no fixing instant there (not in the intraday inventory)")
    return cal.localize(d.date(), fixing_time) if fixing_time is not None else cal.close_at(d.date())


def _dcn_events(product, cal, fixing_time):
    """Daily knock-in at every daily-KI date; per monthly row the knock-out (KO-eligible) and the fixed coupon
    (coupon-eligible), each paid on ``DCNOption.payment_dates()``; the terminal (loss leg) at the final row, paid on
    the loss settlement. Same-instant order KI, KO, coupon, terminal is the DCN kernel's."""
    contract = dcn_contract(product)
    s, pay = contract.schedule, contract.payment_dates()
    coupon_cash, ko_cash = dcn_row_cash(contract)
    events = []
    for i, d in enumerate(s.daily_ki_dates):
        ts = dcn_instant(cal, d, fixing_time, f"ki[{i}]")
        events.append(ContractEvent.make(EventKind.KI, i, ts, ts, contract.ki_barrier, None, True))
    last = len(s.monthly) - 1
    for j, m in enumerate(s.monthly):
        ts = dcn_instant(cal, m.observation_date, fixing_time, f"row[{j}]")
        if m.is_ko_obs:
            pay_ts = _payment(cal, timestamp=None, dt=pay.ko_payment_dates[j], tau=None, origin=None, fallback=ts)
            events.append(ContractEvent.make(EventKind.KO, j, ts, pay_ts, contract.ko_barrier, ko_cash[j], True))
        if m.is_coupon_obs:
            pay_ts = _payment(cal, timestamp=None, dt=pay.coupon_payment_dates[j], tau=None, origin=None, fallback=ts)
            events.append(ContractEvent.make(EventKind.COUPON, j, ts, pay_ts, contract.coupon_barrier, coupon_cash[j],
                                             True))
        if j == last:
            pay_ts = _payment(cal, timestamp=None, dt=pay.loss_payment_date, tau=None, origin=None, fallback=ts)
            events.append(ContractEvent.make(EventKind.TERMINAL, 0, ts, pay_ts, None, None, True))
    return contract, events


def resolve_timeline(product, session_calendar: TradingSessionCalendar, template_env: PricingEnvironment, *,
                     fixing_time_of_day: Optional[time] = None,
                     schedule_origin: Optional[datetime] = None) -> ContractTimeline:
    """Resolve every contractual event of ``product`` to aware instants (the product is not mutated)."""
    from quantark.asset.equity.product.option.american_option import AmericanOption
    from quantark.asset.equity.product.option.barrier_option import BarrierOption
    from quantark.asset.equity.product.option.dcn_option import DCNOption
    from quantark.asset.equity.product.option.digital_option import CashOrNothingDigitalOption
    from quantark.asset.equity.product.option.european_vanilla_option import EuropeanVanillaOption
    from quantark.asset.equity.product.option.ki_termination_snowball_option import KnockInTerminationSnowballOption
    from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption
    from quantark.asset.equity.product.option.one_touch_option import OneTouchOption
    from quantark.asset.equity.product.option.phoenix_option import PhoenixOption
    from quantark.asset.equity.product.option.snowball_option import SnowballOption
    if schedule_origin is not None:
        require_aware(schedule_origin, "schedule_origin")
    if fixing_time_of_day is not None and not isinstance(fixing_time_of_day, time):
        raise ValidationError("fixing_time_of_day must be a datetime.time")
    env = _schedule_env(product, template_env)
    continuous_barrier = None
    first_schedule_payment = None
    if type(product) is KnockOutResetSnowballOption:
        events, continuous, first_schedule_payment = _ko_reset_events(product, session_calendar, env, schedule_origin,
                                                                      fixing_time_of_day)
    elif type(product) in (BarrierOption, OneTouchOption):
        events, continuous_barrier = _barrier_events(product, session_calendar, env, schedule_origin, fixing_time_of_day)
        continuous = None
    elif type(product) is PhoenixOption:
        events, continuous = _autocallable_events(product, session_calendar, env, schedule_origin, fixing_time_of_day, True)
    elif type(product) is SnowballOption:
        events, continuous = _autocallable_events(product, session_calendar, env, schedule_origin, fixing_time_of_day, False)
    elif type(product) is KnockInTerminationSnowballOption:
        # the snowball's events; a knock-in ends the note and pays at its record's settlement (spec 2026-12-10 N1)
        events, continuous = _autocallable_events(product, session_calendar, env, schedule_origin, fixing_time_of_day,
                                                  False, ki_settles=True)
    elif type(product) in (CashOrNothingDigitalOption, EuropeanVanillaOption, AmericanOption):
        events = [_terminal_event(product, session_calendar, env, schedule_origin, fixing_time_of_day)]
        continuous = None
    elif type(product) is DCNOption:
        contract, events = _dcn_events(product, session_calendar, fixing_time_of_day)
        continuous = None
    else:
        raise ValidationError(f"resolve_timeline: {type(product).__name__} is not in the intraday timeline inventory")
    initial = getattr(product, "initial_date", None)
    if type(product) is DCNOption:
        initial = product.schedule.spec.initial_date
    if initial is not None:
        d = initial.date()
        initial_ts = session_calendar.close_at(d) if session_calendar.is_trading_day(d) else session_calendar.payment_at(d)
    else:
        initial_ts = schedule_origin
    if type(product) is DCNOption:
        tenor = float(contract.get_maturity(None))       # inception to the final observation, ACT/365F (contract data)
    elif hasattr(product, "get_contract_tenor"):
        tenor = float(product.get_contract_tenor(env))
    else:
        tenor = float(product.get_maturity(env))
    return ContractTimeline(tuple(events), initial_ts, tenor, continuous, schedule_origin, continuous_barrier,
                            first_schedule_payment)
