"""Cash legs of an RFQ row: what a trader types (a premium, a margin rate, a backend fee) as ``CashLeg`` objects.

Conventions shared by every builder (spec 2026-12-16 D8, D9):

- a leg is absolute cash for the whole trade, in the holder's direction; nothing here reads the trade's quantity;
- leg times run from the valuation date (a trade date ahead of it included), on calendar days over 365, and
  interest accrues from the trade date on the same count. A market on another day count is refused, because its event
  times would not line up;
- a leg that ends with the note takes its dates from ``note_end_schedule``, the engines' own event axis.
"""

from __future__ import annotations

from datetime import date
from typing import Any, List, Optional, Sequence

from quantark.asset.equity.product.option import (
    KnockInTerminationSnowballOption,
    PhoenixOption,
    SnowballOption,
)
from quantark.cashleg import (
    AccrualLeg,
    AutocallableCashLeg,
    AutocallableLegType,
    BaseAmount,
    BaseAmountMode,
    DeterministicLeg,
    FixedPayoffLeg,
    KOBehavior,
    LegDirection,
    LegSchedule,
    NoteEndSchedule,
    PaymentTrigger,
    SurvivalAnchor,
    note_end_schedule,
    run_time,
)
from quantark.priceenv import PricingEnvironment
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_negative, same_instant

__all__ = ["event_leg", "is_autocallable", "margin_interest_leg", "note_end_leg", "premium_leg"]


def is_autocallable(product: Any) -> bool:
    """Whether ``product`` is a note an observation can end early (the Snowball and Phoenix family)."""
    return isinstance(product, (SnowballOption, PhoenixOption))


def _time(env: PricingEnvironment, day: date) -> float:
    """Leg time of ``day``: whole calendar days from the valuation date over 365."""
    time = run_time(env.valuation_date, day)
    if is_negative(time):
        raise ValidationError(f"{day} is before the valuation date {env.valuation_date:%Y-%m-%d}")
    return time


def _note_ends(product: Any, env: PricingEnvironment, end: date) -> NoteEndSchedule:
    """The note's end dates, on the legs' clock."""
    ends = note_end_schedule(product, env)
    last = (ends.maturity_ki or ends.maturity_no_ki).determination_time
    if not same_instant(last, _time(env, end)):
        raise ValidationError(f"the note's last observation is at {last:g} on the market's clock but {end} is "
                              f"{_time(env, end):g} calendar years away; RFQ legs need a calendar-day market")
    return ends


def premium_leg(direction: LegDirection, amount: float, pay_date: date, env: PricingEnvironment,
                name: str = "premium") -> DeterministicLeg:
    """A fixed amount of cash on ``pay_date``."""
    return DeterministicLeg(direction, name=name, amount=float(amount), payment_time=_time(env, pay_date))


def note_end_leg(direction: LegDirection, leg_type: AutocallableLegType, notional: float, rate: float, product: Any,
                 env: PricingEnvironment, trade_date: date, end: date, *, annual: bool,
                 name: str) -> AutocallableCashLeg:
    """``notional * rate`` (``annual``: per year from the trade date to the observation that ends the note), paid
    when the note settles, at a knock-out or at maturity.

    Raises:
        ValidationError: the note can end at maturity on two different dates (a KO-reset whose first schedule ends
            before the exercise date), or ``annual`` on a knock-in termination snowball: the leg has one terminal
            date and one terminal accrual.
    """
    ends = _note_ends(product, env, end)
    terminal, knocked_in = ends.maturity_no_ki, ends.maturity_ki or ends.maturity_no_ki
    if not (same_instant(terminal.determination_time, knocked_in.determination_time)
            and same_instant(terminal.payment_time, knocked_in.payment_time)):
        raise ValidationError(f"{name}: the note ends at {terminal.determination_time:g} years without a knock-in and "
                              f"at {knocked_in.determination_time:g} with one; a leg paid at its end needs one "
                              "maturity")
    if annual and isinstance(product, KnockInTerminationSnowballOption):
        # TODO: an accrual to each knock-in termination needs one factor per knock-in record; AutocallableCashLeg
        # carries a single terminal factor
        raise ValidationError(f"{name}: interest accrued to a knock-in termination is not supported on a leg paid at "
                              "the note's end; use a flat amount or periodic margin interest")
    start = _time(env, trade_date)

    def accrual(time: float) -> float:
        return time - start if annual else 1.0

    return AutocallableCashLeg(
        direction, name=name, leg_type=leg_type, notional=float(notional), rate=float(rate),
        observation_schedule=tuple(e.determination_time for e in ends.knock_outs),
        accrual_factors=tuple(accrual(e.determination_time) for e in ends.knock_outs),
        settlement_schedule=tuple(e.payment_time for e in ends.knock_outs),
        terminal_accrual_factor=accrual(terminal.determination_time),
        terminal_settlement_time=terminal.payment_time)


def margin_interest_leg(direction: LegDirection, rate: float, margin: float, product: Any, env: PricingEnvironment,
                        trade_date: date, end: date, payment_dates: Optional[Sequence[date]] = None,
                        name: str = "margin") -> Any:
    """Interest at ``rate`` a year on ``margin`` (cash) from the trade date.

    On an autocallable it stops accruing at the observation that ends the note. ``payment_dates`` None: paid once,
    when the note settles. With dates: each margin period pays on its own end date, also after the note has ended
    inside it, for the days the note was alive. On any other product interest accrues to ``end`` whatever happens to
    the option.
    """
    if payment_dates is None and is_autocallable(product):
        return note_end_leg(direction, AutocallableLegType.MARGIN, margin, rate, product, env, trade_date, end,
                            annual=True, name=name)
    start = _time(env, trade_date)
    payments = [_time(env, day) for day in payment_dates or (end,)]
    cuts: List[float] = []
    if is_autocallable(product):
        ends = _note_ends(product, env, end)
        cuts = [e.determination_time for e in (*ends.knock_outs, ends.maturity_no_ki)]
        if isinstance(product, KnockInTerminationSnowballOption):
            cuts += [float(record.observation_time) for record in product.resolve_ki_observations(env)]
    starts, stops, pays = [], [], []
    for begin, pay in zip([start, *payments], payments):
        edges = [begin]
        for time in sorted(cuts):
            if edges[-1] < time < pay and not same_instant(time, edges[-1]) and not same_instant(time, pay):
                edges.append(time)
        edges.append(pay)
        starts += edges[:-1]
        stops += edges[1:]
        pays += [pay] * (len(edges) - 1)
    # SurvivalAnchor.PAYMENT reads the exact step at each end of the note; the default anchor interpolates between
    # knock-out dates and would lose interest inside a lock-out
    ending = dict(ko_behavior=KOBehavior.TRUNCATE_AT_KO, survival_until=SurvivalAnchor.PAYMENT) if cuts else dict(
        ko_behavior=KOBehavior.PAY_FULL_SCHEDULE)
    return AccrualLeg(direction, name=name, rate=float(rate), base=BaseAmount(float(margin), BaseAmountMode.ABSOLUTE),
                      schedule=LegSchedule(starts, stops, pays), **ending)


def event_leg(direction: LegDirection, amount: float, trigger: PaymentTrigger, offset_days: int = 0,
              name: str = "event") -> FixedPayoffLeg:
    """A fixed amount of cash ``offset_days`` after the settlement of an event of the note."""
    return FixedPayoffLeg(direction, name=name, amount=float(amount), trigger=trigger,
                          payment_offset_days=int(offset_days))
