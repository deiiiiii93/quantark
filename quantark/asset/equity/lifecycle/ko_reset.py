"""Lifecycle tracking for the knock-out-reset snowball (spec 2026-10-08 KO-reset lifecycle).

The contract's rules, as the desk stated them and every engine applies them:

* R1 a knock-in during schedule 1 replaces it by schedule 2 for good, schedule 2 in force from the knock-in
  observation, that observation included;
* R2 a contract not knocked in when schedule 1 ends has matured there: it pays V0 on schedule 1's contract
  length, and a knock-in is never tested after that;
* R3 a schedule-1 knock-out and a knock-in at the same observation: the knock-out wins;
* R4 a carried knock-in happened;
* R5 a knocked-in contract observes schedule 2 up to its last observation; not knocked out, it is a live put to the
  PRODUCT'S EXERCISE DATE and pays V1 on the exercise close's spot at the product terminal's payment (the explicit
  settlement date when booked, else the exercise date plus the settlement delay; owner ruling 2026-11-27, run 9).

A knocked-in REBASED contract is the ABSOLUTE contract ``with_absolute_schedule_2`` builds at the knock-in
time (keeping the exercise date), so every engine prices an ordinary knocked-in contract and the tracker books from
that same contract. A knock-in close later than its record (a record due on a non-trading day) can place schedule 2
past the exercise date; that copy's exercise date (numeric: maturity) extends to schedule 2's last observation and
its settlement follows (owner ruling 2026-11-28), and every terminal read here follows the copy.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, fields, replace
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from quantark.asset.equity.engine.settlement_support import first_schedule_terminal_timing, resolve_terminal_timing
from quantark.asset.equity.product.option.accrual import knock_in_anchor_for, leg_annualized
from quantark.asset.equity.product.option.ko_reset_snowball_option import LIFECYCLE_TRIGGERED
from quantark.asset.equity.product.option.snowball_config import BarrierConfig
from quantark.asset.equity.settlement import effective_settlement_calendar
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import CouponPayType
from quantark.util.enum.option_enums import PostKOScheduleMode
from quantark.util.exceptions import ValidationError

from .autocallable import AutocallableLifecycleTracker, CalendarSchedule, DateResolver, drop_observed_residue
from .events import LifecycleEvent, LifecycleEventType
from .snapping import is_off_day
from .state import AutocallableLifecycleState

DAYS_PER_YEAR = 365.0

__all__ = ["KOResetCalendarSchedule", "KOResetLifecycleTracker", "SchedulePlacement", "tracker_for"]


@dataclass(frozen=True)
class SchedulePlacement:
    """Schedule 2 and the knocked-in maturity (V1 at the exercise date, R5) on a run calendar: an ABSOLUTE
    contract's, or a REBASED one's for one knock-in day. Every ``*_day`` is a position in the calendar, -1 past its
    end."""

    ko_due_day: np.ndarray
    ko_barrier: np.ndarray
    ko_payoff: np.ndarray
    ko_settlement_day: np.ndarray
    ko_settlement_delay: np.ndarray
    final_due_day: int
    final_settlement_day: int
    final_settlement_delay: float
    final_tenor: float          # NaN when V1 is not annualized (no tenor is read)


@dataclass(frozen=True)
class KOResetCalendarSchedule(CalendarSchedule):
    """A KO-reset's observations on a run calendar (``KOResetLifecycleTracker.resolve_calendar_schedule``).

    The inherited ``ko_*`` fields are schedule 1 and the ``ki_*`` fields the knock-in; ``terminal_*`` is the
    latest terminal the calendar may have to hold (the knocked-in maturity at the exercise date, which a REBASED
    late-close knock-in extends; the latest knock-in day's placement ends last), which is what the run's data-end
    check reads. ``pre_*`` is schedule 1's maturity (V0 on ``pre_tenor``).
    Schedule 2 is ``absolute`` for an ABSOLUTE contract, or ``place(knock_in_day)`` for a REBASED one.
    """

    pre_due_day: int
    pre_settlement_day: int
    pre_settlement_delay: float
    pre_tenor: float            # NaN when V0 is not annualized
    rebased: bool
    absolute: Optional[SchedulePlacement]
    place: Optional[Callable[[int], SchedulePlacement]]

    def placement(self, knock_in_day: int) -> SchedulePlacement:
        """Schedule 2 for a path knocked in on ``knock_in_day``."""
        return self.place(int(knock_in_day)) if self.rebased else self.absolute


class KOResetLifecycleTracker(AutocallableLifecycleTracker):
    """Tracks one ``KnockOutResetSnowballOption`` under rules R1-R4 (see the module docstring).

    The knock-in close is the state's ``ki_date`` (set by ``mark_ki``); the knock-in time is
    ``(ki_date - clock_origin).days / 365`` on the tracker's one clock (``clock_origin``: ``initial_date`` when set,
    else ``start_date``). It is the reset's TIMING. The reset's ACCRUAL hangs from the state's
    ``knock_in_anchor``: the knock-in record that fired, at its contractual fixing, resolved once at the knock-in
    (accrual time spec §5.1). Without a ``lifecycle`` the starting state is the product's carried one:
    ``_otc_lifecycle_knocked_in``, ``_otc_lifecycle_knock_in_date`` and ``_otc_lifecycle_knock_in_anchor``.
    """

    def __init__(
        self,
        *,
        product: Any,
        quantity: float,
        lifecycle: Optional[AutocallableLifecycleState] = None,
        start_date: Optional[pd.Timestamp] = None,
        date_resolver: Optional[DateResolver] = None,
        has_lifecycle: bool = True,
    ) -> None:
        carried_trigger = bool(getattr(product, "has_reset_trigger", False) and product.triggered_at_valuation)
        if lifecycle is None:
            knocked_in = bool(getattr(product, "_otc_lifecycle_knocked_in", False))
            lifecycle = AutocallableLifecycleState(knocked_in=knocked_in)
            if knocked_in:
                lifecycle.ki_date = getattr(product, "_otc_lifecycle_knock_in_date", None)
                lifecycle.knock_in_anchor = getattr(product, "_otc_lifecycle_knock_in_anchor", None)
            if carried_trigger:
                lifecycle.mark_triggered()          # the contract's own carried trigger (spec 2026-12-10 A17)
        elif carried_trigger and not lifecycle.schedule_two_in_force:
            raise ValidationError(
                "KO-reset snowball: the contract is flagged triggered_at_valuation but the lifecycle state given with "
                "it is neither triggered nor knocked in: pass a triggered state, or the contract without the flag"
            )
        if lifecycle.knocked_in and product.post_ko_mode == PostKOScheduleMode.REBASED:
            if lifecycle.ki_date is None:
                raise ValidationError(
                    "KO-reset snowball: a carried knock-in on a REBASED contract needs its knock-in date "
                    "(_otc_lifecycle_knock_in_date): schedule 2 holds offsets from it and cannot be placed without it"
                )
            if lifecycle.knock_in_anchor is None and product.knock_in_anchor_required():
                # accrual time spec §5.1: resolved once at the knock-in and persisted; a date can match zero
                # records or several, so it is never looked up by date
                raise ValidationError(
                    "KO-reset snowball: a carried knock-in on a REBASED contract needs its knock-in anchor "
                    "(_otc_lifecycle_knock_in_anchor, or knock_in_anchor on the state): schedule 2's accrual hangs "
                    "from the record that fired, which is never looked up by date"
                )
        super().__init__(
            product=product,
            quantity=quantity,
            lifecycle=lifecycle,
            start_date=start_date,
            date_resolver=date_resolver,
            has_lifecycle=has_lifecycle,
        )
        self._previous_close: Optional[pd.Timestamp] = None

    # ------------------------------------------------------------------
    # The contract in force
    # ------------------------------------------------------------------

    def _schedule_two_base(self) -> Optional[pd.Timestamp]:
        """The day a REBASED contract's converted schedule 2 is dated from (its knocked-in end is the exercise date,
        R5): the tracker's
        ``clock_origin`` (``initial_date`` when set, else ``start_date``), the origin ``product_for_pricing`` ages
        every numeric time from and ``knock_in_time`` is measured from. ``None`` for ABSOLUTE, whose numeric records
        are contract times dated like schedule 1's.

        One clock for schedule 2's events and its pricing copy (tracker clock decision A, 2026-10-09): the converted
        records sit at ``knock_in_time + offset`` from this origin, are dated from it and are aged from it, so each
        hangs ``offset`` after the knock-in close in every consumer. The accrual is the anchor's (§5.1).
        """
        origin = self.clock_origin
        if self.product.post_ko_mode != PostKOScheduleMode.REBASED or origin is None:
            return None
        if self.product._dated_rebased():
            return None         # its converted schedule 2 is dated (the generated dates): nothing to date from
        return origin.normalize()

    def knock_in_time(self) -> Optional[float]:
        """Years from the clock origin (``clock_origin``) to the knock-in close; ``None`` while not knocked in. A
        REBASED schedule 2 is placed at ``knock_in_time + offset`` and dated from the same origin
        (``_schedule_two_base``), so it hangs from the knock-in close in every consumer."""
        origin = self.clock_origin
        if not self.lifecycle.knocked_in or self.lifecycle.ki_date is None or origin is None:
            return None
        return (pd.Timestamp(self.lifecycle.ki_date).normalize() - origin.normalize()).days / DAYS_PER_YEAR

    def contract(self, env: Optional[PricingEnvironment] = None) -> Any:
        """The snapped contract, or the ABSOLUTE contract a knocked-in REBASED one has become (on the generated dates
        of its knock-in date for a dated contract, ship spec 2026-10-26 Decision 6).

        ``env`` supplies the settlement calendar a late-close copy's booked settlement date shifts on when the contract's
        convention names none (``effective_settlement_calendar``, controller ruling 2026-11-28). Every tracker path
        passes the environment it holds; without one only the convention's calendar is read."""
        if self.lifecycle.knocked_in and self.product.post_ko_mode == PostKOScheduleMode.REBASED:
            calendar = effective_settlement_calendar(self.product, env)
            if self.product._dated_rebased():
                knock_in_date = pd.Timestamp(self.lifecycle.ki_date).normalize().to_pydatetime()
                return self.product.with_absolute_schedule_2(knock_in_date, anchor=self.lifecycle.knock_in_anchor,
                                                             settlement_calendar=calendar)
            knock_in_time = self.knock_in_time()
            if knock_in_time is None:
                raise ValidationError("a knocked-in REBASED KO-reset needs start_date and its knock-in date")
            converted = self.product.with_absolute_schedule_2(knock_in_time, anchor=self.lifecycle.knock_in_anchor,
                                                              settlement_calendar=calendar)
            return _on_the_day_grid(converted)
        return self.product

    def product_for_lifecycle(self) -> Any:
        product = super().product_for_lifecycle()
        setattr(product, "_otc_lifecycle_knock_in_date", self.lifecycle.ki_date)
        self._carry_trigger(product)
        return product

    def _contract_for_pricing(self, pricing_env: Optional[PricingEnvironment] = None) -> Any:
        product = deepcopy(self.contract(pricing_env))
        setattr(product, "_otc_lifecycle_knocked_in", self.lifecycle.knocked_in)
        setattr(product, "_otc_lifecycle_knock_in_date", self.lifecycle.ki_date)
        setattr(product, "_otc_lifecycle_knock_in_anchor", self.lifecycle.knock_in_anchor)
        self._carry_trigger(product)
        return product

    def _carry_trigger(self, product: Any) -> None:
        """A contract with a separate reset trigger carries the tracker's trigger state as its lifecycle twin
        ``_otc_lifecycle_triggered`` (``triggered_at_valuation``, spec 2026-12-10 A17), which every engine reads.
        Without a trigger nothing is set (the copy is the one it always was)."""
        if getattr(product, "has_reset_trigger", False):
            setattr(product, LIFECYCLE_TRIGGERED, bool(self.lifecycle.triggered))

    def age_copy(self, product, elapsed, date, pricing_env, *, initial, decay_maturity=True):
        """``AutocallableLifecycleTracker.age_copy``; a per-record ``reset_trigger_barrier`` drops the levels of the
        knock-in records the ageing drops, exactly as ``ki_barrier`` lists are trimmed (``BarrierConfig._trim_to_side``;
        ``KnockOutResetSnowballOption.time_shift``'s rule)."""
        trigger = getattr(product, "reset_trigger_barrier", None)
        before = _ki_count(product.barrier_config) if isinstance(trigger, list) else None
        product = super().age_copy(product, elapsed, date, pricing_env, initial=initial,
                                   decay_maturity=decay_maturity)
        if before is not None:
            product.reset_trigger_barrier = BarrierConfig._trim_to_side(
                trigger, before, _ki_count(product.barrier_config))
        return product

    def _age_extra(self, product, elapsed, date, pricing_env, keep_landing) -> None:
        """Age schedule 2 with schedule 1; a REBASED one (offsets) stays until a knock-in converts it."""
        if product.post_ko_mode == PostKOScheduleMode.ABSOLUTE:
            before = product._get_observation_length_for_config(product.post_barrier_config) or 0
            product.post_barrier_config, _ = product.post_barrier_config.time_shift(
                elapsed, date, pricing_env, keep_landing=keep_landing
            )
            if not keep_landing:
                product.post_barrier_config = drop_observed_residue(product.post_barrier_config)
            # schedule 2's explicit factors drop with its records, as KnockOutResetSnowballOption.time_shift drops
            # them (a copy whose factor list outlived its records fails validate(), which QUAD V2 calls). The
            # elapsed time was banked with schedule 1 in observe(): this only takes schedule 2's prefix off.
            dropped = before - (product._get_observation_length_for_config(product.post_barrier_config) or 0)
            product.accrual_config = product.accrual_config.shifted(0.0, dropped_post=dropped)

    # ------------------------------------------------------------------
    # Records, tenors and terminal timings
    # ------------------------------------------------------------------

    def _schedule_records(self, product: Any, env: PricingEnvironment, config: Any) -> List[Dict[str, Any]]:
        """One schedule's knock-out records; the cash is the product's own ``_ko_cash`` (both schedules)."""
        schedule_env = self._schedule_resolution_env(product, env)
        resolved, rates, sources = product._resolve_ko_schedule(config, schedule_env)
        payoffs = [
            product._ko_cash(record.observation_time, rate, source, schedule_env)
            for record, rate, source in zip(resolved, rates, sources)
        ]
        base = self._schedule_two_base() if config is getattr(product, "post_barrier_config", None) else None
        return self._record_dicts(product, resolved, payoffs, base=base)

    def pre_contract_tenor(self, env: PricingEnvironment) -> Optional[float]:
        """Schedule 1's contract length (V0's tenor); ``None`` when the rebate is not annualized, which reads none (a
        non-accruing contract has no tenor to resolve)."""
        if not leg_annualized(self.product, "rebate"):
            return None
        return float(self.product._resolve_pre_contract_tenor(self._schedule_resolution_env(self.product, env)))

    def final_contract_tenor(self, env: PricingEnvironment) -> Optional[float]:
        """The knocked-in contract's length (V1's tenor); ``None`` when the knock-in amount is not annualized, which
        reads none (a non-accruing REBASED contract has no anchor, so its tenor cannot be resolved -- and is not
        needed). The Monte Carlo route gates it the same way."""
        contract = self.contract(env)
        if not leg_annualized(contract, "knock_in"):
            return None
        return float(contract._resolve_post_contract_tenor(self._schedule_resolution_env(contract, env)))

    def _last_pre_record(self, product: Any, env: PricingEnvironment) -> Dict[str, Any]:
        records = self._schedule_records(product, env, product.barrier_config)
        if not records:
            raise ValidationError(
                "KO-reset snowball: schedule 1 has no observation left, so a contract not knocked in has matured "
                "before this run; it cannot be tracked from here"
            )
        return records[-1]

    def _pre_timing(self, product: Any, env: PricingEnvironment, last: Dict[str, Any]):
        """V0's terminal timing: determined at schedule 1's last observation, paid on the explicit settlement date
        when booked, else by the settlement convention (``first_schedule_terminal_timing``, spec D33)."""
        schedule_env = self._schedule_resolution_env(product, env)
        if self._uses_date_timing(product) and last["determination_date"] is not None:
            return first_schedule_terminal_timing(
                product, schedule_env, determination_date=pd.Timestamp(last["determination_date"]).to_pydatetime()
            )
        return first_schedule_terminal_timing(product, schedule_env, determination_time=float(last["time"]))

    def _booked_schedule_one_records(self, product: Any, env: PricingEnvironment) -> List[Dict[str, Any]]:
        """Schedule 1's knock-out records as they are booked. Under EXPIRY pay a schedule-1 knock-out is paid with
        the note it ends (spec D30, D33): a path never knocked in, whose note ends at schedule 1's maturity, so each
        record settles when V0 does (``_pre_timing``: the explicit settlement date when booked, else schedule 1's
        maturity plus the settlement delay). Under INSTANT pay each record keeps its own settlement."""
        records = self._schedule_records(product, env, product.barrier_config)
        if product.accrual_config.coupon_pay_type != CouponPayType.EXPIRY or not records:
            return records
        last = records[-1]
        timing = self._pre_timing(product, env, last)
        payment_date = self._terminal_payment_date(product, timing)
        if payment_date is None:
            payment_date = last["date"]          # paid at schedule 1's maturity itself
        return [
            dict(record, settlement_date=payment_date, settlement_time=float(timing.payment_time))
            for record in records
        ]

    def _final_timing(self, env: PricingEnvironment):
        """V1's terminal timing (R5): the product terminal of the contract in force -- determined at its exercise date
        (numeric: its maturity) and paid on the explicit settlement date when booked, else by the settlement
        convention -- the timing every engine prices the knocked-in put with (``resolve_terminal_timing``). A REBASED
        contract's ABSOLUTE copy keeps the original exercise date and settlement date, unless a late knock-in close
        places schedule 2 past them: then they extend with it (``with_absolute_schedule_2``, owner ruling
        2026-11-28)."""
        contract = self.contract(env)
        return resolve_terminal_timing(contract, self._schedule_resolution_env(contract, env))

    def terminal_date(self, env: PricingEnvironment) -> Optional[pd.Timestamp]:
        """The KO-reset's maturity: V1 at the exercise date once knocked in (R5), else V0 at schedule 1's last record
        (R2), the day ``settle_maturity_if_due`` books it."""
        if self.lifecycle.knocked_in:
            return self._timing_date(self._final_timing(env))
        last = self._last_pre_record(self.product, env)
        return None if last["date"] is None else pd.Timestamp(last["date"]).normalize()

    def _due_at_previous_close(self, product: Any, record: Dict[str, Any]) -> bool:
        """Whether ``record`` was already due at the previous observed close (none: nothing was)."""
        if self._previous_close is None:
            return False
        previous = self._previous_close
        return self._record_is_due(previous, self._valuation_point(previous, product), record)

    # ------------------------------------------------------------------
    # The day's close
    # ------------------------------------------------------------------

    def observe(
        self, date: pd.Timestamp, product: Any, env: PricingEnvironment, spot: float
    ) -> List[LifecycleEvent]:
        """Schedule-1 knock-out, then the knock-in, then schedule 2 (the knock-in close included)."""
        if getattr(self.product, "has_reset_trigger", False):
            return self._observe_with_trigger(date, product, env, spot)
        valuation_point = self._valuation_point(date, product)
        self.lifecycle.valuation_point = valuation_point
        if self.retire_if_matured_before_run(env) or not self.lifecycle.alive or not self.has_lifecycle:
            return []
        events: List[LifecycleEvent] = []
        try:
            if not self.lifecycle.knocked_in:
                knock_out = self._test_knock_outs(date, product, env, spot, valuation_point, schedule=1)
                if knock_out is not None:
                    return [knock_out]                      # R3: a knock-out ends the day
                knock_in = self._test_knock_in(date, product, env, spot, valuation_point)
                if knock_in is None:
                    return events
                events.append(knock_in)
                self._consume_schedule_two(env)
            contract = self.contract(env)
            if not contract.barrier_config.disable_ko_after_ki:
                knock_out = self._test_knock_outs(date, contract, env, spot, valuation_point, schedule=2)
                if knock_out is not None:
                    events.append(knock_out)
            return events
        finally:
            self._previous_close = pd.Timestamp(date).normalize()

    def _observe_with_trigger(
        self, date: pd.Timestamp, product: Any, env: PricingEnvironment, spot: float
    ) -> List[LifecycleEvent]:
        """``observe`` for a contract with a separate reset trigger (spec 2026-12-10 D11/D12; ABSOLUTE, standard
        direction, discrete knock-in records, knock-outs kept after a knock-in -- all validated by the product).

        Not yet in schedule 2: the schedule-1 knock-out first (it wins the close, D12a). Then, while schedule 1 is
        live (R2), the knock-in records due today: a close at or below a record's trigger level fires the trigger
        and one at or below its knock-in level knocks in (and triggers: each trigger level is at or above its
        knock-in level). A triggered note keeps testing the knock-in -- it decides V1 against the post-trigger V0.
        Schedule 2 is in force from the trigger close, that close included (D12b): its records due on an earlier
        close are consumed, and today's are tested."""
        valuation_point = self._valuation_point(date, product)
        self.lifecycle.valuation_point = valuation_point
        if self.retire_if_matured_before_run(env) or not self.lifecycle.alive or not self.has_lifecycle:
            return []
        events: List[LifecycleEvent] = []
        try:
            was_in_force = self.lifecycle.schedule_two_in_force
            if not was_in_force:
                knock_out = self._test_knock_outs(date, product, env, spot, valuation_point, schedule=1)
                if knock_out is not None:
                    return [knock_out]                      # D12a: a schedule-1 knock-out ends the close
            if not self.lifecycle.knocked_in:
                events += self._test_trigger_and_knock_in(date, product, env, spot, valuation_point)
            if not self.lifecycle.schedule_two_in_force:
                return events
            if not was_in_force:
                self._consume_schedule_two(env)
            contract = self.contract(env)
            knock_out = self._test_knock_outs(date, contract, env, spot, valuation_point, schedule=2)
            if knock_out is not None:
                events.append(knock_out)
            return events
        finally:
            self._previous_close = pd.Timestamp(date).normalize()

    def _test_trigger_and_knock_in(self, date, product, env, spot, valuation_point) -> List[LifecycleEvent]:
        """The trigger and the knock-in on the knock-in records due today, only while schedule 1 is live (R2): a
        RESET_TRIGGER event when the trigger fires first here, a KNOCK_IN event on a knock-in (state only)."""
        if self._due_at_previous_close(product, self._last_pre_record(product, env)):
            return []
        ki_records = self._scheduled_records(product, env, "ki")
        contract_ki = self._contract_ki_records(product) if ki_records else []
        levels = self.product.booked_reset_trigger_levels()       # the contract's records, in order
        trigger_hit = knock_in_hit = None
        for idx, rec in enumerate(ki_records):
            if idx in self.lifecycle.observed_ki_indices or not self._record_is_due(date, valuation_point, rec):
                continue
            self.lifecycle.observed_ki_indices.add(idx)
            if self._before_run(rec):
                continue                    # observed before the run: neither triggered nor knocked in (decision 2)
            if trigger_hit is None and self._barrier_hit(spot, levels[idx], product.is_reverse, is_ko=False):
                trigger_hit = (idx, float(levels[idx]))
            if knock_in_hit is None and self._barrier_hit(spot, rec["barrier"], product.is_reverse, is_ko=False):
                knock_in_hit = (idx, rec["barrier"])
        events: List[LifecycleEvent] = []
        if trigger_hit is None and knock_in_hit is not None:
            trigger_hit = (knock_in_hit[0], float(levels[knock_in_hit[0]]))     # a knock-in is a trigger
        if trigger_hit is not None and not self.lifecycle.triggered:
            before = self._state_snapshot()
            self.lifecycle.mark_triggered()
            events.append(LifecycleEvent(
                event_type=LifecycleEventType.RESET_TRIGGER, date=date, spot=spot, observation_index=trigger_hit[0],
                barrier=trigger_hit[1], payoff=0.0, cashflow=0.0, terminates_position=False, state_before=before,
                state_after=self._state_snapshot(), metadata={"schedule": 1},
            ))
        if knock_in_hit is not None:
            index, barrier = knock_in_hit
            anchor = knock_in_anchor_for(contract_ki[index], index)
            before = self._state_snapshot()
            if self.lifecycle.mark_ki(pd.Timestamp(date).normalize().to_pydatetime(), anchor):
                events.append(LifecycleEvent(
                    event_type=LifecycleEventType.KNOCK_IN, date=date, spot=spot, observation_index=index,
                    barrier=barrier, payoff=0.0, cashflow=0.0, terminates_position=False, state_before=before,
                    state_after=self._state_snapshot(), metadata={"schedule": 1},
                ))
        return events

    def _test_knock_outs(self, date, product, env, spot, valuation_point, *, schedule: int):
        observed = (
            self.lifecycle.observed_ko_indices if schedule == 1 else self.lifecycle.observed_post_ko_indices
        )
        records = (
            self._booked_schedule_one_records(product, env)
            if schedule == 1
            else self._schedule_records(product, env, product.post_barrier_config)
        )
        for idx, rec in enumerate(records):
            if idx in observed or not self._record_is_due(date, valuation_point, rec):
                continue
            observed.add(idx)
            if self._before_run(rec):
                continue                    # observed before the run: not knocked out (decision 2)
            if not self._barrier_hit(spot, rec["barrier"], product.is_reverse, is_ko=True):
                continue
            before = self._state_snapshot()
            payoff = float(rec["payoff"])
            cashflow = self.quantity * payoff
            settlement_date = rec.get("settlement_date")
            if settlement_date is not None:
                settlement_date = pd.Timestamp(settlement_date).to_pydatetime()
            realized = self._record_cashflow(
                LifecycleEventType.KNOCK_OUT, f"knock-out:ko{schedule}:{idx}", cashflow, rec, valuation_point,
                metadata={"schedule": schedule},
            )
            if self.lifecycle.mark_ko(
                pd.Timestamp(date).to_pydatetime(),
                cashflow,
                settlement_date=settlement_date,
                realized_cashflow=realized,
                valuation_point=valuation_point,
            ):
                return LifecycleEvent(
                    event_type=LifecycleEventType.KNOCK_OUT,
                    date=date,
                    spot=spot,
                    observation_index=idx,
                    barrier=rec["barrier"],
                    payoff=payoff,
                    cashflow=cashflow,
                    realized_cashflow=realized,
                    terminates_position=True,
                    state_before=before,
                    state_after=self._state_snapshot(),
                    metadata={"payoff": payoff, "settlement_date": settlement_date, "schedule": schedule},
                )
        return None

    def _test_knock_in(self, date, product, env, spot, valuation_point) -> Optional[LifecycleEvent]:
        """The knock-in, only while schedule 1 is live (R2): never once its last observation has passed."""
        if self._due_at_previous_close(product, self._last_pre_record(product, env)):
            return None
        config = product.barrier_config
        ki_observation_type = getattr(config, "ki_observation_type", None)
        continuous = getattr(product, "has_ki_barrier", False) and (
            config.ki_continuous or getattr(ki_observation_type, "name", None) == "CONTINUOUS"
        )
        if continuous:
            barrier = config.ki_barrier[0] if isinstance(config.ki_barrier, list) else config.ki_barrier
            hits = [(None, float(barrier))] if self._barrier_hit(
                spot, float(barrier), product.is_reverse, is_ko=False) else []
            metadata = {"monitoring": "daily_close", "schedule": 1}
        else:
            hits = []
            ki_records = self._scheduled_records(product, env, "ki")
            # the anchor and observed_ki_indices address the contract's own records: refuse an aged copy's
            contract_ki = self._contract_ki_records(product) if ki_records else []
            for idx, rec in enumerate(ki_records):
                if idx in self.lifecycle.observed_ki_indices or not self._record_is_due(date, valuation_point, rec):
                    continue
                self.lifecycle.observed_ki_indices.add(idx)
                if self._before_run(rec):
                    continue                # observed before the run: not knocked in (decision 2)
                if self._barrier_hit(spot, rec["barrier"], product.is_reverse, is_ko=False):
                    hits.append((idx, rec["barrier"]))
            metadata = {"schedule": 1}
        if not hits:
            return None
        index, barrier = hits[0]
        # the anchor is the record whose test fired, at its contractual fixing (accrual time spec §5.1); a
        # continuous knock-in has none (a REBASED contract requires discrete monitoring)
        anchor = None if index is None else knock_in_anchor_for(contract_ki[index], index)
        before = self._state_snapshot()
        if not self.lifecycle.mark_ki(pd.Timestamp(date).normalize().to_pydatetime(), anchor):
            return None
        return LifecycleEvent(
            event_type=LifecycleEventType.KNOCK_IN,
            date=date,
            spot=spot,
            observation_index=index,
            barrier=barrier,
            payoff=0.0,
            cashflow=0.0,
            terminates_position=False,
            state_before=before,
            state_after=self._state_snapshot(),
            metadata=metadata,
        )

    def _consume_schedule_two(self, env: PricingEnvironment) -> None:
        """At the knock-in close: schedule-2 records that fell due on an EARLIER close were due while schedule 2
        was not in force, so the knock-in consumes them (observed, never tested)."""
        contract = self.contract(env)
        for idx, rec in enumerate(self._schedule_records(contract, env, contract.post_barrier_config)):
            if self._due_at_previous_close(contract, rec):
                self.lifecycle.observed_post_ko_indices.add(idx)

    def settle_maturity_if_due(
        self, date: pd.Timestamp, product: Any, env: PricingEnvironment, spot: float
    ) -> Optional[LifecycleEvent]:
        """V0 at schedule 1's last observation (R2), or V1 at the exercise date on that close's spot (R5)."""
        valuation_point = self._valuation_point(date, product)
        self.lifecycle.valuation_point = valuation_point
        if self.retire_if_matured_before_run(env) or not self.lifecycle.alive:
            return None
        if self.lifecycle.knocked_in:
            timing = self._final_timing(env)
            if not self._timing_is_due(date, valuation_point, timing):
                return None
            contract = self.contract(env)
            payoff = float(contract.get_maturity_payoff_v1(
                spot, self._schedule_resolution_env(contract, env), contract_tenor=self.final_contract_tenor(env)
            ))
        else:
            last = self._last_pre_record(product, env)
            if not self._record_is_due(date, valuation_point, last):
                return None
            timing = self._pre_timing(product, env, last)
            if self.lifecycle.triggered:
                # triggered, never knocked in: the post-trigger rebate, paid as V0 (spec 2026-12-10 D11)
                payoff = float(product.get_maturity_payoff_v0_triggered(
                    spot, self._schedule_resolution_env(product, env), contract_tenor=self.pre_contract_tenor(env)
                ))
            else:
                payoff = float(product.get_maturity_payoff_v0(
                    spot, self._schedule_resolution_env(product, env), contract_tenor=self.pre_contract_tenor(env)
                ))
        return self._book_maturity(date, spot, payoff, timing, valuation_point)

    def _calendar_terminal(self, product, env, first_due, settlement_position, terminal_payment_date):
        """Not resolved here: a KO-reset has two terminals (V0 at schedule 1's end, V1 at the exercise date), which
        ``resolve_calendar_schedule`` places itself and writes into the ``terminal_*`` fields. The snowball's
        single-terminal rule does not apply (a dated KO-reset with a numeric maturity has no date for it)."""
        return -1, -1, 0.0

    def knock_in_anchor_on(self, dates: pd.DatetimeIndex, knock_in_day: int, env: PricingEnvironment):
        """The anchor of a knock-in observed on run-calendar position ``knock_in_day``, for a consumer that keys a
        REBASED path by its knock-in day (the simulated paths): the lowest-index discrete knock-in record due on that
        close, the record ``observe`` fires first. ``resolve_calendar_schedule`` refuses a REBASED contract whose
        records due on one close carry different levels, so a path knocked in on that close breached every one of
        them and this IS the record that fired (accrual time spec §5.1). ``None`` when no anchor is required."""
        product = self.product
        if not product.knock_in_anchor_required():
            return None
        records = self._scheduled_records(product, env, "ki")
        due = [index for index, rec in enumerate(records) if self._record_first_due(dates, rec, product) == knock_in_day]
        if not due:
            raise ValidationError(f"KO-reset snowball: no knock-in record is due on run day {knock_in_day}")
        index = due[0]
        return knock_in_anchor_for(product.barrier_config.ki_observation_schedule.records[index], index)

    def resolve_calendar_schedule(self, dates: pd.DatetimeIndex, env: PricingEnvironment) -> "KOResetCalendarSchedule":
        """Map this contract's observations onto ``dates`` (one resolution), by the records and due rules
        ``observe`` and ``settle_maturity_if_due`` use; a REBASED schedule 2 is placed per knock-in day."""
        if getattr(self.product, "has_reset_trigger", False):
            # TODO(owner): the calendar schedule (simulated paths) has no reset-trigger state; schedule 2 would switch
            # at the knock-in instead of the trigger (spec 2026-12-10 D11).
            raise NotImplementedError(
                "KO-reset snowball with a reset trigger: the calendar schedule (simulated-path lifecycle) carries no "
                "trigger state; not supported"
            )
        return _resolve_calendar_schedule(self, dates, env)


def _resolve_calendar_schedule(tracker: KOResetLifecycleTracker, dates, env) -> KOResetCalendarSchedule:
    dates = pd.DatetimeIndex(dates)
    product = tracker.product
    base = AutocallableLifecycleTracker.resolve_calendar_schedule(tracker, dates, env)

    def records_on_calendar(owner, contract, config):
        # schedule 1 as booked (``_booked_schedule_one_records``: under EXPIRY paid with the note it ends)
        recs = (owner._booked_schedule_one_records(contract, env) if config is contract.barrier_config
                else owner._schedule_records(contract, env, config))
        due = [owner._record_first_due(dates, r, contract) for r in recs]
        return (
            np.array(due, dtype=np.int64),
            np.array([float(r["barrier"]) if r["barrier"] is not None else np.nan for r in recs], dtype=float),
            np.array([float(r["payoff"]) for r in recs], dtype=float),
            np.array([owner._settlement_position(dates, r["settlement_date"], d) for r, d in zip(recs, due)],
                     dtype=np.int64),
            np.array([float(r["settlement_time"]) - float(r["time"]) for r in recs], dtype=float),
        )

    def placement(owner: KOResetLifecycleTracker) -> SchedulePlacement:
        contract = owner.contract(env)
        due, barrier, payoff, settle, delay = records_on_calendar(owner, contract, contract.post_barrier_config)
        timing = owner._final_timing(env)
        final_due = owner._first_due(dates, lambda day, vp: owner._timing_is_due(day, vp, timing), contract)
        return SchedulePlacement(
            ko_due_day=due, ko_barrier=barrier, ko_payoff=payoff, ko_settlement_day=settle, ko_settlement_delay=delay,
            final_due_day=int(final_due),
            final_settlement_day=int(owner._settlement_position(
                dates, owner._terminal_payment_date(contract, timing, base=owner._schedule_two_base()), final_due)),
            final_settlement_delay=float(timing.payment_time) - float(timing.determination_time),
            final_tenor=_or_nan(owner.final_contract_tenor(env)),
        )

    rebased = product.post_ko_mode == PostKOScheduleMode.REBASED
    absolute = None
    place = None
    if rebased:
        _refuse_ambiguous_anchors(base, product)
        memo: Dict[int, SchedulePlacement] = {}

        def place(knock_in_day: int) -> SchedulePlacement:
            hit = memo.get(knock_in_day)
            if hit is None:
                scratch = KOResetLifecycleTracker(
                    product=product, quantity=tracker.quantity,
                    lifecycle=AutocallableLifecycleState(
                        knocked_in=True, ki_date=pd.Timestamp(dates[knock_in_day]).normalize().to_pydatetime(),
                        knock_in_anchor=tracker.knock_in_anchor_on(dates, knock_in_day, env)),
                    start_date=tracker.start_date, date_resolver=tracker._date_resolver,
                )
                hit = memo[knock_in_day] = placement(scratch)
            return hit
    else:
        absolute = placement(tracker)

    ko_due, ko_barrier, ko_payoff, ko_settle, ko_delay = records_on_calendar(tracker, product, product.barrier_config)
    last = tracker._last_pre_record(product, env)
    pre_due = tracker._first_due(dates, lambda day, vp: tracker._record_is_due(day, vp, last), product)
    pre_timing = tracker._pre_timing(product, env, last)
    pre_settle = tracker._settlement_position(dates, tracker._terminal_payment_date(product, pre_timing), pre_due)
    pre_delay = float(pre_timing.payment_time) - float(pre_timing.determination_time)

    # the latest terminal the calendar may have to hold: the knocked-in maturity (the exercise, R5) of the last
    # knock-in day (a late-close extension is monotone in the knock-in day, so it still ends last)
    if rebased:
        knock_in_days = [int(d) for d in base.ki_due_day if d >= 0 and (pre_due < 0 or d <= pre_due)]
        latest = place(max(knock_in_days)) if knock_in_days else None
    else:
        latest = absolute
    if latest is not None:
        terminal = (latest.final_due_day, latest.final_settlement_day, latest.final_settlement_delay)
    else:
        terminal = (int(pre_due), int(pre_settle), pre_delay)

    values = {f.name: getattr(base, f.name) for f in fields(CalendarSchedule)}
    values.update(
        ko_due_day=ko_due, ko_barrier=ko_barrier, ko_payoff=ko_payoff, ko_settlement_day=ko_settle,
        ko_settlement_delay=ko_delay, terminal_due_day=int(terminal[0]), terminal_settlement_day=int(terminal[1]),
        terminal_settlement_delay=float(terminal[2]),
    )
    return KOResetCalendarSchedule(
        **values, pre_due_day=int(pre_due), pre_settlement_day=int(pre_settle), pre_settlement_delay=pre_delay,
        pre_tenor=_or_nan(tracker.pre_contract_tenor(env)), rebased=rebased, absolute=absolute, place=place,
    )


def _ki_count(config: Any) -> int:
    """How many knock-in observations a barrier config carries (``BarrierConfig._side_count``)."""
    return BarrierConfig._side_count(config.ki_observation_schedule, config.ki_observation_dates)


def _or_nan(tenor: Optional[float]) -> float:
    """A calendar schedule's tenor field: NaN where the contract reads none (not annualized)."""
    return float("nan") if tenor is None else float(tenor)


def _day_grid(time: float) -> float:
    """A whole-day time as exactly ``k / 365``; an off-day time unchanged."""
    return time if is_off_day(time) else round(float(time) * DAYS_PER_YEAR) / DAYS_PER_YEAR


def _on_the_day_grid(contract: Any) -> Any:
    """A converted REBASED copy's schedule 2 and maturity on the tracker's day grid (review finding C2).

    The knock-in time is whole days and every snapped offset is whole days, so each converted observation is a whole
    day, but the float sum ``k1 / 365 + k2 / 365`` can sit an ulp off ``(k1 + k2) / 365``: ageing by the elapsed days
    then left the record ~1e-17 years ahead on the very close that observed it (QUAD raised on it). Each observation
    becomes exactly ``k / 365``, its settlement lag kept; accrual periods are untouched (timing only).
    """
    schedule = contract.post_barrier_config.ko_observation_schedule
    records = []
    for record in schedule.records:
        time = record.observation_time
        if time is None or record.observation_date is not None:
            records.append(record)
            continue
        grid = _day_grid(time)
        settlement = record.settlement_time
        if settlement is not None:
            settlement = grid + (float(settlement) - float(time))
        records.append(replace(record, observation_time=grid, settlement_time=settlement))
    contract.post_barrier_config = replace(
        contract.post_barrier_config, ko_observation_schedule=replace(schedule, records=records))
    if contract.exercise_date is None and isinstance(contract.maturity, (int, float)):
        contract.maturity = _day_grid(contract.maturity)
    return contract


def _refuse_ambiguous_anchors(base: CalendarSchedule, product: Any) -> None:
    """A REBASED path is keyed by its knock-in day. When knock-in records due on one close carry different levels,
    which of them fired -- the anchor its accrual hangs from -- depends on the path's spot, not on the day."""
    if not product.knock_in_anchor_required():
        return
    levels: Dict[int, set] = {}
    for day, level in zip(base.ki_due_day, base.ki_barrier):
        if day >= 0:
            levels.setdefault(int(day), set()).add(float(level))
    clash = sorted(day for day, seen in levels.items() if len(seen) > 1)
    if clash:
        raise ValidationError(
            "KO-reset snowball (REBASED): knock-in records with different levels fall due on one close of the run "
            f"calendar (positions {clash}); the record that fires, and so the anchor schedule 2 accrues from, would "
            "depend on the path's spot. Simulated paths key a knocked-in path by its knock-in day only."
        )


def tracker_for(product: Any, **kwargs):
    """The tracker a product's rules need: the DCN's (W14b), KO-reset, or the snowball/Phoenix one."""
    from quantark.asset.equity.product.option.dcn_option import DCNOption
    from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption

    if isinstance(product, DCNOption):
        from .dcn import DCNLifecycleTracker

        return DCNLifecycleTracker(product=product, **kwargs)
    cls = KOResetLifecycleTracker if isinstance(product, KnockOutResetSnowballOption) else AutocallableLifecycleTracker
    return cls(product=product, **kwargs)
