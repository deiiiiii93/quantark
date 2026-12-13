"""
Lifecycle tracking for autocallable products (Snowball, Phoenix).

Extracted from the replay's ``ProductReplay`` (now
``quantark/backtest/replay/product_replay.py``); the
event-detection logic is unchanged. Differences from the original:

- Methods return ``LifecycleEvent`` objects instead of appending dict rows to
  sink lists; the caller decides how to record them.
- The market-calendar lookup is an injected ``date_resolver`` callable
  (``ProductReplay`` passes its market-data resolver; the dynamic scenario
  engine uses the default identity resolver because its simulation days are
  consecutive calendar days).

``start_date`` may be ``None`` at construction and assigned later (the OTC
backtest engine sets it at the top of ``run()``); it must be set before any
observation method is called.

One clock (tracker clock decision A, 2026-10-09): every time the tracker
measures -- a numeric record's date, the pricing copy's ageing, the numeric
valuation point, the terminal's due day, a ledger entry's time -- runs from
``lifecycle_clock_origin``: a dated contract's ``initial_date`` when it has
one, else the run's ``start_date``. A numeric contract (no dates at all, clock
rule 2026-10-26) counts from the run's start, so it books what its dated twin
books when it is booked aged to that day.

Records dated before ``start_date`` (decision 2): a knock-out, knock-in or
coupon record whose date lies before the run, and that the caller did not
carry as observed, was observed before the run. It is marked observed and never
tested against the run's first close: it did not knock out or knock in, and a
coupon there is history (a memory coupon was paid, so nothing is memorized). A
record dated ON ``start_date`` is today's and is tested on that close.

A contract whose maturity falls before ``start_date`` (user ruling
2026-10-09, the same strictly-before rule) matured before the run: it is never
settled in it. The tracker warns once (``MaturedBeforeRunWarning``) and marks
it dead with no ledger entry, so the run books no terminal cash and values it at
zero on every day (``retire_if_matured_before_run``).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import timedelta
from typing import Any, Callable, Dict, List, Optional

import warnings

import numpy as np
import pandas as pd

from quantark.asset.equity.engine.settlement_support import (
    resolve_terminal_timing,
)
from quantark.asset.equity.product.option.accrual import knock_in_anchor_for
from quantark.asset.equity.product.option.contract_clock import canonicalize_contract_clock
from quantark.asset.equity.product.option.observation_schedule import LIFECYCLE_KNOCKED_IN, ObservationSchedule
from quantark.asset.equity.product.option.phoenix_option import PhoenixOption
from quantark.asset.equity.settlement import SettlementLagUnit
from quantark.priceenv import PricingEnvironment
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_zero
from quantark.util.run_fixings import participates

from .events import LifecycleEvent, LifecycleEventType
from .cashflows import RealizedCashflow, ValuationPoint
from .snapping import snap_contract
from .state import AutocallableLifecycleState

#: Ledger metadata key: the contractual coupon periods a memory coupon released
#: as arrears alongside the period named by its own cashflow id.
COUPON_ARREARS_INDICES = "coupon_arrears_indices"

#: Ledger id prefix (``knock-in:{record}``) and event metadata key of a knock-in-termination snowball's settlement.
KI_TERMINATION_ID = "knock-in"

DateResolver = Callable[[pd.Timestamp], pd.Timestamp]


def _terminates_at_knock_in(product: Any) -> bool:
    """A knock-in-termination snowball (spec 2026-12-10 N1): its knock-in ends the note."""
    from quantark.asset.equity.product.option.ki_termination_snowball_option import (
        KnockInTerminationSnowballOption,
    )

    return isinstance(product, KnockInTerminationSnowballOption)


def _identity_date_resolver(date: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(date).normalize()


class MaturedBeforeRunWarning(UserWarning):
    """A contract matured before the run's ``start_date``: it is not settled in the run, books no cash and is valued
    at zero on every day (user ruling 2026-10-09)."""


def lifecycle_clock_origin(product: Any, start_date) -> Optional[pd.Timestamp]:
    """The day a lifecycle measures every time from: a dated contract's ``initial_date`` when set, else the run's
    ``start_date``.

    The tracker's one clock (decision A, 2026-10-09). Under the clock rule (2026-10-26) a numeric contract carries no
    date at all (its times count from the day it is booked on), so its origin is the run's start: its records are
    dated from it, the pricing copy is aged by the time since it, and its valuation point, terminal and ledger entries
    read their times off it. ``None`` when neither date is known. The value is returned as given (not normalized):
    each consumer keeps its own day arithmetic.
    """
    initial = getattr(product, "initial_date", None)
    origin = initial if initial is not None else start_date
    return None if origin is None else pd.Timestamp(origin)


class AutocallableLifecycleTracker:
    """
    Tracks realized lifecycle state of one autocallable product and detects
    KO / KI / coupon / maturity events from daily closes.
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
        # The snapped contract (spec 2026-10-08 section 4a): every numeric observation time on the
        # day this tracker observes it, so every consumer that builds from it agrees with the tracker.
        # The contract's own knock-in flag (``knocked_in_at_valuation``) seeds the state, as the KO-reset tracker
        # does; it was overwritten by a fresh not-knocked-in state, silently pricing a flagged contract as not
        # knocked in (0.16.0 run 6, D7). A flag an explicit state contradicts is refused, not overwritten.
        flagged = bool(getattr(product, LIFECYCLE_KNOCKED_IN, False))
        if lifecycle is None:
            lifecycle = AutocallableLifecycleState(knocked_in=flagged)
            if flagged:
                lifecycle.ki_date = getattr(product, "_otc_lifecycle_knock_in_date", None)
                lifecycle.knock_in_anchor = getattr(product, "_otc_lifecycle_knock_in_anchor", None)
        elif flagged and not lifecycle.knocked_in:
            raise ValidationError(
                f"{type(product).__name__} is flagged knocked_in_at_valuation but the lifecycle state given with it "
                "is not knocked in: pass a knocked-in state, or the contract without the flag"
            )
        self.product = snap_contract(product)
        self.quantity = float(quantity)
        self.lifecycle = lifecycle
        self.start_date = start_date
        self.has_lifecycle = has_lifecycle
        self._date_resolver = date_resolver or _identity_date_resolver
        self._matured_before_run = False
        self._maturity_checked_for: Optional[pd.Timestamp] = None

    # ------------------------------------------------------------------
    # Pricing-product construction (mirrors ProductReplay)
    # ------------------------------------------------------------------

    @property
    def clock_origin(self) -> Optional[pd.Timestamp]:
        """The tracker's one clock origin (``lifecycle_clock_origin`` of its contract and ``start_date``)."""
        return lifecycle_clock_origin(self.product, self.start_date)

    def _before_run(self, record: Dict[str, Any]) -> bool:
        """Whether ``record`` is dated before the run's ``start_date`` (decision 2: observed before the run, never
        tested). A record dated on ``start_date`` is not: it is tested on the first close."""
        if record.get("date") is None or self.start_date is None:
            return False
        return pd.Timestamp(record["date"]).normalize() < pd.Timestamp(self.start_date).normalize()

    def _timing_date(self, timing) -> Optional[pd.Timestamp]:
        """The close a terminal timing falls due on: its determination date, or the clock origin plus its
        determination time in whole days (``_timing_is_due``'s rule)."""
        if timing.determination_date is not None:
            return pd.Timestamp(timing.determination_date).normalize()
        origin = self.clock_origin
        if origin is None:
            return None
        return origin.normalize() + timedelta(days=int(round(float(timing.determination_time) * 365.0)))

    def terminal_date(self, env: PricingEnvironment) -> Optional[pd.Timestamp]:
        """The day the contract's terminal falls due on (its maturity)."""
        product = self.product
        return self._timing_date(resolve_terminal_timing(product, self._schedule_resolution_env(product, env)))

    def matured_before_run(self, env: PricingEnvironment) -> bool:
        """Whether the contract's terminal falls due strictly before ``start_date`` (the decision-2 rule): it matured
        before the run. A maturity ON ``start_date`` is settled on the first close."""
        if self.start_date is None:
            return False
        maturity = self.terminal_date(env)
        return maturity is not None and maturity < pd.Timestamp(self.start_date).normalize()

    def retire_if_matured_before_run(self, env: PricingEnvironment) -> bool:
        """Retire a live contract that matured before the run (user ruling 2026-10-09): warn once, and mark it dead
        with no ledger entry, so the run books no terminal cash and values it at zero. True when the contract is
        (now, or already) retired by this rule; idempotent."""
        if self._matured_before_run:
            return True
        if not self.lifecycle.alive or self.start_date is None:
            return False
        # Checked once per run start: an event in the run can only move the maturity later (a KO-reset's knock-in
        # on a close of the run), never before the start.
        start = pd.Timestamp(self.start_date).normalize()
        if self._maturity_checked_for == start:
            return False
        self._maturity_checked_for = start
        if not self.matured_before_run(env):
            return False
        maturity = self.terminal_date(env)
        warnings.warn(
            MaturedBeforeRunWarning(
                f"{type(self.product).__name__} matured on {maturity.date()}, before the run start "
                f"{pd.Timestamp(self.start_date).date()}: it is not settled in the run, books no cash and is "
                "valued at zero"
            ),
            stacklevel=2,
        )
        self.lifecycle.mark_matured_before_run(maturity.to_pydatetime())
        self._matured_before_run = True
        return True

    @property
    def lifecycle_contract(self) -> Any:
        """The snapped contract every consumer builds from (spec 2026-10-08 section 4a)."""
        return self.product

    def _contract_for_pricing(self, pricing_env: Optional[PricingEnvironment] = None) -> Any:
        """The contract the pricing copy ages; a subclass may convert it first (KO-reset REBASED, which reads the
        environment's settlement calendar)."""
        product = deepcopy(self.product)
        setattr(product, "_otc_lifecycle_knocked_in", self.lifecycle.knocked_in)
        setattr(product, "_otc_lifecycle_knock_in_anchor", self.lifecycle.knock_in_anchor)
        return product

    def _age_extra(self, product: Any, elapsed: float, date, pricing_env, keep_landing: bool) -> None:
        """Age schedules beyond ``barrier_config`` (none for snowball and Phoenix)."""

    def product_for_lifecycle(self) -> Any:
        """
        Return a copy of the product carrying the current knocked-in state.

        Used for event observation; the copy's ``_otc_lifecycle_knocked_in``
        attribute reflects the tracker's lifecycle state.
        """
        product = deepcopy(self.product)
        setattr(product, "_otc_lifecycle_knocked_in", self.lifecycle.knocked_in)
        setattr(product, "_otc_lifecycle_knock_in_anchor", self.lifecycle.knock_in_anchor)
        return product

    def product_for_pricing(
        self, date: pd.Timestamp, pricing_env: PricingEnvironment, *, initial: bool = False
    ) -> Any:
        """
        Return a time-decayed copy of the product for pricing on ``date``.

        The copy is aged by the time since ``clock_origin`` (the contract's
        ``initial_date`` when set, else ``start_date``); with neither, no time
        decay or barrier-schedule shift is applied (elapsed defaults to 0.0).
        The returned product's ``_otc_lifecycle_knocked_in`` attribute
        reflects the current lifecycle state.

        ``initial`` is the run's first valuation, before its first close is
        observed: a record due that day is still pending and kept at time 0.
        Otherwise (a post-close valuation) the day's records have been
        applied and are gone.
        """
        product = self._contract_for_pricing(pricing_env)
        origin = self.clock_origin
        # whole days, as ``_valuation_point`` and the record dates count them: a booked ``initial_date`` carrying a
        # time of day must not age the copy one day less than the close that books the record
        elapsed = 0.0 if origin is None else max(
            0.0, (pd.Timestamp(date).normalize() - origin.normalize()).days / 365.0)
        return self.age_copy(product, elapsed, date, pricing_env, initial=initial, decay_maturity=origin is not None)

    def age_copy(
        self, product: Any, elapsed: float, date, pricing_env: PricingEnvironment, *, initial: bool,
        decay_maturity: bool = True,
    ) -> Any:
        """Age the pricing copy ``product`` (mutated and returned) by ``elapsed`` years to ``date``: the maturity, the
        barrier schedules and the banked accrual, as ``product_for_pricing`` ages its copy. ``initial`` keeps a record
        due on ``date`` at time 0 (before that day's close)."""
        if (
            getattr(product, "exercise_date", None) is None
            and getattr(product, "maturity", None) is not None
            and decay_maturity
        ):
            if participates(product):
                # a run-fixings product's records move with its maturity (spec 2026-10-09 run fixings §3.5). No
                # floor: on its maturity day the maturity is exactly 0.0 and the contract prices its settled value,
                # equal to its dated twin on the exercise date (W8, user ruling 2026-10-09 option (a); this
                # replaces the run-fixings plan's Ruling 12, which kept the trackers' 1e-8 floor). Past it the
                # maturity is negative and pricing refuses, as the dated twin past its exercise date does.
                product = product.with_time_elapsed(elapsed)
            else:
                product.maturity = max(float(product.maturity) - elapsed, 1e-8)
        barrier_config = getattr(product, "barrier_config", None)
        if barrier_config is not None and hasattr(barrier_config, "time_shift"):
            # The shift is kept even when nothing survives it.  An aged
            # contract with every observation behind it is its terminal
            # payoff, and that is what an emptied schedule says; falling
            # back to the ORIGINAL schedule instead would re-arm
            # observations that have already happened, against a maturity
            # that has gone on decaying.
            shifted_config, _dropped_all = barrier_config.time_shift(
                elapsed,
                pd.Timestamp(date).to_pydatetime(),
                pricing_env,
                keep_landing=initial,
            )
            if shifted_config is not None and not initial:
                shifted_config = drop_observed_residue(shifted_config)
            if shifted_config is not None:
                dropped = barrier_config.ko_observation_count - shifted_config.ko_observation_count
                product.barrier_config = shifted_config
                # The accrual has to move with the schedule.  This path
                # shifts the barrier config directly rather than going
                # through ``product.time_shift``, so it banks the elapsed
                # period itself: without it a contract with no
                # ``initial_date`` loses exactly that much off every
                # surviving coupon, and explicit accrual factors slide
                # onto observations that have already paid.
                accrual = getattr(product, "accrual_config", None)
                if accrual is not None and hasattr(accrual, "shifted"):
                    product.accrual_config = accrual.shifted(elapsed, dropped, barrier_config.ko_observation_schedule)
        self._age_extra(product, elapsed, pd.Timestamp(date).to_pydatetime(), pricing_env, initial)
        # this path ages the configs directly, not through the decorated ``time_shift``: snap the aged clock here
        # (a landing kept at 0.0 next to an equal settlement's ~1e-17 residue; CP1 finding 4)
        canonicalize_contract_clock(product)
        return product

    # ------------------------------------------------------------------
    # Event detection (mirrors ProductReplay.apply_lifecycle_events)
    # ------------------------------------------------------------------

    def observe(
        self, date: pd.Timestamp, product: Any, env: PricingEnvironment, spot: float
    ) -> List[LifecycleEvent]:
        """Detect KO / KI / coupon events at this day's close."""
        timestamp = pd.Timestamp(date).to_pydatetime()
        valuation_point = self._valuation_point(date, product)
        self.lifecycle.valuation_point = valuation_point
        if self.retire_if_matured_before_run(env):
            return []
        if not self.lifecycle.alive:
            return []
        if not self.has_lifecycle:
            return []
        events: List[LifecycleEvent] = []

        ko_records = self._scheduled_records(product, env, "ko")
        ko_disabled_after_ki = bool(
            self.lifecycle.knocked_in
            and getattr(product.barrier_config, "disable_ko_after_ki", False)
        )
        if not ko_disabled_after_ki:
            for idx, rec in enumerate(ko_records):
                if idx in self.lifecycle.observed_ko_indices:
                    continue
                if not self._record_is_due(date, valuation_point, rec):
                    continue
                self.lifecycle.observed_ko_indices.add(idx)
                if self._before_run(rec):
                    # observed before the run: not knocked out, and its coupon (a Phoenix's) is history
                    if isinstance(product, PhoenixOption):
                        self.lifecycle.observed_coupon_indices.add(idx)
                    continue
                if self._barrier_hit(spot, rec["barrier"], product.is_reverse, is_ko=True):
                    # A Phoenix knock-out settles this period's coupon too (the engines add
                    # it to the knock-out payoff), and it is the last chance for memorized
                    # arrears. Book it before the knock-out ends the position.
                    if (
                        isinstance(product, PhoenixOption)
                        and idx not in self.lifecycle.observed_coupon_indices
                    ):
                        # The release rule (spec 3B decision 4): a knock-out that misses this
                        # period's coupon still pays the memorized arrears, at its settlement.
                        released = self._release_phoenix_arrears(
                            product, idx, rec, date, spot, valuation_point
                        )
                        if released is not None:
                            events.append(released)
                        coupon_event = self._observe_phoenix_coupon(
                            product, idx, rec, date, spot, valuation_point
                        )
                        if coupon_event is not None:
                            events.append(coupon_event)
                    before = self._state_snapshot()
                    payoff = float(rec.get("payoff", 0.0))
                    cashflow = self.quantity * payoff
                    settlement_date = rec.get("settlement_date")
                    if settlement_date is not None:
                        settlement_date = pd.Timestamp(settlement_date).to_pydatetime()
                    realized = self._record_cashflow(
                        LifecycleEventType.KNOCK_OUT,
                        f"knock-out:{idx}",
                        cashflow,
                        rec,
                        valuation_point,
                    )
                    if self.lifecycle.mark_ko(
                        timestamp,
                        cashflow,
                        settlement_date=settlement_date,
                        realized_cashflow=realized,
                        valuation_point=valuation_point,
                    ):
                        events.append(
                            LifecycleEvent(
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
                                metadata={
                                    "payoff": payoff,
                                    "settlement_date": settlement_date,
                                },
                            )
                        )
                    return events

        ki_observation_type = getattr(product.barrier_config, "ki_observation_type", None)
        ki_continuous = getattr(product, "has_ki_barrier", False) and (
            product.barrier_config.ki_continuous
            or getattr(ki_observation_type, "name", None) == "CONTINUOUS"
        )
        if ki_continuous:
            barrier = product.barrier_config.ki_barrier
            if isinstance(barrier, list):
                barrier = barrier[0]
            if self._barrier_hit(spot, float(barrier), product.is_reverse, is_ko=False):
                before = self._state_snapshot()
                if self.lifecycle.mark_ki(pd.Timestamp(date).to_pydatetime()):
                    events.append(
                        LifecycleEvent(
                            event_type=LifecycleEventType.KNOCK_IN,
                            date=date,
                            spot=spot,
                            observation_index=None,
                            barrier=float(barrier),
                            payoff=0.0,
                            cashflow=0.0,
                            terminates_position=False,
                            state_before=before,
                            state_after=self._state_snapshot(),
                            metadata={"monitoring": "daily_close"},
                        )
                    )
        else:
            ki_records = self._scheduled_records(product, env, "ki")
            contract_ki = self._contract_ki_records(product) if ki_records else []
            terminates = _terminates_at_knock_in(product)
            for idx, rec in enumerate(ki_records):
                if idx in self.lifecycle.observed_ki_indices:
                    continue
                if not self._record_is_due(date, valuation_point, rec):
                    continue
                self.lifecycle.observed_ki_indices.add(idx)
                if self._before_run(rec):
                    continue                    # observed before the run: not knocked in
                if terminates and self._barrier_hit(spot, rec["barrier"], product.is_reverse, is_ko=False):
                    # a knock-in-termination snowball: the knock-in (no knock-out won this close, tested above)
                    # ends the note and fixes its settlement on this close (spec 2026-12-10 D7/D9/D12c-d)
                    terminated = self._terminate_at_knock_in(idx, rec, date, product, env, spot, valuation_point)
                    if terminated is not None:
                        events.append(terminated)
                    return events
                if self._barrier_hit(spot, rec["barrier"], product.is_reverse, is_ko=False):
                    before = self._state_snapshot()
                    # the anchor is the record whose test fired, at its contractual fixing (spec §5.1)
                    anchor = knock_in_anchor_for(contract_ki[idx], idx)
                    if self.lifecycle.mark_ki(pd.Timestamp(date).to_pydatetime(), anchor):
                        events.append(
                            LifecycleEvent(
                                event_type=LifecycleEventType.KNOCK_IN,
                                date=date,
                                spot=spot,
                                observation_index=idx,
                                barrier=rec["barrier"],
                                payoff=0.0,
                                cashflow=0.0,
                                terminates_position=False,
                                state_before=before,
                                state_after=self._state_snapshot(),
                            )
                        )

        if isinstance(product, PhoenixOption):
            for idx, rec in enumerate(ko_records):
                if idx in self.lifecycle.observed_coupon_indices:
                    continue
                if not self._record_is_due(date, valuation_point, rec):
                    continue
                if self._before_run(rec):
                    # a coupon dated before the run is history: paid (memory) or not owed, nothing memorized
                    self.lifecycle.observed_coupon_indices.add(idx)
                    continue
                event = self._observe_phoenix_coupon(
                    product, idx, rec, date, spot, valuation_point
                )
                if event is not None:
                    events.append(event)

        return events

    def _terminate_at_knock_in(
        self, idx: int, rec: Dict[str, Any], date: pd.Timestamp, product: Any, env: PricingEnvironment,
        spot: float, valuation_point: ValuationPoint,
    ) -> Optional[LifecycleEvent]:
        """Book a knock-in-termination snowball's knock-in on knock-in record ``idx``: the note ends and its settlement
        ``get_knock_in_settlement`` on this close is due at the record's settlement (D9: its own settlement time, else
        the observation). A KNOCK_IN event that terminates the position, ledger id ``knock-in:{idx}``."""
        before = self._state_snapshot()
        payoff = float(product.get_knock_in_settlement(spot, self._schedule_resolution_env(product, env)))
        cashflow = self.quantity * payoff
        settlement_date = rec.get("settlement_date")
        if settlement_date is not None:
            settlement_date = pd.Timestamp(settlement_date).to_pydatetime()
        realized = self._record_cashflow(
            LifecycleEventType.KNOCK_IN, f"{KI_TERMINATION_ID}:{idx}", cashflow, rec, valuation_point,
        )
        if not self.lifecycle.mark_ki_termination(
            pd.Timestamp(date).to_pydatetime(), cashflow, settlement_date=settlement_date,
            realized_cashflow=realized, valuation_point=valuation_point,
        ):
            return None
        return LifecycleEvent(
            event_type=LifecycleEventType.KNOCK_IN,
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
            metadata={"payoff": payoff, "settlement_date": settlement_date, KI_TERMINATION_ID: True},
        )

    def _observe_phoenix_coupon(
        self,
        product: Any,
        idx: int,
        rec: dict,
        date: pd.Timestamp,
        spot: float,
        valuation_point: Any,
    ) -> Optional[LifecycleEvent]:
        """Settle coupon period ``idx``: pay it (with any memorized arrears), or memorize it.

        The amount is the one the engines pay for the same periods -- each period's own
        ``principal x rate x fraction``, summed over the arrears a memory coupon releases.
        """
        self.lifecycle.observed_coupon_indices.add(idx)
        if not product.is_coupon_triggered(spot, idx):
            if product.has_memory_coupon:
                self.lifecycle.missed_coupon_indices.add(idx)
                self.lifecycle.coupon_memory_count += 1
            return None

        memorized = (
            sorted(self.lifecycle.missed_coupon_indices)
            if product.has_memory_coupon
            else []
        )
        payoff = float(product.get_coupon_payoff(idx)) + sum(
            float(product.get_coupon_payoff(i)) for i in memorized
        )
        return self._book_phoenix_coupon(product, idx, rec, date, spot, valuation_point, payoff, memorized)

    def _release_phoenix_arrears(
        self,
        product: Any,
        idx: int,
        rec: dict,
        date: pd.Timestamp,
        spot: float,
        valuation_point: Any,
    ) -> Optional[LifecycleEvent]:
        """At a knock-out that misses period ``idx``'s coupon, pay the memorized arrears (the release rule,
        spec 3B decision 4); ``None`` when the coupon triggers (it pays them itself) or nothing is owed."""
        if not product.has_memory_coupon or product.is_coupon_triggered(spot, idx):
            return None
        memorized = sorted(self.lifecycle.missed_coupon_indices)
        if not memorized:
            return None
        payoff = sum(float(product.get_coupon_payoff(i)) for i in memorized)
        return self._book_phoenix_coupon(product, idx, rec, date, spot, valuation_point, payoff, memorized)

    def _book_phoenix_coupon(
        self,
        product: Any,
        idx: int,
        rec: dict,
        date: pd.Timestamp,
        spot: float,
        valuation_point: Any,
        payoff: float,
        memorized: list,
    ) -> LifecycleEvent:
        """Book one coupon entry ``coupon:{idx}`` of ``payoff`` per unit, settled with record ``rec``,
        releasing ``memorized`` arrears periods."""
        before = self._state_snapshot()
        coupon = self.quantity * payoff
        realized = self._record_cashflow(
            LifecycleEventType.COUPON,
            f"coupon:{idx}",
            coupon,
            rec,
            valuation_point,
            # A memory coupon settles several contractual periods in one entry.
            # Naming them keeps the ledger reconcilable against the contract's
            # own per-period cash table instead of this period's amount alone.
            metadata={COUPON_ARREARS_INDICES: tuple(memorized)} if memorized else None,
        )
        self.lifecycle.add_cashflow(
            coupon,
            realized_cashflow=realized,
            valuation_point=valuation_point,
        )
        self.lifecycle.missed_coupon_indices.clear()
        self.lifecycle.coupon_memory_count = 0
        return LifecycleEvent(
            event_type=LifecycleEventType.COUPON,
            date=date,
            spot=spot,
            observation_index=idx,
            barrier=product.get_coupon_barrier_at(idx),
            payoff=payoff,
            cashflow=coupon,
            realized_cashflow=realized,
            terminates_position=False,
            state_before=before,
            state_after=self._state_snapshot(),
            metadata={"memorized_periods": memorized} if memorized else {},
        )

    def settle_maturity_if_due(
        self,
        date: pd.Timestamp,
        product: Any,
        env: PricingEnvironment,
        spot: float,
        *,
        settled_product: Any = None,
        previous_spot: Optional[float] = None,
    ) -> Optional[LifecycleEvent]:
        """Determine the terminal payoff once contractual maturity is reached.

        ``product`` (the lifecycle copy) decides the timing. A run-fixings participant (an Asian or a range
        accrual, ``participates``) settles from ``settled_product``, the run-fixed copy its run recorded on this
        date, through ``settled_maturity_payoff`` (spec 2026-10-13 I7 / A3); without it the maturity is refused,
        since the lifecycle copy carries none of the run's fixings. On the maturity date itself the maturity spot
        is ``spot``; on a later run date (the run's clock skipped the maturity date) it is ``previous_spot``, the
        spot of the run instant before the maturity (the W6 gap rule, ``gap=True`` on the event and the ledger
        entry), and the entry keeps the contract's own determination and payment timing. Another product with
        ``settled_maturity_payoff`` (an Asian booked without records) settles from what it carries, or refuses.
        """
        valuation_point = self._valuation_point(date, product)
        self.lifecycle.valuation_point = valuation_point
        if self.retire_if_matured_before_run(env) or not self.lifecycle.alive:
            return None
        schedule_env = self._schedule_resolution_env(product, env)
        timing = resolve_terminal_timing(product, schedule_env)
        if not self._timing_is_due(date, valuation_point, timing):
            return None

        if participates(product):
            if settled_product is None:
                raise ValidationError(
                    f"{type(product).__name__} settles its maturity from the run-fixed copy that records the run's "
                    "fixings (settled_product); the lifecycle copy carries none of them"
                )
            gap = self._due_after_determination(date, valuation_point, timing)
            if gap and previous_spot is None:
                raise ValidationError(
                    f"{type(product).__name__} matured between run instants: its maturity fixing is decided at the "
                    "previous run instant's spot (W6 gap rule), and none was given (previous_spot)"
                )
            maturity_spot = float(previous_spot) if gap else float(spot)
            payoff = float(settled_product.settled_maturity_payoff(maturity_spot, env))
            return self._book_maturity(
                date, spot, payoff, timing, valuation_point,
                metadata={"maturity_spot": maturity_spot, "gap": gap}, contract_timing=gap,
            )
        if callable(getattr(product, "settled_maturity_payoff", None)):
            # an Asian booked without records: not a participant, it settles from what it carries or refuses
            payoff = float(product.settled_maturity_payoff(spot, env))
        elif isinstance(product, PhoenixOption):
            # Phoenix takes the knock-in state second and the environment by keyword; the snowball
            # call below raised TypeError for every Phoenix alive at maturity. Its coupons are
            # ledger entries of their own (``_observe_phoenix_coupon``), so none is folded in here.
            payoff = float(
                product.get_payoff(
                    spot,
                    knocked_in=self.lifecycle.knocked_in,
                    accumulated_coupons=0.0,
                    pricing_env=env,
                )
            )
        else:
            payoff = float(
                product.get_payoff(spot, env, knocked_in=self.lifecycle.knocked_in)
            )
        return self._book_maturity(date, spot, payoff, timing, valuation_point)

    def _book_maturity(
        self,
        date: pd.Timestamp,
        spot: float,
        payoff: float,
        timing,
        valuation_point: ValuationPoint,
        *,
        metadata: Optional[Dict[str, Any]] = None,
        contract_timing: bool = False,
    ) -> Optional[LifecycleEvent]:
        """Book a maturity of ``payoff`` per unit, settled with ``timing``; the MATURITY event or ``None``.

        ``metadata`` goes on the event and the ledger entry. ``contract_timing`` keeps a numeric entry on the
        contract's own determination / payment times instead of today's valuation time (a maturity booked after
        its instant)."""
        timestamp = pd.Timestamp(date).to_pydatetime()
        before = self._state_snapshot()
        cashflow = self.quantity * payoff
        realized = self._timing_cashflow(
            LifecycleEventType.MATURITY,
            "maturity",
            cashflow,
            timing,
            valuation_point,
            metadata=metadata,
            contract_timing=contract_timing,
        )
        if self.lifecycle.mark_maturity(
            timestamp,
            cashflow,
            realized_cashflow=realized,
            valuation_point=valuation_point,
        ):
            return LifecycleEvent(
                event_type=LifecycleEventType.MATURITY,
                date=date,
                spot=spot,
                observation_index=None,
                barrier=None,
                payoff=payoff,
                cashflow=cashflow,
                realized_cashflow=realized,
                terminates_position=True,
                state_before=before,
                state_after=self._state_snapshot(),
                metadata={"payoff": payoff, **(metadata or {})},
            )
        return None

    # ------------------------------------------------------------------
    # Calendar resolution (consumed by the simulated-path ensemble)
    # ------------------------------------------------------------------

    def resolve_calendar_schedule(
        self, dates: pd.DatetimeIndex, env: PricingEnvironment
    ) -> "CalendarSchedule":
        """Map this product's observations onto ``dates`` (one resolution).

        A vectorised replay needs to know, once, which day each observation
        first becomes due on; walking ``observe`` day by day would answer
        the same question one path at a time.  The records and the due rule
        here are the ones ``observe`` and ``settle_maturity_if_due`` use.
        """
        dates = pd.DatetimeIndex(dates)
        product = self.product

        def first_due(is_due) -> int:
            return self._first_due(dates, is_due, product)

        def settlement_position(settlement_date, due_day: int) -> int:
            return self._settlement_position(dates, settlement_date, due_day)

        def terminal_payment_date(timing) -> Optional[pd.Timestamp]:
            return self._terminal_payment_date(product, timing)

        ko_records = self._scheduled_records(product, env, "ko")
        ko_due, ko_barrier, ko_payoff, ko_settle, ko_delay = [], [], [], [], []
        for rec in ko_records:
            due = self._record_first_due(dates, rec, product)
            ko_due.append(due)
            ko_barrier.append(float(rec["barrier"]) if rec["barrier"] is not None else np.nan)
            ko_payoff.append(float(rec["payoff"]))
            ko_settle.append(settlement_position(rec["settlement_date"], due))
            ko_delay.append(float(rec["settlement_time"]) - float(rec["time"]))

        ki_observation_type = getattr(product.barrier_config, "ki_observation_type", None)
        ki_continuous = bool(
            getattr(product, "has_ki_barrier", False)
            and (
                product.barrier_config.ki_continuous
                or getattr(ki_observation_type, "name", None) == "CONTINUOUS"
            )
        )
        ki_due, ki_barrier = [], []
        ki_settle, ki_delay = [], []
        terminating = _terminates_at_knock_in(product)
        continuous_barrier: Optional[float] = None
        if ki_continuous:
            barrier = product.barrier_config.ki_barrier
            if isinstance(barrier, list):
                barrier = barrier[0]
            continuous_barrier = float(barrier)
        else:
            for rec in self._scheduled_records(product, env, "ki"):
                ki_due.append(self._record_first_due(dates, rec, product))
                ki_barrier.append(float(rec["barrier"]) if rec["barrier"] is not None else np.nan)
                if terminating:
                    ki_settle.append(settlement_position(rec["settlement_date"], ki_due[-1]))
                    ki_delay.append(float(rec["settlement_time"]) - float(rec["time"]))

        terminal_due, terminal_settle, terminal_delay = self._calendar_terminal(
            product, env, first_due, settlement_position, terminal_payment_date)
        return CalendarSchedule(
            dates=dates,
            ko_due_day=np.array(ko_due, dtype=np.int64),
            ko_barrier=np.array(ko_barrier, dtype=float),
            ko_payoff=np.array(ko_payoff, dtype=float),
            ko_settlement_day=np.array(ko_settle, dtype=np.int64),
            ki_due_day=np.array(ki_due, dtype=np.int64),
            ki_barrier=np.array(ki_barrier, dtype=float),
            ki_settlement_day=np.asarray(ki_settle, dtype=np.int64) if terminating else None,
            ki_settlement_delay=np.asarray(ki_delay, dtype=float) if terminating else None,
            ki_continuous=ki_continuous,
            ki_continuous_barrier=continuous_barrier,
            terminal_due_day=int(terminal_due),
            terminal_settlement_day=int(terminal_settle),
            is_reverse=bool(product.is_reverse),
            disable_ko_after_ki=bool(
                getattr(product.barrier_config, "disable_ko_after_ki", False)
            ),
            uses_date_timing=bool(self._uses_date_timing(product)),
            ko_settlement_delay=np.array(ko_delay, dtype=float),
            terminal_settlement_delay=terminal_delay,
            clock_origin=None if self.clock_origin is None else self.clock_origin.normalize(),
            matured_before_run=bool(self.matured_before_run(env)),
        )

    def _calendar_terminal(self, product, env, first_due, settlement_position, terminal_payment_date):
        """(due day, settlement day, settlement delay) of the contract's terminal on the run calendar."""
        timing = resolve_terminal_timing(product, self._schedule_resolution_env(product, env))
        terminal_due = first_due(lambda day, vp: self._timing_is_due(day, vp, timing))
        terminal_settle = settlement_position(terminal_payment_date(timing), terminal_due)
        return terminal_due, terminal_settle, float(timing.payment_time) - float(timing.determination_time)

    def _first_due(self, dates: pd.DatetimeIndex, is_due, product: Any) -> int:
        """The first position in ``dates`` whose close ``is_due(day, valuation_point)``; -1 past the end."""
        for d, day in enumerate(dates):
            if is_due(day, self._valuation_point(day, product)):
                return d
        return -1

    def _record_first_due(self, dates: pd.DatetimeIndex, record: Dict[str, Any], product: Any) -> int:
        """The position in ``dates`` whose close tests ``record``: -1 past the end, and -1 for a record dated before
        the run, which ``observe`` never tests (decision 2)."""
        if self._before_run(record):
            return -1
        return self._first_due(dates, lambda day, vp: self._record_is_due(day, vp, record), product)

    @staticmethod
    def _settlement_position(dates: pd.DatetimeIndex, settlement_date, due_day: int) -> int:
        """The first position on or after ``settlement_date`` (the due day when it has none); -1 past the end."""
        if due_day < 0:
            return -1
        if settlement_date is None:
            return due_day
        stamp = pd.Timestamp(settlement_date).normalize()
        later = np.flatnonzero(dates >= stamp)
        return int(later[0]) if later.size else -1

    def _terminal_payment_date(self, product: Any, timing, base=None) -> Optional[pd.Timestamp]:
        """The terminal payment day, on the same clock ``_scheduled_records`` uses (or ``base``'s)."""
        if getattr(timing, "payment_date", None) is not None:
            return pd.Timestamp(timing.payment_date).normalize()
        if base is None:
            base = lifecycle_clock_origin(product, self.start_date)
        if base is None:
            return None
        payment_time = float(timing.payment_time)
        if payment_time <= float(timing.determination_time):
            return None          # pays at determination
        return self._date_resolver(
            (pd.Timestamp(base) + timedelta(days=int(round(payment_time * 365)))).normalize()
        )

    # ------------------------------------------------------------------
    # Schedule resolution helpers (mirrors ProductReplay)
    # ------------------------------------------------------------------

    def _state_snapshot(self) -> Dict[str, bool]:
        snapshot = {
            "alive": self.lifecycle.alive,
            "knocked_in": self.lifecycle.knocked_in,
            "knocked_out": self.lifecycle.knocked_out,
            "matured": self.lifecycle.matured,
        }
        if getattr(self.product, "has_reset_trigger", False):
            # a RESET_TRIGGER event changes only this flag; other products keep their four keys
            snapshot["triggered"] = bool(self.lifecycle.triggered)
        return snapshot

    def _schedule_resolution_env(
        self, product: Any, env: PricingEnvironment
    ) -> PricingEnvironment:
        """Resolve lifecycle schedules from the contract issue date (the clock origin)."""
        base_date = lifecycle_clock_origin(product, self.start_date)
        if base_date is None:
            return env

        schedule_env = deepcopy(env)
        schedule_env.valuation_date = pd.Timestamp(base_date).to_pydatetime()
        return schedule_env

    def _contract_ki_records(self, product: Any) -> list:
        """The tracker's contract's knock-in records, which ``observed_ki_indices`` and a knock-in anchor's
        ``source_index`` index. ``observe()`` takes the contract's own schedule (``product_for_lifecycle()``): an aged
        pricing copy has dropped its past records, so its indices are not the contract's."""
        contract = self.product.barrier_config.ki_observation_schedule.records
        observed = product.barrier_config.ki_observation_schedule.records
        if len(observed) != len(contract):
            raise ValidationError(
                f"observe() was handed a knock-in schedule of {len(observed)} records for a contract of "
                f"{len(contract)}: observe the contract's own schedule (product_for_lifecycle()), not an aged copy"
            )
        return contract

    def _scheduled_records(
        self, product: Any, env: PricingEnvironment, kind: str
    ) -> List[Dict[str, Any]]:
        schedule_env = self._schedule_resolution_env(product, env)
        if kind == "ko":
            resolved = product.resolve_ko_observations(schedule_env)
        else:
            if not getattr(product, "has_ki_barrier", False):
                return []
            # a knock-in-termination snowball's records carry the settlement its knock-in pays at (D9)
            resolved = (product.resolve_ki_settlements(schedule_env) if _terminates_at_knock_in(product)
                        else product.resolve_ki_observations(schedule_env))
        return self._record_dicts(product, resolved)

    def _record_dicts(
        self, product: Any, resolved, payoffs: Optional[List[float]] = None, base=None
    ) -> List[Dict[str, Any]]:
        """The replay-clock record dicts of resolved observations; ``payoffs`` overrides each ``rec.payoff``.
        ``base`` dates numeric records from another day than the product's clock origin (the KO-reset tracker's
        REBASED schedule 2 passes the tracker's own origin, ``_schedule_two_base``)."""
        records: List[Dict[str, Any]] = []
        # Replay clock: a numeric schedule still plays out on real calendar
        # days of this run, so dates absent from the schedule are derived from
        # the run's base date. The settlement RESOLVER never fabricates dates;
        # this is the replay layer's own calendar, and it is what date-based
        # due checks, pending settlement, and run termination key on.
        if base is None:
            base = lifecycle_clock_origin(product, self.start_date)
        base_date = pd.Timestamp(base) if base is not None else None
        for position, rec in enumerate(resolved):
            obs_time = float(rec.observation_time)
            settlement_time = float(rec.settlement_time)
            observation_date = getattr(rec, "observation_date", None)
            determination_date = observation_date
            if observation_date is not None:
                obs_date = self._date_resolver(
                    pd.Timestamp(observation_date).normalize()
                )
            elif base_date is not None:
                obs_date = self._date_resolver(
                    (
                        base_date + timedelta(days=int(round(obs_time * 365)))
                    ).normalize()
                )
                determination_date = obs_date
            else:
                obs_date = None
            settlement_date = getattr(rec, "settlement_date", None)
            if settlement_date is None and obs_date is not None:
                if settlement_time <= obs_time:
                    settlement_date = obs_date
                elif base_date is not None:
                    settlement_date = self._date_resolver(
                        (
                            base_date
                            + timedelta(days=int(round(settlement_time * 365)))
                        ).normalize()
                    )
            records.append(
                {
                    "date": obs_date,
                    "determination_date": determination_date,
                    "time": obs_time,
                    "settlement_date": settlement_date,
                    "settlement_time": settlement_time,
                    "barrier": (
                        float(rec.barrier)
                        if rec.barrier is not None
                        else None
                    ),
                    "payoff": float(rec.payoff if payoffs is None else payoffs[position]),
                }
            )
        return records

    def _valuation_point(
        self, date: pd.Timestamp, product: Any
    ) -> ValuationPoint:
        if self._uses_date_timing(product):
            return ValuationPoint(date=pd.Timestamp(date).to_pydatetime())
        origin = self.clock_origin
        if origin is None:
            raise ValueError(
                "start_date is required for numeric lifecycle schedules"
            )
        elapsed_days = (pd.Timestamp(date).normalize() - origin.normalize()).days
        return ValuationPoint(time=max(0.0, elapsed_days / 365.0))

    @staticmethod
    def _uses_date_timing(product: Any) -> bool:
        convention = getattr(product, "settlement_convention", None)
        if (
            convention is not None
            and convention.lag_unit is SettlementLagUnit.YEAR_FRACTION
        ):
            return False
        if (
            getattr(product, "exercise_date", None) is not None
            or getattr(product, "maturity_date", None) is not None
        ):
            return True
        barrier_config = getattr(product, "barrier_config", None)
        has_date_schedule = False
        for name in ("ko_observation_schedule", "ki_observation_schedule"):
            schedule = getattr(barrier_config, name, None)
            if schedule is None or not schedule.uses_dates():
                continue
            has_date_schedule = True
            if any(
                record.settlement_time is not None
                and record.settlement_date is None
                for record in schedule.records
            ):
                return False
        return has_date_schedule

    @staticmethod
    def _record_is_due(
        date: pd.Timestamp,
        valuation_point: ValuationPoint,
        record: Dict[str, Any],
    ) -> bool:
        if record["date"] is not None:
            return pd.Timestamp(date).normalize() >= record["date"]
        elapsed_days = int(round(float(valuation_point.time) * 365.0))
        due_days = int(round(float(record["time"]) * 365.0))
        return elapsed_days >= due_days

    @staticmethod
    def _due_after_determination(date, valuation_point, timing) -> bool:
        """True when ``date`` lies strictly after the determination instant (the run's clock skipped it); the
        day counting ``_timing_is_due`` uses."""
        if timing.determination_date is not None:
            return (
                pd.Timestamp(date).normalize()
                > pd.Timestamp(timing.determination_date).normalize()
            )
        elapsed_days = int(round(float(valuation_point.time) * 365.0))
        due_days = int(round(float(timing.determination_time) * 365.0))
        return elapsed_days > due_days

    @staticmethod
    def _timing_is_due(date, valuation_point, timing) -> bool:
        if timing.determination_date is not None:
            return (
                pd.Timestamp(date).normalize()
                >= pd.Timestamp(timing.determination_date).normalize()
            )
        elapsed_days = int(round(float(valuation_point.time) * 365.0))
        due_days = int(round(float(timing.determination_time) * 365.0))
        return elapsed_days >= due_days

    @staticmethod
    def _record_cashflow(
        event_type: LifecycleEventType,
        cashflow_id: str,
        amount: float,
        record: Dict[str, Any],
        valuation_point: ValuationPoint,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> RealizedCashflow:
        # The entry's representation must match the product's timing (the
        # valuation point already encodes that choice): a numeric lifecycle
        # keeps time-based flows even when the record carries replay-clock
        # dates, so ledger queries never mix dates with times.
        if (
            valuation_point.date is not None
            and record["date"] is not None
            and record["settlement_date"] is not None
        ):
            determination_date = pd.Timestamp(
                record["determination_date"]
            ).to_pydatetime()
            payment_date = pd.Timestamp(
                record["settlement_date"]
            ).to_pydatetime()
            return RealizedCashflow(
                cashflow_id=cashflow_id,
                event_type=event_type,
                amount=amount,
                determination_date=determination_date,
                payment_date=payment_date,
                metadata=dict(metadata or {}),
            )

        delay = float(record["settlement_time"]) - float(record["time"])
        determination_time = float(valuation_point.time)
        return RealizedCashflow(
            cashflow_id=cashflow_id,
            event_type=event_type,
            amount=amount,
            determination_time=determination_time,
            payment_time=determination_time + delay,
            metadata=dict(metadata or {}),
        )

    @staticmethod
    def _timing_cashflow(
        event_type: LifecycleEventType,
        cashflow_id: str,
        amount: float,
        timing,
        valuation_point: ValuationPoint,
        *,
        metadata: Optional[Dict[str, Any]] = None,
        contract_timing: bool = False,
    ) -> RealizedCashflow:
        extra = {} if metadata is None else {"metadata": dict(metadata)}
        if (
            timing.determination_date is not None
            and timing.payment_date is not None
        ):
            return RealizedCashflow(
                cashflow_id=cashflow_id,
                event_type=event_type,
                amount=amount,
                determination_date=timing.determination_date,
                payment_date=timing.payment_date,
                **extra,
            )

        if contract_timing:
            return RealizedCashflow(
                cashflow_id=cashflow_id,
                event_type=event_type,
                amount=amount,
                determination_time=float(timing.determination_time),
                payment_time=float(timing.payment_time),
                **extra,
            )
        delay = float(timing.payment_time) - float(timing.determination_time)
        determination_time = float(valuation_point.time)
        return RealizedCashflow(
            cashflow_id=cashflow_id,
            event_type=event_type,
            amount=amount,
            determination_time=determination_time,
            payment_time=determination_time + delay,
            **extra,
        )

    @staticmethod
    def _barrier_hit(
        spot: float, barrier: Optional[float], is_reverse: bool, is_ko: bool
    ) -> bool:
        if barrier is None:
            return False
        if is_ko:
            return spot <= barrier if is_reverse else spot >= barrier
        return spot >= barrier if is_reverse else spot <= barrier


def _without_residue(schedule):
    """``schedule`` without the numeric records an ulp ahead of the valuation instant (``0 < t``, ``is_zero(t)``)."""
    if schedule is None:
        return None
    kept = [
        r for r in schedule.records
        if r.observation_date is not None or r.observation_time is None
        or not (0.0 < float(r.observation_time) and is_zero(float(r.observation_time)))
    ]
    if len(kept) == len(schedule.records):
        return schedule
    return ObservationSchedule(records=kept, aggregation_mode=schedule.aggregation_mode,
                               frequency=schedule.frequency, monitoring_ended=not kept)


def drop_observed_residue(config):
    """A post-close pricing copy's barrier config without the records observed on this close that ageing left an ulp
    ahead (spec 2026-10-08 KO-reset lifecycle §4a: ageing removes a record on the close that observed it).

    A whole-day time kept as its exact float (``k * (1/365)``) can sit an ulp above ``k / 365``; aged by the
    elapsed ``k / 365`` it stays ~1e-18 years ahead, which QUAD refuses ("below the lattice's time resolution") and
    every other engine decides at the valuation instant all over again. ``ObservationSchedule.time_shift`` keeps it
    on purpose (lifecycle ageing byte-identical, theta spec R2); the tracker owns the day rule, so it drops it here.
    """
    if config is None:
        return None
    changes = {}
    for name in ("ko_observation_schedule", "ki_observation_schedule"):
        schedule = getattr(config, name)
        kept = _without_residue(schedule)
        if kept is not schedule:
            changes[name] = kept
    for name in ("ko_observation_dates", "ki_observation_dates"):
        dates = getattr(config, name)
        if dates:
            kept = [t for t in dates if not (isinstance(t, (int, float)) and 0.0 < t and is_zero(t))]
            if len(kept) != len(dates):
                changes[name] = kept
    if not changes:
        return config
    trimmed = replace(config, **changes)
    # the per-observation lists ``time_shift`` aligned to the record counts lose the dropped entries too (0.19.1 #18)
    side_count, trim = type(config)._side_count, type(config)._trim_to_side
    ko_before = side_count(config.ko_observation_schedule, config.ko_observation_dates)
    ko_after = side_count(trimmed.ko_observation_schedule, trimmed.ko_observation_dates)
    ki_before = side_count(config.ki_observation_schedule, config.ki_observation_dates)
    ki_after = side_count(trimmed.ki_observation_schedule, trimmed.ki_observation_dates)
    return replace(
        trimmed,
        ko_barrier=trim(config.ko_barrier, ko_before, ko_after),
        ko_rate=trim(config.ko_rate, ko_before, ko_after),
        ki_barrier=trim(config.ki_barrier, ki_before, ki_after),
    )


@dataclass(frozen=True)
class CalendarSchedule:
    """When a product's observations fall on a given run calendar.

    Every ``*_day`` is a position in ``dates``, or ``-1`` when the day lies
    beyond the calendar's end.  Built by
    :meth:`AutocallableLifecycleTracker.resolve_calendar_schedule` from the
    same records and due rule ``observe`` uses, so a caller that fires on
    these days fires exactly when the tracker does.

    A record dated before the run's ``start_date`` is due on no day (``-1``):
    the tracker marks it observed and never tests it (decision 2).

    ``uses_date_timing`` says which clock the tracker keeps for this
    product (``_uses_date_timing``). ``clock_origin`` is the day its numeric
    times run from (``lifecycle_clock_origin``, normalized): the numeric
    valuation point of position ``d`` is ``(dates[d] - clock_origin).days /
    365``. ``matured_before_run``: the contract's maturity lies before the
    run's start, so it is dead from day 0 with no cash (user ruling
    2026-10-09).  On the numeric clock a terminal
    cashflow's payment time is its determination time plus the record's
    ``settlement_time - time`` (``ko_settlement_delay`` per observation,
    ``terminal_settlement_delay`` for maturity), and that is what the ledger
    compares the valuation point against.
    """

    dates: pd.DatetimeIndex
    ko_due_day: np.ndarray
    ko_barrier: np.ndarray
    ko_payoff: np.ndarray
    ko_settlement_day: np.ndarray
    ki_due_day: np.ndarray
    ki_barrier: np.ndarray
    ki_continuous: bool
    ki_continuous_barrier: Optional[float]
    terminal_due_day: int
    terminal_settlement_day: int
    is_reverse: bool
    disable_ko_after_ki: bool
    uses_date_timing: bool
    ko_settlement_delay: np.ndarray
    terminal_settlement_delay: float
    clock_origin: Optional[pd.Timestamp]
    matured_before_run: bool
    ki_settlement_day: Optional[np.ndarray] = field(default=None, kw_only=True)
    ki_settlement_delay: Optional[np.ndarray] = field(default=None, kw_only=True)
