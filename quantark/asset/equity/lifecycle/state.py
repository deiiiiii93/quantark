"""
Lifecycle state objects for equity structured products.

``AutocallableLifecycleState`` was extracted from the historical replay's
strategy state (now ``quantark.backtest.replay.strategy_state``). ``BarrierLifecycleState`` is the simpler analogue for the
vanilla barrier product family. ``DCNLifecycleState`` carries a DCN's realized decisions (W14).
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Optional, Protocol

from quantark.util.exceptions import ValidationError

from .cashflows import (
    LifecycleCashflowLedger,
    RealizedCashflow,
    ValuationPoint,
)
from .events import LifecycleEventType

if TYPE_CHECKING:
    from quantark.asset.equity.product.option.accrual import KnockInAnchor


class EquityOptionLifecycleState(Protocol):
    """Structural lifecycle state consumed by settlement-aware engines."""

    valuation_point: Optional[ValuationPoint]
    ledger: LifecycleCashflowLedger


@dataclass
class AutocallableLifecycleState:
    """Realized product lifecycle state during historical replay."""

    alive: bool = True
    knocked_in: bool = False
    knocked_out: bool = False
    matured: bool = False
    ki_date: Optional[datetime] = None
    ko_date: Optional[datetime] = None
    maturity_date: Optional[datetime] = None
    coupon_memory_count: int = 0
    valuation_point: Optional[ValuationPoint] = None
    ledger: LifecycleCashflowLedger = field(
        default_factory=LifecycleCashflowLedger
    )
    observed_ko_indices: set[int] = field(default_factory=set)
    observed_ki_indices: set[int] = field(default_factory=set)
    observed_coupon_indices: set[int] = field(default_factory=set)
    #: KO-reset schedule-2 records already observed, or consumed by the knock-in (spec 2026-10-08 section 4).
    observed_post_ko_indices: set[int] = field(default_factory=set)
    #: Coupon periods observed below their barrier and still unpaid. A memory
    #: coupon pays these together with the period that finally triggers, so the
    #: periods themselves are kept: under an annualized rate they need not be
    #: worth the same, which a bare count cannot express.
    missed_coupon_indices: set[int] = field(default_factory=set)
    # Pending-settlement state: a terminal cashflow whose settlement date lies
    # after its observation date is parked here (economic termination and cash
    # posting are separate moments); ``settled`` marks cash fully posted.
    pending_settlement_cashflow: float = 0.0
    settlement_date: Optional[datetime] = None
    settled: bool = False
    #: The knock-in a REBASED schedule hangs from (accrual time spec §5.1): resolved once, from the record whose
    #: test fired, and persisted, never looked up again. ``None`` before a knock-in, for a continuously monitored
    #: one, or for a non-accruing record. ``ki_date`` (the close it was observed on) stays the reset's timing.
    knock_in_anchor: Optional["KnockInAnchor"] = None

    # Two flags of the 2026-12-10 products, kept as CLASS attributes (not dataclass fields): an instance carries one
    # only once it is set, so every other state's ``vars`` -- and the intraday checkpoint fingerprint that reads them
    # -- is unchanged. ``triggered``: a KO-reset's separate reset trigger has fired (schedule 2 in force; a knock-in
    # implies it, ``schedule_two_in_force``). ``terminated_at_knock_in``: a knock-in-termination snowball's knock-in
    # ended the note and booked its settlement (``mark_ki_termination``); the note is never ``knocked_in``.
    triggered = False
    terminated_at_knock_in = False

    def mark_triggered(self) -> bool:
        """The reset trigger fired (a KO-reset with ``reset_trigger_barrier``). False when already triggered or dead."""
        if self.triggered or not self.alive:
            return False
        self.triggered = True
        return True

    def mark_ki_termination(
        self,
        timestamp: datetime,
        cashflow: float = 0.0,
        settlement_date: Optional[datetime] = None,
        *,
        realized_cashflow: Optional[RealizedCashflow] = None,
        valuation_point: Optional[ValuationPoint] = None,
    ) -> bool:
        """A knock-in ended a knock-in-termination snowball at ``timestamp`` and fixed its settlement ``cashflow``
        (spec 2026-12-10 D7/D9): dead, ``ki_date`` set, the flow on the ledger and mirrored as a receivable like a
        knock-out's. The state is NOT ``knocked_in``: the note was settled, there is no knocked-in claim left."""
        if not self.alive or self.knocked_out or self.matured:
            return False
        self.terminated_at_knock_in = True
        self.alive = False
        self.ki_date = timestamp
        entry = realized_cashflow or RealizedCashflow(
            cashflow_id=f"knock-in:{timestamp.isoformat()}",
            event_type=LifecycleEventType.KNOCK_IN,
            amount=cashflow,
            determination_date=timestamp,
            payment_date=settlement_date or timestamp,
        )
        self._advance_to(valuation_point or self._point_for(entry))
        self.ledger.register(entry)
        self._mirror_terminal_settlement(entry, timestamp, settlement_date=settlement_date)
        return True

    @property
    def schedule_two_in_force(self) -> bool:
        """A KO-reset's schedule 2 is in force: knocked in, or its separate reset trigger fired."""
        return bool(self.knocked_in or self.triggered)

    def mark_matured_before_run(self, maturity_date: datetime) -> bool:
        """The contract matured before the run started (user ruling 2026-10-09): dead, matured and settled, with no
        ledger entry -- the run books no terminal cash and values it at zero. False when it is already dead."""
        if not self.alive:
            return False
        self.alive = False
        self.matured = True
        self.maturity_date = maturity_date
        self.settled = True
        return True

    def mark_ki(self, timestamp: datetime, anchor: Optional["KnockInAnchor"] = None) -> bool:
        if self.knocked_in or self.knocked_out:
            return False
        self.knocked_in = True
        self.ki_date = timestamp
        self.knock_in_anchor = anchor
        return True

    def mark_ko(
        self,
        timestamp: datetime,
        cashflow: float = 0.0,
        settlement_date: Optional[datetime] = None,
        *,
        realized_cashflow: Optional[RealizedCashflow] = None,
        valuation_point: Optional[ValuationPoint] = None,
    ) -> bool:
        if self.knocked_out or self.matured:
            return False
        self.knocked_out = True
        self.alive = False
        self.ko_date = timestamp
        entry = realized_cashflow or RealizedCashflow(
            cashflow_id=f"knock-out:{timestamp.isoformat()}",
            event_type=LifecycleEventType.KNOCK_OUT,
            amount=cashflow,
            determination_date=timestamp,
            payment_date=settlement_date or timestamp,
        )
        self._advance_to(valuation_point or self._point_for(entry))
        self.ledger.register(entry)
        self._mirror_terminal_settlement(
            entry, timestamp, settlement_date=settlement_date
        )
        return True

    def mark_maturity(
        self,
        timestamp: datetime,
        cashflow: float = 0.0,
        *,
        realized_cashflow: Optional[RealizedCashflow] = None,
        valuation_point: Optional[ValuationPoint] = None,
    ) -> bool:
        if self.knocked_out or self.matured:
            return False
        self.matured = True
        self.alive = False
        self.maturity_date = timestamp
        entry = realized_cashflow or RealizedCashflow(
            cashflow_id=f"maturity:{timestamp.isoformat()}",
            event_type=LifecycleEventType.MATURITY,
            amount=cashflow,
            determination_date=timestamp,
            payment_date=timestamp,
        )
        self._advance_to(valuation_point or self._point_for(entry))
        self.ledger.register(entry)
        # A default maturity entry pays at determination, so this marks the
        # position settled immediately — without that, clean/KI-maturity runs
        # would never satisfy the all-settled termination predicate. An entry
        # carrying a later payment date parks the cash as pending instead.
        self._mirror_terminal_settlement(entry, timestamp)
        return True

    def settle(self) -> float:
        """Post the pending receivable to paid cash; returns the amount.

        The ledger already holds the dated flow (registered by ``mark_ko``);
        posting means advancing the valuation point past its payment date so
        ``realized_cashflows`` counts it as paid.
        """
        amount = float(self.pending_settlement_cashflow)
        if amount != 0.0 or (not self.settled and not self.alive):
            point = self.valuation_point
            if point is not None and point.date is None:
                # Numeric clock: move past every pending payment time so the
                # flows count as paid; never graft a date onto a time-based
                # point (ledger queries must not mix representations).
                times = [
                    cf.payment_time
                    for cf in self.ledger.pending(point)
                    if cf.payment_time is not None
                ]
                if times:
                    self.valuation_point = ValuationPoint(
                        time=max(max(times), float(point.time))
                    )
            elif self.settlement_date is not None:
                self._advance_valuation_point(self.settlement_date)
            self.pending_settlement_cashflow = 0.0
            self.settled = True
        return amount

    def add_cashflow(
        self,
        amount: float,
        *,
        cashflow_id: Optional[str] = None,
        timestamp: Optional[datetime] = None,
        realized_cashflow: Optional[RealizedCashflow] = None,
        valuation_point: Optional[ValuationPoint] = None,
    ) -> bool:
        if realized_cashflow is not None:
            self._advance_to(valuation_point or self._point_for(realized_cashflow))
            return self.ledger.register(realized_cashflow)

        timestamp = timestamp or (
            self.valuation_point.date
            if self.valuation_point is not None
            else None
        )
        if timestamp is None:
            raise ValidationError(
                "timestamp or date-based valuation_point is required "
                "to register a cashflow"
            )
        self._advance_valuation_point(timestamp)
        return self.ledger.register(
            RealizedCashflow(
                cashflow_id=(
                    cashflow_id
                    or f"coupon:{timestamp.isoformat()}:{len(self.ledger.cashflows)}"
                ),
                event_type=LifecycleEventType.COUPON,
                amount=amount,
                determination_date=timestamp,
                payment_date=timestamp,
            )
        )

    def _advance_valuation_point(self, date: datetime) -> None:
        """Move the valuation point forward, never backward: replay feeds
        events chronologically, and a paid flow must stay paid."""
        current = (
            self.valuation_point.date if self.valuation_point is not None else None
        )
        if current is None or date > current:
            self.valuation_point = ValuationPoint(date=date)

    def _advance_to(self, point: ValuationPoint) -> None:
        """Advance to a resolved point; time-based points replace outright
        (numeric-only products never mix representations mid-run)."""
        if point.date is not None:
            self._advance_valuation_point(point.date)
        else:
            self.valuation_point = point

    def _mirror_terminal_settlement(
        self,
        entry: RealizedCashflow,
        timestamp: datetime,
        settlement_date: Optional[datetime] = None,
    ) -> None:
        """Mirror a terminal flow into the scalar receivable fields.

        The ledger carries the dated flow; ``pending_settlement_cashflow`` /
        ``settlement_date`` / ``settled`` are what backtest.replay reads to
        price the receivable day by day and to terminate the run.
        ``settlement_date`` supplies the calendar date for a time-based entry
        (the replay layer's own clock) so date-keyed settlement still fires.
        """
        delayed = (
            entry.payment_date is not None
            and entry.determination_date is not None
            and entry.payment_date > entry.determination_date
        ) or (
            entry.payment_date is None
            and entry.payment_time is not None
            and entry.determination_time is not None
            and entry.payment_time > entry.determination_time
        )
        if delayed:
            self.pending_settlement_cashflow += float(entry.amount)
            if entry.payment_date is not None:
                self.settlement_date = entry.payment_date
            elif settlement_date is not None:
                self.settlement_date = settlement_date
        else:
            # Paid at determination (or unspecified): historical behavior.
            self.settlement_date = entry.payment_date or timestamp
            self.settled = True

    @staticmethod
    def _point_for(cashflow: RealizedCashflow) -> ValuationPoint:
        if cashflow.determination_date is not None:
            return ValuationPoint(date=cashflow.determination_date)
        return ValuationPoint(time=cashflow.determination_time)

    @property
    def realized_cashflows(self) -> float:
        if self.valuation_point is None:
            return 0.0
        return self.ledger.paid_total(self.valuation_point)


@dataclass
class TerminalLifecycleState:
    """Realized lifecycle state of a contract whose single terminal fixing decides everything.

    Digitals and European vanillas have no intermediate observation: before the
    fixing nothing is realized, and the fixing turns the whole claim into one
    fixed receivable settling on the contract's own payment date. ``alive`` is
    False from that moment on -- the remaining value is the ledger, not a
    contingent payoff.
    """

    alive: bool = True
    expired: bool = False
    expiry_date: Optional[datetime] = None
    valuation_point: Optional[ValuationPoint] = None
    ledger: LifecycleCashflowLedger = field(
        default_factory=LifecycleCashflowLedger
    )

    def mark_expired(self, timestamp: datetime) -> None:
        self.expired = True
        self.alive = False
        self.expiry_date = timestamp

    @property
    def realized_cashflows(self) -> float:
        if self.valuation_point is None:
            return 0.0
        return self.ledger.paid_total(self.valuation_point)


@dataclass
class BarrierLifecycleState:
    """Realized lifecycle state for vanilla barrier-family products."""

    alive: bool = True
    knocked_in: bool = False
    knocked_out: bool = False
    expired: bool = False
    hit_date: Optional[datetime] = None
    valuation_point: Optional[ValuationPoint] = None
    ledger: LifecycleCashflowLedger = field(
        default_factory=LifecycleCashflowLedger
    )

    @property
    def realized_cashflows(self) -> float:
        if self.valuation_point is None:
            return 0.0
        return self.ledger.paid_total(self.valuation_point)


@dataclass
class DCNLifecycleState:
    """Realized lifecycle state of a DCN (W14, contract C1 / A5).

    What the run has already decided, as of ``valuation_point`` (a DATE: a
    DCN is dated-only):

    * ``ledger``: the realized coupon / knock-out / loss-leg cash, each a
      dated ``RealizedCashflow`` (determination = its observation date,
      payment = ``DCNOption.payment_dates()``), amounts SIGNED like the PV
      (``direction_sign`` applied). Only flows whose determination date no
      longer has a row in the priced product's schedule belong here; the
      engines refuse any other (the double-count guard).
    * ``knocked_in`` / ``ki_date``: the sticky daily knock-in; must equal the
      priced product's ``knocked_in_at_valuation``.
    * ``knocked_out`` / ``ko_date``, ``matured``: terminal flags. A terminal
      state prices exactly the ledger's pending receivable PV.
    * ``observed_row_indices``: monthly rows of the BOOKED schedule already
      observed (run bookkeeping; engines do not read it).

    It satisfies the ``EquityOptionLifecycleState`` protocol.
    """

    valuation_point: Optional[ValuationPoint] = None
    ledger: LifecycleCashflowLedger = field(
        default_factory=LifecycleCashflowLedger
    )
    knocked_in: bool = False
    knocked_out: bool = False
    ko_date: Optional[datetime] = None
    matured: bool = False
    observed_row_indices: set[int] = field(default_factory=set)
    ki_date: Optional[datetime] = None

    @property
    def alive(self) -> bool:
        """Neither knocked out nor matured: the contingent claim is still priced."""
        return not (self.knocked_out or self.matured)

    @property
    def realized_cashflows(self) -> float:
        """Ledger cash paid at or before the valuation point."""
        if self.valuation_point is None:
            return 0.0
        return self.ledger.paid_total(self.valuation_point)

    # -- the run consumers' receivable view (A5): derived from the ledger, never stored twice --------------------
    def _pending(self) -> tuple:
        if self.valuation_point is None:
            return self.ledger.cashflows
        return self.ledger.pending(self.valuation_point)

    @property
    def pending_settlement_cashflow(self) -> float:
        """Determined, not yet paid ledger cash (undiscounted)."""
        return float(sum(cf.amount for cf in self._pending()))

    @property
    def settlement_date(self) -> Optional[datetime]:
        """The last payment date of the pending cash, or ``None`` when nothing is pending."""
        dates = [cf.payment_date for cf in self._pending() if cf.payment_date is not None]
        return max(dates) if dates else None

    @property
    def settled(self) -> bool:
        """Terminated (knocked out / matured) and every ledger flow paid."""
        return not self.alive and not self._pending()

    def advance_to(self, date: datetime) -> float:
        """Move the valuation point forward to ``date`` (never backward); returns the cash that became paid."""
        if self.valuation_point is not None and self.valuation_point.date is None:
            raise ValidationError("a DCN lifecycle state is dated: its valuation point needs a date")
        before = self.realized_cashflows
        if self.valuation_point is None or date > self.valuation_point.date:
            self.valuation_point = ValuationPoint(date=date)
        return self.realized_cashflows - before

    def settle(self) -> float:
        """Post every pending flow (advance to the last pending payment date); returns the amount posted."""
        last = self.settlement_date
        return 0.0 if last is None else self.advance_to(last)

    def mark_matured_before_run(self, maturity_date: datetime) -> bool:
        """Matured before the run (W1 rule): dead and matured with no ledger entry. False when already dead."""
        if not self.alive:
            return False
        self.matured = True
        return True
