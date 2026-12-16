"""
Observation schedule structures for barrier-like products.
"""

from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime
from math import isclose, isfinite
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING
from copy import deepcopy

from quantark.asset.equity.settlement import (
    CashflowKind,
    SettlementConvention,
    SettlementRequest,
    SettlementResolver,
)
from quantark.util.enum import ObservationAggregation, TenorEnd, ObservationFrequency, ObservationType
from quantark.util.calendar import (
    DayCountConvention,
    calculate_day_count_fraction,
    calculate_year_fraction,
)
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_close, is_zero

from ..base_equity_product import ordered_step_events

if TYPE_CHECKING:
    from quantark.priceenv import PricingEnvironment
    from .accrual import AccrualPeriod

# Type alias for cleaner signatures
PricingEnv = Optional["PricingEnvironment"]


@dataclass
class ObservationRecord:
    """
    Single observation entry with optional per-date barrier and payoff data.

    Fields for annualized rate handling:
        is_rate_annualized: Whether return_rate is annualized (default: False)
        initial_date: Start date for accrual period calculation
        settlement_date: Settlement date (used if tenor_end = SETTLEMENT)
        maturity_date: Maturity date (used if tenor_end = MATURITY)
        day_count_convention: Per-observation day count convention override
        tenor_end: Defines end date for accrual (SETTLEMENT/MATURITY/default to observation)
        day_count_fraction: Pre-calculated day count fraction (optional, computed if not provided)
    """

    observation_time: Optional[float] = None
    observation_date: Optional[datetime] = None
    barrier: Optional[float] = None
    upper_barrier: Optional[float] = None
    lower_barrier: Optional[float] = None
    payoff: Optional[float] = None
    return_rate: Optional[float] = None
    is_rate_annualized: Optional[bool] = False

    # Date-based accrual fields
    initial_date: Optional[datetime] = None
    settlement_date: Optional[datetime] = None
    maturity_date: Optional[datetime] = None
    day_count_convention: Optional[DayCountConvention] = None
    tenor_end: Optional[TenorEnd] = None
    day_count_fraction: Optional[float] = None
    settlement_time: Optional[float] = None
    #: Explicit fixing instant (timezone-aware). Intraday mode uses it instead
    #: of the exchange-close convention for ``observation_date``; day-level
    #: resolution ignores it. ``observation_date`` stays the contractual identity.
    observation_timestamp: Optional[datetime] = None
    #: Explicit payment instant (timezone-aware); intraday mode only.
    settlement_timestamp: Optional[datetime] = None
    #: The record's accrual period (accrual time spec 2026-10-08), filled once at product construction and never
    #: recomputed: observation timing (``observation_time``) may move, this does not.
    accrual: Optional["AccrualPeriod"] = None

    def resolve_time(self, pricing_env: PricingEnv) -> float:
        """Resolve observation time to a year fraction.
        
        Args:
            pricing_env: PricingEnvironment containing valuation date and calendar conventions
            
        Returns:
            Year fraction from valuation date to observation date
            
        Raises:
            ValidationError: If observation time/date cannot be resolved
        """
        if self.observation_time is not None:
            return self.observation_time
        if self.observation_date is not None:
            if pricing_env is None or calculate_year_fraction is None:
                raise ValidationError(
                    "PricingEnvironment is required to resolve observation_date."
                )
            return calculate_year_fraction(
                pricing_env.valuation_date,
                self.observation_date,
                pricing_env.day_count_convention,
                pricing_env.bus_days_in_year,
                calendar=getattr(pricing_env, "calendar", None),
            )
        raise ValidationError("ObservationRecord requires observation_time or observation_date.")

    def get_payoff(self, default_payoff: float, pricing_env: PricingEnv = None) -> float:
        """
        Return the payoff for this record, following the calculation flow:
        1. If payoff is explicitly set, return it
        2. If return_rate is not annualized, return return_rate
        3. If day_count_fraction is pre-calculated, return day_count_fraction * return_rate
        4. Calculate day_count_fraction based on tenor_end and dates, then return day_count_fraction * return_rate
        
        Args:
            default_payoff: Default payoff value if not specified
            pricing_env: Optional pricing environment for date resolution
            
        Returns:
            Resolved payoff value for this observation
        """
        # If explicit payoff is set, use it
        if self.payoff is not None:
            return self.payoff

        # If no return_rate, use default
        if self.return_rate is None:
            return default_payoff

        # If return_rate is not annualized, return it directly
        if not self.is_rate_annualized:
            return self.return_rate

        # If day_count_fraction is pre-calculated, use it
        if self.day_count_fraction is not None:
            return self.day_count_fraction * self.return_rate

        # Calculate day_count_fraction based on tenor_end
        if self.initial_date is None:
            # Cannot calculate day_count_fraction without initial_date
            return self.return_rate

        # Determine end_date based on tenor_end
        end_date = self._determine_end_date()
        if end_date is None:
            # Cannot calculate day_count_fraction without end_date
            return self.return_rate

        # Calculate day_count_fraction
        return self._calculate_annualized_payoff(end_date)

    def _determine_end_date(self) -> Optional[datetime]:
        """Determine the end date for accrual period based on tenor_end setting."""
        if self.tenor_end == TenorEnd.SETTLEMENT and self.settlement_date is not None:
            return self.settlement_date
        if self.tenor_end == TenorEnd.MATURITY and self.maturity_date is not None:
            return self.maturity_date
        if self.observation_date is not None:
            return self.observation_date
        return None

    def _calculate_annualized_payoff(self, end_date: datetime) -> float:
        """Calculate annualized payoff using day count fraction."""
        if self.day_count_convention is not None and calculate_day_count_fraction is not None:
            try:
                dcf = calculate_day_count_fraction(
                    self.initial_date, end_date, self.day_count_convention
                )
                return dcf * self.return_rate
            except ImportError:
                # If calculation fails due to import issues, return raw return_rate
                return self.return_rate

        # Fallback to raw return_rate if no day count convention
        return self.return_rate

    def validate(self, require_single: bool = False, require_double: bool = False) -> None:
        """Validate record fields."""
        if self.observation_time is None and self.observation_date is None:
            raise ValidationError("ObservationRecord must provide observation_time or observation_date.")
        if self.accrual is not None:
            from .accrual import AccrualPeriod
            if not isinstance(self.accrual, AccrualPeriod):
                raise ValidationError(
                    f"ObservationRecord.accrual must be AccrualPeriod, got {type(self.accrual).__name__}"
                )
        for name in ("observation_timestamp", "settlement_timestamp"):
            ts = getattr(self, name)
            if ts is None:
                continue
            if not isinstance(ts, datetime) or ts.tzinfo is None or ts.utcoffset() is None:
                raise ValidationError(f"{name} must be a timezone-aware datetime, got {ts!r}")
        if self.observation_timestamp is not None:
            if self.observation_date is None:
                raise ValidationError("observation_timestamp requires observation_date (the contractual date)")
            if self.observation_timestamp.date() != self.observation_date.date():
                raise ValidationError("observation_timestamp must fall on the same local date as observation_date")
        if require_single:
            if self.barrier is None:
                raise ValidationError("Single-barrier observation requires barrier level.")
            if self.upper_barrier is not None or self.lower_barrier is not None:
                raise ValidationError("Single-barrier observation must not include upper/lower barriers.")
        if require_double:
            if self.upper_barrier is None or self.lower_barrier is None:
                raise ValidationError("Double-barrier observation requires both upper_barrier and lower_barrier.")
            if self.upper_barrier <= 0 or self.lower_barrier <= 0:
                raise ValidationError("Barrier levels must be positive.")
            if self.lower_barrier >= self.upper_barrier:
                raise ValidationError("lower_barrier must be less than upper_barrier.")

        # Validate date consistency for annualized rates
        if self.is_rate_annualized and self.return_rate is not None:
            if self.day_count_fraction is None and self.initial_date is not None:
                # Check that we have sufficient info to calculate day_count_fraction
                has_end_date = (
                    (self.tenor_end == TenorEnd.SETTLEMENT and self.settlement_date is not None)
                    or (self.tenor_end == TenorEnd.MATURITY and self.maturity_date is not None)
                    or self.observation_date is not None
                )
                if not has_end_date:
                    raise ValidationError(
                        "Annualized return_rate requires either day_count_fraction, "
                        "or initial_date with appropriate tenor_end and corresponding date."
                    )


@dataclass
class ResolvedObservationRecord:
    """
    ObservationRecord with resolved time and concrete barrier/payoff values.

    This is the final state used by pricing engines. It contains only:
    - observation_time: When to check for barrier breach
    - barrier levels: What levels to check against
    - payoff: The final payoff amount if barrier is hit
    - settlement_time: When the payoff is settled (for discounting)

    All intermediate calculation values (return_rate, day_count_fraction)
    have been consumed during resolution to produce the final payoff.
    """

    observation_time: float
    barrier: Optional[float] = None
    upper_barrier: Optional[float] = None
    lower_barrier: Optional[float] = None
    payoff: float = 0.0
    settlement_time: Optional[float] = None
    observation_date: Optional[datetime] = None
    settlement_date: Optional[datetime] = None


def same_instant_ko_groups(
    records: List["ResolvedObservationRecord"], is_reverse: bool
) -> List[List["ResolvedObservationRecord"]]:
    """The knock-out records each environment instant holds, as engines must test them (0.16.0 DCN/dated run D2).

    Owner ruling: the records on one instant (``same_instant``, the contract clock's rule) are tested at the same spot
    in contract order; the first whose barrier is breached knocks out and pays its own payoff. A later record whose
    breach region lies inside the earlier records' (up: barrier >= the lowest earlier barrier; reverse: <= the
    highest) can never trigger first and is dropped, so a group's remaining barriers are strictly monotone in contract
    order. A record with no barrier (no knock-out test) stays in place and neither dominates nor is dominated.
    Groups come in time order; ``records`` is taken in contract order (a stable sort keeps it inside an instant).
    """
    from quantark.util.numerical import same_instant

    ordered = sorted(enumerate(records), key=lambda pair: (float(pair[1].observation_time), pair[0]))
    groups: List[List["ResolvedObservationRecord"]] = []
    anchor = None
    for _, record in ordered:
        t = float(record.observation_time)
        if anchor is None or not same_instant(t, anchor):
            groups.append([])
            anchor = t
        groups[-1].append(record)
    effective: List[List["ResolvedObservationRecord"]] = []
    for group in groups:
        kept: List["ResolvedObservationRecord"] = []
        bound = None          # up: lowest earlier barrier; reverse: highest
        for record in group:
            if record.barrier is None:
                kept.append(record)
                continue
            level = float(record.barrier)
            if bound is not None and (level <= bound if is_reverse else level >= bound):
                continue
            kept.append(record)
            bound = level
        effective.append(kept)
    return effective


def same_instant_ki_groups(
    records: List["ResolvedObservationRecord"], is_reverse: bool
) -> List[List["ResolvedObservationRecord"]]:
    """The discrete knock-in records each environment instant holds, as engines test them (0.16.0 zero-gap rule).

    The records of one instant are consecutive observations with zero elapsed time at one spot, in contract order: a
    path knocks in where the spot breaches ANY of them (the widest level -- a knock-in is idempotent at one spot), and
    the knock-in is the first record (contract order) whose level is breached. A knock-in breaches below its level
    (above on a reverse note), the mirror of a knock-out: ``same_instant_ko_groups`` with the direction flipped. A
    later record whose region an earlier one's contains never knocks in first and is dropped; the remaining levels
    widen strictly in contract order (the last is the widest).
    """
    return same_instant_ko_groups(records, not is_reverse)


def at_valuation_instant(observation_time: float) -> bool:
    """Whether a resolved observation sits AT the valuation instant: its time is exactly zero.

    Exact on purpose: a dated schedule resolves its valuation-date records to 0.0, and the intraday twin's times are
    seconds-exact from the valuation timestamp. A positive time, however small, is an observation still ahead, to be
    simulated or solved. A 1e-10-year tolerance decided one 3 ms ahead on the known spot (review 2026-09-21 R1).
    """
    return observation_time == 0.0


@dataclass(frozen=True)
class ObservationsAtValuation:
    """What the observations scheduled at the valuation instant decide on the known spot.

    Attributes:
        knocked_out: a discrete knock-out observation at time zero is breached (and not disabled by an
            earlier knock-in).
        knocked_in: the carried knock-in state, or a knock-in decided at this instant.
        ko_record: the breached knock-out record (payoff and settlement), when ``knocked_out``.
        ko_index: its position in the resolved knock-out schedule it came from.
    """

    knocked_out: bool
    knocked_in: bool
    ko_record: Optional[ResolvedObservationRecord] = None
    ko_index: Optional[int] = None


def active_record_indices(schedule: Optional["ObservationSchedule"], pricing_env) -> List[int]:
    """The schedule positions of the records still ahead of the valuation: not at a negative time and not dated
    before the valuation date (a record AT the valuation instant is pending). The autocallables' knock-out
    resolvers keep exactly these (spec 3B decision 13); their knock-in resolvers keep them too (W11, 2026-10-10).

    A passed record is history: its outcome is the carried lifecycle state, and it is never resolved forward (a
    dated one would need a year fraction from the valuation date back to its date). It is what ``time_shift``
    drops from the numeric twin.
    """
    if schedule is None:
        return []
    return [
        index
        for index, record in enumerate(schedule.records)
        if not (
            (record.observation_time is not None and float(record.observation_time) < 0.0)
            or (
                record.observation_date is not None
                and pricing_env is not None
                and record.observation_date < pricing_env.valuation_date
            )
        )
    ]


#: The lifecycle flag every engine, tracker and reader of the autocallables reads (``getattr(product, ..., False)``).
LIFECYCLE_KNOCKED_IN = "_otc_lifecycle_knocked_in"


def _get_knocked_in_at_valuation(self) -> bool:
    return bool(getattr(self, LIFECYCLE_KNOCKED_IN, False))


def _set_knocked_in_at_valuation(self, value) -> None:
    setattr(self, LIFECYCLE_KNOCKED_IN, bool(value))


#: Public ``knocked_in_at_valuation`` of Snowball, Phoenix and KO-reset (0.16.0 run 6): the public spelling of the
#: lifecycle flag ``_otc_lifecycle_knocked_in``, one storage slot, so the two can never disagree. Assigned on the
#: classes WITHOUT an annotation: an annotated name would become a dataclass field (``__eq__``, ``cache_key``).
knocked_in_at_valuation_property = property(
    _get_knocked_in_at_valuation,
    _set_knocked_in_at_valuation,
    doc="""Whether the contract is already knocked in at the valuation date (the lifecycle flag
    ``_otc_lifecycle_knocked_in``; both spellings read and write one attribute). Every engine prices a flagged contract
    as knocked in; a knock-in decided by the market at valuation still applies to an unflagged one. Not a dataclass
    field, so ``asdict`` ignores it; ``==`` and ``cache_key()`` see it (0.19.1): a flagged contract differs from the same
    contract unflagged, and an unflagged contract's ``cache_key()`` is unchanged. A KO-reset whose schedule 2
    is REBASED also needs its knock-in date, which only the private ``_otc_lifecycle_knock_in_date`` /
    ``_otc_lifecycle_knock_in_anchor`` carry (the lifecycle tracker sets them); without it MC and the tracker refuse.""",
)


def fields_and_knock_in_flag_equal(a, b) -> bool:
    """The autocallables' ``==``: every compared dataclass field (the dataclass rule) and the knock-in flag
    ``knocked_in_at_valuation`` (not a field; 0.19.1). Callers check the classes match first."""
    from dataclasses import fields as _fields

    names = [f.name for f in _fields(a) if f.compare]
    if tuple(getattr(a, n) for n in names) != tuple(getattr(b, n) for n in names):
        return False
    return bool(a.knocked_in_at_valuation) == bool(b.knocked_in_at_valuation)


def add_knock_in_flag_to_cache_key(product, key: dict) -> dict:
    """``cache_key()`` with the knock-in flag: the entry is added only for a flagged contract, so every unflagged
    contract's key is the one 0.18.1 built."""
    if product.knocked_in_at_valuation:
        key["knocked_in_at_valuation"] = True
    return key


def contract_cache_key(product) -> Dict[str, object]:
    """An autocallable's ``cache_key()``: its whole content in plain values.

    A cache that outlives the product must key on this and never on ``id(product)``: Python gives the id of a freed
    product to the next one.
    """
    key = {f.name: _plain_contract_value(getattr(product, f.name)) for f in fields(product)}
    key["contract_multiplier"] = _plain_contract_value(product.contract_multiplier)
    return add_knock_in_flag_to_cache_key(product, key)


def _plain_contract_value(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "name"):
        return value.name
    if isinstance(value, ObservationSchedule):
        frequency, aggregation = value.frequency, value.aggregation_mode
        return {
            "aggregation_mode": aggregation.name if hasattr(aggregation, "name") else None,
            "frequency": frequency.name if hasattr(frequency, "name") else frequency,
            "records": [_plain_contract_value(record) for record in value.records],
        }
    if is_dataclass(value):
        return {f.name: _plain_contract_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {k: _plain_contract_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_contract_value(v) for v in value]
    return repr(value)


def knock_in_decided_at_valuation(product, spot: float, pricing_env) -> bool:
    """Whether a knock-in observation AT the valuation instant is breached by the known spot.

    Continuous monitoring observes its level now; discrete monitoring observes the records resolved to
    time zero. Shared by the autocallables' ``decide_observations_at_valuation``.
    """
    from quantark.util.enum import ObservationType

    config = product.barrier_config
    if config.ki_barrier is None:
        return False
    if config.ki_observation_type == ObservationType.CONTINUOUS or config.ki_continuous:
        level = config.ki_barrier[0] if isinstance(config.ki_barrier, list) else config.ki_barrier
        levels = [level]
    else:
        levels = [
            record.barrier
            for record in product.resolve_ki_observations(pricing_env)
            if at_valuation_instant(record.observation_time) and record.barrier is not None
        ]
    return any((spot >= level) if product.is_reverse else (spot <= level) for level in levels)


def _same_levels(a: tuple, b: tuple, tolerance: float) -> bool:
    """Whether two ``(barrier, upper_barrier, lower_barrier)`` tuples are the same levels: the same levels set, each
    pair within ``tolerance`` (relative and absolute)."""
    for x, y in zip(a, b):
        if (x is None) != (y is None):
            return False
        if x is not None and not is_close(float(x), float(y), rel_tol=tolerance, abs_tol=tolerance):
            return False
    return True


def refuse_accumulate(schedule: Optional["ObservationSchedule"], product_name: str) -> None:
    """Raise when a never-hit contract carries an ``ACCUMULATE`` schedule (user ruling 2026-10-07).

    A no-touch pays only if its barrier is never hit up to and including expiry, and so does a sharkfin's no-hit
    leg: there is nothing to accumulate, so the mode has no meaning and is refused rather than given one.
    """
    if schedule is not None and schedule.aggregation_mode == ObservationAggregation.ACCUMULATE:
        raise ValidationError(
            f"{product_name}: ACCUMULATE has no meaning here - the contract pays only if its barrier is never hit "
            "up to and including expiry; use STOP_FIRST_HIT"
        )


def in_theta_step(
    pricing_env: PricingEnv,
    time_bump: float,
    bumped_date: Optional[datetime],
    *,
    time: Optional[float] = None,
    date: Optional[datetime] = None,
) -> bool:
    """Whether a contract record lies in a theta step's window (t0, t1] (theta equation view, spec 2026-12-10 D7).

    t0 is the valuation instant (time 0, ``pricing_env.valuation_date``), t1 the bumped one (``time_bump``,
    ``bumped_date``). A numeric record (``time``, which wins when both are given, as ``resolve_time`` reads it)
    counts iff it is after t0 (``time > 0`` and not ``is_zero(time)``) and it is before t1 or lands on it (``is_zero(time - time_bump)``). A dated record
    counts iff ``valuation_date.date() < date.date() <= bumped_date.date()`` -- the calendar-day landing rule of
    ``ObservationSchedule.time_shift``. A record ON t0 is excluded: the price at t0 already observes it.

    Args:
        pricing_env: The environment of t0 (its ``valuation_date`` places dated records).
        time_bump: The step's year fraction on the contract clock.
        bumped_date: The date of t1.
        time: The record's numeric time from t0, if it has one.
        date: The record's date, read when it has no numeric time.

    Returns:
        True when the record is in (t0, t1].
    """
    if time is not None:
        t = float(time)
        return t > 0.0 and not is_zero(t) and (t < time_bump or is_zero(t - time_bump))
    valuation_date = getattr(pricing_env, "valuation_date", None)
    if date is None or bumped_date is None or valuation_date is None:
        return False
    return valuation_date.date() < date.date() <= bumped_date.date()


def observed_not_before_valuation(
    pricing_env: PricingEnv, *, time: Optional[float] = None, date: Optional[datetime] = None
) -> bool:
    """Whether an observation is at or after t0 (still decided by the price at t0, so its payment is still priced):
    a numeric time that is not negative, or a date not on an earlier calendar day than the valuation date."""
    if time is not None:
        t = float(time)
        return t >= 0.0 or is_zero(t)
    valuation_date = getattr(pricing_env, "valuation_date", None)
    if date is None or valuation_date is None:
        return False
    return date.date() >= valuation_date.date()


def discrete_schedule_step_events(
    product,
    pricing_env: PricingEnv,
    time_bump: float,
    bumped_date: Optional[datetime],
    observation_labels: Tuple[str, ...],
) -> Tuple[str, ...]:
    """``theta_step_events`` of a product monitored on its ``observation_schedule``: ``observation_labels`` when a
    record is observed in (t0, t1], ``"payment"`` when a record settles there, ordered. Only DISCRETE monitoring has
    records; continuous and expiry monitoring report ``()``."""
    schedule = getattr(product, "observation_schedule", None)
    if schedule is None or getattr(product, "observation_type", None) != ObservationType.DISCRETE:
        return ()
    return ordered_step_events(schedule.step_events(pricing_env, time_bump, bumped_date, observation_labels))


@dataclass
class ObservationSchedule:
    """Ordered schedule of observation records with aggregation semantics."""

    records: List[ObservationRecord] = field(default_factory=list)
    aggregation_mode: ObservationAggregation = ObservationAggregation.STOP_FIRST_HIT
    frequency: ObservationFrequency = ObservationFrequency.CUSTOM
    #: set only by ``time_shift`` when it drops the last record: the contract's monitoring is over and an empty
    #: schedule is legal (spec 2026-10-07 theta boundary, 3.3); a schedule emptied by hand is still refused
    monitoring_ended: bool = False

    def validate(self, require_single: bool = False, require_double: bool = False) -> None:
        """Validate schedule ordering and record completeness."""
        if len(self.records) == 0:
            if self.monitoring_ended:
                return
            raise ValidationError("ObservationSchedule must contain at least one record for discrete monitoring.")
        if not isinstance(self.aggregation_mode, ObservationAggregation):
            raise ValidationError(f"Invalid aggregation mode: {self.aggregation_mode}")
        times: List[float] = []
        for rec in self.records:
            rec.validate(require_single=require_single, require_double=require_double)
            if rec.observation_time is not None:
                times.append(rec.observation_time)
        if times and not self._is_sorted(times):
            raise ValidationError("Observation records must be ordered by observation_time.")

    def uses_dates(self) -> bool:
        """Return True if any record uses observation_date."""
        return any(
            getattr(rec, "observation_date", None) is not None for rec in self.records
        )

    def uses_times(self) -> bool:
        """Return True if any record uses observation_time."""
        return any(
            getattr(rec, "observation_time", None) is not None for rec in self.records
        )

    def time_shift(
        self,
        time_bump: float,
        bumped_date: Optional[datetime] = None,
        *,
        keep_landing: bool = False,
    ) -> "ObservationSchedule":
        """Shift the schedule by ``time_bump`` (to ``bumped_date``) and drop what is past.

        A record before the bumped instant is dropped. A record ON it (numeric: ``is_zero(t - time_bump)``; dated:
        the same calendar date, whatever the time of day) is kept at the new as-of instant when ``keep_landing``
        (theta: it is observed there, spec 2026-10-07 theta boundary R1), with ``observation_time = 0.0`` and a
        dated record's date moved to ``bumped_date`` itself so date and time agree; it is dropped otherwise
        (lifecycle aging has already observed it, R2). A schedule left with no record comes back empty with
        ``monitoring_ended`` set, never ``None``.
        """
        if not self.records:
            return self

        updated_records = []
        # One memo for the whole schedule: the records share their accrual basis (calendar) and terms key, and a
        # memo per record would copy that metadata once per record (0.11.0 regression: 716 calendar copies).
        memo: dict = {}
        for rec in self.records:
            rec_copy = deepcopy(rec, memo)
            if not keep_landing:
                # lifecycle aging: today's comparisons verbatim (R2, byte-identical)
                if getattr(rec_copy, "observation_date", None) is not None:
                    if bumped_date is not None and rec_copy.observation_date <= bumped_date:
                        continue
                if getattr(rec_copy, "observation_time", None) is not None:
                    adjusted_time = rec_copy.observation_time - time_bump
                    if adjusted_time <= 0:
                        continue
                    rec_copy.observation_time = adjusted_time
                if getattr(rec_copy, "settlement_time", None) is not None:
                    rec_copy.settlement_time -= time_bump
                updated_records.append(rec_copy)
                continue
            landing = False
            if getattr(rec_copy, "observation_date", None) is not None and bumped_date is not None:
                day, bumped_day = rec_copy.observation_date.date(), bumped_date.date()
                if day < bumped_day:
                    continue
                landing = day == bumped_day
            if getattr(rec_copy, "observation_time", None) is not None:
                adjusted_time = rec_copy.observation_time - time_bump
                if is_zero(adjusted_time):
                    landing = True
                elif adjusted_time < 0.0:
                    continue
                else:
                    rec_copy.observation_time = adjusted_time
            if landing:
                rec_copy.observation_time = 0.0
                if rec_copy.observation_date is not None:
                    rec_copy.observation_date = bumped_date
            if getattr(rec_copy, "settlement_time", None) is not None:
                rec_copy.settlement_time -= time_bump
            updated_records.append(rec_copy)

        return ObservationSchedule(
            records=updated_records,
            aggregation_mode=self.aggregation_mode,
            frequency=self.frequency,
            monitoring_ended=not updated_records,
        )

    def resolve(
        self,
        pricing_env,
        default_barrier: Optional[float] = None,
        default_upper: Optional[float] = None,
        default_lower: Optional[float] = None,
        default_payoff: float = 0.0,
        require_single: bool = False,
        require_double: bool = False,
        product=None,
        settlement_convention: Optional[SettlementConvention] = None,
    ) -> List[ResolvedObservationRecord]:
        """
        Resolve records to concrete numeric times and defaults.
        Payoff calculation is delegated to ObservationRecord.get_payoff().
        """
        if product is not None and settlement_convention is not None:
            raise ValidationError(
                "provide either product or settlement_convention, not both"
            )
        if settlement_convention is not None and not isinstance(
            settlement_convention, SettlementConvention
        ):
            raise ValidationError(
                "settlement_convention must be SettlementConvention or None"
            )

        settlement_context = product
        if settlement_context is None:
            settlement_context = SimpleNamespace(
                settlement_date=None,
                settlement_convention=settlement_convention,
            )

        self.validate(require_single=require_single, require_double=require_double)

        resolved: List[ResolvedObservationRecord] = []
        times: List[float] = []

        for index, rec in enumerate(self.records):
            request = SettlementRequest(
                kind=CashflowKind.OBSERVATION,
                determination_date=rec.observation_date,
                determination_time=rec.observation_time,
                explicit_payment_date=rec.settlement_date,
                explicit_payment_time=rec.settlement_time,
                cashflow_id=f"observation[{index}]",
            )
            if pricing_env is None:
                timing = self._resolve_numeric_without_environment(
                    settlement_context, request
                )
            else:
                timing = SettlementResolver.resolve_contingent(
                    settlement_context,
                    request,
                    pricing_env,
                )
            t = timing.determination_time
            times.append(t)

            # Get payoff using the record's get_payoff method
            payoff_value = rec.get_payoff(default_payoff, pricing_env)

            resolved.append(
                ResolvedObservationRecord(
                    observation_time=t,
                    barrier=rec.barrier if rec.barrier is not None else default_barrier,
                    upper_barrier=rec.upper_barrier if rec.upper_barrier is not None else default_upper,
                    lower_barrier=rec.lower_barrier if rec.lower_barrier is not None else default_lower,
                    payoff=payoff_value,
                    settlement_time=timing.payment_time,
                    observation_date=timing.determination_date,
                    settlement_date=timing.payment_date,
                )
            )

        if times and not self._is_sorted(times):
            raise ValidationError("Observation records must be ordered by resolved observation time.")
        return resolved

    @staticmethod
    def _resolve_numeric_without_environment(product, request):
        """Retain the legacy numeric-only schedule helper contract.

        This path exists for product-level payoff-profile helpers that do not
        consume discount factors. Date conversion and non-zero lag derivation
        still require a real PricingEnvironment and fail closed here.
        """
        if (
            request.determination_date is not None
            or request.explicit_payment_date is not None
        ):
            raise ValidationError(
                "PricingEnvironment is required to resolve settlement dates"
            )

        convention = getattr(product, "settlement_convention", None)
        if convention is not None and not isinstance(
            convention, SettlementConvention
        ):
            raise ValidationError(
                "product settlement_convention must be SettlementConvention"
            )
        if convention is not None and convention.lag != 0.0:
            raise ValidationError(
                "PricingEnvironment is required to resolve a settlement convention"
            )

        try:
            determination_time = float(request.determination_time)
            payment_time = (
                determination_time
                if request.explicit_payment_time is None
                else float(request.explicit_payment_time)
            )
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                "numeric-only observation resolution requires numeric times"
            ) from exc
        if not isfinite(determination_time) or not isfinite(payment_time):
            raise ValidationError(
                "observation and settlement times must be finite"
            )
        if determination_time < 0.0:
            raise ValidationError("observation time must be non-negative")
        if payment_time < determination_time:
            raise ValidationError(
                "payment is before determination "
                f"({payment_time:.12g} < {determination_time:.12g})"
            )

        return SimpleNamespace(
            determination_time=determination_time,
            determination_date=None,
            payment_time=payment_time,
            payment_date=None,
        )

    def ensure_regular_frequency(
        self,
        times: List[float],
        tolerance: float = 1e-8,
        business_days_in_year: float = 252.0,
    ) -> float:
        """Ensure schedule has a regular observation frequency; return the interval.

        This method supports three usage modes:
        1) `frequency` is `ObservationFrequency.CUSTOM` or None: infer dt from `times`.
        2) `frequency` is a numeric dt (legacy): validate against that dt.
        3) `frequency` is an `ObservationFrequency`: validate against calendar or business-day dt.

        Args:
            times: List of observation times in years
            tolerance: Tolerance for comparing floating-point intervals (default: 1e-8)
            business_days_in_year: Business-day year length used when validating
                business-day frequency conventions (default: 252.0).

        Returns:
            The regular frequency interval (float)

        Raises:
            ValidationError: If spacing is irregular or does not match declared frequency.
        """
        if len(times) < 2:
            raise ValidationError("Need at least 2 observation times to determine interval.")

        inferred_dt = times[1] - times[0]
        if inferred_dt <= 0.0:
            raise ValidationError("Observation times must be strictly increasing.")

        for i in range(1, len(times) - 1):
            dt_i = times[i + 1] - times[i]
            if dt_i <= 0.0:
                raise ValidationError("Observation times must be strictly increasing.")
            if not isclose(dt_i, inferred_dt, rel_tol=tolerance, abs_tol=tolerance):
                raise ValidationError(
                    "ObservationSchedule requires a regular frequency for analytical usage, "
                    "but observation_times are not equally spaced."
                )

        frequency = self.frequency

        if frequency is None or frequency == ObservationFrequency.CUSTOM:
            return inferred_dt

        if isinstance(frequency, (int, float)):
            expected_dt = float(frequency)
            if not isclose(
                inferred_dt, expected_dt, rel_tol=tolerance, abs_tol=tolerance
            ):
                raise ValidationError(
                    f"ObservationSchedule declared frequency '{frequency}' "
                    f"does not match inferred interval {inferred_dt:.6f} from observation_times."
                )
            return expected_dt

        if not isinstance(frequency, ObservationFrequency):
            raise ValidationError(
                f"Invalid schedule frequency type: {type(frequency).__name__}"
            )

        expected_dt_calendar = frequency.to_year_fraction(use_business_days=False)
        expected_dt_business = frequency.to_year_fraction(
            use_business_days=True, days_in_year=business_days_in_year
        )

        matches_calendar = isclose(
            inferred_dt, expected_dt_calendar, rel_tol=tolerance, abs_tol=tolerance
        )
        matches_business = isclose(
            inferred_dt, expected_dt_business, rel_tol=tolerance, abs_tol=tolerance
        )

        if not (matches_calendar or matches_business):
            raise ValidationError(
                f"ObservationSchedule declared frequency '{frequency.name}' "
                f"(expected dt={expected_dt_calendar:.6f} or {expected_dt_business:.6f}) "
                f"does not match inferred interval {inferred_dt:.6f} from observation_times."
            )

        return inferred_dt

    def has_fixed_payoff(self, default_payoff: float = 0.0, tolerance: float = 1e-8) -> bool:
        """Check if all records share the same payoff within tolerance.
        
        Args:
            default_payoff: Default payoff value to use for records without explicit payoffs
            tolerance: Tolerance for comparing payoff values (default: 1e-8 for floating-point precision)
            
        Returns:
            True if all payoffs are equal within tolerance, False otherwise
            
        Note:
            Payoffs are computed once per record and cached for efficiency.
        """
        if not self.records:
            return True
        
        # Compute payoffs once and cache in list
        payoffs = [rec.get_payoff(default_payoff) for rec in self.records]
        base = payoffs[0]
        
        for payoff in payoffs[1:]:
            if not isclose(payoff, base, rel_tol=tolerance, abs_tol=tolerance):
                return False
        return True

    def remaining_records(self, pricing_env: PricingEnv = None) -> List[ObservationRecord]:
        """The records strictly after the valuation instant (t > 0), in schedule order.

        A record at the valuation instant (t = 0: a numeric time within ``Tolerance.ZERO`` of zero, or a dated record
        on the valuation date) is decided at valuation on the known spot; one behind it is history. A dated record
        after the valuation date is resolved through ``pricing_env`` (required then). The analytical engines'
        ``first_future_observation`` keeps the same records.
        """
        remaining = []
        for rec in self.records:
            if rec.observation_time is None and rec.observation_date is not None and pricing_env is not None:
                if rec.observation_date <= pricing_env.valuation_date:
                    continue
            t = float(rec.resolve_time(pricing_env))
            if t > 0.0 and not is_zero(t):
                remaining.append(rec)
        return remaining

    def remaining_levels(self, pricing_env: PricingEnv = None, tolerance: float = 1e-8) -> List[tuple]:
        """The distinct ``(barrier, upper_barrier, lower_barrier)`` levels of the remaining records (t > 0), in order.

        Two records share a level when every set level agrees within ``tolerance`` (the payoff check's tolerance)
        and the same levels are unset. One entry: a uniform forward level; none: no record remains.
        """
        distinct: List[tuple] = []
        for rec in self.remaining_records(pricing_env):
            levels = (rec.barrier, rec.upper_barrier, rec.lower_barrier)
            if not any(_same_levels(levels, seen, tolerance) for seen in distinct):
                distinct.append(levels)
        return distinct

    def assert_analytical_ready(
        self,
        default_payoff: float = 0.0,
        tolerance: float = 1e-8,
        business_days_in_year: float = 252.0,
        pricing_env: PricingEnv = None,
    ) -> None:
        """
        Validate preconditions for analytical engines that rely on barrier shift:
        regular observation frequency, fixed payoff across observations, and one
        barrier level (both levels on a double barrier) across the remaining
        observations (W18c, spec 2026-10-13 A8).

        Args:
            default_payoff: Default payoff value to use for records without explicit payoffs
            tolerance: Tolerance for validation checks (default: 1e-8 for numerical stability)
            business_days_in_year: Number of business days in a year used for validating
                business-day frequency conventions (default: 252.0).
            pricing_env: Resolves dated records for the level check (``remaining_records``).

        Raises:
            ValidationError: If schedule is not suitable for analytical pricing
        """
        times = [
            rec.observation_time
            for rec in self.records
            if rec.observation_time is not None
        ]
        self.ensure_regular_frequency(
            times, tolerance=tolerance, business_days_in_year=business_days_in_year
        )
        if not self.has_fixed_payoff(
            default_payoff=default_payoff, tolerance=tolerance
        ):
            raise ValidationError(
                "Analytical barrier shift requires a fixed payoff across observation records."
            )
        levels = self.remaining_levels(pricing_env, tolerance=tolerance)
        if len(levels) > 1:
            # TODO(w18c): a remaining schedule with per-record levels has no closed form; price it on MC/PDE/QUAD
            raise ValidationError(
                "Analytical barrier shift requires one barrier level: the levels differ across the remaining "
                f"observation records ({levels[0]} vs {levels[1]}, as (barrier, upper, lower))."
            )

    def records_in_step(
        self, pricing_env: PricingEnv, time_bump: float, bumped_date: Optional[datetime]
    ) -> List[ObservationRecord]:
        """The records observed in the theta step's window (t0, t1], in schedule order (``in_theta_step``)."""
        return [
            rec
            for rec in self.records
            if in_theta_step(
                pricing_env, time_bump, bumped_date, time=rec.observation_time, date=rec.observation_date
            )
        ]

    def settles_in_step(self, pricing_env: PricingEnv, time_bump: float, bumped_date: Optional[datetime]) -> bool:
        """Whether a record observed at or after t0 settles in the theta step's window (t0, t1].

        A record observed before t0 is history (its outcome is lifecycle state, never priced forward), so its
        payment is not one of the step's. The settlement is read as the observation is: ``settlement_time`` when
        set, else ``settlement_date``.
        """
        return any(
            observed_not_before_valuation(pricing_env, time=rec.observation_time, date=rec.observation_date)
            and in_theta_step(
                pricing_env, time_bump, bumped_date, time=rec.settlement_time, date=rec.settlement_date
            )
            for rec in self.records
        )

    def step_events(
        self,
        pricing_env: PricingEnv,
        time_bump: float,
        bumped_date: Optional[datetime],
        observation_labels: Tuple[str, ...],
    ) -> Tuple[str, ...]:
        """The theta-step event labels of this schedule: ``observation_labels`` when a record is observed in
        (t0, t1], and ``"payment"`` when one settles there (``settles_in_step``). Unordered; the product orders."""
        labels: Tuple[str, ...] = ()
        if self.records_in_step(pricing_env, time_bump, bumped_date):
            labels += tuple(observation_labels)
        if self.settles_in_step(pricing_env, time_bump, bumped_date):
            labels += ("payment",)
        return labels

    @property
    def times(self) -> List[float]:
        """Return observation_time values when present."""
        return [rec.observation_time for rec in self.records if rec.observation_time is not None]

    @classmethod
    def from_legacy(
        cls,
        observation_dates: List[float],
        default_barrier: Optional[float],
        default_payoff: float,
        aggregation_mode: ObservationAggregation = ObservationAggregation.STOP_FIRST_HIT,
        frequency: ObservationFrequency = ObservationFrequency.CUSTOM,
        upper_barrier: Optional[float] = None,
        lower_barrier: Optional[float] = None,
    ) -> "ObservationSchedule":
        """Create a schedule from legacy observation_dates and uniform barrier/payoff."""
        if observation_dates is None or len(observation_dates) == 0:
            raise ValidationError("observation_dates required to build ObservationSchedule from legacy fields.")
        records = [
            ObservationRecord(
                observation_time=t,
                barrier=default_barrier,
                upper_barrier=upper_barrier,
                lower_barrier=lower_barrier,
                payoff=default_payoff,
            )
            for t in observation_dates
        ]
        schedule = cls(
            records=records,
            aggregation_mode=aggregation_mode,
            frequency=frequency,
        )
        schedule.validate(require_single=upper_barrier is None and lower_barrier is None, require_double=upper_barrier is not None or lower_barrier is not None)
        return schedule

    @staticmethod
    def _is_sorted(values: List[float]) -> bool:
        """Check if list is non-decreasing."""
        return all(values[i] <= values[i + 1] for i in range(len(values) - 1))
