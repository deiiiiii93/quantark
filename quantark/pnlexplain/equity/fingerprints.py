"""Semantic identities: calendars, contracts (rolled in time), lifecycle states.

contract_fingerprint excludes the fields the lifecycle trackers change day to
day (spec §5.3); lifecycle_fingerprint is generic over every dataclass field
of a state so a new pricing-relevant field can never be missed (spec §8).

Normalisation is TYPE-TAGGED: ``1``, ``1.0``, ``True`` and an ``IntEnum``
member with value 1 are four different contract terms, and a mapping keyed by
``1`` differs from one keyed by ``"1"``. Values of a type this module cannot
serialise canonically are rejected (``ValidationError``) rather than fingerprinted
by ``repr``, whose default form carries object addresses.
"""
from __future__ import annotations

import dataclasses
from datetime import date, datetime, timedelta
from enum import Enum
from typing import Any, Mapping, Optional, Tuple

import numpy as np

from quantark.asset.equity.lifecycle.cashflows import LifecycleCashflowLedger, ValuationPoint
from quantark.asset.equity.product.option.dcn_option import DCNOption
from quantark.util.calendar.business_calendar import Calendar
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_close
from quantark.util.run_fixings import participates

LIFECYCLE_FINGERPRINT_VERSION = "v2"    # v2: type-tagged normalisation
ROLL_TOL = 1e-12        # spec §5.3 roll equation tolerance
ROLLED_FIELDS = frozenset({"maturity", "_otc_lifecycle_knocked_in", "_otc_lifecycle_triggered"})
# ``_otc_lifecycle_triggered`` (a KO-reset's reset trigger fired) rolls like ``_otc_lifecycle_knocked_in``: the
# lifecycle state carries the event (``INSTANCE_FLAGS``), so a step across it needs a transition.
INSTANCE_FLAGS = ("triggered", "terminated_at_knock_in")
SCHEDULE_FIELDS = frozenset({
    "barrier_config", "post_barrier_config", "observation_schedule",
    "coupon_schedule", "ko_observation_schedule", "ki_observation_schedule",
})
_TIMING_TOKENS = ("date", "time")      # leaf names the trackers advance daily
MATURITY_FLOOR = 1e-8   # the trackers clamp a rolled float maturity here
OUTCOME_FIELDS = frozenset({"observed_in_range", "observed_price"})   # a fixing's recorded outcome (run fixings E5)
_CLOCK_LEAVES = frozenset({"observation_time", "accrued_offset"})     # numeric clock terms the run clock moves


def calendars_equal(a: Any, b: Any) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if type(a) is not type(b):
        return False
    if getattr(a, "name", None) != getattr(b, "name", None):
        return False
    return set(getattr(a, "holidays", ())) == set(getattr(b, "holidays", ()))


def engines_equivalent(a: Any, b: Any) -> bool:
    """Identity, or the same class with equal, normalisable model fingerprints (patch spec §7).

    Engines without a fingerprint (``model_fingerprint()`` is None: MC, PDE, QUAD,
    vol-model engines) compare by identity; a fingerprint the normaliser cannot
    represent counts as NOT equivalent. Never raises.
    """
    if a is b:
        return True
    if a is None or b is None or type(a) is not type(b):
        return False
    fa, fb = getattr(a, "model_fingerprint", None), getattr(b, "model_fingerprint", None)
    if not callable(fa) or not callable(fb):
        return False
    try:
        # model_fingerprint() reads each declared attribute directly, so a subclass that
        # declares MODEL_FINGERPRINT_ATTRS without setting one raises AttributeError here;
        # an unrepresentable value raises ValidationError in _normalize. Neither may turn a
        # comparison into a hard failure (Kimi review 2026-09-03).
        ra, rb = fa(), fb()
        if ra is None or rb is None:
            return False
        return _normalize(ra) == _normalize(rb)
    except (AttributeError, ValidationError):
        return False


def _sorted_items(pairs: Any) -> tuple:
    """Deterministic order for normalised (key, value) pairs of mixed key types."""
    return tuple(sorted(pairs, key=repr))


def _normalize(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, Enum):             # before the primitives: IntEnum / str-mixin members ARE ints / strs
        return ("enum", type(value).__name__, _normalize(value.value))
    if isinstance(value, bool):             # before int: bool is an int subclass
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        return ("float", value)
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, np.generic):
        return _normalize(value.item())
    if isinstance(value, datetime):
        return ("datetime", value.isoformat())
    if isinstance(value, date):
        return ("date", value.isoformat())
    if isinstance(value, timedelta):
        return ("timedelta", value.total_seconds())
    if isinstance(value, ValuationPoint):
        return ("point", "date", value.date.isoformat()) if value.date is not None \
            else ("point", "time", float(value.time))
    if isinstance(value, LifecycleCashflowLedger):
        return ("ledger", tuple(
            (cf.cashflow_id, cf.event_type.value, float(cf.amount),
             cf.determination_date.isoformat() if cf.determination_date is not None else cf.determination_time,
             cf.payment_date.isoformat() if cf.payment_date is not None else cf.payment_time,
             _sorted_items((_normalize(k), _normalize(v)) for k, v in cf.metadata.items()))
            for cf in value.cashflows
        ))
    if isinstance(value, Calendar):
        return ("calendar", type(value).__name__, value.name,
                tuple(sorted((_normalize(d) for d in value.holidays), key=repr)),
                tuple(sorted(int(d) for d in value.weekend_days)))
    if isinstance(value, (set, frozenset)):
        return ("set", tuple(sorted((_normalize(v) for v in value), key=repr)))
    if isinstance(value, (list, tuple)):
        return ("seq", tuple(_normalize(v) for v in value))
    if isinstance(value, np.ndarray):
        return ("ndarray", value.shape, tuple(_normalize(v) for v in value.ravel().tolist()))
    if isinstance(value, Mapping):
        return ("map", _sorted_items((_normalize(k), _normalize(v)) for k, v in value.items()))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (type(value).__name__, tuple(
            (f.name, _normalize(getattr(value, f.name))) for f in dataclasses.fields(value)
        ))
    raise ValidationError(
        f"cannot fingerprint a {type(value).__module__}.{type(value).__name__} value: "
        "contract and lifecycle identity need a canonical normalisation, not repr()"
    )


def _public_fields(obj: Any) -> Tuple[Tuple[str, Any], ...]:
    """Dataclass fields plus every public instance attribute, by sorted name.

    Several products are decorated ``@dataclass`` without declaring annotated
    fields of their own (the contract terms are plain attributes set by the
    base class ``__init__``), so ``dataclasses.fields`` alone can be empty.
    Names are sorted: attribute insertion order is not contract semantics.
    """
    names = set()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        names.update(f.name for f in dataclasses.fields(obj))
    names.update(k for k in vars(obj) if not k.startswith("_") or k in ROLLED_FIELDS)
    return tuple((n, getattr(obj, n)) for n in sorted(names))


def _timing_name(name: str) -> bool:
    return any(tok in name for tok in _TIMING_TOKENS)


def _static_terms(value: Any) -> Any:
    """Schedule-bearing config -> its static terms, recursively.

    Only LEAF fields whose name marks them as timing (``observation_time``,
    ``settlement_date``, ``ko_observation_dates``, ``time_shift`` ...) are
    dropped: the trackers advance those every day. Containers are always
    entered, whatever they are called, so the per-observation barriers,
    payoffs and return rates inside a schedule's records stay part of the
    contract's identity.
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (type(value).__name__, tuple(
            (f.name, _static_terms(getattr(value, f.name)))
            for f in dataclasses.fields(value)
            if not _timing_name(f.name)
        ))
    if isinstance(value, (list, tuple)):
        return ("seq", tuple(_static_terms(v) for v in value))
    if isinstance(value, Mapping):
        return ("map", _sorted_items((_normalize(k), _static_terms(v)) for k, v in value.items()))
    return _normalize(value)


def contract_fingerprint(product: Any) -> tuple:
    items = []
    for name, val in _public_fields(product):
        if name in ROLLED_FIELDS:
            continue
        items.append((name, _static_terms(val) if name in SCHEDULE_FIELDS else _normalize(val)))
    return (type(product).__name__, tuple(items))


def _schedule_node(node: Any) -> bool:
    return isinstance(node, tuple) and len(node) == 2 and node[0] == "ObservationSchedule"


def _accrual_node(node: Any) -> bool:
    return isinstance(node, tuple) and len(node) == 2 and node[0] == "AccrualConfig"


_MISSING = object()


def _float_leaf(node: Any) -> Optional[float]:
    """The number behind a normalised numeric leaf, or ``None`` if it is not one."""
    if isinstance(node, tuple) and len(node) == 2 and node[0] in ("float", "int"):
        return float(node[1])
    return None


_PERIOD_INSTANTS = frozenset({"origin", "start", "end"})


def _same_record(a: Any, b: Any) -> bool:
    """Exact equality of two normalised schedule records, except the numeric endpoints of an accrual period,
    which agree within ``ROLL_TOL``: a contract rebuilt on the aged clock ends its periods at
    ``offset + (t - offset)``, an ulp from the original's ``t`` (accrual time spec §4.2). Dated endpoints and
    every other term stay exact."""
    if not (isinstance(a, tuple) and isinstance(b, tuple)) or len(a) != len(b):
        return a == b
    if len(a) == 2 and a[0] == "AccrualPeriod" == b[0]:
        fa, fb = a[1], b[1]
        if len(fa) != len(fb):
            return False
        for (name_a, va), (name_b, vb) in zip(fa, fb):
            if name_a != name_b:
                return False
            xa, xb = _float_leaf(va), _float_leaf(vb)
            if name_a in _PERIOD_INSTANTS and xa is not None and xb is not None:
                if not is_close(xa, xb, rel_tol=0.0, abs_tol=ROLL_TOL):
                    return False
            elif not _same_record(va, vb):
                return False
        return True
    return all(_same_record(x, y) for x, y in zip(a, b))


def _rolled_suffix(a: Any, b: Any, same=lambda x, y: x == y) -> bool:
    """`b` is `a` with a prefix removed, for a normalised sequence or ``None``; ``same`` compares elements."""
    if a is None or b is None:
        return a == b
    if not (isinstance(a, tuple) and a[:1] == ("seq",)):
        return a == b
    if not (isinstance(b, tuple) and b[:1] == ("seq",)):
        return False
    sa, sb = a[1], b[1]
    return len(sb) <= len(sa) and all(same(x, y) for x, y in zip(sa[len(sa) - len(sb):], sb))


def _rolled_equal(a: Any, b: Any) -> bool:
    """Fingerprint equality where `b` may be `a` rolled forward in time.

    A rolled observation schedule keeps its non-record terms and its records
    are a SUFFIX of the original's (the shifter drops observations that have
    passed); a schedule whose observations have all passed becomes ``None``.
    A record's numeric accrual-period endpoints match within ``ROLL_TOL`` (a
    contract rebuilt on the aged clock lands them an ulp away).

    A rolled accrual moves with it: ``accrued_offset`` banks the elapsed
    period, so it only advances, and ``accrual_factors`` (``post_accrual_factors``)
    are addressed by position in the knock-out schedule (KO-reset schedule 2),
    so a roll takes the same prefix off them.  Both are bookkeeping that keeps the aged contract paying what the
    original promised -- the thing this check exists to confirm -- so
    neither may read as a different contract.

    Everything else must match exactly.
    """
    if _schedule_node(a):
        if b is None:
            return True                              # every observation has passed
        if not _schedule_node(b):
            return False
        fa, fb = dict(a[1]), dict(b[1])
        if set(fa) != set(fb):
            return False
        ra, rb = fa.pop("records"), fb.pop("records")
        if fa != fb:
            return False
        return _rolled_suffix(ra, rb, _same_record)
    if _accrual_node(a):
        if not _accrual_node(b):
            return False
        fa, fb = dict(a[1]), dict(b[1])
        if set(fa) != set(fb):
            return False
        oa, ob = fa.pop("accrued_offset", _MISSING), fb.pop("accrued_offset", _MISSING)
        if oa is not _MISSING or ob is not _MISSING:
            va, vb = _float_leaf(oa), _float_leaf(ob)
            if va is None or vb is None or vb < va - ROLL_TOL:
                return False
        # where the first remaining coupon period started (0.9.0): it advances with the dropped
        # observations; a known start is never re-derived from an unknown one
        sa, sb = fa.pop("first_period_start", _MISSING), fb.pop("first_period_start", _MISSING)
        if sa is not _MISSING or sb is not _MISSING:
            va, vb = _float_leaf(sa), _float_leaf(sb)
            if vb is not None and (va is None or vb < va - ROLL_TOL):
                return False
        # both positional factor lists lose the prefix their schedule lost (KO-reset ageing slices schedule 2's)
        for name in ("accrual_factors", "post_accrual_factors"):
            if not _rolled_suffix(fa.pop(name, None), fb.pop(name, None)):
                return False
        return fa == fb
    if _barrier_config_node(a):
        if not _barrier_config_node(b):
            return False
        fa, fb = dict(a[1]), dict(b[1])
        if set(fa) != set(fb):
            return False
        # per-observation lists lose the prefix their side lost; a spent side keeps its last value as a scalar
        # (BarrierConfig.time_shift, 0.19.1)
        for name, schedule in _PER_OBSERVATION_BARRIER_FIELDS.items():
            count = _surviving_records(fa.get(schedule), fb.get(schedule))
            if not _rolled_per_observation(fa.pop(name, None), fb.pop(name, None), count):
                return False
        return all(_rolled_equal(fa[k], fb[k]) for k in fa)
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
        return all(_rolled_equal(x, y) for x, y in zip(a, b))
    return a == b


#: ``BarrierConfig`` fields that may hold one value per observation of their side, with that side's schedule
_PER_OBSERVATION_BARRIER_FIELDS = {
    "ko_barrier": "ko_observation_schedule",
    "ko_rate": "ko_observation_schedule",
    "ki_barrier": "ki_observation_schedule",
}


def _barrier_config_node(node: Any) -> bool:
    return isinstance(node, tuple) and len(node) == 2 and node[0] == "BarrierConfig"


def _surviving_records(a_schedule: Any, b_schedule: Any) -> Optional[int]:
    """How many records one side of the rolled config keeps: its schedule's records, ``0`` once a schedule has gone
    (every observation passed), ``None`` when neither config carries a schedule on that side (legacy dates only,
    which the static terms drop)."""
    if isinstance(b_schedule, tuple) and len(b_schedule) == 2 and isinstance(b_schedule[1], tuple):
        records = dict(b_schedule[1]).get("records")
        if isinstance(records, tuple) and records[:1] == ("seq",):
            return len(records[1])
    if b_schedule is None and a_schedule is not None:
        return 0
    return None


def _rolled_per_observation(a: Any, b: Any, count: Optional[int] = None) -> bool:
    """A per-observation ``BarrierConfig`` value rolled forward: unchanged, a suffix of the original list as long as
    its side's surviving records (``count``), or the original list's last value as a scalar once its side is spent
    (``count == 0``). ``count`` is ``None`` when no schedule says how many records survive (a legacy dates-only
    config, whose dates the static terms drop): then any suffix, or the last value, is accepted."""
    is_list = isinstance(b, tuple) and b[:1] == ("seq",)
    if a == b:
        return not is_list or count is None or len(b[1]) == count
    if is_list and _rolled_suffix(a, b):
        return count is None or len(b[1]) == count
    return (isinstance(a, tuple) and a[:1] == ("seq",) and bool(a[1]) and b == a[1][-1]
            and count in (None, 0))


def _clock_equal(a: Any, b: Any) -> bool:
    xa, xb = _float_leaf(a), _float_leaf(b)
    if xa is None or xb is None:
        return a == b
    return is_close(xa, xb, rel_tol=0.0, abs_tol=ROLL_TOL)


def _fixing_records_equal(a: Any, b: Any, allowed: frozenset) -> bool:
    """Normalised ``observation_records``: equal except clock leaves within ROLL_TOL and an outcome that is open in
    ``a`` and recorded in ``b`` on a record index in ``allowed`` (spec 2026-10-09 run fixings E5)."""
    if a is None or b is None or not (isinstance(a, tuple) and a[:1] == ("seq",) and b[:1] == ("seq",)):
        return a == b
    if len(a[1]) != len(b[1]):
        return False
    for i, (ra, rb) in enumerate(zip(a[1], b[1])):
        if ra[0] != rb[0] or len(ra[1]) != len(rb[1]):
            return False
        for (na, va), (nb, vb) in zip(ra[1], rb[1]):
            if na != nb:
                return False
            if na in OUTCOME_FIELDS:
                if va != vb and not (va is None and vb is not None and i in allowed):
                    return False
            elif na in _CLOCK_LEAVES:
                if not _clock_equal(va, vb):
                    return False
            elif va != vb:
                return False
    return True


def _run_fixings_roll_equal(expected: Any, alive: Any, allowed: frozenset) -> bool:
    fa, fb = contract_fingerprint(expected), contract_fingerprint(alive)
    if fa[0] != fb[0]:
        return False
    ia, ib = dict(fa[1]), dict(fb[1])
    if set(ia) != set(ib):
        return False
    for name, va in ia.items():
        vb = ib[name]
        if name == "observation_records":
            if not _fixing_records_equal(va, vb, allowed):
                return False
        elif name in _CLOCK_LEAVES:
            if not _clock_equal(va, vb):
                return False
        elif va != vb:
            return False
    return True


def _float_maturity(value: Any, what: str) -> float:
    try:
        m = float(value)
    except (TypeError, ValueError):
        raise ValidationError(f"{what} product maturity must be a number, got {value!r}") from None
    if not np.isfinite(m):
        raise ValidationError(f"{what} product maturity must be finite, got {value!r}")
    return m


def _check_dcn_roll(product_t0: DCNOption, alive: Any, days: int, pricing_env_t1: Any) -> None:
    """``check_contract_roll`` of a DCN, which ages by its schedule's valuation date: the same terms and the same
    schedule spec, valued on t1's date, holding exactly t0's rows and daily knock-in dates still ahead there. The
    dates of t1 itself may be kept (before its close) or all gone (after it). A booking whose valuation date is later
    does not age before it; one past its final observation stands on that date."""
    replaced = ValidationError("contract replacement is not a time step")
    if not isinstance(alive, DCNOption):
        raise replaced
    a, b = product_t0.schedule, alive.schedule

    def terms(product):
        return [(name, _normalize(value)) for name, value in _public_fields(product) if name != "schedule"]

    spec = dataclasses.replace(a.spec, valuation_date=b.spec.valuation_date)
    if terms(product_t0) != terms(alive) or spec != b.spec or not calendars_equal(a.calendar, b.calendar):
        raise replaced
    expected = a.valuation_date
    if days:
        t1 = expected + timedelta(days=days) if pricing_env_t1 is None else pricing_env_t1.valuation_date
        expected = min(max(expected, t1), a.monthly[-1].observation_date)
    if b.valuation_date != expected:
        raise ValidationError(f"the alive DCN must be valued on {expected:%Y-%m-%d} (its contract rolled by {days} "
                              f"days), not on {b.valuation_date:%Y-%m-%d}")
    for ahead in (lambda d: d >= expected, lambda d: d > expected):
        if (b.monthly == tuple(m for m in a.monthly if ahead(m.observation_date))
                and b.daily_ki_dates == tuple(d for d in a.daily_ki_dates if ahead(d))):
            return
    raise replaced


def check_contract_roll(
    product_t0: Any,
    product_alive_t1: Any,
    calendar_days: int,
    *,
    expected_decrement: Optional[float] = None,
    pricing_env_t1: Any = None,
) -> None:
    """Raise unless product_alive_t1 is product_t0 rolled forward calendar_days (spec §5.3).

    A float maturity must equal ``max(MATURITY_FLOOR, m0 - decrement)`` within
    ROLL_TOL, where the decrement defaults to ``calendar_days/365``: the
    trackers' floor is only reached when the roll would cross it, so a floored
    maturity is validated, not waved through. A run-fixings product is not
    floored: its maturity is ``with_time_elapsed``'s (snapped to exactly 0.0 on
    the maturity instant, where it prices its settled value like its dated twin
    on the exercise date -- W8, user ruling 2026-10-09 option (a)). ``calendar_days == 0`` declares an
    unrolled contract (same maturity, same schedules); otherwise a schedule may
    have lost the observations that passed inside the step (its records are a
    suffix of the t0 records).

    ``expected_decrement`` overrides the calendar-year default for a contract
    whose float maturity is quoted on another clock. A trading-day contract ages
    by (trading days elapsed) / (days in a trading year), which is a different
    number from calendar days / 365, and the caller is the only one who knows
    the clock: a float maturity carries none of its own (see
    ``PricingEnvironment``, whose convention a float maturity bypasses).

    A run-fixings product (``participates``; spec 2026-10-09 run fixings E5, plan Ruling 5) is compared with
    ``product_t0.with_time_elapsed(decrement)``: exact on every term except the numeric clock leaves
    (``observation_time``, ``accrued_offset``), which match within ``ROLL_TOL``, and an outcome open in the t0
    contract and recorded in the alive contract on a record strictly past at t1 — a fixing, not a replacement.
    ``pricing_env_t1`` is the t1 environment that says which records are strictly past there; without it no
    outcome may change. A changed t0-recorded outcome is still refused.
    """
    if isinstance(product_t0, DCNOption):
        return _check_dcn_roll(product_t0, product_alive_t1, int(calendar_days), pricing_env_t1)
    run_fixings_expected = None
    if participates(product_t0):
        days0 = int(calendar_days) == 0
        decrement = 0.0 if days0 else (calendar_days / 365.0 if expected_decrement is None
                                       else float(expected_decrement))
        expected = run_fixings_expected = product_t0.with_time_elapsed(decrement)
        allowed = (frozenset(expected.missing_fixing_fills(pricing_env_t1)) if pricing_env_t1 is not None
                   else frozenset())
        same = _run_fixings_roll_equal(expected, product_alive_t1, allowed)
    else:
        fp0, fp1 = contract_fingerprint(product_t0), contract_fingerprint(product_alive_t1)
        same = fp0 == fp1 if int(calendar_days) == 0 else _rolled_equal(fp0, fp1)
    if not same:
        raise ValidationError("contract replacement is not a time step")
    date_based = getattr(product_t0, "exercise_date", None) is not None \
        or getattr(product_t0, "maturity_date", None) is not None
    if date_based:
        return                      # dates are in the fingerprint; the float is derived metadata
    m0 = getattr(product_t0, "maturity", None)
    m1 = getattr(product_alive_t1, "maturity", None)
    if m0 is None and m1 is None:
        return                      # no expiry on either side (spot, perpetual)
    if m0 is None or m1 is None:
        raise ValidationError(
            "alive product switches between an expiring and a non-expiring contract"
        )
    m0 = _float_maturity(m0, "t0")
    m1 = _float_maturity(m1, "alive-at-t1")
    days = int(calendar_days)
    if days < 0:
        raise ValidationError(f"calendar_days must be non-negative, got {calendar_days}")
    decrement = days / 365.0 if expected_decrement is None else float(expected_decrement)
    if decrement < 0.0:
        raise ValidationError(f"expected_decrement must be non-negative, got {decrement}")
    if days == 0:
        expected = m0
    elif run_fixings_expected is not None:
        expected = _float_maturity(run_fixings_expected.maturity, "rolled t0")   # snapped, never floored
    else:
        expected = max(MATURITY_FLOOR, m0 - decrement)
    if not is_close(m1, expected, rel_tol=0.0, abs_tol=ROLL_TOL):
        basis = ("calendar_days/365" if expected_decrement is None
                 else f"the environment's own clock ({decrement:.10g} of a year)")
        raise ValidationError(
            f"alive product maturity {m1} is not {m0} rolled by {days} days (expected {expected}; "
            f"a float-maturity contract must be supplied rolled by {basis}, "
            + ("snapped to 0.0 at its maturity)" if run_fixings_expected is not None
               else f"floored at {MATURITY_FLOOR})")
        )


BOOKKEEPING_FIELDS = frozenset({
    "observed_ko_indices", "observed_ki_indices", "observed_coupon_indices", "observed_post_ko_indices",
    "observed_row_indices", "valuation_point", "pending_settlement_cashflow", "settled",
})   # change without an event; pricing-neutral (spec §8).
# ``observed_post_ko_indices`` is the KO-reset schedule-2 analogue of ``observed_ko_indices``.
# ``observed_row_indices`` is the DCN's: a coupon row observed and missed pays nothing and is no event.
# ``valuation_point`` is the tracker's last-observation clock stamp: the snapshot
# carries its own valuation point, so the stamp is bookkeeping, not contract state.
# ``pending_settlement_cashflow`` / ``settled`` mirror the ledger for the replay
# engine and flip when a receivable is PAID (``state.settle()``), which is a
# time-step fact read from the ledger, not a lifecycle event.


def lifecycle_fingerprint(state: Any) -> tuple:
    if state is None:
        return (LIFECYCLE_FINGERPRINT_VERSION, None)
    if not dataclasses.is_dataclass(state):
        raise ValidationError(f"lifecycle state must be a dataclass, got {type(state).__name__}")
    fields = tuple(
        (f.name, _normalize(getattr(state, f.name)))
        for f in dataclasses.fields(state) if f.name not in BOOKKEEPING_FIELDS
    )
    # Lifecycle flags kept as class attributes (``AutocallableLifecycleState.triggered`` /
    # ``terminated_at_knock_in``): an instance carries one only once it is set, so a state without them keeps
    # its fingerprint byte-identical, and setting one (a reset trigger, a knock-in termination) is a lifecycle
    # event P&L explain must see.
    flags = tuple((name, _normalize(vars(state)[name])) for name in INSTANCE_FLAGS if name in vars(state))
    return (LIFECYCLE_FINGERPRINT_VERSION, type(state).__name__, fields + flags)
