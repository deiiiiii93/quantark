"""Incremental update of a saved scenario-grid book (spec 2026-12-07, amendments A1-A10).

``update_scenario_grid`` compares today's whole book with the grids by position id, through two fingerprints per
position (``fingerprint``), and patches only what changed:

* resizes reweight a stored surface (no solve): the position's P&L segment closes at ``(at, spots[u])`` and a new
  one opens there;
* unwinds (absent, or quantity 0) close the segment into the underlying's ``realized`` and drop the surface;
* added and amended trades are solved alone, on their own mesh, on the grid's own axes, from the inputs the build
  knew (fixings and checkpoints up to the build instant, A3); one whose events are not all columns of the grid is
  left uncovered with the reason;
* a trade on an underlying the book lacks builds that underlying's grid at the build market;
* intraday lifecycle events recorded after the build switch branch or end the position (O5).

Everything that would make the patched grid disagree with its build -- another market, another spec, an instant
outside the grid -- is refused before any work, with a message that says a full rebuild is needed.
"""
from __future__ import annotations

import time
from copy import copy
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from quantark.execution.scenario_grid.contracts import (ColumnSide, PositionGrid, RealizedPnl, ScenarioGridBook,
                                                        UncoveredPosition, UnderlyingScenarioGrid)
from quantark.util.exceptions import ValidationError

__all__ = ["UnderlyingUpdate", "UpdateProgress", "UpdateReport", "missing_event_columns", "update_scenario_grid",
           "update_scenario_grid_file"]

_REBUILD = "a full rebuild is needed"
ProgressCallback = Callable[["UpdateProgress"], None]
_LIFECYCLE = "lifecycle moved past the build in a way the map does not carry; rebuild"


@dataclass(frozen=True)
class UnderlyingUpdate:
    """What one update did to one underlying's grid.

    ``realized`` is the P&L this update banked: the closed segments' ``quantity x (V - opened_value)`` summed over
    resizes, unwinds, amendments, branch switches and ends (earlier banked amounts are carried, not re-counted).
    """

    underlying: str
    added: Tuple[str, ...] = ()
    amended: Tuple[str, ...] = ()
    resized: Mapping[str, Tuple[float, float]] = field(default_factory=dict)   # id -> (old, new)
    unwound: Tuple[str, ...] = ()
    state_changed: Mapping[str, str] = field(default_factory=dict)            # id -> "ki" | "ended"
    provisional: Tuple[str, ...] = ()
    newly_uncovered: Mapping[str, str] = field(default_factory=dict)          # id -> reason
    unchanged: Tuple[str, ...] = ()
    realized: float = 0.0
    solve_seconds: float = 0.0


@dataclass(frozen=True)
class UpdateProgress:
    """Where an update is: sent before each solve (``done`` solves finished of ``total``; ``position_id`` the one
    starting, or ``"<underlying> (new grid)"``; ``kind`` ``"added"`` / ``"amended"`` / ``"new underlying"``) and
    once at the end (``kind="done"``, ``done == total``). An update with nothing to solve sends nothing."""

    at: datetime
    total: int
    done: int
    underlying: Optional[str]
    position_id: Optional[str]
    kind: str
    underlyings: Tuple[str, ...] = ()                   # every grid this update changes, solved or not


class _Ticker:
    def __init__(self, callback: Optional[ProgressCallback], at: datetime, total: int,
                 underlyings: Tuple[str, ...]) -> None:
        self.callback, self.at, self.total, self.done, self.underlyings = callback, at, total, 0, underlyings

    def before(self, underlying: str, position_id: str, kind: str) -> None:
        if self.callback is not None:
            self.callback(UpdateProgress(self.at, self.total, self.done, underlying, position_id, kind,
                                         self.underlyings))
        self.done += 1

    def end(self) -> None:
        if self.callback is not None and self.total:
            self.callback(UpdateProgress(self.at, self.total, self.total, None, None, "done", self.underlyings))


@dataclass(frozen=True)
class UpdateReport:
    """Per-underlying outcome of one ``update_scenario_grid`` call."""

    at: datetime
    underlyings: Mapping[str, UnderlyingUpdate]
    wall_seconds: float


def _utc(ts: datetime) -> datetime:
    from quantark.intraday.timestamp import to_utc

    return to_utc(ts)


def missing_event_columns(grid: UnderlyingScenarioGrid, timestamps: Iterable[datetime]) -> Tuple[datetime, ...]:
    """Event timestamps inside the grid's time axis that are not one of its paired (before/after) instants.

    Events before the axis's first instant or after its last are not columns by design (spec A6) and are never
    reported. Returned sorted, one per instant.
    """
    paired = {_utc(c.timestamp) for c in grid.columns if c.side is ColumnSide.AFTER}
    first, last = _utc(grid.columns[0].timestamp), _utc(grid.columns[-1].timestamp)
    out = {}
    for ts in timestamps:
        key = _utc(ts)
        if first <= key <= last and key not in paired:
            out.setdefault(key, ts)
    return tuple(out[k] for k in sorted(out))


def _event_timestamps(cand) -> Tuple[datetime, ...]:
    """Every contractual event instant of a prepared position (what its surface must be able to fix)."""
    return tuple(e.timestamp for e in cand.plan.events)


# --- refusals ---------------------------------------------------------------------------------------------------------

def _check_at(grid: UnderlyingScenarioGrid, at: datetime) -> None:
    u = grid.underlying
    if _utc(at) < _utc(grid.built_at):
        raise ValidationError(f"{u}: update instant {at.isoformat()} is before the build {grid.built_at.isoformat()}; "
                              f"{_REBUILD}")
    if grid.updated_at is not None and _utc(at) < _utc(grid.updated_at):
        raise ValidationError(f"{u}: update instant {at.isoformat()} is before the last update "
                              f"{grid.updated_at.isoformat()}; updates run forward only")


def _check_last_column(grid: UnderlyingScenarioGrid, at: datetime) -> None:
    """Only a grid the update changes must still hold ``at`` (an untouched one may have expired earlier)."""
    u = grid.underlying
    last = grid.columns[-1].timestamp
    if _utc(at) > _utc(last):
        raise ValidationError(f"{u}: update instant {at.isoformat()} is after the grid's last column "
                              f"{last.isoformat()}; {_REBUILD}")


def _valuation(env, u: str) -> datetime:
    from quantark.intraday.timestamp import require_aware

    return require_aware(env.valuation_date, f"pricing environment of {u!r}: valuation_date")


def _check_build_inputs(grid: UnderlyingScenarioGrid, env, spec) -> None:
    from quantark.execution.scenario_grid.fingerprint import spec_fingerprint
    from quantark.intraday.context import market_snapshot_id

    u = grid.underlying
    recorded = grid.provenance.get("spec_fingerprint")
    if not recorded or any(not p.terms_fingerprint for p in grid.positions):
        raise ValidationError(f"{u}: the grid was saved before incremental updates existed (no fingerprints); "
                              "rebuild once with this version")
    valuation = _valuation(env, u)
    if _utc(valuation) != _utc(grid.built_at):
        raise ValidationError(f"{u}: the pricing environment's valuation instant {valuation.isoformat()} is not the "
                              f"build instant {grid.built_at.isoformat()}; the update needs the build market, or "
                              f"{_REBUILD}")
    if market_snapshot_id(env) != grid.provenance.get("market_snapshot_id"):
        raise ValidationError(f"{u}: the pricing environment is not the build market (market snapshot differs); "
                              f"{_REBUILD}")
    if spec_fingerprint(spec) != recorded:
        raise ValidationError(f"{u}: the spec differs from the build's (spec fingerprint); {_REBUILD}")


def _check_spot(u: str, spots: Mapping[str, float], lo: float, hi: float) -> float:
    if u not in spots:
        raise ValidationError(f"{u}: the book changed but no spot at the update instant was given (spots[{u!r}])")
    spot = float(spots[u])
    if not lo <= spot <= hi:
        raise ValidationError(f"{u}: spot {spot} is outside the grid's spot axis [{lo}, {hi}]; {_REBUILD}")
    return spot


# --- the diff ---------------------------------------------------------------------------------------------------------

@dataclass
class _Plan:
    """The diff of one underlying, computed without solving and without touching the grid."""

    kept: Dict[str, str] = field(default_factory=dict)            # covered id -> "unchanged" | "resized"
    unwound: List[str] = field(default_factory=list)              # covered ids to close
    dropped: List[str] = field(default_factory=list)              # uncovered ids gone from the book
    solve: List[Tuple[object, str]] = field(default_factory=list)  # (book position, "added" | "amended"), book order
    events: Dict[str, str] = field(default_factory=dict)          # covered id -> "ki" | "ended" (O5)
    lifecycle_uncovered: Dict[str, str] = field(default_factory=dict)  # covered id -> reason
    uncovered_kept: List[str] = field(default_factory=list)
    inert: List[str] = field(default_factory=list)                # booked already terminated, never on the grid
    quantities: Dict[str, float] = field(default_factory=dict)
    positions: Dict[str, object] = field(default_factory=dict)    # id -> today's book position

    @property
    def needs_spot(self) -> bool:
        return bool(self.unwound or self.solve or self.events or self.lifecycle_uncovered
                    or any(v == "resized" for v in self.kept.values()))


def _terminated(position) -> bool:
    state = getattr(position, "lifecycle_state", None)
    return state is not None and (bool(getattr(state, "knocked_out", False)) or not getattr(state, "alive", True))


def _outcome(position, states: Tuple[str, ...], default_state: str) -> Optional[str]:
    """The O5 reading of a checkpoint recorded after the build: ``"ended"`` (knocked out or no longer alive),
    ``"ki"`` (knocked in and the stored ``ki`` branch is not yet in force), ``"uncovered"`` (knocked in without a
    stored ``ki`` branch: still a live claim the map does not hold; or a ``ki`` branch in force that the booking
    now says never knocked in), or None (no event: a routine roll)."""
    state = position.lifecycle_state
    if _terminated(position):
        return "ended"
    knocked_in = bool(getattr(state, "knocked_in", False))
    if knocked_in and default_state != "ki":
        return "ki" if "ki" in states else "uncovered"
    if not knocked_in and default_state == "ki":
        return "uncovered"
    return None


def _ended_after_build(position, spec, at: datetime, built_at: datetime) -> bool:
    """True when the position's lifecycle checkpoint is after the build instant (O5). A checkpoint that cannot be
    read is not "after the build" here: the regular path below reports it."""
    from quantark.execution.scenario_grid.fingerprint import checkpoint_instant_of

    try:
        later = checkpoint_instant_of(position, spec, at)
    except Exception:
        return False
    return later is not None and _utc(later) > _utc(built_at)


def _diff(grid: UnderlyingScenarioGrid, positions, env, spec, at: datetime) -> _Plan:
    from quantark.execution.scenario_grid.fingerprint import (checkpoint_instant_of, state_fingerprint,
                                                              terms_fingerprint)

    plan = _Plan()
    covered = {p.position_id: p for p in grid.positions}
    uncovered = {u.position_id: u for u in grid.uncovered}
    closed = {r.position_id for r in grid.realized}
    seen = set()
    for position in positions:
        pid = str(position.position_id)
        seen.add(pid)
        q = float(position.quantity)
        plan.quantities[pid] = q
        plan.positions[pid] = position
        if pid in covered:
            stored = covered[pid]
            if q == 0.0:
                plan.unwound.append(pid)
                continue
            if _terminated(position) and _ended_after_build(position, spec, at, grid.built_at):
                plan.events[pid] = "ended"          # A7 before the terms: after a knock-out the claim is 0 whatever
                continue                            # the (possibly amended) terms say, so nothing is solved
            try:
                terms = terms_fingerprint(position, env, spec)
            except Exception:                                            # cannot even be described: re-solve
                terms = None
            if terms != stored.terms_fingerprint:
                plan.solve.append((position, "amended"))
                continue
            try:
                later = checkpoint_instant_of(position, spec, at)
                state = state_fingerprint(position, spec, grid.built_at, at)
            except Exception as exc:                                     # spec A4: the state side never amends
                plan.lifecycle_uncovered[pid] = f"{_LIFECYCLE} ({exc})"
                continue
            if later is not None and _utc(later) > _utc(grid.built_at):  # O5, read on every update
                outcome = _outcome(position, stored.states, stored.default_state)
                if outcome == "uncovered":
                    plan.lifecycle_uncovered[pid] = _LIFECYCLE
                    continue
                if outcome is not None:
                    plan.events[pid] = outcome
                    continue                                             # (a resize rides on a "ki" switch)
            elif state != stored.state_fingerprint:
                plan.solve.append((position, "amended"))                # history before the build corrected
                continue
            plan.kept[pid] = "unchanged" if q == float(stored.quantity) else "resized"
        elif pid in uncovered:
            entry = uncovered[pid]
            if _terminated(position):                                    # it ended: nothing left to carry
                plan.dropped.append(pid)
                continue
            if q == 0.0:
                (plan.uncovered_kept if entry.zero_quantity else plan.dropped).append(pid)
                continue
            try:
                terms = terms_fingerprint(position, env, spec)
            except Exception:                                            # still not describable: nothing to try
                plan.uncovered_kept.append(pid)
                continue
            if entry.zero_quantity or not entry.terms_fingerprint or terms != entry.terms_fingerprint:
                plan.solve.append((position, "added"))                   # A9, or resolvable now, or new terms
                continue
            try:
                same = state_fingerprint(position, spec, grid.built_at, at) == entry.state_fingerprint
            except Exception:                                            # its checkpoint is still in the future:
                same = True                                              # nothing a solve could learn yet
            (plan.uncovered_kept.append(pid) if same else plan.solve.append((position, "added")))
        elif q == 0.0 or (pid in closed and _terminated(position)):
            continue                                                     # nothing held, or closed for good (A2)
        elif _terminated(position):
            plan.inert.append(pid)                                       # booked already ended: holds no claim
        else:
            plan.solve.append((position, "added"))
    plan.unwound += [pid for pid in covered if pid not in seen]
    plan.dropped += [pid for pid in uncovered if pid not in seen]
    return plan


# --- solving one position on a grid's axes ----------------------------------------------------------------------------

def _build_time_inputs(position, spec, built_at: datetime, at: datetime):
    """``(position, spec)`` as the build knew them (spec A3): the position's fixings up to the build instant only, and
    its lifecycle state only when its checkpoint is not after the build. A later checkpoint is state, applied by the
    O5 rules after the solve. Raises what ``checkpoint_instant_of`` raises."""
    from quantark.execution.scenario_grid.fingerprint import checkpoint_instant_of

    pid = str(position.position_id)
    fixings = dict(spec.fixings or {})
    if pid in fixings:
        fixings[pid] = tuple(f for f in fixings[pid] if _utc(f.timestamp) <= _utc(built_at))
    later = checkpoint_instant_of(position, spec, at)
    if later is not None and _utc(later) > _utc(built_at):
        position = copy(position)
        position.lifecycle_state = None
    return position, replace(spec, fixings=fixings)


def _solve_on(grid: UnderlyingScenarioGrid, position, env, spec, at: datetime, axes: dict) -> PositionGrid:
    """One position solved alone, on its own mesh, on ``grid``'s axes, through the builder's path and gate.

    Raises ``builder._Uncovered`` (or anything the solve raises) when the grid cannot carry it.
    """
    from quantark.execution.scenario_grid import builder
    from quantark.execution.scenario_grid.fingerprint import is_provisional, state_fingerprint, terms_fingerprint

    built_at = grid.built_at
    prepared_position, prepared_spec = _build_time_inputs(position, spec, built_at, at)
    cand = builder._prepare(prepared_position, env, prepared_spec)
    missing = missing_event_columns(grid, _event_timestamps(cand))
    if missing:
        raise builder._Uncovered(f"fixes at {missing[0].isoformat()}, not a column of this grid; rebuild to carry it")
    solved = builder._solve_position(cand, None, False, **axes, spec=prepared_spec)
    if prepared_position is not position:                     # its checkpoint is after the build: O5 on arrival
        outcome = _outcome(position, solved.states, solved.default_state)
        if outcome == "ended":
            raise _EndedOnArrival()
        if outcome == "uncovered":
            raise builder._Uncovered(_LIFECYCLE)
        if outcome == "ki":                                   # it enters the book knocked in: opens on ki
            solved = replace(solved, default_state="ki")
    return replace(solved, terms_fingerprint=terms_fingerprint(position, env, spec),
                   state_fingerprint=state_fingerprint(position, spec, built_at, at),
                   provisional_terms=is_provisional(position.product, spec, built_at), added_at=at)


class _EndedOnArrival(Exception):
    """A trade the book adds already knocked out: it never holds a claim on the grid."""


# --- applying the diff ------------------------------------------------------------------------------------------------

def _entry(position, env, spec, built_at: datetime, at: datetime, reason: str,
           zero_quantity: bool = False) -> UncoveredPosition:
    """An uncovered entry an update creates, with the fingerprints the NEXT update compares against: the state one
    read at ``at`` (a checkpoint after the build gives the stable after-build marker), so the entry settles instead
    of being re-solved every update (CP2 finding 2). A fingerprint that cannot be computed is left empty."""
    from quantark.execution.scenario_grid.fingerprint import state_fingerprint, terms_fingerprint

    try:
        terms = terms_fingerprint(position, env, spec)
    except Exception:
        terms = ""
    try:
        state = state_fingerprint(position, spec, built_at, at)
    except Exception:
        state = ""
    return UncoveredPosition(str(position.position_id), type(getattr(position, "product", position)).__name__,
                             reason, terms_fingerprint=terms, state_fingerprint=state, zero_quantity=zero_quantity)


def _opened(p: PositionGrid, at_build: Dict[str, float]) -> float:
    return float(p.opened_value) if p.opened_value is not None else at_build[p.position_id]


def _record(grid: UnderlyingScenarioGrid, update: UnderlyingUpdate, at: datetime, spot: Optional[float]) -> dict:
    from quantark.execution.scenario_grid.builder import _plain

    provenance = dict(grid.provenance)
    provenance["updates"] = list(provenance.get("updates", [])) + [_plain({
        "at": at, "spot": spot, "added": update.added, "amended": update.amended, "resized": update.resized,
        "unwound": update.unwound, "state_changed": update.state_changed, "provisional": update.provisional,
        "uncovered": update.newly_uncovered})]
    return provenance


def _open_new(grid: UnderlyingScenarioGrid, ids, at: datetime, spot: float) -> UnderlyingScenarioGrid:
    """``grid`` with the P&L segments of ``ids`` opened at ``(at, spot)`` on the value the grid itself reads there."""
    from quantark.execution.scenario_grid.query import position_claims

    if not ids:
        return grid
    claims = position_claims(grid, spot, at)
    return replace(grid, positions=tuple(
        replace(p, opened_at=at, opened_spot=spot, opened_value=claims[p.position_id]) if p.position_id in ids else p
        for p in grid.positions))


def _apply(grid: UnderlyingScenarioGrid, plan: _Plan, env, spec, at: datetime,
           spot: Optional[float], ticker: Optional[_Ticker] = None) -> Tuple[UnderlyingScenarioGrid, UnderlyingUpdate]:
    from quantark.execution.scenario_grid import builder
    from quantark.execution.scenario_grid.builder import _axes_of
    from quantark.execution.scenario_grid.query import position_claims

    claims = position_claims(grid, spot, at) if spot is not None and grid.positions else {}
    at_build = position_claims(grid, grid.spot0, grid.built_at) if any(
        p.opened_value is None for p in grid.positions) else {}
    amended_ids = {str(position.position_id) for position, kind in plan.solve if kind == "amended"}
    realized = list(grid.realized)
    banked = 0.0
    kept: List[PositionGrid] = []
    resized: Dict[str, Tuple[float, float]] = {}
    state_changed: Dict[str, str] = {}
    newly_uncovered: Dict[str, str] = {}
    new_entries: List[UncoveredPosition] = []
    for p in grid.positions:
        pid = p.position_id
        verdict, event = plan.kept.get(pid), plan.events.get(pid)
        if verdict == "unchanged":
            kept.append(p)
            continue
        if event == "ended":                                              # A7: closes at claim value 0
            segment = float(p.quantity) * (0.0 - _opened(p, at_build))
            banked += segment
            realized.append(RealizedPnl(pid, p.realized_pnl + segment, at, cash_outside=True))
            state_changed[pid] = "ended"
            continue
        if verdict is None and event is None and pid not in amended_ids and pid not in plan.unwound \
                and pid not in plan.lifecycle_uncovered:                  # every covered id has a verdict
            raise AssertionError(f"internal: {pid} has no update verdict; its P&L would be lost")
        segment = float(p.quantity) * (claims[pid] - _opened(p, at_build))
        banked += segment
        if verdict == "resized" or event == "ki":
            # the segment closes on the branch in force; the new one opens there at the same value, so a switch to
            # ki moves pnl by exactly quantity x (V_ki - V_alive) at (spot, at): the event's P&L (A1)
            q = plan.quantities[pid]
            if q != float(p.quantity):
                resized[pid] = (float(p.quantity), q)
            if event == "ki":
                state_changed[pid] = "ki"
            kept.append(replace(p, quantity=q, realized_pnl=p.realized_pnl + segment, opened_at=at,
                                opened_spot=spot, opened_value=claims[pid],
                                default_state="ki" if event == "ki" else p.default_state))
            continue
        realized.append(RealizedPnl(pid, p.realized_pnl + segment, at))
        if pid in plan.lifecycle_uncovered:
            newly_uncovered[pid] = plan.lifecycle_uncovered[pid]
            new_entries.append(_entry(plan.positions[pid], env, spec, grid.built_at, at,
                                      plan.lifecycle_uncovered[pid]))

    # added and amended trades: solved alone on the grid's axes; one that cannot be carried is uncovered
    previous = {u.position_id: u for u in grid.uncovered}
    solved: List[PositionGrid] = []
    added, amended, provisional, retried_same = [], [], [], []
    solve_seconds = 0.0
    axes = _axes_of(grid) if plan.solve else {}
    for position, kind in plan.solve:
        pid = str(position.position_id)
        if ticker is not None:
            ticker.before(grid.underlying, pid, kind)
        started = time.perf_counter()
        try:
            pg = _solve_on(grid, position, env, spec, at, axes)
        except _EndedOnArrival:
            state_changed[pid] = "ended"
            continue
        except Exception as exc:                                          # one position never fails the update
            reason = builder._reason(exc)
            entry = _entry(position, env, spec, grid.built_at, at, reason,
                           zero_quantity=isinstance(exc, builder._ZeroQuantity))
            new_entries.append(entry)
            if pid in previous and previous[pid].reason == reason:
                retried_same.append(pid)                                  # spec A10: same reason, not news
            else:
                newly_uncovered[pid] = reason
            continue
        finally:
            solve_seconds += time.perf_counter() - started
        solved.append(pg)
        (amended if kind == "amended" else added).append(pid)
        if pg.provisional_terms:
            provisional.append(pid)

    replaced = set(plan.dropped) | {str(position.position_id) for position, _ in plan.solve}
    uncovered = tuple(u for u in grid.uncovered if u.position_id not in replaced) + tuple(new_entries)
    update = UnderlyingUpdate(
        underlying=grid.underlying, added=tuple(added), amended=tuple(amended), resized=resized,
        unwound=tuple(plan.unwound) + tuple(plan.dropped), state_changed=state_changed,
        provisional=tuple(provisional), newly_uncovered=newly_uncovered,
        unchanged=tuple(pid for pid, v in plan.kept.items() if v == "unchanged") + tuple(plan.uncovered_kept)
        + tuple(retried_same) + tuple(plan.inert),
        realized=banked, solve_seconds=solve_seconds)
    new_grid = replace(grid, positions=tuple(kept) + tuple(solved), uncovered=uncovered, realized=tuple(realized),
                       updated_at=at, provenance=_record(grid, update, at, spot))
    return _open_new(new_grid, {p.position_id for p in solved}, at, spot), update


def _build_new_underlying(u: str, positions, env, spec, at: datetime, spot: float,
                          ticker: Optional[_Ticker] = None) -> Tuple[UnderlyingScenarioGrid, UnderlyingUpdate]:
    """A grid for an underlying the book lacks, built at its (build-instant) market from the inputs the build
    knew (A3); every P&L segment opens at ``(at, spot)``."""
    if ticker is not None:
        ticker.before(u, f"{u} (new grid)", "new underlying")
    from quantark.execution.scenario_grid import builder
    from quantark.execution.scenario_grid.fingerprint import state_fingerprint

    started = time.perf_counter()
    built_at = _valuation(env, u)
    prepared, fixings, arriving, inert = [], dict(spec.fixings or {}), set(), []
    for position in positions:
        pid = str(position.position_id)
        if _terminated(position):                                         # booked already ended: no claim
            inert.append(pid)
            continue
        try:
            build_time, own = _build_time_inputs(position, spec, built_at, at)
            fixings[pid] = own.fixings.get(pid, ())
            if build_time is not position:
                arriving.add(pid)                                         # its checkpoint is after the build
            position = build_time
        except Exception:                                                 # the builder reports it uncovered
            pass
        prepared.append(position)
    grid = builder._build_underlying(u, env, prepared, replace(spec, fixings=fixings))
    by_id = {str(p.position_id): p for p in positions}
    kept, entries, state_changed = [], [], {}
    for p in grid.positions:                                              # O5 on arrival (A3), as _solve_on does
        outcome = _outcome(by_id[p.position_id], p.states, p.default_state) if p.position_id in arriving else None
        if outcome == "uncovered":
            entries.append(_entry(by_id[p.position_id], env, spec, built_at, at, _LIFECYCLE))
            continue
        if outcome == "ki":
            p = replace(p, default_state="ki")
            state_changed[p.position_id] = "ki"
        kept.append(replace(p, added_at=at,
                            state_fingerprint=state_fingerprint(by_id[p.position_id], spec, built_at, at)))
    entries = [_entry(by_id[e.position_id], env, spec, built_at, at, e.reason, zero_quantity=e.zero_quantity)
               for e in grid.uncovered] + entries
    grid = replace(grid, positions=tuple(kept), uncovered=tuple(entries))
    update = UnderlyingUpdate(
        underlying=u, added=tuple(p.position_id for p in grid.positions), state_changed=state_changed,
        provisional=tuple(p.position_id for p in grid.positions if p.provisional_terms),
        newly_uncovered={e.position_id: e.reason for e in grid.uncovered}, unchanged=tuple(inert),
        solve_seconds=time.perf_counter() - started)
    grid = replace(grid, updated_at=at, provenance=_record(grid, update, at, spot))
    return _open_new(grid, {p.position_id for p in grid.positions}, at, spot), update


def update_scenario_grid(book: ScenarioGridBook, portfolio, spec, *, at: datetime, spots: Mapping[str, float],
                         underlyings: Optional[Iterable[str]] = None,
                         progress: Optional[ProgressCallback] = None) -> Tuple[ScenarioGridBook, UpdateReport]:
    """Patch ``book`` to today's ``portfolio`` at the instant ``at`` without rebuilding unchanged positions.

    Args:
        book: the saved grids (typically ``load_scenario_grid(path)``); it is never modified.
        portfolio: today's whole book; ``portfolio.pricing_environments[u]`` must be the build market of ``u``
            (for an underlying the book lacks: a market at the book's build instant).
        spec: the build's ``ScenarioGridSpec`` (``fixings`` as the booking has them now: fixings after the build
            are state, not amendments).
        at: timezone-aware update instant: at or after the build and the last update, at or before the grid's last
            column. At a fixing instant P&L segments are read on the ``before`` side (as ``query`` defaults).
        spots: underlying -> spot at ``at``, for every underlying with a change; it must lie on that grid's spot
            axis. Extra keys are ignored.
        underlyings: optional restriction to these underlyings.
        progress: optional callback, sent an ``UpdateProgress`` before each solve and once at the end (nothing when
            the update solves nothing).

    Returns:
        ``(new_book, report)``: the patched book (untouched underlyings shared as they are) and what was done.

    Raises:
        ValidationError: before any solve, for a naive ``at``; ``at`` outside the grid; a market or spec that is not
            the build's; a grid saved before fingerprints existed; a missing or off-axis spot for a changed
            underlying; a new underlying whose market is not at the book's build instant.
    """
    from quantark.execution.scenario_grid.axis import spot_axis
    from quantark.intraday.timestamp import require_aware

    started = time.perf_counter()
    at = require_aware(at, "at")
    by_underlying: Dict[str, list] = {}
    for position in portfolio.positions.values():
        by_underlying.setdefault(str(position.underlying), []).append(position)
    names = list(book.grids) + [u for u in by_underlying if u not in book.grids]
    if underlyings is not None:
        wanted = {str(u) for u in underlyings}
        names = [u for u in names if u in wanted]

    work = {}
    for u in names:
        if u not in portfolio.pricing_environments:
            raise ValidationError(f"no pricing environment for underlying {u!r}")
        env = portfolio.pricing_environments[u]
        grid = book.grids.get(u)
        if grid is None:                                                  # a new underlying: built fresh
            instants = {_utc(g.built_at) for g in book.grids.values()}
            if len(instants) != 1:
                raise ValidationError(f"{u}: a new underlying needs one build instant across the book, found "
                                      f"{len(instants)}; {_REBUILD}")
            (built_at,) = instants
            valuation = _valuation(env, u)
            if _utc(valuation) != built_at:
                raise ValidationError(f"{u}: the new underlying's market is at {valuation.isoformat()}, not the "
                                      f"book's build instant {built_at.isoformat()}; {_REBUILD}")
            if _utc(at) < built_at:
                raise ValidationError(f"{u}: update instant {at.isoformat()} is before the build; {_REBUILD}")
            axis = spot_axis(float(env.spot), spec.spot_range, spec.spot_step)
            work[u] = ("new", None, env, by_underlying[u], _check_spot(u, spots, float(axis[0]), float(axis[-1])))
            continue
        _check_at(grid, at)
        _check_build_inputs(grid, env, spec)
        plan = _diff(grid, by_underlying.get(u, ()), env, spec, at)
        lo, hi = float(grid.spots[0]), float(grid.spots[-1])
        spot = None                                                       # an unchanged grid reads no value at all
        if plan.needs_spot:
            _check_last_column(grid, at)
            spot = _check_spot(u, spots, lo, hi)
        work[u] = ("diff", grid, env, plan, spot)

    grids = dict(book.grids)
    report = {}
    changing = tuple(u for u, (kind, _g, _e, plan, _s) in work.items()
                     if kind == "new" or plan.needs_spot or plan.dropped)
    ticker = _Ticker(progress, at, sum(1 if kind == "new" else len(plan.solve)
                                       for kind, _grid, _env, plan, _spot in work.values()), changing)
    for u, (kind, grid, env, plan, spot) in work.items():
        if kind == "new":
            grids[u], report[u] = _build_new_underlying(u, plan, env, spec, at, spot, ticker)
        else:
            grids[u], report[u] = _apply(grid, plan, env, spec, at, spot, ticker)
    ticker.end()
    new_book = ScenarioGridBook(grids=grids, provenance=dict(book.provenance))
    return new_book, UpdateReport(at=at, underlyings=report, wall_seconds=time.perf_counter() - started)


def update_scenario_grid_file(path, portfolio, spec, *, at: datetime, spots: Mapping[str, float],
                              underlyings: Optional[Iterable[str]] = None, label: Optional[str] = None,
                              heartbeat: float = 5.0) -> Tuple[ScenarioGridBook, UpdateReport]:
    """Update the grid saved at ``path`` in place, saying so while it solves (see ``scenario_grid.pending``).

    Loads ``path``, runs ``update_scenario_grid`` and saves the result over ``path`` atomically. Before its first
    solve it writes the pending marker beside ``path`` (what is being solved, ``done`` of ``total``), refreshes it
    as each solve starts and every ``heartbeat`` seconds, and removes it once the save is done; an update with
    nothing to solve writes no marker. If anything raises, the marker is left in state ``failed`` with the error
    and the artifact is untouched; the next successful update of ``path`` removes it. ``label`` is free text for the
    screens (e.g. what was booked). One writer per artifact.
    """
    import os
    import socket
    import threading

    from quantark.execution.scenario_grid import pending as pending_mod
    from quantark.execution.scenario_grid.artifact import load_scenario_grid, save_scenario_grid

    started = time.time()
    lock = threading.Lock()
    state: Dict[str, object] = {"marker": None}
    stop = threading.Event()

    def marker(**kw) -> "pending_mod.PendingUpdate":
        base = dict(state="pending", at=at, started=started, heartbeat=time.time(), pid=os.getpid(),
                    host=socket.gethostname(), label=label)
        base.update(kw)
        return pending_mod.PendingUpdate(**base)

    def beat() -> None:
        while not stop.wait(heartbeat):
            with lock:
                current = state["marker"]
                if current is not None:
                    state["marker"] = replace(current, heartbeat=time.time())
                    pending_mod.write_pending(path, state["marker"])

    def on_progress(step: UpdateProgress) -> None:
        if step.kind == "done":
            return
        with lock:
            first = state["marker"] is None
            state["marker"] = marker(underlyings=step.underlyings, total=step.total, done=step.done,
                                     solving=step.position_id)
            pending_mod.write_pending(path, state["marker"])
        if first:
            threading.Thread(target=beat, name="grid-update-heartbeat", daemon=True).start()

    try:
        book = load_scenario_grid(path)
        new_book, report = update_scenario_grid(book, portfolio, spec, at=at, spots=spots, underlyings=underlyings,
                                                progress=on_progress)
        save_scenario_grid(new_book, path)
    except BaseException as exc:
        stop.set()
        with lock:
            current = state["marker"]
            failed = (replace(current, state="failed", heartbeat=time.time(), error=f"{type(exc).__name__}: {exc}")
                      if current is not None else marker(state="failed", error=f"{type(exc).__name__}: {exc}"))
            state["marker"] = None
            pending_mod.write_pending(path, failed)
        raise
    stop.set()
    with lock:
        state["marker"] = None
        pending_mod.clear_pending(path)
    return new_book, report
