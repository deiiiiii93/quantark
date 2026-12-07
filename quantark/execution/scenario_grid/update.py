"""Incremental update of a saved scenario-grid book (spec 2026-12-07, amendments A1-A10).

``update_scenario_grid`` compares today's whole book with the grids by position id, through two fingerprints per
position (``fingerprint``), and patches only what changed:

* resizes reweight a stored surface (no solve): the position's P&L segment closes at ``(at, spots[u])`` and a new
  one opens there;
* unwinds (absent, or quantity 0) close the segment into the underlying's ``realized`` and drop the surface;
* added and amended trades are solved alone, on their own mesh, on the grid's own axes (Task 5);
* intraday lifecycle events recorded after the build switch branch or end the position (Task 6).

Everything that would make the patched grid disagree with its build -- another market, another spec, an instant
outside the grid -- is refused before any work, with a message that says a full rebuild is needed.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

from quantark.execution.scenario_grid.contracts import (PositionGrid, RealizedPnl, ScenarioGridBook,
                                                        UncoveredPosition, UnderlyingScenarioGrid)
from quantark.util.exceptions import ValidationError

__all__ = ["UnderlyingUpdate", "UpdateReport", "update_scenario_grid"]

_REBUILD = "a full rebuild is needed"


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
class UpdateReport:
    """Per-underlying outcome of one ``update_scenario_grid`` call."""

    at: datetime
    underlyings: Mapping[str, UnderlyingUpdate]
    wall_seconds: float


# --- refusals ---------------------------------------------------------------------------------------------------------

def _utc(ts: datetime) -> datetime:
    from quantark.intraday.timestamp import to_utc

    return to_utc(ts)


def _check_at(grid: UnderlyingScenarioGrid, at: datetime) -> None:
    u = grid.underlying
    if _utc(at) < _utc(grid.built_at):
        raise ValidationError(f"{u}: update instant {at.isoformat()} is before the build {grid.built_at.isoformat()}; "
                              f"{_REBUILD}")
    if grid.updated_at is not None and _utc(at) < _utc(grid.updated_at):
        raise ValidationError(f"{u}: update instant {at.isoformat()} is before the last update "
                              f"{grid.updated_at.isoformat()}; updates run forward only")
    last = grid.columns[-1].timestamp
    if _utc(at) > _utc(last):
        raise ValidationError(f"{u}: update instant {at.isoformat()} is after the grid's last column "
                              f"{last.isoformat()}; {_REBUILD}")


def _check_build_inputs(grid: UnderlyingScenarioGrid, env, spec) -> None:
    from quantark.execution.scenario_grid.fingerprint import spec_fingerprint
    from quantark.intraday.context import market_snapshot_id
    from quantark.intraday.timestamp import require_aware

    u = grid.underlying
    recorded = grid.provenance.get("spec_fingerprint")
    if not recorded or any(not p.terms_fingerprint for p in grid.positions):
        raise ValidationError(f"{u}: the grid was saved before incremental updates existed (no fingerprints); "
                              "rebuild once with this version")
    valuation = require_aware(env.valuation_date, f"pricing environment of {u!r}: valuation_date")
    if _utc(valuation) != _utc(grid.built_at):
        raise ValidationError(f"{u}: the pricing environment's valuation instant {valuation.isoformat()} is not the "
                              f"build instant {grid.built_at.isoformat()}; the update needs the build market, or "
                              f"{_REBUILD}")
    if market_snapshot_id(env) != grid.provenance.get("market_snapshot_id"):
        raise ValidationError(f"{u}: the pricing environment is not the build market (market snapshot differs); "
                              f"{_REBUILD}")
    if spec_fingerprint(spec) != recorded:
        raise ValidationError(f"{u}: the spec differs from the build's (spec fingerprint); {_REBUILD}")


def _check_spot(grid: UnderlyingScenarioGrid, spots: Mapping[str, float]) -> float:
    u = grid.underlying
    if u not in spots:
        raise ValidationError(f"{u}: the book changed but no spot at the update instant was given (spots[{u!r}])")
    spot = float(spots[u])
    lo, hi = float(grid.spots[0]), float(grid.spots[-1])
    if not lo <= spot <= hi:
        raise ValidationError(f"{u}: spot {spot} is outside the grid's spot axis [{lo}, {hi}]; {_REBUILD}")
    return spot


# --- the diff ---------------------------------------------------------------------------------------------------------

@dataclass
class _Plan:
    """The diff of one underlying, computed without solving and without touching the grid."""

    kept: Dict[str, str] = field(default_factory=dict)          # covered id -> "unchanged" | "resized"
    unwound: List[str] = field(default_factory=list)            # covered ids to close
    dropped: List[str] = field(default_factory=list)            # uncovered ids gone from the book
    added: List[object] = field(default_factory=list)           # book positions to solve
    amended: List[object] = field(default_factory=list)         # covered ids re-solved: (position)
    state: List[object] = field(default_factory=list)           # covered positions with a post-build checkpoint
    lifecycle_uncovered: Dict[str, str] = field(default_factory=dict)  # covered id -> reason
    uncovered_kept: List[str] = field(default_factory=list)
    quantities: Dict[str, float] = field(default_factory=dict)

    @property
    def changes(self) -> bool:
        return bool(self.unwound or self.dropped or self.added or self.amended or self.state
                    or self.lifecycle_uncovered or any(v == "resized" for v in self.kept.values()))


def _terminated(position) -> bool:
    state = getattr(position, "lifecycle_state", None)
    return state is not None and (bool(getattr(state, "knocked_out", False)) or not getattr(state, "alive", True))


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
        if pid in covered:
            stored = covered[pid]
            if q == 0.0:
                plan.unwound.append(pid)
                continue
            try:
                terms = terms_fingerprint(position, env, spec)
            except Exception:                                            # cannot even be described: re-solve
                terms = None
            if terms != stored.terms_fingerprint:
                plan.amended.append(position)
                continue
            try:
                state = state_fingerprint(position, spec, grid.built_at, at)
                later = checkpoint_instant_of(position, spec, at)
            except Exception as exc:                                     # spec A4: state side never amends
                plan.lifecycle_uncovered[pid] = (
                    f"lifecycle moved past the build in a way the map does not carry; rebuild ({exc})")
                continue
            if state != stored.state_fingerprint:
                if later is not None and _utc(later) > _utc(grid.built_at):
                    plan.state.append(position)
                else:
                    plan.amended.append(position)                        # history before the build corrected
                continue
            plan.kept[pid] = "unchanged" if q == float(stored.quantity) else "resized"
        elif pid in uncovered:
            entry = uncovered[pid]
            if q == 0.0:
                (plan.uncovered_kept if entry.zero_quantity else plan.dropped).append(pid)
                continue
            if entry.zero_quantity or not (entry.terms_fingerprint and entry.state_fingerprint):
                plan.added.append(position)                              # A9, or never resolvable: try again
                continue
            try:
                same = (terms_fingerprint(position, env, spec) == entry.terms_fingerprint
                        and state_fingerprint(position, spec, grid.built_at, at) == entry.state_fingerprint)
            except Exception:
                same = False
            (plan.uncovered_kept.append(pid) if same else plan.added.append(position))
        elif pid in closed and (q == 0.0 or _terminated(position)):
            continue                                                     # spec A2: closed ids stay closed
        elif q == 0.0:
            continue                                                     # never on the grid, nothing held
        else:
            plan.added.append(position)
    plan.unwound += [pid for pid in covered if pid not in seen]
    plan.dropped += [pid for pid in uncovered if pid not in seen]
    return plan


# --- applying it ------------------------------------------------------------------------------------------------------

def _opened(grid: UnderlyingScenarioGrid, p: PositionGrid, at_build: Dict[str, float]) -> float:
    return float(p.opened_value) if p.opened_value is not None else at_build[p.position_id]


def _apply(grid: UnderlyingScenarioGrid, plan: _Plan, positions, env, spec, at: datetime,
           spot: Optional[float]) -> Tuple[UnderlyingScenarioGrid, UnderlyingUpdate]:
    from quantark.execution.scenario_grid.builder import _plain
    from quantark.execution.scenario_grid.query import position_claims

    if plan.added or plan.amended:
        raise NotImplementedError("added and amended positions are solved in plan Task 5")
    if plan.state:
        raise NotImplementedError("lifecycle state changes are applied in plan Task 6")

    claims = position_claims(grid, spot, at) if spot is not None else {}
    at_build = position_claims(grid, grid.spot0, grid.built_at) if any(
        p.opened_value is None for p in grid.positions) else {}
    realized = list(grid.realized)
    banked = 0.0
    kept: List[PositionGrid] = []
    resized: Dict[str, Tuple[float, float]] = {}
    newly_uncovered: Dict[str, str] = {}
    lifecycle_entries: List[UncoveredPosition] = []
    for p in grid.positions:
        pid = p.position_id
        verdict = plan.kept.get(pid)
        if verdict == "unchanged":
            kept.append(p)
            continue
        segment = float(p.quantity) * (claims[pid] - _opened(grid, p, at_build)) if verdict or pid in (
            set(plan.unwound) | set(plan.lifecycle_uncovered)) else 0.0
        if verdict == "resized":
            q = plan.quantities[pid]
            resized[pid] = (float(p.quantity), q)
            kept.append(replace(p, quantity=q, realized_pnl=p.realized_pnl + segment, opened_at=at,
                                opened_spot=spot, opened_value=claims[pid]))
            banked += segment
        elif pid in plan.unwound or pid in plan.lifecycle_uncovered:
            realized.append(RealizedPnl(pid, p.realized_pnl + segment, at))
            banked += segment
            if pid in plan.lifecycle_uncovered:
                reason = plan.lifecycle_uncovered[pid]
                newly_uncovered[pid] = reason
                lifecycle_entries.append(UncoveredPosition(pid, p.product_type, reason))
    gone = set(plan.dropped)
    uncovered = tuple(u for u in grid.uncovered if u.position_id not in gone) + tuple(lifecycle_entries)
    update = UnderlyingUpdate(
        underlying=grid.underlying,
        resized=resized,
        unwound=tuple(pid for pid in plan.unwound) + tuple(plan.dropped),
        newly_uncovered=newly_uncovered,
        unchanged=tuple(pid for pid, v in plan.kept.items() if v == "unchanged") + tuple(plan.uncovered_kept),
        realized=banked,
    )
    provenance = dict(grid.provenance)
    provenance["updates"] = list(provenance.get("updates", [])) + [_plain({
        "at": at, "spot": spot, "added": update.added, "amended": update.amended, "resized": update.resized,
        "unwound": update.unwound, "state_changed": update.state_changed, "provisional": update.provisional,
        "uncovered": update.newly_uncovered})]
    new_grid = replace(grid, positions=tuple(kept), uncovered=uncovered, realized=tuple(realized), updated_at=at,
                       provenance=provenance)
    return new_grid, update


def update_scenario_grid(book: ScenarioGridBook, portfolio, spec, *, at: datetime, spots: Mapping[str, float],
                         underlyings: Optional[Iterable[str]] = None) -> Tuple[ScenarioGridBook, UpdateReport]:
    """Patch ``book`` to today's ``portfolio`` at the instant ``at`` without rebuilding unchanged positions.

    Args:
        book: the saved grids (typically ``load_scenario_grid(path)``); it is never modified.
        portfolio: today's whole book; ``portfolio.pricing_environments[u]`` must be the build market of ``u``.
        spec: the build's ``ScenarioGridSpec`` (``fixings`` as the booking has them now: fixings after the build
            are state, not amendments).
        at: timezone-aware update instant: at or after the build and the last update, at or before the grid's last
            column. At a fixing instant P&L segments are read on the ``before`` side (as ``query`` defaults).
        spots: underlying -> spot at ``at``, for every underlying with a change; it must lie on that grid's spot
            axis. Extra keys are ignored.
        underlyings: optional restriction to these underlyings.

    Returns:
        ``(new_book, report)``: the patched book (untouched underlyings shared as they are) and what was done.

    Raises:
        ValidationError: before any work, for a naive ``at``; ``at`` outside the grid; a market or spec that is not
            the build's; a grid saved before fingerprints existed; a missing or off-axis spot for a changed
            underlying.
    """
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

    plans = {}
    for u in names:
        grid = book.grids.get(u)
        if grid is None:
            raise NotImplementedError("a trade on a new underlying is built in plan Task 5")
        _check_at(grid, at)
        if u not in portfolio.pricing_environments:
            raise ValidationError(f"no pricing environment for underlying {u!r}")
        env = portfolio.pricing_environments[u]
        _check_build_inputs(grid, env, spec)
        plan = _diff(grid, by_underlying.get(u, ()), env, spec, at)
        spot = _check_spot(grid, spots) if plan.changes else (float(spots[u]) if u in spots else None)
        plans[u] = (grid, env, plan, spot)

    grids = dict(book.grids)
    report = {}
    for u, (grid, env, plan, spot) in plans.items():
        grids[u], report[u] = _apply(grid, plan, by_underlying.get(u, ()), env, spec, at, spot)
    new_book = ScenarioGridBook(grids=grids, provenance=dict(book.provenance))
    return new_book, UpdateReport(at=at, underlyings=report, wall_seconds=time.perf_counter() - started)
