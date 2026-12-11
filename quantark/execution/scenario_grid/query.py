"""Scenario-grid lookup (spec D12, A3, A11-A13): exposure at (spot, instant) with no solve.

Interpolation: linear in ln S between spot nodes; linear in calendar time
between adjacent instants, from the earlier instant's ``after`` column to the
later instant's ``before`` column, so never across a fixing. No extrapolation
in spot or time. At a node the stored value is returned untouched (no blend
with a neighbour), so a lookup at a node equals ``total`` there bit for bit.

Each position's contribution is ``quantity x per-contract value``; the total is
their sum in position order. This module imports numpy only.
"""
from __future__ import annotations

from bisect import bisect_right
from datetime import datetime, timezone
from math import isfinite, log
from typing import Dict, Mapping, Optional

import numpy as np

from quantark.execution.scenario_grid.aggregate import resolve_selection, selected_slabs
from quantark.execution.scenario_grid.contracts import ColumnSide, GridExposure, GridPnl
from quantark.util.exceptions import ValidationError

__all__ = ["pnl", "position_claims", "query"]

_CACHE = "_lookup_cache"


def _utc(timestamp, name: str = "timestamp") -> datetime:
    if not isinstance(timestamp, datetime) or timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValidationError(f"{name} must be a timezone-aware datetime, got {timestamp!r}")
    return timestamp.astimezone(timezone.utc)


class _Lookup:
    """Everything a query reads, derived once per grid."""

    def __init__(self, grid):
        self.instants, self.columns_of = [], []          # utc instants; (before-or-at column, after-or-at column)
        for k, column in enumerate(grid.columns):
            stamp = _utc(column.timestamp)
            if self.instants and self.instants[-1] == stamp:
                self.columns_of[-1] = (self.columns_of[-1][0], k)
            else:
                self.instants.append(stamp)
                self.columns_of.append((k, k))
        self.spots = np.asarray(grid.spots, dtype=float)
        self.spot_list = self.spots.tolist()
        self.log_spots = np.log(self.spots).tolist()
        positions = grid.positions
        self.ids = tuple(p.position_id for p in positions)
        self.index = {pid: n for n, pid in enumerate(self.ids)}
        self.quantity = np.asarray([float(p.quantity) for p in positions], dtype=float)
        shape = (len(grid.measures), len(grid.columns), len(self.spots))
        self.default = (np.stack([p.values[p.default_state] for p in positions]) if positions
                        else np.zeros((0,) + shape))
        levels = {}
        for p in positions:
            done = frozenset(p.ki_levels) if p.default_state == "ki" else frozenset()   # a knocked-in note's KI
            for k, values in p.event_levels.items():                                   # levels are history
                levels.setdefault(int(k), set()).update(float(v) for v in values if float(v) not in done)
        self.levels = {k: tuple(sorted(v)) for k, v in levels.items()}
        self.event_instants = sorted({_utc(grid.columns[int(k)].timestamp) for p in positions for k in p.event_levels})
        self.gate_failed = tuple(p.position_id for p in positions if not p.gate.passed)
        self.legs_excluded = tuple(p.position_id for p in positions if p.legs_excluded)
        self.uncovered = tuple(u.position_id for u in grid.uncovered)
        self.provisional = tuple(p.position_id for p in positions if p.provisional_terms)
        self.complete = not (self.gate_failed or self.legs_excluded or self.uncovered or self.provisional)
        self.measures = tuple(grid.measures)
        self.pv, self.theta = self.measures.index("pv"), self.measures.index("theta")
        self.gaps = np.asarray(grid.theta_gap_seconds, dtype=float).tolist()
        self.live = (np.stack([np.asarray(p.live, dtype=bool) for p in positions]) if positions
                     else np.zeros((0, len(grid.columns)), dtype=bool))


def _lookup(grid) -> _Lookup:
    cached = getattr(grid, _CACHE, None)
    if cached is None:
        cached = _Lookup(grid)
        object.__setattr__(grid, _CACHE, cached)
    return cached


def _parse_side(side) -> Optional[ColumnSide]:
    if side is None or isinstance(side, ColumnSide):
        return side
    try:
        return ColumnSide(str(side))
    except ValueError:
        raise ValidationError(f"side must be one of {[s.value for s in ColumnSide]}, got {side!r}") from None


def _locate_time(lookup: _Lookup, timestamp, side):
    """``(first column, second column or None, weight of the second, reported side)``."""
    stamp = _utc(timestamp)
    instants = lookup.instants
    if stamp < instants[0] or stamp > instants[-1]:
        raise ValidationError(f"{timestamp.isoformat()} is outside the grid's time axis "
                              f"[{instants[0].isoformat()}, {instants[-1].isoformat()}]: no extrapolation")
    side = _parse_side(side)
    j = bisect_right(instants, stamp) - 1
    if instants[j] == stamp:
        before, after = lookup.columns_of[j]
        if before == after:
            return before, None, 0.0, ColumnSide.AT
        if side is ColumnSide.AT:
            raise ValidationError(f"{timestamp.isoformat()} is a fixing instant: ask for side 'before' or 'after'")
        if side is ColumnSide.AFTER:
            return after, None, 0.0, ColumnSide.AFTER
        return before, None, 0.0, ColumnSide.BEFORE
    if side not in (None, ColumnSide.AT):
        raise ValidationError(f"{timestamp.isoformat()} is not a fixing instant of the grid: it has no "
                              f"{side.value!r} side")
    span = (instants[j + 1] - instants[j]).total_seconds()
    weight = (stamp - instants[j]).total_seconds() / span
    return lookup.columns_of[j][1], lookup.columns_of[j + 1][0], weight, ColumnSide.AT


def _locate_spot(lookup: _Lookup, spot):
    """``(first node, second node or None, weight of the second)``; linear in ln S."""
    try:
        spot = float(spot)
    except (TypeError, ValueError):
        raise ValidationError(f"spot must be a number, got {spot!r}") from None
    spots = lookup.spot_list
    if not isfinite(spot) or spot < spots[0] or spot > spots[-1]:
        raise ValidationError(f"spot {spot!r} is outside the grid's spot axis [{spots[0]!r}, {spots[-1]!r}]: "
                              "no extrapolation")
    i = bisect_right(spots, spot) - 1
    if spots[i] == spot:
        return spot, i, None, 0.0
    logs = lookup.log_spots
    return spot, i, i + 1, (log(spot) - logs[i]) / (logs[i + 1] - logs[i])


def _read(values: np.ndarray, where) -> np.ndarray:
    """``values[..., column, spot]`` at the located cell: a node's value untouched, else the blend."""
    ka, kb, wt, i, i2, ws = where

    def column(k):
        first = values[..., k, i]
        return first if i2 is None else (1.0 - ws) * first + ws * values[..., k, i2]

    first = column(ka)
    return first if kb is None else (1.0 - wt) * first + wt * column(kb)


def _measures_at(lookup: _Lookup, values: np.ndarray, where) -> np.ndarray:
    """A COPY of ``values[..., measure, column, spot]`` at the located cell, shape ``(..., n_measure)``.

    Between two instants theta is not a blend of two stored rolls (their gaps differ): it is the roll from the
    query instant to the next instant, ``pv(next instant, before side) - pv(query)``, over the remaining gap.
    """
    ka, kb, _, i, i2, ws = where
    out = np.array(_read(values, where))
    if kb is not None:
        out[..., lookup.theta] = _read(values, (kb, None, 0.0, i, i2, ws))[..., lookup.pv] - out[..., lookup.pv]
    return out


def _near_level(lookup: _Lookup, where) -> bool:
    ka, kb, _, i, i2, _ = where
    spots = lookup.spot_list
    lo, hi = (spots[max(i - 1, 0)], spots[min(i + 1, len(spots) - 1)]) if i2 is None else (spots[i], spots[i2])
    return any(lo <= level <= hi for k in ((ka,) if kb is None else (ka, kb)) for level in lookup.levels.get(k, ()))


def query(grid, spot: float, timestamp: datetime, *, side=None, states: Optional[Mapping[str, str]] = None,
          arrears: Optional[Mapping[str, int]] = None) -> GridExposure:
    """The underlying's exposure at ``(spot, timestamp)``.

    ``side``: at a fixing instant ``"before"`` (default) or ``"after"``; elsewhere leave it out. ``states`` maps a
    position id to ``"alive"`` / ``"ki"`` and ``arrears`` to a missed-period count; other positions keep their
    defaults.

    Raises:
        ValidationError: spot or timestamp outside the axes (no extrapolation), a naive timestamp, an unknown side,
            position id, state or arrears count.
    """
    lookup = _lookup(grid)
    states, arrears = resolve_selection(grid, states, arrears)
    ka, kb, wt, reported = _locate_time(lookup, timestamp, side)
    spot, i, i2, ws = _locate_spot(lookup, spot)
    where = (ka, kb, wt, i, i2, ws)
    # (n_position, n_measure); a COPY: at a node the read is a view of the cached array, and a toggle writes below
    values = _measures_at(lookup, lookup.default, where)
    for pid in set(states) | set(arrears):
        n = lookup.index[pid]
        slab, extra_cash, unit = selected_slabs(grid.positions[n], states.get(pid), arrears.get(pid))
        row = _measures_at(lookup, slab, where)
        values[n] = row if unit is None else row + extra_cash * _measures_at(lookup, unit, where)
    gap = lookup.gaps[ka]
    if kb is not None:
        # a position on its last live instant has no next instant to roll to (spec A2)
        values[lookup.live[:, ka] & ~lookup.live[:, kb], lookup.theta] = np.nan
        gap = (1.0 - wt) * gap
    contributions = lookup.quantity[:, None] * values
    # the position-order sum from an exact zero, as ``total`` (np.cumsum adds sequentially)
    totals = (0.0 + np.cumsum(contributions, axis=0)[-1] if len(contributions)
              else np.zeros(len(lookup.measures))).tolist()
    by_measure = dict(zip(lookup.measures, totals))
    names = lookup.measures
    per_position = {pid: dict(zip(names, row)) for pid, row in zip(lookup.ids, contributions.tolist())}
    return GridExposure(
        spot=spot, timestamp=timestamp, side=reported, pv=by_measure["pv"], delta=by_measure["delta"],
        gamma=by_measure["gamma"], theta=by_measure["theta"], vega=by_measure["vega"],
        delta_cash=by_measure["delta"] * spot, gamma_cash_1pct=by_measure["gamma"] * spot * spot / 100.0,
        theta_gap_seconds=gap, near_event_level=_near_level(lookup, where), per_position=per_position,
        gate_failed_positions=lookup.gate_failed, uncovered_positions=lookup.uncovered,
        legs_excluded_positions=lookup.legs_excluded, complete=lookup.complete,
        provisional_positions=lookup.provisional)


def position_claims(grid, spot: float, timestamp: datetime, *, side=None) -> Dict[str, float]:
    """Per-contract claim value (pv) of every covered position on its default state at ``(spot, timestamp)``.

    Read exactly as ``query`` reads, so ``quantity x position_claims(...)[id]`` is ``query(...).per_position[id]
    ["pv"]`` bit for bit. ``side`` as in ``query``.
    """
    lookup = _lookup(grid)
    ka, kb, wt, _ = _locate_time(lookup, timestamp, side)
    _, i, i2, ws = _locate_spot(lookup, spot)
    values = _measures_at(lookup, lookup.default, (ka, kb, wt, i, i2, ws))
    return {pid: float(values[n, lookup.pv]) for n, pid in enumerate(lookup.ids)}


def pnl(grid, spot: float, timestamp: datetime, *, side=None, states: Optional[Mapping[str, str]] = None,
        arrears: Optional[Mapping[str, int]] = None) -> GridPnl:
    """Claim-value change of the book since each position's current size entered it, at map value (spec 2026-12-07 O4).

    Each covered position contributes ``quantity x (value now - opened_value) + realized_pnl``: its open segment
    started at ``opened_at`` (the build instant unless an update resized, added or switched it), and earlier
    segments are banked in ``realized_pnl``; positions that left the grid are banked in ``grid.realized``. A grid
    never updated gives exactly the claim-value change against (spot0, build instant) at the default states (spec
    A3). The bookkeeping runs forward only: an instant before the last update raises.

    Cash fixed between the build instant and the query (a coupon, a knock-out payment) is not credited:
    ``cash_events_between`` says when a position has an event instant on the way, or a closed position paid cash
    outside its claim.
    """
    lookup = _lookup(grid)
    stamp = _utc(timestamp)
    updated_at = getattr(grid, "updated_at", None)
    if updated_at is not None and stamp < _utc(updated_at, "updated_at"):
        raise ValidationError(f"{timestamp.isoformat()} is before the grid's last update {updated_at.isoformat()}: "
                              "P&L since each position entered the book is kept forward only")
    there = query(grid, spot, timestamp, side=side, states=states, arrears=arrears)
    opened = _opened_total(grid, lookup)
    value = there.pv - opened
    banked = [float(p.realized_pnl) for p in grid.positions if p.realized_pnl] + [float(r.amount)
                                                                               for r in grid.realized]
    for amount in banked:                      # nothing banked: the value stays bit for bit there.pv - opened
        value = value + amount
    start = lookup.instants[0]
    crossed = any(start <= event and (event < stamp or (event == stamp and there.side is ColumnSide.AFTER))
                  for event in lookup.event_instants) or any(r.cash_outside for r in grid.realized)
    return GridPnl(value=value, cash_events_between=bool(crossed))


def _opened_total(grid, lookup: _Lookup) -> float:
    """Position-order sum of ``quantity x opened_value``, summed as ``query`` sums its total, so a never-updated grid
    reproduces the build point's ``query(...).pv`` bit for bit; a missing ``opened_value`` (an artifact from before
    the bookkeeping) is read at (spot0, build instant)."""
    if not grid.positions:
        return 0.0
    missing = any(p.opened_value is None for p in grid.positions)
    at_build = position_claims(grid, grid.spot0, grid.built_at) if missing else {}
    opened = np.asarray([float(p.opened_value) if p.opened_value is not None else at_build[p.position_id]
                         for p in grid.positions], dtype=float)
    return float(0.0 + np.cumsum(lookup.quantity * opened)[-1])
