"""The scenario-grid screen's numbers: pure functions from (book, prices, view, now) to a JSON-ready snapshot.

This is the only place the screen produces a number, and it produces every one by calling ``query``: the book rows,
the ladder, the compact strip and the position contributions. Nothing is formatted here; the snapshot carries raw
floats (NaN stays NaN until the message is encoded, where it becomes null) and the page formats them.

Price states, per underlying (no price is ever substituted, the build spot included):

- ``live``: a fresh price inside the spot axis; numbers computed.
- ``stale``: the last price is older than the board's threshold; numbers computed at it, and flagged.
- ``out_of_range``: the price is outside the grid's spot axis; numbers are None (the lookup never extrapolates).
- ``no_price``: no price yet; numbers are None.
"""
from __future__ import annotations

from bisect import bisect_left
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional

from quantark.execution.scenario_grid.aggregate import selected_slabs
from quantark.execution.scenario_grid.query import query
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_close
from quantark.workstation.screens.scenario_grid.horizon import (Horizon, fixing_crossed, horizon_model, in_range,
                                                                side_for)

__all__ = ["DECIMALS", "LADDER_SPAN_PCT", "LAYOUTS", "SETS", "SIDES", "STEPS", "build_snapshot", "coverage_gaps",
           "normalise_view", "price_state"]

LAYOUTS = ("split", "blotter", "ladder")
SETS = ("1d", "closes")
SIDES = ("before", "after")
STEPS = (0.25, 0.5, 1.0)                   # ladder step, percent of the build spot
LADDER_SPAN_PCT = 5.0                       # the ladder runs +-5% around the build spot
COMPACT_MOVES = (-3, -2, -1, 0, 1, 2, 3)    # percent moves of the compact strip, centred on the last price
SORT_KEYS = ("abs_delta", "position_id", "product_type", "quantity", "pv", "delta", "gamma", "theta", "vega")
GREEKS = ("pv", "delta", "gamma", "theta", "vega")
EXPOSURE_FIELDS = GREEKS + ("delta_cash", "gamma_cash_1pct")
# display decimals per field: the page formats, these are its hints
DECIMALS = {"spot": 2, "move": 2, "pv": 0, "delta": 2, "gamma": 4, "theta": 0, "vega": 0, "delta_cash": 0,
            "gamma_cash_1pct": 0, "pnl_vs_now": 0, "change": 2, "quantity": 2}


# --- views ------------------------------------------------------------------------------------------------------------

def _default_set(h: Horizon) -> str:
    return "1d" if h.one_day_available else "closes"


def _reset_stop(set_name: str, h: Horizon) -> str:
    """Where a stop that is gone or past goes: NOW whenever NOW is readable (it heads both sets), else the first
    stop of the set, else the first stop anywhere."""
    if h.now_available:
        return "now"
    first = (h.closes if set_name == "closes" else h.one_day) or h.one_day or h.closes
    return first[0].id if first else "now"


def _states(book, raw: Any, strict: bool) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    if raw is None:
        return out
    if not isinstance(raw, Mapping):
        if strict:
            raise ValidationError(f"states must map underlying -> {{position id: state}}, got {raw!r}")
        return out
    for name, chosen in raw.items():
        grid = book.grids.get(name)
        if grid is None or not isinstance(chosen, Mapping):
            if strict:
                raise ValidationError(f"states: no underlying {name!r} with a position map")
            continue
        positions = {p.position_id: p for p in grid.positions}
        for pid, state in chosen.items():
            p = positions.get(pid)
            if p is None or state not in p.states:
                if strict:
                    raise ValidationError(f"states: {name!r} has no position {pid!r} with state {state!r}")
                continue
            if state != p.default_state:
                out.setdefault(name, {})[pid] = state
    return out


def _arrears(book, raw: Any, strict: bool) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    if raw is None:
        return out
    if not isinstance(raw, Mapping):
        if strict:
            raise ValidationError(f"arrears must map underlying -> {{position id: count}}, got {raw!r}")
        return out
    for name, chosen in raw.items():
        grid = book.grids.get(name)
        if grid is None or not isinstance(chosen, Mapping):
            if strict:
                raise ValidationError(f"arrears: no underlying {name!r} with a position map")
            continue
        positions = {p.position_id: p for p in grid.positions}
        for pid, count in chosen.items():
            p = positions.get(pid)
            try:
                if p is None:
                    raise ValidationError(f"arrears: {name!r} has no position {pid!r}")
                if isinstance(count, bool) or not isinstance(count, int):
                    raise ValidationError(f"arrears for {pid!r} must be a whole number, got {count!r}")
                selected_slabs(p, None, count)        # the library's own check of a count
            except ValidationError:
                if strict:
                    raise
                continue
            if count != int(p.arrears_count0):
                out.setdefault(name, {})[pid] = count
    return out


def _choice(raw: Mapping, key: str, allowed: tuple, default: Any, strict: bool) -> Any:
    value = raw.get(key, default)
    if isinstance(value, bool) or value not in allowed:
        if strict:
            raise ValidationError(f"{key} must be one of {list(allowed)}, got {value!r}")
        return default
    return value


def normalise_view(book, view: Any, now: datetime, *, strict: bool = True,
                   horizon: Optional[Horizon] = None) -> Dict[str, Any]:
    """The view as the snapshot uses it: every field present, every reference checked against ``book`` at ``now``.

    ``strict`` (a view posted by the page) raises ``ValidationError`` for anything the book does not hold;
    otherwise (a view kept across a new grid) such entries are dropped or reset. Either way a stop that is gone or
    already past is reset to NOW, which heads both sets, or to the set's first stop when NOW is outside every grid's
    time range: the clock moves, the page cannot know first.
    States and arrears equal to a position's defaults are dropped, so an empty map means "defaults".
    """
    h = horizon or horizon_model(book, now)
    if view is None:
        view = {}
    if not isinstance(view, Mapping):
        if strict:
            raise ValidationError(f"a view is a JSON object, got {view!r}")
        view = {}
    names = sorted(book.grids)
    out: Dict[str, Any] = {"layout": _choice(view, "layout", LAYOUTS, "split", strict)}
    selected = view.get("selected", names[0])
    if not isinstance(selected, str) or selected not in book.grids:
        if strict:
            raise ValidationError(f"no underlying {selected!r} in the grid")
        selected = names[0]
    out["selected"] = selected
    opened = view.get("open", [])
    if not isinstance(opened, (list, tuple)):
        if strict:
            raise ValidationError(f"open must be a list of underlyings, got {opened!r}")
        opened = []
    kept: List[str] = []
    for name in opened:
        known = isinstance(name, str) and name in book.grids
        if known and name not in kept:
            kept.append(name)
        elif strict and not known:
            raise ValidationError(f"open: no underlying {name!r} in the grid")
    out["open"] = kept
    out["step"] = _choice(view, "step", STEPS, 0.5, strict)
    out["side"] = _choice(view, "side", SIDES, "before", strict)
    set_name = _choice(view, "set", SETS, _default_set(h), strict)
    if set_name == "1d" and not h.one_day_available:
        set_name = "closes"
    stop = view.get("stop", "now")
    if not isinstance(stop, str):
        if strict:
            raise ValidationError(f"stop must be 'now' or a stop id, got {stop!r}")
        stop = "now"
    if stop != "now":
        found = h.stop(stop)
        if found is None:
            stop = _reset_stop(set_name, h)
        else:
            stop = found.id
            set_name = "1d" if found in h.one_day else "closes"
    elif not h.now_available:
        stop = _reset_stop(set_name, h)
    if stop != "now":
        set_name = "1d" if h.stop(stop) in h.one_day else "closes"
    out["set"], out["stop"] = set_name, stop
    out["states"] = _states(book, view.get("states"), strict)
    out["arrears"] = _arrears(book, view.get("arrears"), strict)
    sort = view.get("sort") or {}
    key = sort.get("key", "abs_delta") if isinstance(sort, Mapping) else "abs_delta"
    desc = sort.get("desc", True) if isinstance(sort, Mapping) else True
    if key not in SORT_KEYS or not isinstance(desc, bool):
        if strict:
            raise ValidationError(f"sort must be {{key: one of {list(SORT_KEYS)}, desc: bool}}, got {sort!r}")
        key, desc = "abs_delta", True
    out["sort"] = {"key": key, "desc": desc}
    return out


# --- numbers ----------------------------------------------------------------------------------------------------------

def coverage_gaps(grid) -> List[str]:
    """What the grid's total leaves out, one phrase each (empty when the book is whole): positions that failed
    the gate, positions no grid covers, and positions whose cash legs the grid excludes."""
    failed = sum(1 for p in grid.positions if not p.gate.passed)
    legs = sum(1 for p in grid.positions if p.legs_excluded)
    parts = []
    if failed:
        parts.append(f"{failed} failed the gate")
    if grid.uncovered:
        parts.append(f"{len(grid.uncovered)} uncovered")
    if legs:
        parts.append(f"{legs} with legs excluded")
    return parts


def provisional_ids(grid) -> List[str]:
    """Positions in the total on provisional terms: same-day notes an incremental update booked before their strike
    close (``provisional_terms``). Their delta is the fixed-strike delta until the strike is set; the next build
    replaces them. They are in the total, so ``coverage_gaps`` does not list them."""
    return [p.position_id for p in grid.positions if p.provisional_terms]


def price_state(grid, prices, name: str, now: datetime):
    """``(state, price, at)`` of one underlying: ``live``, ``stale``, ``out_of_range`` or ``no_price``.

    Out of range is exactly the lookup's own rule (``spots[0] <= price <= spots[-1]``, no extrapolation).
    """
    quote = prices.quote(name, now)
    if quote is None:
        return "no_price", None, None
    if not float(grid.spots[0]) <= quote.price <= float(grid.spots[-1]):
        return "out_of_range", quote.price, quote.at
    return ("stale" if quote.stale else "live"), quote.price, quote.at


class _Read:
    """One underlying's inputs to ``query`` at the snapshot's instant, and its book-row exposure."""

    def __init__(self, name: str, grid, prices, view: Mapping, now: datetime, pinned: Optional[datetime]):
        self.name, self.grid, self.now, self.pinned = name, grid, now, pinned
        self.at = now if pinned is None else pinned
        self.side = None if pinned is None else side_for(grid, pinned, view["side"])
        self.states = dict(view["states"].get(name, {}))
        self.arrears = dict(view["arrears"].get(name, {}))
        self.spot_range = [float(grid.spots[0]), float(grid.spots[-1])]
        self.state, self.price, self.price_at = price_state(grid, prices, name, now)
        self.usable = self.state in ("live", "stale")
        self.time_ok = in_range(grid, self.at)
        self.exposure = self.query(self.price) if (self.usable and self.time_ok) else None

    def query(self, spot: float, at: Optional[datetime] = None, *, side: Any = "default"):
        """``query`` with this underlying's states and arrears, at the snapshot's instant and side by default."""
        return query(self.grid, spot, self.at if at is None else at, side=self.side if side == "default" else side,
                     states=self.states, arrears=self.arrears)

    def pv_now(self) -> Optional[float]:
        """PV at (last price, now) with the same states and arrears: the far end of ``PNL VS NOW``."""
        if self.pinned is None or not self.usable or not in_range(self.grid, self.now):
            return None
        return self.query(self.price, self.now, side=None).pv


def _greeks(exposure) -> Dict[str, float]:
    return {f: getattr(exposure, f) for f in EXPOSURE_FIELDS}


def _positions(read: _Read) -> List[Dict[str, Any]]:
    out = []
    per = None if read.exposure is None else read.exposure.per_position
    for p in read.grid.positions:
        arrears = None
        if p.arrears_unit is not None:
            arrears = {"count": read.arrears.get(p.position_id, int(p.arrears_count0)),
                       "count0": int(p.arrears_count0), "adjustable": float(p.arrears_period_cash) > 0.0}
        out.append({
            "position_id": p.position_id, "product_type": p.product_type, "quantity": float(p.quantity),
            "gate_passed": bool(p.gate.passed), "legs_excluded": bool(p.legs_excluded),
            "provisional": bool(p.provisional_terms),
            "states": list(p.states), "state": read.states.get(p.position_id, p.default_state),
            "default_state": p.default_state, "arrears": arrears,
            "contribution": None if per is None else {f: per[p.position_id][f] for f in GREEKS},
        })
    return out


def _uncovered(grid) -> List[Dict[str, str]]:
    return [{"position_id": u.position_id, "product_type": u.product_type, "reason": u.reason}
            for u in grid.uncovered]


def _snap_to_node(spots, spot: float) -> float:
    """The axis node a computed ladder spot lands on (``is_close``), else the spot itself."""
    j = bisect_left(spots, spot)
    for k in (j - 1, j):
        if 0 <= k < len(spots) and is_close(spots[k], spot):
            return spots[k]
    return spot


def _row(read: _Read, spot: float, move: Optional[float], last: bool, pv_now: Optional[float]) -> Dict[str, Any]:
    e = read.query(spot)
    row: Dict[str, Any] = {"spot": spot, "move": move, "last": last}
    row.update({f: getattr(e, f) for f in GREEKS})
    row["near_event_level"] = e.near_event_level
    row["pnl_vs_now"] = None if pv_now is None else e.pv - pv_now
    return row


def _ladder(read: _Read, step: float) -> Dict[str, Any]:
    grid = read.grid
    spots = [float(s) for s in grid.spots]
    lo, hi = spots[0], spots[-1]
    ladder: Dict[str, Any] = {"step": step, "rows": [], "fixing_on_the_way": False,
                              "time_state": "ok" if read.time_ok else "out_of_time_range"}
    if not read.time_ok:
        return ladder
    pv_now = read.pv_now()
    n = int(round(LADDER_SPAN_PCT / step))
    rows = []
    for k in range(n, -n - 1, -1):
        move = k * step / 100.0
        spot = _snap_to_node(spots, float(grid.spot0) * (1.0 + move))
        if lo <= spot <= hi:                               # the lookup's axis, exactly
            rows.append(_row(read, spot, move, False, pv_now))
    if read.usable:
        last = _row(read, read.price, read.price / float(grid.spot0) - 1.0, True, pv_now)
        where = next((i for i, r in enumerate(rows) if r["spot"] <= read.price), len(rows))
        rows.insert(where, last)
    ladder["rows"] = rows
    if read.pinned is not None:
        ladder["fixing_on_the_way"] = fixing_crossed(grid, read.now, read.pinned, read.side)
    return ladder


def _compact(read: _Read) -> List[Dict[str, Any]]:
    cells = []
    for m in COMPACT_MOVES:
        cell: Dict[str, Any] = {"move": m / 100.0, "spot": None, "delta": None, "gamma": None}
        if read.usable and read.time_ok:
            spot = read.price if m == 0 else read.price * (1.0 + m / 100.0)
            cell["spot"] = spot
            try:
                e = read.query(spot)
                cell["delta"], cell["gamma"] = e.delta, e.gamma
            except ValidationError:                        # off the spot axis: no extrapolation
                pass
        cells.append(cell)
    return cells


def _underlying_row(read: _Read, view: Mapping) -> Dict[str, Any]:
    grid = read.grid
    gate_failed = [p.position_id for p in grid.positions if not p.gate.passed]
    legs = [p.position_id for p in grid.positions if p.legs_excluded]
    provisional = provisional_ids(grid)
    change = None if read.price is None else read.price - float(grid.spot0)
    return {
        "name": read.name, "built_at": grid.built_at, "spot0": float(grid.spot0), "spot_range": read.spot_range,
        "price": {"state": read.state, "price": read.price, "at": read.price_at},
        "change": change, "change_pct": None if change is None else change / float(grid.spot0),
        "time_state": "ok" if read.time_ok else "out_of_time_range",
        "side": read.side,
        "exposure": None if read.exposure is None else {
            **_greeks(read.exposure), "theta_gap_seconds": read.exposure.theta_gap_seconds,
            "near_event_level": read.exposure.near_event_level},
        "status": {"gate_failed": gate_failed, "uncovered": _uncovered(grid), "legs_excluded": legs,
                   "provisional": provisional,
                   "near_level": bool(read.exposure is not None and read.exposure.near_event_level),
                   "complete": not (gate_failed or legs or grid.uncovered or provisional)},
        "non_default": bool(view["states"].get(read.name) or view["arrears"].get(read.name)),
    }


def _stop_dict(stop) -> Dict[str, Any]:
    return {"id": stop.id, "label": stop.label, "fixing": stop.fixing}


def build_snapshot(book, prices, view: Any, now: datetime) -> Dict[str, Any]:
    """The screen's snapshot for one tab: book rows, the selected underlying's ladder, compact strip and positions,
    the open underlyings' positions, and the horizon. ``view`` is normalised leniently against ``book`` first."""
    h = horizon_model(book, now)
    v = normalise_view(book, view, now, strict=False, horizon=h)
    stop = None if v["stop"] == "now" else h.stop(v["stop"])
    pinned = None if stop is None else stop.at
    reads = {name: _Read(name, book.grids[name], prices, v, now, pinned) for name in sorted(book.grids)}
    chosen = reads[v["selected"]]
    built = [g.built_at for g in book.grids.values()]
    return {
        "view": v,
        "decimals": DECIMALS,
        "horizon": {
            "set": v["set"], "stop": v["stop"], "side": v["side"], "at": None if stop is None else stop.id,
            "label": "NOW" if stop is None else stop.label, "fixing": bool(stop is not None and stop.fixing),
            "now_available": h.now_available, "now_reason": h.now_reason,
            "one_day_available": h.one_day_available, "one_day_reason": h.one_day_reason,
            "previous_session": h.previous_session, "today": h.today,
            "one_day": [_stop_dict(s) for s in h.one_day], "closes": [_stop_dict(s) for s in h.closes],
        },
        "built": {"earliest": min(built), "latest": max(built), "previous_session": h.previous_session},
        "underlyings": [_underlying_row(reads[name], v) for name in sorted(book.grids)],
        "selected": {
            "name": chosen.name,
            "ladder": _ladder(chosen, v["step"]),
            "compact": _compact(chosen),
            "positions": _positions(chosen),
            "uncovered": _uncovered(chosen.grid),
        },
        "open": {name: _positions(reads[name]) for name in v["open"]},
    }
