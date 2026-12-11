"""HEDGE numbers: a row per underlying, its ladder, barrier markers and the options P&L.

Every figure comes from one of three places: the scenario grid's lookup (``grid.query`` / ``grid.pnl``, at the booked
states), the hedge strategy through ``HedgeContract`` (the sizing replay uses), or the ledger. Sign convention
(spec D5, A12): ``book_lots`` is the book's delta in lots (negative for a short-delta book), ``target`` the whole
contracts the strategy wants held, ``net_lots = book_lots + held`` and ``ticket = target - held``.

A ladder point is a grid spot node, so it reads the grid without spot interpolation; the futures price there is
``F * node / S``, the proportional strategy's own frozen-basis assumption (spec A5).
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_zero

from quantark.workstation.screens.hedge.contract import HedgeContract

__all__ = ["LADDER_MOVES", "hedge_row", "ladder", "markers", "options_pnl"]

LADDER_MOVES: Tuple[float, ...] = (0.02, 0.01, -0.01, -0.02, -0.04)


def _query(grid: Any, spot: float, now: datetime) -> Tuple[Any, Optional[str]]:
    """The grid's exposure at ``(spot, now)`` at the booked states, or ``(None, why)`` outside its axes."""
    try:
        return grid.query(float(spot), now), None
    except ValidationError as exc:
        return None, str(exc)


def _node(grid: Any, level: float) -> Optional[float]:
    """The grid spot node nearest ``level``; None when ``level`` is outside the grid's spot range."""
    spots = np.asarray(grid.spots, dtype=float)
    if level < spots[0] or level > spots[-1]:
        return None
    return float(spots[int(np.argmin(np.abs(spots - level)))])


def _future_at(future: Optional[float], node: float, spot: float) -> Optional[float]:
    return None if future is None else float(future) * node / float(spot)


def hedge_row(grid: Any, contract: HedgeContract, *, spot: Optional[float], future: Optional[float], held: float,
              now: datetime) -> Dict[str, Any]:
    """The blotter row of one underlying.

    ``spot`` / ``future`` are the fresh index and futures prices, or None when missing or stale; no ticket is shown
    without both, nor when the clock or the spot is outside the grid.
    """
    row: Dict[str, Any] = {
        "name": grid.underlying, "contract": contract.contract, "spot": spot, "future": future,
        "basis": None if spot is None or future is None else float(future) - float(spot),
        "book_delta": None, "book_gamma": None, "book_lots": None, "target": None, "held": float(held),
        "net_lots": None, "gamma_lots_1pct": None, "ticket": None, "ticket_reason": "", "in_range": None,
    }
    if spot is None:
        row["ticket_reason"] = "no fresh index price"
        return row
    exposure, why = _query(grid, spot, now)
    if exposure is None:
        row.update(in_range=False, ticket_reason=f"outside the grid: {why}")
        return row
    row.update(in_range=True, book_delta=float(exposure.delta), book_gamma=float(exposure.gamma))
    book_lots = contract.book_lots(exposure.delta, spot, future)
    target = contract.target(exposure.delta, spot, future)
    row.update(book_lots=book_lots, target=target)
    if book_lots is not None:
        row["net_lots"] = book_lots + float(held)
        up = _node(grid, float(spot) * 1.01)
        if up is not None and not is_zero(up / float(spot) - 1.0):
            there, _ = _query(grid, up, now)
            lots_up = None if there is None else contract.book_lots(there.delta, up, _future_at(future, up, spot))
            if lots_up is not None:
                row["gamma_lots_1pct"] = (lots_up - book_lots) * 0.01 / (up / float(spot) - 1.0)
    if future is None or target is None:
        row["ticket_reason"] = "no fresh futures price"
    elif contract.should_rebalance(held, target):
        row.update(ticket=int(round(target - float(held))), ticket_reason="out of band")
    else:
        row["ticket_reason"] = "in band"
    return row


def _live_levels(position: Any, levels: Sequence[float]) -> Sequence[float]:
    """``levels`` less the position's knock-in levels once it has knocked in."""
    ki = getattr(position, "ki_levels", ())
    if not ki or position.default_state != "ki":
        return levels
    return [level for level in levels if float(level) not in ki]


def markers(grid: Any, now: datetime, spot: Optional[float] = None) -> List[Dict[str, Any]]:
    """Barrier levels the grid records: every continuously monitored level, and the event levels of the next event
    column at or after ``now`` with that column's instant (``at``). Read from the grid, never from the products.
    ``distance`` is ``level / spot - 1`` when a spot is given. A position already knocked in (``default_state``
    ``"ki"``) shows no knock-in level: that barrier is history."""
    found: List[Tuple[float, str, Optional[datetime]]] = []
    continuous = sorted({float(level) for p in grid.positions for level in _live_levels(p, p.continuous_levels)},
                        reverse=True)
    found += [(level, "continuous", None) for level in continuous]
    for k, column in enumerate(grid.columns):
        if column.timestamp < now:
            continue
        levels = sorted({float(level) for p in grid.positions for level in _live_levels(p, p.event_levels.get(k, ()))},
                        reverse=True)
        if levels:
            found += [(level, "event", column.timestamp) for level in levels]
            break
    return [{"level": level, "kind": kind, "at": stamp,
             "distance": None if spot is None else level / float(spot) - 1.0} for level, kind, stamp in found]


def ladder(grid: Any, contract: HedgeContract, *, spot: Optional[float], future: Optional[float], held: float,
           now: datetime, moves: Sequence[float] = LADDER_MOVES) -> List[Dict[str, Any]]:
    """Lots the book needs if spot moves: one row per move at the grid node nearest ``S (1 + m)`` plus LAST,
    highest spot first. A row past the grid is null with ``outside`` set; empty when LAST is unreadable.

    A row carries the grid's barrier markers that lie within half a step of its node (the step to its nearest
    neighbouring row); a level farther from every row is on no row (``markers`` lists it with its distance)."""
    if spot is None or _query(grid, spot, now)[0] is None:
        return []
    points = sorted([(float(m), f"{m * 100:+.0f}%") for m in moves] + [(0.0, "LAST")], reverse=True)
    rows: List[Dict[str, Any]] = []
    for move, label in points:
        node = float(spot) if label == "LAST" else _node(grid, float(spot) * (1.0 + move))
        row: Dict[str, Any] = {"label": label, "node": node, "move": None, "book_lots": None, "target": None,
                               "trade": None, "outside": False, "markers": []}
        exposure = None if node is None else _query(grid, node, now)[0]
        if exposure is None:
            row.update(node=None, outside=True)
            rows.append(row)
            continue
        f = future if label == "LAST" else _future_at(future, node, spot)
        target = contract.target(exposure.delta, node, f)
        row.update(move=node / float(spot) - 1.0, book_lots=contract.book_lots(exposure.delta, node, f),
                   target=target, trade=None if target is None else int(round(target - float(held))))
        rows.append(row)
    placed = sorted((r for r in rows if r["node"] is not None), key=lambda r: r["node"])
    if not placed:
        return rows
    for marker in markers(grid, now, spot):
        level = marker["level"]
        k = min(range(len(placed)), key=lambda i: abs(placed[i]["node"] - level))
        gaps = [abs(placed[j]["node"] - placed[k]["node"]) for j in (k - 1, k + 1) if 0 <= j < len(placed)]
        gaps = [g for g in gaps if g > 0.0]
        if gaps and abs(level - placed[k]["node"]) <= 0.5 * min(gaps):
            placed[k]["markers"].append(marker)
    return rows


def options_pnl(grid: Any, *, opened_at: datetime, spot: Optional[float], now: datetime) -> Dict[str, Any]:
    """The book's options P&L since the grid's build point (``grid.pnl``, booked states) — only when the grid was
    built for the ledger's session; otherwise None with the reason (spec A7)."""
    if grid.built_at != opened_at:
        return {"value": None, "cash_events_between": None,
                "reason": f"grid built {grid.built_at.isoformat()}, hedge ledger opened {opened_at.isoformat()}"}
    if spot is None:
        return {"value": None, "cash_events_between": None, "reason": "no fresh index price"}
    try:
        result = grid.pnl(float(spot), now)
    except ValidationError as exc:
        return {"value": None, "cash_events_between": None, "reason": f"outside the grid: {exc}"}
    return {"value": float(result.value), "cash_events_between": bool(result.cash_events_between), "reason": None}
