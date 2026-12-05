"""Synthetic scenario-grid books for the workstation's screen tests. No desk data: every number is a seeded draw.

``book()`` holds two underlyings with their own time axes:

IDX    built 2026-09-15 09:30 +08:00; stops 09:30 ... 15:00 (close, a before/after pair), then the closes of 09-16,
       09-17, 09-18 (pairs). Positions: ``sb1`` (alive|ki, default alive; fixings at the 09-16 and 09-18 closes),
       ``ph1`` (arrears: count0 1, period cash 0.5; fixing at today's close), ``kin`` (alive|ki, default ki),
       ``bad`` (gate failed), and the uncovered ``asian``.
SMILE  built 2026-09-15 10:00 +08:00; stops 10:00 ... 15:00 (pair), an intraday fixing at 13:45 (pair), and the
       closes of 09-16 and 09-17 (pairs). Position ``sm1`` (fixing at 13:45).
"""
from datetime import datetime, timedelta, timezone

import numpy as np

from quantark.execution.scenario_grid.contracts import (MEASURES, ColumnSide, GateRecord, GateSample, GridColumn,
                                                        PositionGrid, ScenarioGridBook, UncoveredPosition,
                                                        UnderlyingScenarioGrid)

SH = timezone(timedelta(hours=8))
DAY = datetime(2026, 9, 15, tzinfo=SH)


def at(day_offset, hour, minute=0):
    """An instant on the synthetic calendar: ``day_offset`` days after 2026-09-15, Shanghai time."""
    return DAY + timedelta(days=day_offset, hours=hour, minutes=minute)


def intraday(day_offset, start, end):
    """The 30-minute instants of one session day between ``start`` and ``end`` (hours, inclusive), lunch skipped."""
    out = []
    t = at(day_offset, *start)
    stop = at(day_offset, *end)
    while t <= stop:
        if not (at(day_offset, 11, 30) < t < at(day_offset, 13, 0)):
            out.append(t)
        t += timedelta(minutes=30)
    return out


def columns(instants, paired):
    """Reporting columns: an instant in ``paired`` gets a BEFORE and an AFTER column, the others one AT column."""
    first = instants[0]
    out = []
    for t in instants:
        tau = (t - first).total_seconds() / (365.0 * 86400.0)
        if t in paired:
            out += [GridColumn(t, ColumnSide.BEFORE, tau), GridColumn(t, ColumnSide.AFTER, tau)]
        else:
            out.append(GridColumn(t, ColumnSide.AT, tau))
    return tuple(out)


def gaps(cols):
    """Seconds to the next distinct instant per column; NaN on the last instant."""
    stamps = [c.timestamp for c in cols]
    out = []
    for t in stamps:
        later = [s for s in stamps if s > t]
        out.append((min(later) - t).total_seconds() if later else np.nan)
    return np.asarray(out, dtype=float)


def gate(passed=True):
    sample = GateSample(spot=100.0, timestamp=DAY, pv_grid=1.0, pv_ref=1.0, delta_grid=0.5, delta_ref=0.5,
                        pv_gap_bp=0.0, delta_gap=0.0, delta_tol=1e-3, passed=passed)
    return GateRecord(passed, (sample,))


def slab(seed, cols, n_spot):
    """A seeded (5, n_col, n_spot) value array with theta NaN on the last instant, like a real grid."""
    values = np.random.default_rng(seed).normal(size=(len(MEASURES), len(cols), n_spot)) * 10.0
    last = cols[-1].timestamp
    for k, c in enumerate(cols):
        if c.timestamp == last:
            values[MEASURES.index("theta"), k] = np.nan
    return values


def event_columns(cols, instants, levels):
    """``{column index: levels}`` for every column at one of ``instants``."""
    return {k: tuple(levels) for k, c in enumerate(cols) if c.timestamp in instants}


def position(pid, cols, n_spot, seed, *, quantity=1.0, states=("alive",), default="alive", events=(),
             levels=(103.0,), passed=True, product="Snowball", **kw):
    values = {s: slab(seed + 17 * i, cols, n_spot) for i, s in enumerate(states)}
    return PositionGrid(position_id=pid, product_type=product, quantity=quantity, unit_notional=100.0,
                        contract_multiplier=1.0, mesh="shared", gate=gate(passed), states=tuple(states),
                        default_state=default, values=values, live=np.ones(len(cols), dtype=bool),
                        event_levels=event_columns(cols, set(events), levels), **kw)


SPOT0 = 100.0
SPOTS = SPOT0 * (0.90 + 0.0025 * np.arange(81))         # the builder's 0.25% lattice, 90 ... 110


def idx_grid(name="IDX", built=None):
    built = built or at(0, 9, 30)
    instants = intraday(0, (9, 30), (15, 0)) + [at(d, 15) for d in (1, 2, 3)]
    closes = {at(0, 15)} | {at(d, 15) for d in (1, 2, 3)}
    cols = columns(instants, closes)
    n = len(SPOTS)
    arrears_unit = {"alive": slab(99, cols, n)}
    positions = (
        position("sb1", cols, n, 1, quantity=3.0, states=("alive", "ki"), events=(at(1, 15), at(3, 15)),
                 levels=(103.0, 80.0)),
        position("ph1", cols, n, 2, quantity=-2.0, events=(at(0, 15),), levels=(104.0,), product="Phoenix",
                 arrears_unit=arrears_unit, arrears0=0.5, arrears_count0=1, arrears_period_cash=0.5),
        position("kin", cols, n, 3, quantity=1.5, states=("alive", "ki"), default="ki"),
        position("bad", cols, n, 4, quantity=1.0, passed=False),
    )
    return UnderlyingScenarioGrid(
        underlying=name, built_at=built, spot0=SPOT0, spots=SPOTS.copy(), columns=cols, theta_gap_seconds=gaps(cols),
        positions=positions, uncovered=(UncoveredPosition("asian", "Asian", "MC only"),),
        provenance={"session_calendar": ["cn", "Asia/Shanghai"], "built_at": built.isoformat()})


def smile_grid(name="SMILE", built=None):
    built = built or at(0, 10)
    instants = sorted(intraday(0, (10, 0), (15, 0)) + [at(0, 13, 45)] + [at(d, 15) for d in (1, 2)])
    pairs = {at(0, 15), at(0, 13, 45), at(1, 15), at(2, 15)}
    cols = columns(instants, pairs)
    n = len(SPOTS)
    positions = (position("sm1", cols, n, 7, quantity=2.0, events=(at(0, 13, 45),), levels=(101.0,)),)
    return UnderlyingScenarioGrid(
        underlying=name, built_at=built, spot0=SPOT0, spots=SPOTS.copy(), columns=cols, theta_gap_seconds=gaps(cols),
        positions=positions, uncovered=(), provenance={"session_calendar": ["cn", "Asia/Shanghai"]})


LIN_QTY = -40000.0                                  # a short book: 40,000 units of one claim


def lin_delta(s):
    """Per-unit delta of the linear grid's claim: 0.5 + 0.01 (S - 100), the same at every instant."""
    return 0.5 + 0.01 * (s - 100.0)


def lin_pv(s):
    """Per-unit PV of the linear grid's claim: 5 + 0.5 (S - 100) + 0.005 (S - 100)^2, the same at every instant."""
    return 5.0 + 0.5 * (s - 100.0) + 0.005 * (s - 100.0) ** 2


def linear_grid(name="LIN", built=None):
    """A grid whose numbers can be checked by hand: values depend on spot only (exact at every node and instant).

    Instants: 09:30, 10:00, 10:30, 11:00 of 2026-09-15, 15:00 of 09-15 (an event column: levels 103 and 80) and
    15:00 of 09-16. One position ``lin`` (quantity ``LIN_QTY``); continuous level 85.
    """
    built = built or at(0, 9, 30)
    instants = [at(0, 9, 30), at(0, 10), at(0, 10, 30), at(0, 11), at(0, 15), at(1, 15)]
    cols = columns(instants, set())
    s = SPOTS
    values = np.zeros((len(MEASURES), len(cols), len(s)))
    values[MEASURES.index("pv")] = lin_pv(s)
    values[MEASURES.index("delta")] = lin_delta(s)
    values[MEASURES.index("gamma")] = 0.01
    pos = PositionGrid(position_id="lin", product_type="Snowball", quantity=LIN_QTY, unit_notional=100.0,
                       contract_multiplier=1.0, mesh="shared", gate=gate(True), states=("alive",),
                       default_state="alive", values={"alive": values}, live=np.ones(len(cols), dtype=bool),
                       event_levels={4: (103.0, 80.0)}, continuous_levels=(85.0,))
    return UnderlyingScenarioGrid(
        underlying=name, built_at=built, spot0=SPOT0, spots=SPOTS.copy(), columns=cols, theta_gap_seconds=gaps(cols),
        positions=(pos,), uncovered=(), provenance={"session_calendar": ["cn", "Asia/Shanghai"]})


def make_book(**grids):
    grids = grids or {"IDX": idx_grid(), "SMILE": smile_grid()}
    return ScenarioGridBook(grids=grids, provenance={"built_by": "test"})
