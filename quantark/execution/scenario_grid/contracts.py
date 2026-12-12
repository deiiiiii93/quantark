"""Scenario-grid contracts: the build spec and the precomputed (S, t) exposure containers.

This module imports numpy only, so a saved grid can be loaded and queried
without importing any engine (the build-side names are resolved lazily).

Units (per contract inside ``PositionGrid``; times the signed ``quantity`` in
totals and in ``GridExposure.per_position``):

* ``pv``     contingent claim value AT the column instant (not discounted to the
             build instant). An ``after`` column includes cash fixed at that same
             instant; cash fixed earlier, and the build instant's pending
             receivables and paid cash, are in no column.
* ``delta``  per unit spot; ``gamma`` per unit spot squared.
* ``theta``  raw value change at the same spot to the next later instant on the
             frozen market (currency per ``theta_gap_seconds``); NaN at a
             position's own event instants, on its last live column and on the
             last instant of the axis.
* ``vega``   central, per +1 vol point: ``(V(+b) - V(-b)) / (2 b) x 0.01``.
             NOT the desk one-sided raw vega.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Mapping, Optional, Tuple

import numpy as np

from quantark.util.exceptions import ValidationError

__all__ = [
    "MEASURES", "SCHEMA_VERSION", "STATES", "ColumnSide", "GateRecord", "GateSample", "GridColumn", "GridExposure",
    "GridGate", "GridPnl", "PositionGrid", "RealizedPnl", "ScenarioGridBook", "ScenarioGridSpec", "UncoveredPosition",
    "UnderlyingScenarioGrid",
]

#: Measure order of every ``(n_measure, n_col, n_spot)`` array.
MEASURES: Tuple[str, ...] = ("pv", "delta", "gamma", "theta", "vega")
#: Path states a position can be read in.
STATES: Tuple[str, ...] = ("alive", "ki")
SCHEMA_VERSION = "scenario-grid/v1"


class ColumnSide(str, Enum):
    """Which side of an instant's fixings a column shows; ``AT`` where the axis stores one column."""

    AT = "at"
    BEFORE = "before"
    AFTER = "after"


@dataclass(frozen=True)
class GridGate:
    """Tolerances of the gate against the intraday PDE route (spec D8).

    Pass: ``|dPV| <= pv_bp`` basis points of unit notional and
    ``|dDelta| <= max(delta_rel x |delta_ref|, delta_abs_floor x contract_multiplier)``.
    """

    pv_bp: float = 1.0
    delta_rel: float = 0.01
    delta_abs_floor: float = 1e-3
    #: Sample spots as multiples of spot0; each is clipped to the reporting range and read at the nearest node.
    #: Every sample costs one intraday PDE valuation per sampled instant, so fewer spots build faster.
    sample_spots: Tuple[float, ...] = (0.90, 0.95, 1.00, 1.05, 1.10)
    #: Also sample the close immediately before every event of the position inside the horizon (a maturity, a
    #: discrete observation): the columns the surface refines (``PRE_EVENT_REFINED_INTERVALS``), where the measured
    #: surface errors concentrate and the last-close samples never look. On by default (owner ruling 2026-12-12);
    #: ``False`` for a quicker gate. Measured on the 20-position benchmark book (21-day horizon): 400 -> 475 samples,
    #: the gate's time 59.4 -> 104.7 s (1.76x; each added reference is a later instant near an event). In the spec
    #: fingerprint it is omitted only when off -- grids built before the field existed were gated without it, so they
    #: keep their identity and never pass for a grid gated with it.
    sample_pre_event_closes: bool = field(default=True, metadata={"identity": "omit_if_default",
                                                                  "identity_default": False})

    def __post_init__(self):
        if not isinstance(self.sample_pre_event_closes, bool):
            raise ValidationError(
                f"GridGate.sample_pre_event_closes must be a bool, got {self.sample_pre_event_closes!r}")
        for name in ("pv_bp", "delta_rel", "delta_abs_floor"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0.0:
                raise ValidationError(f"GridGate.{name} must be positive and finite, got {value!r}")
        spots = tuple(float(s) for s in self.sample_spots)
        if not spots or not all(np.isfinite(s) and s > 0.0 for s in spots):
            raise ValidationError(f"GridGate.sample_spots must be positive multiples of spot0, got {self.sample_spots!r}")
        object.__setattr__(self, "sample_spots", spots)


@dataclass(frozen=True)
class ScenarioGridSpec:
    """What to build: the clock, the axes, the vega bump and the gate.

    ``session_calendar`` and ``variance_profile`` are required desk inputs (no
    default is guessed). ``fixings`` maps a position id to its confirmed
    ``Fixing`` objects. ``pde_params`` is used for a position whose own engine is
    not the 1D BSM PDE solver of its product type. ``min_num_std`` (opt-in)
    widens every surface mesh to at least that many standard deviations.
    ``shared_mesh_points`` (opt-in) sets the shared mesh's point count; by
    default it is the largest among the positions sharing it.
    """

    session_calendar: Any
    variance_profile: Any
    intraday_step_minutes: int = 30
    horizon_trading_days: int = 21
    spot_range: Tuple[float, float] = (0.90, 1.10)
    spot_step: float = 0.0025
    vol_bump: float = 0.01
    gate: GridGate = field(default_factory=GridGate)
    pde_params: Any = None
    event_phase: Any = "before"
    fixings: Optional[Mapping[str, tuple]] = None
    shared_mesh: bool = True
    min_num_std: Optional[float] = None
    shared_mesh_points: Optional[int] = None

    def __post_init__(self):
        from quantark.intraday.events import EventPhase

        if self.session_calendar is None:
            raise ValidationError("ScenarioGridSpec needs a session_calendar")
        if self.variance_profile is None:
            raise ValidationError("ScenarioGridSpec needs a variance_profile (no default is guessed)")
        if int(self.intraday_step_minutes) != self.intraday_step_minutes or self.intraday_step_minutes <= 0:
            raise ValidationError("intraday_step_minutes must be a positive whole number of minutes")
        if int(self.horizon_trading_days) != self.horizon_trading_days or self.horizon_trading_days < 0:
            raise ValidationError("horizon_trading_days must be a non-negative integer")
        if not np.isfinite(self.vol_bump) or self.vol_bump <= 0.0:
            raise ValidationError("vol_bump must be positive")
        if not np.isfinite(self.spot_step) or self.spot_step <= 0.0:
            raise ValidationError("spot_step must be positive")
        if self.min_num_std is not None and (not np.isfinite(self.min_num_std) or self.min_num_std <= 0.0):
            raise ValidationError("min_num_std must be positive when given")
        points = self.shared_mesh_points
        if points is not None and (isinstance(points, bool) or int(points) != points or points <= 0):
            raise ValidationError("shared_mesh_points must be a positive whole number when given")
        if not isinstance(self.gate, GridGate):
            raise ValidationError("gate must be a GridGate")
        object.__setattr__(self, "spot_range", (float(self.spot_range[0]), float(self.spot_range[1])))
        object.__setattr__(self, "event_phase", EventPhase.parse(self.event_phase))
        object.__setattr__(self, "fixings", dict(self.fixings or {}))


@dataclass(frozen=True)
class GridColumn:
    """One time column: an instant, the side of its fixings, and its calendar year fraction from the build."""

    timestamp: datetime
    side: ColumnSide
    tau: float


@dataclass(frozen=True)
class GateSample:
    """One gate comparison of the grid against the intraday PDE route."""

    spot: float
    timestamp: datetime
    pv_grid: float
    pv_ref: float
    delta_grid: float
    delta_ref: float
    pv_gap_bp: float
    delta_gap: float
    delta_tol: float
    passed: bool


@dataclass(frozen=True)
class GateRecord:
    """The gate's verdict for one position on the mesh it ended on.

    ``shared_mesh_failed`` is True when the position was first tried on the
    shared mesh and moved to its own. ``skipped`` counts samples that could not
    be compared, each with its reason in ``skip_reasons`` (the sample spot ends
    the contract or changes its branch, or the route refuses the scenario). A
    record with no compared sample is not passed. A sample whose reference
    point delta is undefined is compared on PV only (its delta fields are NaN).
    """

    passed: bool
    samples: Tuple[GateSample, ...] = ()
    skipped: int = 0
    shared_mesh_failed: bool = False
    skip_reasons: Tuple[str, ...] = ()
    shared_mesh_note: str = ""                 # why the shared mesh was abandoned (gate gaps or the error raised)

    @property
    def max_pv_gap_bp(self) -> float:
        return max((s.pv_gap_bp for s in self.samples), default=0.0)

    @property
    def max_delta_gap(self) -> float:
        """Largest compared delta gap (samples compared on PV only carry NaN and are left out)."""
        return max((s.delta_gap for s in self.samples if s.delta_gap == s.delta_gap), default=0.0)


@dataclass(frozen=True, eq=False)
class PositionGrid:
    """One covered position on its underlying's reporting axes, per contract.

    ``values[state]`` has shape ``(len(MEASURES), n_col, n_spot)`` and is the
    claim at the build instant's arrears. ``arrears_unit[state]`` (memory
    Phoenix only) is the same-shaped value of one more unit of arrears CASH, so
    the claim with ``m`` missed periods is
    ``values[state] + (m x arrears_period_cash - arrears0) x arrears_unit[state]``.
    """

    position_id: str
    product_type: str
    quantity: float
    unit_notional: float                       # the gate's "1 bp" scale only: initial price x multiplier; a DCN's
    #                                            notional; a one-touch's payout. Never scales a value.
    contract_multiplier: float
    mesh: str                                 # "shared" | "own"
    gate: GateRecord
    states: Tuple[str, ...]
    default_state: str
    values: Mapping[str, np.ndarray]
    live: np.ndarray                           # (n_col,) bool
    event_levels: Mapping[int, Tuple[float, ...]]   # column index -> spot levels of the position's events there
    legs_excluded: bool = False
    pending_receivable_pv0: float = 0.0
    paid_cash0: float = 0.0
    arrears_unit: Optional[Mapping[str, np.ndarray]] = None
    arrears0: float = 0.0
    arrears_count0: int = 0
    arrears_period_cash: float = 0.0
    resolution: str = ""
    solve_seconds: float = 0.0
    continuous_levels: Tuple[float, ...] = ()  # levels monitored continuously (every live column)
    ki_levels: Tuple[float, ...] = ()          # the levels above that only knock-in events use: display (ladder
                                               # markers, near_event_level) drops them once default_state is "ki"
    desk_engine: str = ""                      # the engine class the position is booked on
    map_engine: str = ""                       # the 1D BSM PDE solver class the map was solved with
    # Incremental-update bookkeeping (optional in the artifact; defaults read as "never updated").
    terms_fingerprint: str = ""
    state_fingerprint: str = ""
    added_at: Optional[datetime] = None        # when an update added the position (None: part of the build)
    provisional_terms: bool = False            # terms not final at the build (strike fixing still ahead)
    opened_at: Optional[datetime] = None       # start of the current P&L segment
    opened_spot: Optional[float] = None
    opened_value: Optional[float] = None       # per-contract claim at (opened_spot, opened_at); None: the build point
    realized_pnl: float = 0.0                  # P&L banked by earlier segments


@dataclass(frozen=True)
class UncoveredPosition:
    """A position the grid does not carry, with the reason (it contributes nothing to any total)."""

    position_id: str
    product_type: str
    reason: str
    terms_fingerprint: str = ""
    state_fingerprint: str = ""
    zero_quantity: bool = False                # a placeholder the book holds at quantity 0


@dataclass(frozen=True)
class RealizedPnl:
    """P&L banked by a position that left the grid (closed, knocked out, ended)."""

    position_id: str
    amount: float
    closed_at: datetime
    cash_outside: bool = False                 # cash paid at the event stays outside the claim value


@dataclass(frozen=True)
class GridExposure:
    """An underlying's exposure at one (spot, instant).

    Totals and ``per_position`` values are signed position contributions
    (``quantity x per-contract value``); each total is the position-order sum of
    ``per_position``. ``complete`` is False when the total is partial: a position
    is uncovered, has cash legs the grid excludes, failed the gate, or carries
    provisional terms (struck after the build, ``provisional_positions``).
    """

    spot: float
    timestamp: datetime
    side: ColumnSide
    pv: float
    delta: float
    gamma: float
    theta: float
    vega: float
    delta_cash: float
    gamma_cash_1pct: float
    theta_gap_seconds: float
    near_event_level: bool
    per_position: Mapping[str, Mapping[str, float]]
    gate_failed_positions: Tuple[str, ...]
    uncovered_positions: Tuple[str, ...]
    legs_excluded_positions: Tuple[str, ...]
    complete: bool
    provisional_positions: Tuple[str, ...] = ()


@dataclass(frozen=True)
class GridPnl:
    """Claim-value change of the book since each position's current size entered it (spec 2026-12-07 O4).

    Each covered position contributes ``quantity x (value now - opened_value) + realized_pnl``; positions that
    left the grid add their banked ``RealizedPnl``. A never-updated grid gives the change against (spot0, build
    instant) at the default states.

    ``cash_events_between`` is True when a live covered position has an event
    instant between the build and the query (or at the query on the ``after``
    side), or a closed position paid cash outside its claim (``cash_outside``):
    such cash is not credited in ``value``.
    """

    value: float
    cash_events_between: bool


@dataclass(frozen=True, eq=False)
class UnderlyingScenarioGrid:
    """The precomputed map of one underlying. Query it with ``total`` / ``query`` / ``pnl``."""

    underlying: str
    built_at: datetime
    spot0: float
    spots: np.ndarray                           # (n_spot,)
    columns: Tuple[GridColumn, ...]
    theta_gap_seconds: np.ndarray               # (n_col,), NaN where theta has no next instant
    positions: Tuple[PositionGrid, ...]
    uncovered: Tuple[UncoveredPosition, ...]
    provenance: Mapping[str, Any]
    build_seconds: float = 0.0
    measures: Tuple[str, ...] = MEASURES
    realized: Tuple[RealizedPnl, ...] = ()
    updated_at: Optional[datetime] = None

    def total(self, states: Optional[Mapping[str, str]] = None,
              arrears: Optional[Mapping[str, int]] = None) -> np.ndarray:
        """``(n_measure, n_col, n_spot)`` position-order sum of ``quantity x value`` (spec D10)."""
        from quantark.execution.scenario_grid.aggregate import total

        return total(self, states=states, arrears=arrears)

    def query(self, spot: float, timestamp: datetime, *, side: Optional[Any] = None,
              states: Optional[Mapping[str, str]] = None,
              arrears: Optional[Mapping[str, int]] = None) -> GridExposure:
        """The underlying's exposure at ``(spot, timestamp)`` by lookup (spec D12)."""
        from quantark.execution.scenario_grid.query import query

        return query(self, spot, timestamp, side=side, states=states, arrears=arrears)

    def pnl(self, spot: float, timestamp: datetime, *, side: Optional[Any] = None,
            states: Optional[Mapping[str, str]] = None,
            arrears: Optional[Mapping[str, int]] = None) -> GridPnl:
        """P&L at the default states: each position since its current size entered the book, plus what closed
        positions banked (see ``query.pnl``; a never-updated grid gives the change against (spot0, built_at))."""
        from quantark.execution.scenario_grid.query import pnl

        return pnl(self, spot, timestamp, side=side, states=states, arrears=arrears)


@dataclass(frozen=True, eq=False)
class ScenarioGridBook:
    """The grids of a portfolio, one per underlying."""

    grids: Mapping[str, UnderlyingScenarioGrid]
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __getitem__(self, underlying: str) -> UnderlyingScenarioGrid:
        try:
            return self.grids[underlying]
        except KeyError:
            raise ValidationError(f"no scenario grid for underlying {underlying!r}; "
                                  f"available: {sorted(self.grids)}") from None

    def __iter__(self):
        return iter(self.grids)

    def __len__(self) -> int:
        return len(self.grids)

    @property
    def underlyings(self) -> Tuple[str, ...]:
        return tuple(self.grids)

    def save(self, path) -> Any:
        """Write the book to one ``.npz`` artifact (spec D13)."""
        from quantark.execution.scenario_grid.artifact import save_scenario_grid

        return save_scenario_grid(self, path)
