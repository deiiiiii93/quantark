"""Scenario grid: precomputed (S, t) exposure maps per underlying.

A grid is built once (``build_scenario_grid``: one backward PDE solve per
position per vol level on the intraday trading clock, gated against the
intraday PDE route) and then queried by lookup with no solve. The containers
and the query path import numpy only, so a saved artifact loads without any
engine; the builder and the report are imported on first use.
"""
from quantark.execution.scenario_grid.contracts import (
    MEASURES,
    SCHEMA_VERSION,
    STATES,
    ColumnSide,
    GateRecord,
    GateSample,
    GridColumn,
    GridExposure,
    GridGate,
    GridPnl,
    PositionGrid,
    RealizedPnl,
    ScenarioGridBook,
    ScenarioGridSpec,
    UncoveredPosition,
    UnderlyingScenarioGrid,
)
from quantark.execution.scenario_grid.pending import PendingUpdate, read_pending
from quantark.execution.scenario_grid.update import UnderlyingUpdate, UpdateProgress, UpdateReport

__all__ = [
    "MEASURES", "SCHEMA_VERSION", "STATES", "ColumnSide", "GateRecord", "GateSample", "GridColumn", "GridExposure",
    "GridGate", "GridPnl", "PositionGrid", "RealizedPnl", "ScenarioGridBook", "ScenarioGridSpec", "UncoveredPosition",
    "PendingUpdate", "UnderlyingScenarioGrid", "UnderlyingUpdate", "UpdateProgress", "UpdateReport",
    "build_scenario_grid", "load_scenario_grid", "read_pending", "render_scenario_grid_report", "update_scenario_grid",
    "update_scenario_grid_file",
]


def build_scenario_grid(portfolio, spec, *, underlyings=None):
    """Build the scenario grids of ``portfolio`` (see ``scenario_grid.builder``)."""
    from quantark.execution.scenario_grid.builder import build_scenario_grid as _build

    return _build(portfolio, spec, underlyings=underlyings)


def load_scenario_grid(path):
    """Load a saved ``ScenarioGridBook`` (see ``scenario_grid.artifact``)."""
    from quantark.execution.scenario_grid.artifact import load_scenario_grid as _load

    return _load(path)


def render_scenario_grid_report(book, path):
    """Write the HTML heatmap report of ``book`` (see ``scenario_grid.report``)."""
    from quantark.execution.scenario_grid.report import render_scenario_grid_report as _render

    return _render(book, path)


def update_scenario_grid(book, portfolio, spec, *, at, spots, underlyings=None, progress=None):
    """Patch a saved book to today's portfolio without rebuilding unchanged positions (see ``scenario_grid.update``)."""
    from quantark.execution.scenario_grid.update import update_scenario_grid as _update

    return _update(book, portfolio, spec, at=at, spots=spots, underlyings=underlyings, progress=progress)


def update_scenario_grid_file(path, portfolio, spec, *, at, spots, underlyings=None, label=None, heartbeat=5.0):
    """Update the grid saved at ``path`` in place, with a pending marker while it solves (see
    ``scenario_grid.update`` and ``scenario_grid.pending``)."""
    from quantark.execution.scenario_grid.update import update_scenario_grid_file as _update_file

    return _update_file(path, portfolio, spec, at=at, spots=spots, underlyings=underlyings, label=label,
                        heartbeat=heartbeat)
