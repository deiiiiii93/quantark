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
    ScenarioGridBook,
    ScenarioGridSpec,
    UncoveredPosition,
    UnderlyingScenarioGrid,
)

__all__ = [
    "MEASURES", "SCHEMA_VERSION", "STATES", "ColumnSide", "GateRecord", "GateSample", "GridColumn", "GridExposure",
    "GridGate", "GridPnl", "PositionGrid", "ScenarioGridBook", "ScenarioGridSpec", "UncoveredPosition",
    "UnderlyingScenarioGrid", "build_scenario_grid", "load_scenario_grid", "render_scenario_grid_report",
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
