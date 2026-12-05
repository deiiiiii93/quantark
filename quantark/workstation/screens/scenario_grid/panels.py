"""The HEATMAP, GATE and PROVENANCE views of one underlying: the static report's drawing, as standalone documents.

Each panel is a complete HTML document the page shows in an ``<iframe>``, so the page never parses server HTML into
its own DOM. The drawing comes from ``quantark.execution.scenario_grid.report``'s helpers by import; the report is
not edited, so its own output cannot change. Panels carry no script: the theme is set on ``<html>`` by the server,
and the heatmaps are static (the report's hover script needs the report's own chrome).
"""
from __future__ import annotations

import math

import numpy as np

from quantark.execution.scenario_grid import report as _report
from quantark.util.exceptions import ValidationError

__all__ = ["PANELS", "THEMES", "render_panel"]

PANELS = ("heatmap", "gate", "provenance")
THEMES = ("dark", "light")

_PANEL_CSS = "body{padding:10px 16px 24px}.blk{margin:0 0 18px}"


def _heatmap(grid) -> str:
    total = np.asarray(grid.total(), dtype=float)
    stamps = _report._column_labels(grid.columns)
    return _report.HATCH_DEFS + "".join(_report._measure_block("u0", m, measure, grid, total, stamps)
                                        for m, measure in enumerate(grid.measures))


def _gate(grid) -> str:
    rows, classes, reasons = _report._gate_rows(grid)
    if rows:
        gate = _report._table(["ID", "PRODUCT", "DESK → MAP ENGINE", "QTY", "MESH", "GATE", "COMPARED", "SKIPPED",
                               "MAX |dPV| BP", "MAX |dΔ|", "FAILS AT", "SHARED MESH FAILED"], rows, row_class=classes)
    else:
        gate = '<p class="note">No covered positions.</p>'
    if reasons:
        gate += f'<details><summary>Skip reasons</summary><ul class="points dim">{"".join(reasons)}</ul></details>'
    uncovered = list(grid.uncovered)
    if uncovered:
        unc = _report._table(["ID", "PRODUCT", "REASON"],
                             [[_report._esc(u.position_id), _report._esc(u.product_type), _report._esc(u.reason)]
                              for u in uncovered], text=True)
    else:
        unc = '<p class="note">Every position is covered.</p>'
    legs = [p for p in grid.positions if p.legs_excluded]
    if legs:
        unc += (_report._sub("LEGS EXCLUDED")
                + '<p class="note">These positions carry cash legs the grid excludes: their totals are the product '
                  'claim only.</p>'
                + _report._table(["ID", "PRODUCT"], [[_report._esc(p.position_id), _report._esc(p.product_type)]
                                                     for p in legs], text=True))
    return (f'<div class="blk">{_report._sub("GATE · AGAINST THE INTRADAY PDE ROUTE")}{gate}</div>'
            f'<div class="blk">{_report._sub("UNCOVERED POSITIONS")}{unc}</div>')


def _provenance(grid) -> str:
    gaps = sorted({float(g) for g in np.asarray(grid.theta_gap_seconds, dtype=float) if math.isfinite(g)})
    gap_text = (f"{_report._num(gaps[0], 0)} s to {_report._num(gaps[-1], 0)} s" if gaps
                else "no column has a next instant")
    units = ('<dl class="spec">' + "".join(f"<dt>{_report._esc(k)}</dt><dd>{_report._esc(v)}</dd>"
                                           for k, v in _report.UNITS)
             + f"<dt>theta gap</dt><dd>{_report._esc(gap_text)} between a column and the next instant.</dd></dl>")
    return (f'<div class="blk">{_report._sub("PROVENANCE · VALIDITY")}{units}'
            f'{_report._sub("GRID PROVENANCE")}{_report._provenance(grid.provenance)}</div>')


_BODIES = {"heatmap": _heatmap, "gate": _gate, "provenance": _provenance}


def render_panel(grid, view: str, theme: str = "dark") -> str:
    """One underlying's ``view`` (``heatmap`` | ``gate`` | ``provenance``) as a standalone document in ``theme``.

    Every interpolated value is escaped by the report's helpers (attributes included).

    Raises:
        ValidationError: an unknown view or theme.
    """
    if view not in PANELS:
        raise ValidationError(f"panel must be one of {list(PANELS)}, got {view!r}")
    if theme not in THEMES:
        raise ValidationError(f"theme must be one of {list(THEMES)}, got {theme!r}")
    title = f"{_report._esc(grid.underlying)} · {view.upper()}"
    return ('<!doctype html>\n'
            f'<html lang="en" data-theme="{theme}"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>'
            f'<style>{_report.CSS}{_report._heat_css()}{_PANEL_CSS}</style></head>'
            f'<body>{_BODIES[view](grid)}</body></html>\n')
