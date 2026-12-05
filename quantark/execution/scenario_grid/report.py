"""Scenario-grid HTML report (spec D14, A11): one self-contained page in the Bloomberg x Swiss UI language.

``render_scenario_grid_report(book, path)`` writes inline CSS, inline JS and inline SVG only (no external fonts,
scripts or images). Per underlying: a summary strip, one diverging heatmap plus a table per measure (the TOTAL at the
default states), an in-page (S, t) lookup, the gate table, the uncovered list and the provenance panel. The in-page
lookup applies the rule of ``query.py`` to the embedded totals and is display-only: ``grid.query`` is the authority.
The output is deterministic (no render timestamp, no random ids) so two renders of one book diff clean.

This module imports numpy, the standard library, the scenario-grid containers and the exceptions only.
"""
from __future__ import annotations

import html as _html
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, List, Mapping, Sequence

import numpy as np

from quantark.execution.scenario_grid.contracts import MEASURES, SCHEMA_VERSION, ColumnSide
from quantark.util.exceptions import ValidationError

__all__ = ["render_scenario_grid_report"]

MINUS = "−"
LEVELS = 20                       # colour steps on each side of zero
SATURATION_PERCENTILE = 98.0
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

MEASURE_TITLE = {"pv": "PV", "delta": "Δ DELTA", "gamma": "Γ GAMMA", "theta": "Θ THETA", "vega": "VEGA"}
MEASURE_NOTE = {
    "pv": "contingent claim value at the column instant; an after column includes cash fixed at that instant",
    "delta": "per unit spot",
    "gamma": "per unit spot squared",
    "theta": "raw value change at the same spot to the next later instant, not per day; hatched = no value",
    "vega": "central, per +1 vol point; NOT the desk one-sided vega",
}
UNITS = (
    ("Totals", "Quantity times the per-contract value, summed over the covered positions in position order, at each "
               "position's default state. A lookup in this page is display-only; Python grid.query is the authority."),
    ("pv", "Contingent claim value AT the column instant (not discounted to the build instant). An after column "
           "includes cash fixed at that same instant; cash fixed earlier and the build instant's pending receivables "
           "and paid cash are in no column."),
    ("delta / gamma", "Delta per unit spot; gamma per unit spot squared. delta_cash = delta x S; "
                      "gamma_cash_1pct = gamma x S^2 / 100."),
    ("theta", "Raw value change at the same spot to the next later instant on the frozen market, in currency per the "
              "theta gap of the column (see below). NaN at a position's own event instants, on its last live column "
              "and on the last instant of the axis."),
    ("vega", "Central, per +1 vol point: (V(+b) - V(-b)) / (2 b) x 0.01. This is NOT the desk one-sided raw vega."),
    ("Lookup rule", "Linear in ln S between spot nodes; linear in calendar time from an instant's after column to the "
                    "next instant's before column, never across a fixing; no extrapolation; exact at a node."),
)


# ---------------------------------------------------------------------------
# Formatting: true minus, never a negative zero, undefined as an en dash
# ---------------------------------------------------------------------------


def _esc(value: Any) -> str:
    return _html.escape(str(value))


def _fix(text: str) -> str:
    return text.replace("-", MINUS)


def _ok(value: Any) -> bool:
    return (isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _num(value: Any, decimals: int = 2) -> str:
    if not _ok(value):
        return "–"
    return _fix(f"{round(float(value), decimals) + 0.0:,.{decimals}f}")


def _sci(value: Any) -> str:
    return "–" if not _ok(value) else ("0" if float(value) == 0.0 else _fix(f"{float(value):.2e}"))


def _g(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".")


def _decimals(scale: float) -> int:
    """Four significant digits at the colour saturation point."""
    if not _ok(scale) or scale <= 0.0:
        return 2
    return int(min(6, max(0, 3 - math.floor(math.log10(scale)))))


def _spot_text(spot: float) -> str:
    return _num(spot, 2 if abs(spot) >= 10.0 else 4)


def _stamp(ts: datetime) -> str:
    offset = ts.utcoffset() or timedelta(0)
    minutes = int(offset.total_seconds() // 60)
    zone = f"{'+' if minutes >= 0 else MINUS}{abs(minutes) // 60:02d}:{abs(minutes) % 60:02d}"
    text = ts.strftime("%Y-%m-%d %H:%M" + (":%S" if ts.second else ""))
    return f"{text} {zone}"


def _epoch_ms(ts: datetime) -> int:
    return int((ts.astimezone(timezone.utc) - _EPOCH) // timedelta(milliseconds=1))


def _clean(array: np.ndarray) -> list:
    """Nested lists with every non-finite value as ``None`` (valid JSON)."""
    obj = np.asarray(array, dtype=float).astype(object)
    obj[~np.isfinite(np.asarray(array, dtype=float))] = None
    return obj.tolist()


def _json_script(uid: str, payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    text = text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return f'<script type="application/json" id="data-{uid}">{text}</script>'


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]], *, text: bool = False, row_class: Sequence[str] = ()) -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = []
    for n, row in enumerate(rows):
        cls = f' class="{row_class[n]}"' if n < len(row_class) and row_class[n] else ""
        body.append(f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>")
    cls = ' class="text"' if text else ""
    return f'<div class="scroll"><table{cls}><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _sub(text: str) -> str:
    return f'<h3 class="sub">{_esc(text)}</h3>'


def _scalar(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return str(value).lower() if isinstance(value, bool) else "null"
    if isinstance(value, (float, np.floating)):
        return "NaN" if math.isnan(float(value)) else _fix(repr(float(value)))
    return str(value)


def _provenance(value: Any) -> str:
    """Nested mappings and lists as readable definition lists."""
    if isinstance(value, Mapping):
        if not value:
            return '<span class="dim">empty</span>'
        return ('<dl class="spec">' + "".join(f"<dt>{_esc(k)}</dt><dd>{_provenance(v)}</dd>" for k, v in value.items())
                + "</dl>")
    if isinstance(value, (list, tuple, np.ndarray)):
        items = list(value.tolist() if isinstance(value, np.ndarray) else value)
        if not items:
            return '<span class="dim">empty</span>'
        if all(not isinstance(x, (Mapping, list, tuple, np.ndarray)) for x in items):
            return _esc(", ".join(_scalar(x) for x in items))
        return '<ul class="points">' + "".join(f"<li>{_provenance(x)}</li>" for x in items) + "</ul>"
    return _esc(_scalar(value))


def _finite_max(values) -> Any:
    finite = [float(v) for v in values if _ok(v)]
    return max(finite) if finite else None


# ---------------------------------------------------------------------------
# Heatmap
# ---------------------------------------------------------------------------


def _heat_class(value: float, sat: float) -> str:
    if not math.isfinite(value):
        return "nv"
    if sat <= 0.0:
        return "z"
    level = min(LEVELS, int(round(abs(value) / sat * LEVELS)))
    return "z" if level == 0 else f"{'p' if value > 0 else 'n'}{level}"


def _legend(vmin: float, vmax: float, sat: float, decimals: int, n_nan: int) -> str:
    swatches = "".join(f'<i class="sw n{k}"></i>' for k in range(LEVELS, 0, -1)) + '<i class="sw z"></i>' \
        + "".join(f'<i class="sw p{k}"></i>' for k in range(1, LEVELS + 1))
    parts = [f'<span>MIN <b>{_num(vmin, decimals)}</b></span>', f'<span class="strip">{swatches}</span>',
             f'<span>MAX <b>{_num(vmax, decimals)}</b></span>', "<span>ZERO at the centre</span>",
             f"<span>saturates at ±{_num(sat, decimals)} (98th percentile of |value|)</span>"]
    if n_nan:
        parts.append(f'<span><i class="sw nv"></i> no value (NaN) · {n_nan:,} cells</span>')
    return '<div class="hlegend">' + "".join(parts) + "</div>"


def _column_labels(columns) -> List[str]:
    return [_stamp(c.timestamp) for c in columns]


def _heatmap(uid: str, name: str, values: np.ndarray, grid, stamps: List[str], sat: float, decimals: int) -> str:
    n_col, n_spot = values.shape[0], values.shape[1]
    spots = np.asarray(grid.spots, dtype=float)
    cw = max(3.0, min(14.0, 880.0 / max(n_col, 1)))
    rh = max(3.0, min(9.0, 440.0 / max(n_spot, 1)))
    left, top, right, bottom = 64.0, 14.0, 70.0, 52.0
    width, height = left + n_col * cw + right, top + n_spot * rh + bottom
    base = top + n_spot * rh
    body: List[str] = []
    for k in range(n_col):
        x = left + k * cw
        column, side = grid.columns[k], grid.columns[k].side.value
        for r in range(n_spot):
            i = n_spot - 1 - r
            value = float(values[k, i])
            shown = _num(value, decimals) if math.isfinite(value) else "no value"
            tip = f"{stamps[k]} · {side} · S {_spot_text(spots[i])} · {name} {shown}"
            body.append(f'<rect class="{_heat_class(value, sat)}" x="{_g(x)}" y="{_g(top + r * rh)}" '
                        f'width="{_g(cw)}" height="{_g(rh)}"><title>{_esc(tip)}</title></rect>')
    # separators: a before/after pair of one instant, and the day changes
    for k in range(1, n_col):
        x = left + k * cw
        a, b = grid.columns[k - 1].timestamp, grid.columns[k].timestamp
        if a == b:
            body.append(f'<line class="sep" x1="{_g(x)}" x2="{_g(x)}" y1="{_g(top)}" y2="{_g(base)}"/>')
        elif a.date() != b.date():
            body.append(f'<line class="day" x1="{_g(x)}" x2="{_g(x)}" y1="{_g(top)}" y2="{_g(base + 22)}"/>')
    # spot0 marker at its (log-interpolated) row
    if n_spot and spots[0] <= grid.spot0 <= spots[-1]:
        j = int(np.searchsorted(spots, grid.spot0, side="right")) - 1
        frac = 0.0 if spots[j] == grid.spot0 or j == n_spot - 1 else \
            math.log(grid.spot0 / spots[j]) / math.log(spots[j + 1] / spots[j])
        y = top + (n_spot - 1 - (j + frac) + 0.5) * rh
        body.append(f'<line class="spot0" x1="{_g(left)}" x2="{_g(left + n_col * cw)}" y1="{_g(y)}" y2="{_g(y)}"/>'
                    f'<text class="dlab" x="{_g(left + n_col * cw + 6)}" y="{_g(y + 3.5)}">S0 {_spot_text(grid.spot0)}</text>')
    # axes: spot ticks left, local time ticks and dates below
    step_i = max(1, int(math.ceil(n_spot / 10.0)))
    for i in range(0, n_spot, step_i):
        y = top + (n_spot - 1 - i + 0.5) * rh
        body.append(f'<text class="tick" x="{_g(left - 6)}" y="{_g(y + 3.5)}" text-anchor="end">{_spot_text(spots[i])}</text>')
    step_k = max(1, int(math.ceil(38.0 / cw)))
    last_date = None
    for k in range(n_col):
        ts = grid.columns[k].timestamp
        x = left + (k + 0.5) * cw
        if k % step_k == 0:
            body.append(f'<text class="tick" x="{_g(x)}" y="{_g(base + 14)}" text-anchor="middle">{ts.strftime("%H:%M")}</text>')
        if ts.date() != last_date:
            last_date = ts.date()
            body.append(f'<text class="axlab" x="{_g(left + k * cw + 3)}" y="{_g(base + 34)}">{ts.strftime("%m-%d")}</text>')
    body.append(f'<text class="axlab" x="6" y="{_g(top - 3)}">SPOT</text>')
    return (f'<svg class="chart heat" viewBox="0 0 {_g(width)} {_g(height)}" role="img" '
            f'aria-label="{_esc(name)} heatmap, spot against time">' + "".join(body) + "</svg>")


def _value_table(values: np.ndarray, grid, decimals: int, stamps: List[str]) -> str:
    spots = np.asarray(grid.spots, dtype=float)
    n_col, n_spot = values.shape[0], values.shape[1]
    heads = ["SPOT"]
    for k in range(n_col):
        side = grid.columns[k].side
        mark = "" if side is ColumnSide.AT else " B" if side is ColumnSide.BEFORE else " A"
        ts = grid.columns[k].timestamp
        heads.append(f'{ts.strftime("%m-%d")}<br>{ts.strftime("%H:%M")}{mark}')
    rows, classes = [], []
    for i in range(n_spot - 1, -1, -1):
        rows.append([_spot_text(spots[i])] + [
            _num(values[k, i], decimals) if math.isfinite(values[k, i]) else '<span class="dim">–</span>'
            for k in range(n_col)])
        classes.append("s0" if spots[i] == grid.spot0 else "")
    return _table(heads, rows, row_class=classes)


def _measure_block(uid: str, m: int, measure: str, grid, total: np.ndarray, stamps: List[str]) -> str:
    values = np.asarray(total[m], dtype=float)                                  # (n_col, n_spot)
    finite = np.abs(values[np.isfinite(values)])
    sat = float(np.percentile(finite, SATURATION_PERCENTILE)) if finite.size else 0.0
    decimals = _decimals(sat)
    n_nan = int((~np.isfinite(values)).sum())
    vmin = float(values[np.isfinite(values)].min()) if finite.size else float("nan")
    vmax = float(values[np.isfinite(values)].max()) if finite.size else float("nan")
    title = MEASURE_TITLE.get(measure, measure.upper())
    note = MEASURE_NOTE.get(measure, "")
    chart = _heatmap(uid, title, values, grid, stamps, sat, decimals)
    legend = _legend(vmin, vmax, sat, decimals, n_nan)
    table = ('<details><summary>Table of the same numbers · spots as rows, columns as columns</summary>'
             + _value_table(values, grid, decimals, stamps) + "</details>")
    return (f'<div class="blk" id="{uid}-{_esc(measure)}" data-nav data-u="{uid}">{_sub(title + " · TOTAL, DEFAULT STATES")}'
            f'<p class="note">{_esc(note)}</p>{legend}<figure>{chart}</figure>{table}</div>')


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------


def _offset_label(offset: timedelta) -> str:
    minutes = int(offset.total_seconds() // 60)
    return f"UTC{'+' if minutes >= 0 else MINUS}{abs(minutes) // 60:02d}:{abs(minutes) % 60:02d}"


def _local(ts: datetime, offset: timedelta) -> str:
    local = ts.astimezone(timezone.utc) + offset
    millis = local.microsecond // 1000          # the page's axis is in whole milliseconds (``_epoch_ms``)
    return local.strftime("%Y-%m-%dT%H:%M:%S") + (f".{millis:03d}" if millis else "")


def _lookup_block(uid: str, grid) -> str:
    offset = grid.built_at.utcoffset() or timedelta(0)
    seen, options = set(), []
    for column in grid.columns:
        key = _epoch_ms(column.timestamp)
        if key in seen:
            continue
        seen.add(key)
        options.append(f'<option value="{_local(column.timestamp, offset)}">{_esc(_stamp(column.timestamp))}</option>')
    return (
        f'<div class="blk lookup" id="{uid}-lookup" data-grid="{uid}" data-nav data-u="{uid}">{_sub("LOOKUP · (S, t)")}'
        '<p class="note">Display only: this box interpolates the embedded totals with the rule of the Python lookup '
        "(linear in ln S, linear in calendar time from an after column to the next before column, no extrapolation); "
        "Python grid.query is the authority. Totals are at the default states.</p>"
        '<div class="lk-form">'
        f'<label>SPOT<input type="number" step="any" class="lk-spot" value="{_esc(repr(float(grid.spot0)))}"></label>'
        f'<label>TIME · {_offset_label(offset)}<input type="datetime-local" step="0.001" class="lk-time" '
        f'value="{_local(grid.built_at, offset)}"></label>'
        f'<label>INSTANT<select class="lk-inst">{"".join(options)}</select></label>'
        '<label>SIDE<select class="lk-side"><option value="">default (before)</option>'
        '<option value="before">before</option><option value="after">after</option></select></label></div>'
        '<div class="lk-out" aria-live="polite"></div></div>')


# ---------------------------------------------------------------------------
# Per-underlying sections
# ---------------------------------------------------------------------------


def _kpi(value: str, label: str) -> str:
    return f'<div class="kpi"><div class="kv">{value}</div><div class="kl">{_esc(label)}</div></div>'


def _gate_rows(grid):
    rows, classes, reasons = [], [], []
    for p in grid.positions:
        record = p.gate
        pv_gap = _finite_max(s.pv_gap_bp for s in record.samples)
        delta_gap = _finite_max(s.delta_gap for s in record.samples)
        status = ('<span class="dn">FAILED</span>' if not record.passed else "PASSED")
        fails_at = sorted({s.timestamp for s in record.samples if not s.passed})
        engines = p.map_engine if p.desk_engine in ("", p.map_engine) else f"{p.desk_engine} → {p.map_engine}"
        rows.append([_esc(p.position_id), _esc(p.product_type), _esc(engines), _num(p.quantity, 4), _esc(p.mesh),
                     status, str(len(record.samples)), str(record.skipped), _num(pv_gap, 4), _sci(delta_gap),
                     _esc(", ".join(t.isoformat(timespec="minutes") for t in fails_at)) or "—",
                     "yes" if record.shared_mesh_failed else "no"])
        classes.append("" if record.passed else "fail")
        if record.shared_mesh_note:
            reasons.append(f"<li><b>{_esc(p.position_id)}</b> · {_esc(record.shared_mesh_note)}</li>")
        for reason in record.skip_reasons:
            reasons.append(f"<li><b>{_esc(p.position_id)}</b> · {_esc(reason)}</li>")
    return rows, classes, reasons


def _underlying(n: int, name: str, grid) -> str:
    uid = f"u{n}"
    total = np.asarray(grid.total(), dtype=float)
    stamps = _column_labels(grid.columns)
    failed = [p.position_id for p in grid.positions if not p.gate.passed]
    legs = [p.position_id for p in grid.positions if p.legs_excluded]
    uncovered = list(grid.uncovered)
    partial = bool(failed or legs or uncovered)
    badge = ('<span class="badge partial">PARTIAL</span>' if partial else '<span class="badge">COMPLETE</span>')
    kpis = "".join((
        _kpi(_esc(grid.built_at.isoformat()), "Built at"), _kpi(_spot_text(grid.spot0), "Spot0"),
        _kpi(f"{len(grid.positions)} / {len(uncovered)}", "Covered / uncovered"),
        _kpi(str(len(failed)), "Gate failed"), _kpi(str(len(legs)), "Legs excluded"), _kpi(badge, "Totals"),
        _kpi(_num(grid.build_seconds, 2) + "<small>s</small>", "Build"),
        _kpi(f"{len(grid.columns)} × {len(grid.spots)}", "Columns × spots")))
    summary = (f'<div class="blk" id="{uid}-summary" data-nav data-u="{uid}"><div class="kpis">{kpis}</div></div>')
    blocks = [summary, _lookup_block(uid, grid)]
    blocks += [_measure_block(uid, m, measure, grid, total, stamps) for m, measure in enumerate(grid.measures)]
    rows, classes, reasons = _gate_rows(grid)
    gate = _table(["ID", "PRODUCT", "DESK → MAP ENGINE", "QTY", "MESH", "GATE", "COMPARED", "SKIPPED",
                   "MAX |dPV| BP", "MAX |dΔ|", "FAILS AT", "SHARED MESH FAILED"], rows, row_class=classes) if rows else '<p class="note">No covered positions.</p>'
    if reasons:
        gate += f'<details><summary>Skip reasons</summary><ul class="points dim">{"".join(reasons)}</ul></details>'
    blocks.append(f'<div class="blk" id="{uid}-gate" data-nav data-u="{uid}">{_sub("GATE · AGAINST THE INTRADAY PDE ROUTE")}{gate}</div>')
    unc = (_table(["ID", "PRODUCT", "REASON"], [[_esc(u.position_id), _esc(u.product_type), _esc(u.reason)] for u in uncovered],
                  text=True) if uncovered else '<p class="note">Every position is covered.</p>')
    if legs:
        unc += (_sub("LEGS EXCLUDED") + '<p class="note">These positions carry cash legs the grid excludes: their totals '
                'are the product claim only.</p>'
                + _table(["ID", "PRODUCT"], [[_esc(p.position_id), _esc(p.product_type)] for p in grid.positions
                                             if p.legs_excluded], text=True))
    blocks.append(f'<div class="blk" id="{uid}-uncovered" data-nav data-u="{uid}">{_sub("UNCOVERED POSITIONS")}{unc}</div>')
    gaps = sorted({float(g) for g in np.asarray(grid.theta_gap_seconds, dtype=float) if math.isfinite(g)})
    gap_text = (f"{_num(gaps[0], 0)} s to {_num(gaps[-1], 0)} s" if gaps else "no column has a next instant")
    units = ('<dl class="spec">' + "".join(f"<dt>{_esc(k)}</dt><dd>{_esc(v)}</dd>" for k, v in UNITS)
             + f"<dt>theta gap</dt><dd>{_esc(gap_text)} between a column and the next instant.</dd></dl>")
    prov = (f'<div class="blk" id="{uid}-provenance" data-nav data-u="{uid}">{_sub("PROVENANCE · VALIDITY")}{units}'
            f'{_sub("GRID PROVENANCE")}{_provenance(grid.provenance)}</div>')
    blocks.append(prov)
    data = {
        "underlying": name, "spot0": float(grid.spot0), "offset_ms": int((grid.built_at.utcoffset() or timedelta(0))
                                                                         .total_seconds() * 1000),
        "offset_label": _offset_label(grid.built_at.utcoffset() or timedelta(0)),
        "measures": list(grid.measures),
        "decimals": [_decimals(float(np.percentile(np.abs(total[m][np.isfinite(total[m])]), SATURATION_PERCENTILE))
                               if np.isfinite(total[m]).any() else 0.0) for m in range(total.shape[0])],
        "spots": np.asarray(grid.spots, dtype=float).tolist(),
        "columns": [{"ms": _epoch_ms(c.timestamp), "side": c.side.value} for c in grid.columns],
        "theta_gap_seconds": _clean(np.asarray(grid.theta_gap_seconds, dtype=float)),
        "levels": _levels(grid),
        "theta_dead": _theta_dead(grid),
        "flags": {"gate_failed": failed, "uncovered": [u.position_id for u in uncovered], "legs_excluded": legs},
        "total": _clean(total),
    }
    head = (f'<div class="rail"><div class="numeral">{n + 1:02d}</div><div class="code">UNDERLYING</div>'
            f'<h2>{_esc(name)}</h2></div>')
    return (f'<section id="{uid}" data-nav data-u="{uid}">{head}<div class="body">{"".join(blocks)}</div></section>'
            + _json_script(uid, data))


def _theta_dead(grid) -> list:
    """Per column: True when a position is on its last live instant there, so the total has no theta to the next
    instant (the rule ``query`` applies between two instants)."""
    columns = grid.columns
    out = []
    for k, column in enumerate(columns):
        later = next((n for n in range(k + 1, len(columns)) if columns[n].timestamp != column.timestamp), None)
        out.append(bool(later is not None and any(bool(p.live[k]) and not bool(p.live[later]) for p in grid.positions)))
    return out


def _levels(grid) -> dict:
    found: dict = {}
    for p in grid.positions:
        for k, values in p.event_levels.items():
            found.setdefault(int(k), set()).update(float(v) for v in values)
    return {str(k): sorted(v) for k, v in sorted(found.items())}


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def _heat_css() -> str:
    rules = []
    for k in range(1, LEVELS + 1):
        pct = int(round(100.0 * k / LEVELS))
        for letter, token in (("p", "up"), ("n", "dn")):
            mix = f"color-mix(in srgb,var(--{token}) {pct}%,var(--panel))"
            rules.append(f".chart .{letter}{k}{{fill:{mix}}}.sw.{letter}{k}{{background:{mix}}}")
    return "\n".join(rules)


CSS = """
:root{
  --bg:#000;--panel:#0b0b0b;--line:#262626;--hair:#1a1a1a;--row:#141414;
  --ink:#e8e6df;--ink-2:#a3a199;--ink-3:#6f6d66;
  --amber:#ffa028;--amber-dim:#b37018;
  --up:#3ecf6e;--dn:#ff5a4f;
  --s1:#d07a00;--s2:#2b95cf;--s3:#e0569b;
  color-scheme:dark}
@media (prefers-color-scheme: light){:root:not([data-theme="dark"]){
  --bg:#f4f2ec;--panel:#ebe8e0;--line:#cbc7bb;--hair:#dedad0;--row:#e8e4da;
  --ink:#111110;--ink-2:#46443e;--ink-3:#77746b;
  --amber:#b35a00;--amber-dim:#9a5b10;
  --up:#13803a;--dn:#c42b20;
  --s1:#c46a00;--s2:#1f7fc0;--s3:#d0457f;
  color-scheme:light}}
:root[data-theme="light"]{
  --bg:#f4f2ec;--panel:#ebe8e0;--line:#cbc7bb;--hair:#dedad0;--row:#e8e4da;
  --ink:#111110;--ink-2:#46443e;--ink-3:#77746b;
  --amber:#b35a00;--amber-dim:#9a5b10;
  --up:#13803a;--dn:#c42b20;
  --s1:#c46a00;--s2:#1f7fc0;--s3:#d0457f;
  color-scheme:light}
:root{
  --bar:#000;--bar-2:#0d0d0d;--bar-line:#2a2a2a;--bar-ink:#e8e6df;--bar-ink-2:#a3a199;--bar-ink-3:#77756e;
  --bar-amber:#ffa028;--top-h:64px;
  --sans:"Helvetica Neue",Helvetica,Inter,Arial,sans-serif;
  --mono:"SF Mono","JetBrains Mono","IBM Plex Mono",Menlo,Consolas,monospace}
*{box-sizing:border-box}
html{background:var(--bg);scroll-padding-top:76px}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 var(--sans);-webkit-font-smoothing:antialiased}
a{color:inherit;text-decoration:none}
b{font-weight:600}

.top{position:sticky;top:0;z-index:5;background:var(--bar)}
.fbar{display:flex;flex-wrap:wrap;align-items:stretch;background:var(--bar);border-bottom:1px solid var(--bar-amber);
  font:12px/1 var(--mono);letter-spacing:.04em}
.fbar>span{padding:9px 12px;border-right:1px solid var(--bar-line);white-space:nowrap;display:flex;align-items:center}
.brand{color:#000;background:var(--bar-amber);font-weight:700}
.cmd{color:var(--bar-amber);font-weight:700}
.fld{color:var(--bar-ink-3)}.fld b{color:var(--bar-ink);font-weight:500;margin-left:6px}
.fld.date{margin-left:auto;color:var(--bar-ink-2)}
.theme{font:12px/1 var(--mono);letter-spacing:.06em;color:var(--bar-ink-2);background:transparent;border:0;padding:9px 14px;cursor:pointer}
.theme b{color:var(--bar-amber);font-weight:600}
.theme:hover{background:var(--bar-amber);color:#000}.theme:hover b{color:#000}
.theme:focus-visible,.menu a:focus-visible,.side a:focus-visible{outline:1px solid var(--bar-amber);outline-offset:-1px}
.menu{display:flex;flex-wrap:wrap;border-bottom:1px solid var(--bar-line);font:11px/1 var(--mono);letter-spacing:.06em;background:var(--bar-2)}
.menu a{padding:9px 14px;color:var(--bar-ink-2);border-right:1px solid var(--bar-line)}
.menu a b{color:var(--bar-amber);font-weight:500}
.menu a:hover,.menu a.on{background:var(--bar-amber);color:#000}.menu a:hover b,.menu a.on b{color:#000}

.layout{display:grid;grid-template-columns:200px minmax(0,1fr);align-items:start}
nav.side{position:sticky;top:var(--top-h);height:calc(100vh - var(--top-h));overflow-y:auto;background:var(--bar-2);
  border-right:1px solid var(--bar-line);font:11px/1.2 var(--mono);letter-spacing:.05em;padding-bottom:24px}
nav.side .grp{padding:12px 14px 6px;color:var(--bar-amber);text-transform:uppercase;letter-spacing:.12em;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
nav.side a{display:block;padding:6px 14px 6px 24px;color:var(--bar-ink-2);border-left:2px solid transparent;text-transform:uppercase}
nav.side a.top1{padding-left:14px}
nav.side a:hover{color:var(--bar-ink)}
nav.side a.on{color:#000;background:var(--bar-amber);border-left-color:var(--bar-amber)}

main{min-width:0;max-width:1320px;padding:0 32px 96px}
.hero{padding:56px 0 32px;border-bottom:1px solid var(--line)}
.kicker{font:11px/1.4 var(--mono);letter-spacing:.14em;color:var(--amber)}
.hero h1{margin:12px 0 0;font:700 clamp(26px,3.4vw,40px)/1.1 var(--sans);letter-spacing:-.025em}
.hero p{margin:18px 0 0;max-width:76ch;color:var(--ink-2);font-size:16px}
section{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));column-gap:24px;padding:48px 0;border-bottom:1px solid var(--line)}
.rail{grid-column:1/3}
.numeral{font:700 72px/0.85 var(--sans);letter-spacing:-.05em;color:var(--amber)}
.code{margin-top:16px;font:11px/1 var(--mono);letter-spacing:.16em;color:var(--ink-3)}
.rail h2{margin:8px 0 0;font:700 20px/1.2 var(--sans);letter-spacing:-.01em;word-break:break-word}
.body{grid-column:3/13;min-width:0}
h3.sub{margin:36px 0 8px;font:11px/1.3 var(--mono);letter-spacing:.16em;color:var(--amber);text-transform:uppercase;
  border-top:1px solid var(--line);padding-top:12px}
.blk:first-child h3.sub{margin-top:0}

.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border-bottom:1px solid var(--line)}
.kpi{padding:18px 16px 18px 0;border-top:1px solid var(--line);min-width:0}
.kv{font:600 clamp(16px,1.8vw,22px)/1.1 var(--mono);letter-spacing:-.02em;color:var(--ink);overflow-wrap:anywhere}
.kv small{font-size:11px;margin-left:4px;color:var(--ink-3);letter-spacing:.08em}
.kl{margin-top:8px;font:11px/1.4 var(--mono);letter-spacing:.06em;color:var(--ink-2);text-transform:uppercase}
.badge{display:inline-block;padding:3px 8px;border:1px solid var(--amber);color:var(--ink);font:600 13px/1.2 var(--mono);letter-spacing:.08em}
.badge.partial{background:var(--amber);color:#000}

dl.spec{display:grid;grid-template-columns:160px minmax(0,1fr);margin:0 0 16px;border-top:1px solid var(--line)}
dl.spec dt,dl.spec dd{margin:0;padding:8px 0;border-bottom:1px solid var(--hair)}
dl.spec dt{font:11px/1.6 var(--mono);letter-spacing:.1em;color:var(--amber);text-transform:uppercase;overflow-wrap:anywhere}
dl.spec dd{font:12.5px/1.5 var(--mono);color:var(--ink-2);overflow-wrap:anywhere}
dl.spec dl.spec{margin:0}

.scroll{overflow-x:auto;margin:10px 0}
table{border-collapse:collapse;width:100%;font:12.5px/1.3 var(--mono);font-variant-numeric:tabular-nums}
th{padding:8px 12px 8px 0;text-align:right;font-weight:500;font-size:10.5px;letter-spacing:.1em;text-transform:uppercase;
  color:var(--amber-dim);border-bottom:1px solid var(--amber-dim);white-space:nowrap;vertical-align:bottom}
td{padding:6px 12px 6px 0;text-align:right;border-bottom:1px solid var(--hair);white-space:nowrap}
th:first-child,td:first-child,table.text th,table.text td{text-align:left}
tbody tr:hover td{background:var(--row)}
tr.s0 td{background:var(--row);color:var(--amber);font-weight:600}
tr.fail td{color:var(--dn);border-bottom-color:var(--dn)}
.up{color:var(--up)}.dn{color:var(--dn);font-weight:600}.dim{color:var(--ink-3)}
.note{margin:6px 0 10px;font:11px/1.5 var(--mono);color:var(--ink-3);max-width:none}
details{margin:12px 0}
details summary{cursor:pointer;font:11px/1.4 var(--mono);letter-spacing:.1em;color:var(--ink-2);text-transform:uppercase}
details summary:hover{color:var(--amber)}
ul.points{padding:0;list-style:none;margin:0;max-width:90ch}
ul.points li{padding:8px 0 8px 18px;border-top:1px solid var(--hair);position:relative;font:12px/1.5 var(--mono)}
ul.points li::before{content:"";position:absolute;left:0;top:17px;width:8px;height:2px;background:var(--amber)}
ul.points.dim li{color:var(--ink-2)}

figure{margin:8px 0 0;padding:0}
.hlegend{display:flex;flex-wrap:wrap;align-items:center;gap:6px 18px;font:11px/1 var(--mono);color:var(--ink-2);margin:4px 0 8px}
.hlegend b{color:var(--ink);font-weight:600}
.strip{display:inline-flex;border:1px solid var(--line)}
.sw{display:inline-block;width:6px;height:12px}
.sw.z{background:var(--panel)}
.sw.nv,.hlegend>span>.sw.nv{width:16px;border:1px solid var(--ink-3);
  background:repeating-linear-gradient(45deg,var(--ink-3) 0 1px,transparent 1px 4px);vertical-align:middle}
svg.chart{width:100%;height:auto;display:block;overflow:visible}
.chart rect{shape-rendering:crispEdges}
.chart .z{fill:var(--panel)}
.chart .nv{fill:url(#nvhatch)}
.chart rect:hover{stroke:var(--ink);stroke-width:1}
.chart .spot0{stroke:var(--amber);stroke-width:1.5}
.chart .sep{stroke:var(--bg);stroke-width:1.5}
.chart .day{stroke:var(--ink-3);stroke-width:.5}
.chart .tick{font:10px var(--mono);fill:var(--ink-3)}
.chart .axlab{font:9.5px var(--mono);letter-spacing:.1em;fill:var(--ink-3)}
.chart .dlab{font:11px var(--mono);fill:var(--ink-2)}
.tip{position:fixed;z-index:10;pointer-events:none;padding:6px 9px;background:var(--panel);border:1px solid var(--amber);
  color:var(--ink);font:11.5px/1.3 var(--mono);white-space:nowrap;display:none}

.lk-form{display:flex;flex-wrap:wrap;gap:12px 20px;margin:8px 0 14px}
.lk-form label{display:flex;flex-direction:column;gap:5px;font:10.5px/1 var(--mono);letter-spacing:.1em;color:var(--amber-dim)}
.lk-form input,.lk-form select{font:12.5px/1.3 var(--mono);color:var(--ink);background:var(--panel);border:1px solid var(--line);
  padding:6px 8px;border-radius:0;font-variant-numeric:tabular-nums}
.lk-form input:focus,.lk-form select:focus{outline:1px solid var(--amber)}
.lk-out .msg{font:12.5px/1.5 var(--mono);color:var(--amber)}
footer{padding:24px 0;font:11px/1.5 var(--mono);color:var(--ink-3);letter-spacing:.04em}

@media (max-width:820px){
  .layout{grid-template-columns:minmax(0,1fr)}
  nav.side{display:none}
  main{padding:0 16px 64px}
  section{grid-template-columns:minmax(0,1fr)}
  .rail,.body{grid-column:1/-1}
  .rail{margin-bottom:20px}.numeral{font-size:48px}
  .kpis{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}
  dl.spec{grid-template-columns:minmax(0,1fr)}dl.spec dt{border-bottom:0;padding-bottom:0}
  .fld{display:none}
  .menu{flex-wrap:nowrap;overflow-x:auto;scrollbar-width:none}.menu a{white-space:nowrap}
}
""" + _heat_css()

THEME_INIT_JS = """<script>
try{const t=localStorage.getItem('qa-theme');if(t==='light'||t==='dark')document.documentElement.dataset.theme=t}catch(e){}
</script>"""

PAGE_JS = r"""<div class="tip" id="tip"></div><script>
(()=>{
const root=document.documentElement,btn=document.getElementById('theme'),os=matchMedia('(prefers-color-scheme: light)');
const current=()=>root.dataset.theme||(os.matches?'light':'dark');
const label=()=>{btn.querySelector('b').textContent=current()==='dark'?'LIGHT':'DARK'};
btn.addEventListener('click',()=>{const next=current()==='dark'?'light':'dark';root.dataset.theme=next;
  try{localStorage.setItem('qa-theme',next)}catch(e){}label()});
os.addEventListener('change',label);label();

const top=document.getElementById('top');
const fit=()=>{const h=top.offsetHeight;root.style.setProperty('--top-h',h+'px');root.style.scrollPaddingTop=(h+12)+'px'};
fit();addEventListener('resize',fit);

document.querySelectorAll('svg.heat rect').forEach(r=>{const t=r.firstElementChild;
  if(t&&t.tagName==='title'){r.dataset.tip=t.textContent;r.removeChild(t)}});
const tip=document.getElementById('tip');
document.addEventListener('pointermove',e=>{const s=e.target.closest&&e.target.closest('[data-tip]');
  if(!s){tip.style.display='none';return}tip.textContent=s.dataset.tip;tip.style.display='block';
  const w=tip.offsetWidth;tip.style.left=Math.min(e.clientX+14,innerWidth-w-8)+'px';tip.style.top=(e.clientY+14)+'px'});

const sideLinks=[...document.querySelectorAll('nav.side a')],menuLinks=[...document.querySelectorAll('#menu a')];
const io=new IntersectionObserver(es=>es.forEach(en=>{if(!en.isIntersecting)return;
  const id=en.target.id,u=en.target.dataset.u;
  sideLinks.forEach(a=>a.classList.toggle('on',a.getAttribute('href')==='#'+id));
  menuLinks.forEach(a=>a.classList.toggle('on',a.getAttribute('href')==='#'+u))}),
  {rootMargin:'-90px 0px -70% 0px'});
document.querySelectorAll('[data-nav]').forEach(s=>io.observe(s));

// ---- (S, t) lookup: display-only mirror of scenario_grid.query; Python grid.query is the authority ----
const MINUS='−';
const fmt=(v,d)=>{if(v===null||!isFinite(v))return '–';const r=Number(v.toFixed(d));
  const s=Math.abs(r).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});return (r<0?MINUS:'')+s};
document.querySelectorAll('.lookup').forEach(box=>{
  const D=JSON.parse(document.getElementById('data-'+box.dataset.grid).textContent);
  const nan=v=>v===null?NaN:v;
  const T=D.total.map(m=>m.map(c=>c.map(nan)));
  const spots=D.spots,logs=spots.map(Math.log),inst=[],colsOf=[];
  D.columns.forEach((c,k)=>{const n=inst.length;if(n&&inst[n-1]===c.ms){colsOf[n-1][1]=k}else{inst.push(c.ms);colsOf.push([k,k])}});
  const stamp=ms=>new Date(ms+D.offset_ms).toISOString().slice(0,19).replace('T',' ')+' '+D.offset_label;
  const $=s=>box.querySelector(s),out=$('.lk-out');
  const msg=t=>{out.textContent='';const p=document.createElement('p');p.className='msg';p.textContent=t;out.appendChild(p)};
  const parse=s=>{const m=/^(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d)(?::(\d\d)(?:\.(\d{1,3})\d*)?)?$/.exec(s);
    return m?Date.UTC(+m[1],+m[2]-1,+m[3],+m[4],+m[5],+(m[6]||0),+((m[7]||'0')+'00').slice(0,3))-D.offset_ms:null};
  const bisectRight=(a,x)=>{let lo=0,hi=a.length;while(lo<hi){const mid=(lo+hi)>>1;if(a[mid]<=x)lo=mid+1;else hi=mid}return lo};
  const near=(ka,kb,i,i2)=>{let lo,hi;
    if(i2===null){lo=spots[Math.max(i-1,0)];hi=spots[Math.min(i+1,spots.length-1)]}else{lo=spots[i];hi=spots[i2]}
    return (kb===null?[ka]:[ka,kb]).some(k=>(D.levels[String(k)]||[]).some(l=>lo<=l&&l<=hi))};
  const run=()=>{
    const spot=parseFloat($('.lk-spot').value),ms=parse($('.lk-time').value),side=$('.lk-side').value;
    if(!isFinite(spot))return msg('Enter a spot.');
    if(ms===null)return msg('Enter a time.');
    if(ms<inst[0]||ms>inst[inst.length-1])return msg('Time is outside the grid time axis ['+stamp(inst[0])+' .. '+stamp(inst[inst.length-1])+']: no extrapolation.');
    if(spot<spots[0]||spot>spots[spots.length-1])return msg('Spot '+spot+' is outside the grid spot axis ['+spots[0]+', '+spots[spots.length-1]+']: no extrapolation.');
    const j=bisectRight(inst,ms)-1;let ka,kb=null,wt=0,shown='at';
    if(inst[j]===ms){const b=colsOf[j][0],a=colsOf[j][1];
      if(b===a){ka=b}else if(side==='after'){ka=a;shown='after'}else{ka=b;shown='before'}}
    else{if(side)return msg('This is not a fixing instant of the grid: it has no '+side+' side.');
      ka=colsOf[j][1];kb=colsOf[j+1][0];wt=(ms-inst[j])/(inst[j+1]-inst[j])}
    const i=bisectRight(spots,spot)-1;let i2=null,ws=0;
    if(spots[i]!==spot){i2=i+1;ws=(Math.log(spot)-logs[i])/(logs[i+1]-logs[i])}
    const mix=(w,f,g)=>(f===null||g===null)?null:(1-w)*f+w*g;
    const col=(m,k)=>{const f=T[m][k][i];return i2===null?f:mix(ws,f,T[m][k][i2])};
    const val=m=>{const f=col(m,ka);return kb===null?f:mix(wt,f,col(m,kb))};
    const v={};D.measures.forEach((n,m)=>{v[n]=val(m)});
    let gap=D.theta_gap_seconds[ka];
    if(kb!==null){const P=D.measures.indexOf('pv'),nxt=col(P,kb);
      v.theta=(D.theta_dead[ka]||nxt===null||v.pv===null)?null:nxt-v.pv;if(gap!==null)gap=(1-wt)*gap}
    const rows=[];
    D.measures.forEach((n,m)=>{let t=fmt(v[n],D.decimals[m]);
      if(n==='theta'){const g=gap;t+=g===null?'  (no next instant)':'  (value change over '+fmt(g/3600,2)+' h)'}
      rows.push([n,t])});
    rows.push(['delta_cash',fmt(v.delta*spot,2)]);
    rows.push(['gamma_cash_1pct',fmt(v.gamma*spot*spot/100,2)]);
    rows.push(['side',shown]);
    rows.push(['near an event level',near(ka,kb,i,i2)?'yes':'no']);
    const f=D.flags,partial=f.gate_failed.length+f.uncovered.length+f.legs_excluded.length>0;
    rows.push(['totals',partial?'PARTIAL (gate failed: '+(f.gate_failed.join(', ')||'none')+'; uncovered: '+(f.uncovered.join(', ')||'none')+'; legs excluded: '+(f.legs_excluded.join(', ')||'none')+')':'COMPLETE']);
    out.textContent='';const dl=document.createElement('dl');dl.className='spec';
    rows.forEach(r=>{const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=r[0];dd.textContent=r[1];dl.append(dt,dd)});
    out.appendChild(dl)};
  $('.lk-inst').addEventListener('change',()=>{$('.lk-time').value=$('.lk-inst').value;run()});
  ['.lk-spot','.lk-time','.lk-side'].forEach(s=>$(s).addEventListener('input',run));
  run();
});
})();
</script>"""

HATCH_DEFS = ('<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>'
              '<pattern id="nvhatch" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
              '<rect width="4" height="4" style="fill:var(--panel)"/>'
              '<line x1="0" y1="0" x2="0" y2="4" style="stroke:var(--ink-3);stroke-width:1"/></pattern></defs></svg>')


def _chrome(entries: Sequence[tuple], first_built: str) -> str:
    """Function bar + numbered menu in one sticky block, and the left navigator."""
    menu = "".join(f'<a href="#{uid}"><b>{n + 1:02d}</b> {_esc(name)}</a>' for n, (uid, name, _) in enumerate(entries))
    top = ('<div class="top" id="top"><div class="fbar"><span class="brand">QUANTARK</span>'
           '<span class="cmd">SGRID &lt;GO&gt;</span>'
           f'<span class="fld">UNDERLYINGS<b>{len(entries)}</b></span><span class="fld">SCHEMA<b>{_esc(SCHEMA_VERSION)}</b></span>'
           f'<span class="fld date">{_esc(first_built)}</span>'
           '<button class="theme" id="theme" type="button" aria-label="Switch theme">THEME <b>LIGHT</b></button></div>'
           f'<div class="menu" id="menu"><a href="#book"><b>00</b> BOOK</a>{menu}</div></div>')
    groups = ['<a class="top1" href="#book">Book</a>']
    for uid, name, parts in entries:
        links = "".join(f'<a href="#{uid}-{_esc(key)}">{_esc(text)}</a>' for key, text in parts)
        groups.append(f'<div class="grp" title="{_esc(name)}">{_esc(name)}</div>{links}')
    side = f'<nav class="side" id="nav" aria-label="Report navigator">{"".join(groups)}</nav>'
    return top, side


def render_scenario_grid_report(book, path) -> Path:
    """Write the HTML heatmap report of ``book`` and return its path.

    ``path`` gets the ``.html`` suffix when it has none; its parent directory must exist.

    Raises:
        ValidationError: the parent directory does not exist.
    """
    target = Path(path)
    if target.suffix.lower() != ".html":
        target = target.with_name(target.name + ".html")
    if not target.parent.is_dir():
        raise ValidationError(f"cannot write the report: directory {str(target.parent)!r} does not exist")
    grids = list(book.grids.items())
    entries, sections = [], []
    for n, (name, grid) in enumerate(grids):
        parts = ([("summary", "Summary"), ("lookup", "Lookup")] + [(m, MEASURE_TITLE.get(m, m.upper()).split()[-1])
                                                                   for m in grid.measures]
                 + [("gate", "Gate"), ("uncovered", "Uncovered"), ("provenance", "Provenance")])
        entries.append((f"u{n}", name, parts))
        sections.append(_underlying(n, name, grid))
    first_built = grids[0][1].built_at.isoformat() if grids else "–"
    top, side = _chrome(entries, first_built)
    lead = ("No underlyings in this book: there is nothing to map." if not grids else
            f"{len(grids)} underlying{'s' if len(grids) != 1 else ''}: spot against time heatmaps of the total "
            "exposure at the default states, a display-only (S, t) lookup, the gate and the provenance.")
    hero = (f'<div class="hero" id="book" data-nav data-u="book"><div class="kicker">SCENARIO GRID · {_esc(SCHEMA_VERSION)}</div>'
            f'<h1>Spot × time exposure map</h1><p>{_esc(lead)}</p>'
            + (_sub("BOOK PROVENANCE") + _provenance(book.provenance) if book.provenance else "") + "</div>")
    footer = (f"<footer>QUANTARK · scenario grid · {_esc(SCHEMA_VERSION)} · lookup in this page is display-only, "
              "Python grid.query is the authority</footer>")
    page = ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Scenario grid report</title>{THEME_INIT_JS}<style>{CSS}</style></head>"
            f"<body>{HATCH_DEFS}{top}<div class=\"layout\">{side}<main>{hero}{''.join(sections)}{footer}</main></div>"
            f"{PAGE_JS}</body></html>\n")
    target.write_text(page, encoding="utf-8")
    return target
