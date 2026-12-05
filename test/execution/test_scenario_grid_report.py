"""Scenario-grid HTML report (spec D14, A11, AC11): one self-contained page, display-only in-page lookup."""
import dataclasses
import json
import math
import os
import re
import subprocess
import sys
from bisect import bisect_right
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from quantark.execution.scenario_grid.artifact import save_scenario_grid
from quantark.execution.scenario_grid.contracts import (MEASURES, ColumnSide, GateRecord, GateSample, GridColumn,
                                                        PositionGrid, ScenarioGridBook, UncoveredPosition,
                                                        UnderlyingScenarioGrid)
from quantark.execution.scenario_grid.report import render_scenario_grid_report
from quantark.util.exceptions import ValidationError

SH = timezone(timedelta(hours=8))
NOW = datetime(2026, 9, 15, 10, 0, tzinfo=SH)
SPOTS = 100.0 * (0.90 + 0.05 * np.arange(5))               # 90, 95, 100, 105, 110
COLUMNS = (GridColumn(NOW, ColumnSide.AT, 0.0),
           GridColumn(NOW + timedelta(hours=1), ColumnSide.AT, 1 / 8760),
           GridColumn(NOW + timedelta(hours=2), ColumnSide.BEFORE, 2 / 8760),
           GridColumn(NOW + timedelta(hours=2), ColumnSide.AFTER, 2 / 8760),
           GridColumn(NOW + timedelta(hours=3), ColumnSide.AT, 3 / 8760))
SHAPE = (5, len(COLUMNS), len(SPOTS))
REASON = "MC only <script>alert(1)</script> & more"


def _slab(seed, theta_nan_cols=()):
    values = np.random.default_rng(seed).normal(size=SHAPE) * 50.0
    for k in theta_nan_cols:
        values[3, k] = np.nan
    return values


def _gate(passed=True):
    sample = GateSample(spot=100.0, timestamp=NOW, pv_grid=1.5, pv_ref=1.5000001, delta_grid=0.25, delta_ref=0.2501,
                        pv_gap_bp=0.1, delta_gap=1e-4, delta_tol=2.5e-3, passed=passed)
    return GateRecord(passed, (sample,), skipped=1, shared_mesh_failed=not passed, skip_reasons=("spot ends <b>x</b>",))


def _position(pid, quantity, seed, *, passed=True, **kw):
    return PositionGrid(
        position_id=pid, product_type="Snowball", quantity=quantity, unit_notional=100.0, contract_multiplier=1.0,
        mesh="own", gate=_gate(passed), states=("alive",), default_state="alive",
        values={"alive": _slab(seed, theta_nan_cols=(2, 3, 4))}, live=np.ones(len(COLUMNS), dtype=bool),
        event_levels={2: (103.0,), 3: (103.0,)}, **kw)


def _grid(name, *positions, uncovered=()):
    gaps = np.array([3600.0, 3600.0, 3600.0, 3600.0, np.nan])
    return UnderlyingScenarioGrid(
        underlying=name, built_at=NOW, spot0=100.0, spots=SPOTS, columns=COLUMNS, theta_gap_seconds=gaps,
        positions=tuple(positions), uncovered=tuple(uncovered),
        provenance={"engine": "pde", "grid": {"nodes": [1, 2, 3], "flag": True, "none": None}}, build_seconds=3.5)


@pytest.fixture()
def book():
    first = _grid("IDX", _position("a", 4.0, 1), _position("bad<id>&", -2.5, 2, passed=False),
                  _position("legs", 1.0, 3, legs_excluded=True),
                  uncovered=(UncoveredPosition("mc", "Asian", REASON),))
    second = _grid("SMILE & co", _position("only", 1.0, 9))
    return ScenarioGridBook(grids={"IDX": first, "SMILE & co": second}, provenance={"built_by": "test", "n": 2})


def _render(book, tmp_path, name="r.html"):
    path = render_scenario_grid_report(book, tmp_path / name)
    return path, path.read_text(encoding="utf-8")


def _data(text, uid):
    found = re.search(rf'<script type="application/json" id="data-{uid}">(.*?)</script>', text, re.S)
    assert found, uid
    return json.loads(found.group(1))


def test_file_is_written_and_is_one_self_contained_document(book, tmp_path):
    path, text = _render(book, tmp_path)
    assert path == tmp_path / "r.html" and path.exists()
    assert text.startswith("<!doctype html>") and text.count("<html") == 1 and text.rstrip().endswith("</html>")
    for banned in ("http://", "https://", "<link", "<script src", "@import", "<img", "url(http", "src="):
        assert banned not in text, banned
    # the only scripts are inline code or JSON data
    for tag in re.findall(r"<script[^>]*>", text):
        assert tag in ("<script>",) or 'type="application/json"' in tag, tag


def test_navigator_theme_switcher_and_sections(book, tmp_path):
    _, text = _render(book, tmp_path)
    assert "position:sticky" in text and 'id="nav"' in text and "<nav" in text
    assert 'id="theme"' in text and "data-theme" in text and "localStorage" in text and "try{" in text
    assert "--bg:#000" in text and "--bg:#f4f2ec" in text and "prefers-color-scheme: light" in text
    assert "--up:#3ecf6e" in text and "--dn:#ff5a4f" in text and "--up:#13803a" in text and "--dn:#c42b20" in text
    assert text.count("<svg") >= 2 * len(MEASURES)
    assert text.count('class="chart heat"') == 2 * len(MEASURES)
    for uid in ("u0", "u1"):
        for part in ("summary", "lookup", *MEASURES, "gate", "uncovered", "provenance"):
            assert f'id="{uid}-{part}"' in text and f'href="#{uid}-{part}"' in text, (uid, part)
    assert "COMPLETE" in text and "PARTIAL" in text          # second underlying complete, first partial
    assert "<details" in text and "<table" in text and 'class="s0"' in text


def test_summary_strip_and_a_complete_underlying(book, tmp_path):
    _, text = _render(book, tmp_path)
    first = text.split('id="u0"')[1].split('id="u1"')[0]
    second = text.split('id="u1"')[1]
    assert "PARTIAL" in first and "COMPLETE" not in first
    assert "COMPLETE" in second and "PARTIAL" not in second
    assert "2026-09-15T10:00:00+08:00" in first and "3.50" in first


def test_gate_table_marks_the_failing_position_and_lists_skip_reasons(book, tmp_path):
    _, text = _render(book, tmp_path)
    gate = text.split('id="u0-gate"')[1].split('id="u0-uncovered"')[0]
    assert gate.count('class="fail"') == 1 and "FAILED" in gate and "PASSED" in gate
    assert "bad&lt;id&gt;&amp;" in gate and "bad<id>" not in text
    assert "spot ends &lt;b&gt;x&lt;/b&gt;" in gate and "<b>x</b>" not in text
    assert "0.1000" in gate                                              # max |dPV| bp


def test_uncovered_list_escapes_free_text_and_legs_excluded_are_noted(book, tmp_path):
    _, text = _render(book, tmp_path)
    assert "<script>alert" not in text and "&lt;script&gt;alert(1)&lt;/script&gt; &amp; more" in text
    block = text.split('id="u0-uncovered"')[1].split('id="u0-provenance"')[0]
    assert "mc" in block and "Asian" in block and "legs" in block and "product claim only" in block


def test_provenance_panel_shows_every_key_and_the_unit_statements(book, tmp_path):
    _, text = _render(book, tmp_path)
    block = text.split('id="u0-provenance"')[1]
    for key in ("engine", "grid", "nodes", "flag", "none"):
        assert f">{key}<" in block
    for needle in ("NOT the desk one-sided vega", "per +1 vol point", "next instant", "after column", "3,600",
                   "built_by"):
        assert needle in text, needle


def test_embedded_json_total_equals_the_grid_total_with_nan_as_null(book, tmp_path):
    _, text = _render(book, tmp_path)
    for uid, name in (("u0", "IDX"), ("u1", "SMILE & co")):
        data = _data(text, uid)
        grid = book[name]
        assert data["underlying"] == name and data["spots"] == SPOTS.tolist() and data["measures"] == list(MEASURES)
        total = grid.total()
        assert np.isnan(total[3]).any()
        raw = np.array(data["total"], dtype=float)              # null -> nan
        assert raw.shape == total.shape and np.array_equal(raw, total, equal_nan=True)
        nulls = sum(v is None for m in data["total"] for c in m for v in c)
        assert nulls == int(np.isnan(total).sum()) > 0
    assert "NaN" not in re.search(r'id="data-u0">(.*?)</script>', text, re.S).group(1)


def _js_lookup(data, spot, when, side=""):
    """The arithmetic of the in-page script, ported line for line."""
    instants, columns_of = [], []
    for k, column in enumerate(data["columns"]):
        if instants and instants[-1] == column["ms"]:
            columns_of[-1][1] = k
        else:
            instants.append(column["ms"])
            columns_of.append([k, k])
    ms = int(when.astimezone(timezone.utc).timestamp() * 1000)
    assert instants[0] <= ms <= instants[-1]
    j = bisect_right(instants, ms) - 1
    if instants[j] == ms:
        before, after = columns_of[j]
        ka, kb, wt = (after if side == "after" else before), None, 0.0
    else:
        ka, kb = columns_of[j][1], columns_of[j + 1][0]
        wt = (ms - instants[j]) / (instants[j + 1] - instants[j])
    spots = data["spots"]
    i = bisect_right(spots, spot) - 1
    if spots[i] == spot:
        i2, ws = None, 0.0
    else:
        i2, ws = i + 1, (math.log(spot) - math.log(spots[i])) / (math.log(spots[i + 1]) - math.log(spots[i]))
    nan = lambda v: float("nan") if v is None else v                                         # noqa: E731

    def col(m, k):
        first = nan(data["total"][m][k][i])
        return first if i2 is None else (1 - ws) * first + ws * nan(data["total"][m][k][i2])

    def read(m):
        first = col(m, ka)
        return first if kb is None else (1 - wt) * first + wt * col(m, kb)

    out = {name: read(m) for m, name in enumerate(data["measures"])}
    if kb is not None:                           # between instants: the roll to the next instant
        pv = data["measures"].index("pv")
        out["theta"] = float("nan") if data["theta_dead"][ka] else col(pv, kb) - out["pv"]
    return out


def test_in_page_lookup_arithmetic_equals_python_query(book, tmp_path):
    _, text = _render(book, tmp_path)
    data = _data(text, "u0")
    grid = book["IDX"]
    cases = ((97.0, NOW, ""), (100.0, NOW + timedelta(minutes=20), ""), (103.3, NOW + timedelta(hours=2), "after"),
             (91.7, NOW + timedelta(hours=2, minutes=40), ""), (95.0, NOW + timedelta(hours=1), ""))
    for spot, when, side in cases:
        exposure = grid.query(spot, when, side=side or None)
        got = _js_lookup(data, spot, when, side)
        for name in MEASURES:
            want = getattr(exposure, name)
            if math.isnan(want):
                assert math.isnan(got[name])
            else:
                assert got[name] == pytest.approx(want, rel=1e-12, abs=1e-12), (spot, when, name)
    # event levels per column are embedded for the near-level flag
    assert {int(k): v for k, v in data["levels"].items()} == {2: [103.0], 3: [103.0]}


def test_rendering_twice_is_byte_identical(book, tmp_path):
    first, _ = _render(book, tmp_path, "one.html")
    second, _ = _render(book, tmp_path, "two.html")
    assert first.read_bytes() == second.read_bytes()


def test_a_sub_second_instant_keeps_its_milliseconds_in_the_lookup_inputs():
    """Final review: a live build instant with a fractional second must still be selectable on the page."""
    from quantark.execution.scenario_grid import report

    stamp = NOW.replace(microsecond=250_999)
    offset = NOW.utcoffset()
    text = report._local(stamp, offset)
    assert text.endswith(":00.250") and report._local(NOW, offset).endswith(":00")
    # the page parses it back to the axis value (whole milliseconds, as _epoch_ms)
    local = datetime.strptime(text, "%Y-%m-%dT%H:%M:%S.%f").replace(tzinfo=timezone.utc) - offset
    assert int(local.timestamp() * 1000 + 0.5) == report._epoch_ms(stamp)
    with open(report.__file__, encoding="utf-8") as handle:
        assert 'step="0.001"' in handle.read()


def test_empty_book_renders_and_path_rules(tmp_path):
    empty = ScenarioGridBook(grids={}, provenance={"why": "nothing"})
    path = render_scenario_grid_report(empty, tmp_path / "noext")
    assert path == tmp_path / "noext.html" and path.exists()
    text = path.read_text(encoding="utf-8")
    assert "no underlyings" in text.lower() and 'id="theme"' in text and 'id="nav"' in text and "why" in text
    with pytest.raises(ValidationError):
        render_scenario_grid_report(empty, tmp_path / "missing_dir" / "x.html")


def test_heatmap_colours_use_the_tokens_and_nan_cells_have_a_distinct_fill(book, tmp_path):
    _, text = _render(book, tmp_path)
    assert "var(--up)" in text and "var(--dn)" in text and "color-mix" in text
    theta = text.split('id="u0-theta"')[1].split('id="u0-vega"')[0]
    assert 'class="nv"' in theta and "no value" in theta and "98th percentile" in theta
    pv = text.split('id="u0-pv"')[1].split('id="u0-delta"')[0]
    assert 'class="nv"' not in pv.split("<details")[0]
    assert 'class="spot0"' in pv


_SUBPROCESS = """
import sys
from quantark.execution.scenario_grid.artifact import load_scenario_grid
from quantark.execution.scenario_grid.report import render_scenario_grid_report
book = load_scenario_grid(sys.argv[1])
path = render_scenario_grid_report(book, sys.argv[2])
assert path.exists() and path.stat().st_size > 1000
bad = sorted(m for m in sys.modules if m.startswith("quantark.asset.equity.engine") or m == "quantark.intraday"
             or m.startswith("quantark.intraday."))
print("BAD", bad)
"""


def test_rendering_a_loaded_artifact_imports_no_engine(book, tmp_path):
    artifact = save_scenario_grid(book, tmp_path / "g.npz")
    script = tmp_path / "probe.py"
    script.write_text(_SUBPROCESS, encoding="utf-8")
    done = subprocess.run([sys.executable, str(script), str(artifact), str(tmp_path / "out.html")],
                          capture_output=True, text=True, env=dict(os.environ), timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == "BAD []", done.stdout


def test_a_hostile_measure_name_never_reaches_the_page_as_markup(book, tmp_path):
    hostile = 'x" onmouseover="alert(1)"><script>alert(2)</script>'
    grid = dataclasses.replace(book.grids["IDX"], measures=("pv", "delta", "gamma", "theta", hostile))
    _, text = _render(ScenarioGridBook(grids={"IDX": grid}, provenance={}), tmp_path)
    assert "<script>alert(2)" not in text
    assert 'onmouseover="alert(1)"' not in text
    assert "&lt;script&gt;alert(2)" in text
