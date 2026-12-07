"""Scenario-grid artifact (spec D13, A15; AC10): one .npz, a JSON manifest, bit-exact round trip, no engine on load."""
import dataclasses
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from quantark.execution.scenario_grid.artifact import load_scenario_grid, save_scenario_grid
from quantark.execution.scenario_grid.contracts import (MEASURES, SCHEMA_VERSION, ColumnSide, GateRecord, GateSample,
                                                        GridColumn, PositionGrid, RealizedPnl, ScenarioGridBook,
                                                        UncoveredPosition, UnderlyingScenarioGrid)
from quantark.util.exceptions import ValidationError

SH = timezone(timedelta(hours=8))
NOW = datetime(2026, 9, 15, 10, 0, tzinfo=SH)
SPOTS = 100.0 * (0.90 + 0.05 * np.arange(5))
COLUMNS = (GridColumn(NOW, ColumnSide.AT, 0.0),
           GridColumn(NOW + timedelta(hours=1), ColumnSide.AT, 1 / 8760),
           GridColumn(NOW + timedelta(hours=2), ColumnSide.BEFORE, 2 / 8760 + 1e-13),
           GridColumn(NOW + timedelta(hours=2), ColumnSide.AFTER, 2 / 8760 + 1e-13),
           GridColumn(NOW + timedelta(hours=3), ColumnSide.AT, 3 / 8760))
SHAPE = (len(MEASURES), len(COLUMNS), len(SPOTS))
SCHEMA_PATH = Path(__file__).resolve().parents[2] / "docs" / "execution" / "schemas" / "scenario-grid.v1.schema.json"


def _slab(seed, nan_theta_last=True):
    values = np.random.default_rng(seed).normal(size=SHAPE) * 50.0
    if nan_theta_last:
        values[3, -1] = np.nan
    return values


def _gate():
    sample = GateSample(spot=100.0, timestamp=NOW, pv_grid=1.5, pv_ref=1.5000001, delta_grid=0.25, delta_ref=0.2501,
                        pv_gap_bp=0.1, delta_gap=1e-4, delta_tol=2.5e-3, passed=True)
    pv_only = GateSample(spot=95.0, timestamp=NOW + timedelta(hours=1), pv_grid=2.5, pv_ref=2.5, delta_grid=float("nan"),
                         delta_ref=float("nan"), pv_gap_bp=0.0, delta_gap=float("nan"), delta_tol=float("nan"),
                         passed=True)
    return GateRecord(True, (sample, pv_only), skipped=2, shared_mesh_failed=True,
                      skip_reasons=("spot ends the contract", "route refuses"),
                      shared_mesh_note="shared mesh failed the gate: max |dPV| 1.2 bp")


def _position(pid, quantity, seed, *, states=("alive",), phoenix=False, **kw):
    return PositionGrid(
        position_id=pid, product_type="Snowball", quantity=quantity, unit_notional=100.0, contract_multiplier=1.0,
        mesh="shared", gate=_gate(), states=tuple(states), default_state=states[0],
        values={s: _slab(seed + 10 * k) for k, s in enumerate(states)},
        live=np.array([True, True, True, True, False]), event_levels={2: (103.0, 98.5), 3: (103.0,)},
        arrears_unit={s: _slab(seed + 5 + 10 * k) for k, s in enumerate(states)} if phoenix else None,
        arrears0=2.0 if phoenix else 0.0, arrears_count0=2 if phoenix else 0,
        arrears_period_cash=1.0 if phoenix else 0.0, resolution="v2", solve_seconds=1.25,
        continuous_levels=(80.0, 120.0), pending_receivable_pv0=0.5, paid_cash0=0.125,
        desk_engine="SnowballQuadEngine", map_engine="SnowballPDESolver", **kw)


def _grid(name, *positions, built_at=NOW, uncovered=()):
    gaps = np.array([3600.0, 3600.0, 3600.0, 3600.0, np.nan])
    return UnderlyingScenarioGrid(
        underlying=name, built_at=built_at, spot0=100.0, spots=SPOTS, columns=COLUMNS, theta_gap_seconds=gaps,
        positions=tuple(positions), uncovered=tuple(uncovered),
        provenance={"engine": "pde", "grid": {"nodes": [1, 2, 3], "flag": True, "none": None}}, build_seconds=3.5)


@pytest.fixture()
def book():
    first = _grid("000852.SH", _position("z-late", 4.0, 1, states=("alive", "ki")),
                  _position("phx", -2.5, 2, phoenix=True, legs_excluded=True),
                  _position("a/b c中", 3.0, 3), uncovered=(UncoveredPosition("mc", "Asian", "MC only"),))
    second = _grid("IC 主力/x", _position("only", 1.0, 9), built_at=datetime(2026, 9, 15, 2, 0, tzinfo=timezone.utc))
    return ScenarioGridBook(grids={"000852.SH": first, "IC 主力/x": second}, provenance={"built_by": "test", "n": 2})


def _same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert np.array_equal(a, b, equal_nan=True)


def _same_float(a, b):
    assert (math.isnan(a) and math.isnan(b)) or a == b


def _assert_books_equal(a, b):
    assert list(a.grids) == list(b.grids) and dict(a.provenance) == dict(b.provenance)
    for name in a.grids:
        x, y = a.grids[name], b.grids[name]
        assert x.underlying == y.underlying and x.built_at == y.built_at and x.built_at.utcoffset() == y.built_at.utcoffset()
        assert x.spot0 == y.spot0 and x.measures == y.measures and x.build_seconds == y.build_seconds
        assert dict(x.provenance) == dict(y.provenance) and x.uncovered == y.uncovered
        _same(x.spots, y.spots)
        _same(x.theta_gap_seconds, y.theta_gap_seconds)
        assert x.columns == y.columns
        for c, d in zip(x.columns, y.columns):
            assert c.timestamp.utcoffset() == d.timestamp.utcoffset() and c.side is d.side and c.tau == d.tau
        assert [p.position_id for p in x.positions] == [p.position_id for p in y.positions]
        for p, q in zip(x.positions, y.positions):
            for f in dataclasses.fields(PositionGrid):
                u, v = getattr(p, f.name), getattr(q, f.name)
                if f.name in ("values", "arrears_unit"):
                    assert (u is None) == (v is None)
                    if u is not None:
                        assert list(u) == list(v)
                        for state in u:
                            _same(u[state], v[state])
                elif f.name == "live":
                    _same(u, v)
                elif f.name == "gate":
                    assert (u.passed, u.skipped, u.shared_mesh_failed, u.skip_reasons, u.shared_mesh_note) == \
                           (v.passed, v.skipped, v.shared_mesh_failed, v.skip_reasons, v.shared_mesh_note)
                    assert v.shared_mesh_note.startswith("shared mesh failed")
                    with pytest.raises(ValueError):                # a loaded grid is read-only
                        q.values[q.default_state][0, 0, 0] = 1.0
                    assert len(u.samples) == len(v.samples)
                    for s, t in zip(u.samples, v.samples):
                        for g in dataclasses.fields(GateSample):
                            m, n = getattr(s, g.name), getattr(t, g.name)
                            if isinstance(m, float):
                                _same_float(m, n)
                            else:
                                assert m == n
                                if isinstance(m, datetime):
                                    assert m.utcoffset() == n.utcoffset()
                else:
                    assert u == v, f.name
                    assert type(u) is type(v), f.name


def _same_exposure(a, b):
    for f in dataclasses.fields(a):
        u, v = getattr(a, f.name), getattr(b, f.name)
        if f.name == "per_position":
            assert list(u) == list(v)
            for pid in u:
                assert list(u[pid]) == list(v[pid])
                for k in u[pid]:
                    _same_float(u[pid][k], v[pid][k])
        elif isinstance(u, float):
            _same_float(u, v)
        else:
            assert u == v, f.name


def test_round_trip_is_bit_exact_in_every_array_scalar_and_order(book, tmp_path):
    path = save_scenario_grid(book, tmp_path / "grid.npz")
    assert path == tmp_path / "grid.npz" and path.exists()
    _assert_books_equal(book, load_scenario_grid(path))


def test_suffix_is_added_and_book_save_delegates(book, tmp_path):
    path = save_scenario_grid(book, tmp_path / "noext")
    assert path == tmp_path / "noext.npz" and path.exists()
    again = book.save(str(tmp_path / "viaBook"))
    assert Path(again) == tmp_path / "viaBook.npz"
    _assert_books_equal(book, load_scenario_grid(str(again)))


def test_round_trip_reproduces_every_query_pnl_and_total(book, tmp_path):
    loaded = load_scenario_grid(save_scenario_grid(book, tmp_path / "g.npz"))
    for name in book.grids:
        a, b = book[name], loaded[name]
        _same(a.total(), b.total())
        stamp = NOW + timedelta(hours=2)
        for spot, when, kw in ((97.0, NOW + timedelta(minutes=20), {}), (100.0, stamp, {"side": "after"}),
                               (100.0, NOW + timedelta(hours=3), {}), (102.5, stamp.astimezone(timezone.utc), {})):
            _same_exposure(a.query(spot, when, **kw), b.query(spot, when, **kw))
            assert a.pnl(spot, when, **kw) == b.pnl(spot, when, **kw)
    a, b = book["000852.SH"], loaded["000852.SH"]
    when = NOW + timedelta(minutes=20)
    _same_exposure(a.query(97.0, when, states={"z-late": "ki"}), b.query(97.0, when, states={"z-late": "ki"}))
    _same_exposure(a.query(97.0, when, arrears={"phx": 4}), b.query(97.0, when, arrears={"phx": 4}))
    assert a.pnl(97.0, when, arrears={"phx": 4}) == b.pnl(97.0, when, arrears={"phx": 4})
    assert b.query(100.0, NOW).uncovered_positions == ("mc",) and not b.query(100.0, NOW).complete


def test_timestamps_come_back_aware_with_the_same_offset(book, tmp_path):
    loaded = load_scenario_grid(save_scenario_grid(book, tmp_path / "g.npz"))
    assert loaded["000852.SH"].built_at.utcoffset() == timedelta(hours=8)
    assert loaded["IC 主力/x"].built_at.utcoffset() == timedelta(0)
    assert all(c.timestamp.tzinfo is not None for c in loaded["000852.SH"].columns)


def test_archive_is_plain_numpy_plus_one_strict_json_manifest(book, tmp_path):
    path = save_scenario_grid(book, tmp_path / "g.npz")
    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.files)
        assert "manifest" in keys
        manifest_array = archive["manifest"]
        assert manifest_array.ndim == 0 and manifest_array.dtype.kind == "U"
        text = str(manifest_array)
        for key in keys - {"manifest"}:
            assert archive[key].dtype in (np.float64, np.bool_)
    manifest = json.loads(text)
    json.dumps(manifest, allow_nan=False)                       # strict JSON: no bare NaN / Infinity anywhere
    assert "Z\"" not in text.replace("\\u", "")                 # offsets are +HH:MM, never "Z"
    assert manifest["schema"] == SCHEMA_VERSION == "scenario-grid/v1"
    assert [u["underlying"] for u in manifest["underlyings"]] == ["000852.SH", "IC 主力/x"]
    assert "u0/spots" in keys and "u0/theta_gap_seconds" in keys and "u0/p0/values/alive" in keys
    assert "u0/p0/values/ki" in keys and "u0/p0/live" in keys and "u0/p1/arrears_unit/alive" in keys
    assert "u0/p0/arrears_unit/alive" not in keys


def _structural_check(schema, value, path="$"):
    """Minimal walk of ``type`` / ``required`` / ``properties`` / ``items`` / ``enum`` (when jsonschema is missing)."""
    kinds = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None), "integer": int,
             "number": (int, float)}
    wanted = schema.get("type")
    if wanted is not None:
        wanted = [wanted] if isinstance(wanted, str) else wanted
        assert any(isinstance(value, kinds[w]) and not (w in ("integer", "number") and isinstance(value, bool))
                   for w in wanted), f"{path}: {value!r} is not {wanted}"
    if "enum" in schema:
        assert value in schema["enum"], f"{path}: {value!r} not in enum"
    if "const" in schema:
        assert value == schema["const"], path
    if isinstance(value, dict):
        for key in schema.get("required", ()):
            assert key in value, f"{path}: missing {key}"
        for key, sub in schema.get("properties", {}).items():
            if key in value:
                _structural_check(sub, value[key], f"{path}.{key}")
    if isinstance(value, list) and "items" in schema:
        for k, item in enumerate(value):
            _structural_check(schema["items"], item, f"{path}[{k}]")


def test_manifest_validates_against_the_json_schema(book, tmp_path):
    path = save_scenario_grid(book, tmp_path / "g.npz")
    with np.load(path, allow_pickle=False) as archive:
        manifest = json.loads(str(archive["manifest"]))
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    try:
        import jsonschema
    except ImportError:
        _structural_check(schema, manifest)
    else:
        jsonschema.Draft202012Validator.check_schema(schema)
        jsonschema.Draft202012Validator(schema).validate(manifest)
        bad = json.loads(json.dumps(manifest))
        bad["underlyings"][0]["columns"][0]["side"] = "sideways"
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.Draft202012Validator(schema).validate(bad)
    _structural_check(schema, manifest)


def _rewrite(path, out, *, manifest=None, drop=(), replace=None):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    for key in drop:
        arrays.pop(key)
    if manifest is not None:
        arrays["manifest"] = np.array(json.dumps(manifest))
    arrays.update(replace or {})
    np.savez_compressed(out, **arrays)
    return out


def _manifest_of(path):
    with np.load(path, allow_pickle=False) as archive:
        return json.loads(str(archive["manifest"]))


def test_bad_files_raise_validation_error_with_a_clear_message(book, tmp_path):
    with pytest.raises(ValidationError, match="not found|does not exist|no such"):
        load_scenario_grid(tmp_path / "missing.npz")
    path = save_scenario_grid(book, tmp_path / "g.npz")
    np.savez_compressed(tmp_path / "nomanifest.npz", x=np.zeros(3))
    with pytest.raises(ValidationError, match="manifest"):
        load_scenario_grid(tmp_path / "nomanifest.npz")
    manifest = _manifest_of(path)
    manifest["schema"] = "scenario-grid/v99"
    with pytest.raises(ValidationError, match="scenario-grid/v99"):
        load_scenario_grid(_rewrite(path, tmp_path / "wrong.npz", manifest=manifest))
    (tmp_path / "junk.npz").write_bytes(b"not an archive")
    with pytest.raises(ValidationError):
        load_scenario_grid(tmp_path / "junk.npz")


def test_corrupt_array_shapes_are_refused(book, tmp_path):
    path = save_scenario_grid(book, tmp_path / "g.npz")
    with pytest.raises(ValidationError, match="shape"):
        load_scenario_grid(_rewrite(path, tmp_path / "v.npz", replace={"u0/p0/values/alive": np.zeros((5, 4, 5))}))
    with pytest.raises(ValidationError, match="shape"):
        load_scenario_grid(_rewrite(path, tmp_path / "s.npz", replace={"u0/spots": np.zeros(4)}))
    with pytest.raises(ValidationError, match="shape"):
        load_scenario_grid(_rewrite(path, tmp_path / "l.npz", replace={"u0/p0/live": np.zeros(4, dtype=bool)}))
    with pytest.raises(ValidationError, match="u0/p1/values/alive"):
        load_scenario_grid(_rewrite(path, tmp_path / "d.npz", drop=("u0/p1/values/alive",)))


_SUBPROCESS = """
import sys
from datetime import datetime, timedelta, timezone
from quantark.execution.scenario_grid.artifact import load_scenario_grid
book = load_scenario_grid(sys.argv[1])
grid = book[book.underlyings[0]]
stamp = grid.columns[0].timestamp + timedelta(minutes=20)
exposure = grid.query(97.0, stamp)
assert exposure.pv == exposure.pv
bad = sorted(m for m in sys.modules if m.startswith("quantark.asset.equity.engine") or m == "quantark.intraday"
             or m.startswith("quantark.intraday."))
print("BAD", bad)
"""


def test_loading_and_querying_imports_no_engine(book, tmp_path):
    # Measured: importing quantark.execution.scenario_grid.artifact (which runs quantark/execution/__init__.py)
    # already imports no engine module, so the plain import path is asserted.
    path = save_scenario_grid(book, tmp_path / "g.npz")
    script = tmp_path / "probe.py"
    script.write_text(_SUBPROCESS, encoding="utf-8")
    done = subprocess.run([sys.executable, str(script), str(path)], capture_output=True, text=True,
                          env=dict(os.environ), timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == "BAD []", done.stdout


@pytest.mark.parametrize("measures", [
    ["pv", "delta", "gamma", "theta", 'x"><script>alert(1)</script>'],
    ["delta", "pv", "gamma", "theta", "vega"],
    ["pv", "delta", "gamma", "theta"],
])
def test_measures_other_than_the_fixed_five_are_refused(book, tmp_path, measures):
    path = save_scenario_grid(book, tmp_path / "g.npz")
    manifest = _manifest_of(path)
    manifest["underlyings"][0]["measures"] = measures
    with pytest.raises(ValidationError, match="measures"):
        load_scenario_grid(_rewrite(path, tmp_path / "m.npz", manifest=manifest))


# ---- incremental-update fields (optional in the artifact) and the atomic save ---------------------------------------
LATER = NOW + timedelta(hours=1)


def _updated_book():
    pos = _position("upd", 2.0, 4, terms_fingerprint="t" * 8, state_fingerprint="s" * 8, added_at=LATER,
                    provisional_terms=True, opened_at=LATER, opened_spot=101.5, opened_value=-3.75, realized_pnl=-12.5)
    unc = (UncoveredPosition("u1", "Asian", "why", terms_fingerprint="tf", state_fingerprint="sf", zero_quantity=True),)
    grid = dataclasses.replace(_grid("X", pos, uncovered=unc),
                               realized=(RealizedPnl("gone", 3.25, LATER), RealizedPnl("ko", -1.5, LATER, True)),
                               updated_at=LATER)
    return ScenarioGridBook(grids={"X": grid}, provenance={})


def test_new_position_fields_round_trip(tmp_path):
    book = _updated_book()
    loaded = load_scenario_grid(save_scenario_grid(book, tmp_path / "g.npz"))
    _assert_books_equal(book, loaded)
    x, y = book.grids["X"], loaded.grids["X"]
    assert y.realized == x.realized and y.updated_at == x.updated_at == LATER
    assert y.updated_at.utcoffset() == LATER.utcoffset()
    assert y.realized[1].cash_outside is True and y.realized[0].cash_outside is False
    p = y.positions[0]
    assert (p.terms_fingerprint, p.state_fingerprint, p.added_at, p.provisional_terms) == ("t" * 8, "s" * 8, LATER, True)
    assert (p.opened_at, p.opened_spot, p.opened_value, p.realized_pnl) == (LATER, 101.5, -3.75, -12.5)
    assert y.uncovered[0].zero_quantity is True and y.uncovered[0].terms_fingerprint == "tf"


def test_an_artifact_without_the_new_keys_loads_with_defaults(tmp_path):
    path = save_scenario_grid(_updated_book(), tmp_path / "g.npz")
    manifest = _manifest_of(path)
    for u in manifest["underlyings"]:
        u.pop("realized"), u.pop("updated_at")
        for e in u["uncovered"]:
            for k in ("terms_fingerprint", "state_fingerprint", "zero_quantity"):
                e.pop(k)
        for q in u["positions"]:
            for k in ("terms_fingerprint", "state_fingerprint", "added_at", "provisional_terms", "opened_at",
                      "opened_spot", "opened_value", "realized_pnl"):
                q.pop(k)
    old = _rewrite(path, tmp_path / "old.npz", manifest=manifest)
    g = load_scenario_grid(old).grids["X"]
    p = g.positions[0]
    assert p.terms_fingerprint == "" and p.state_fingerprint == "" and p.added_at is None
    assert p.provisional_terms is False and p.opened_at is None and p.opened_spot is None
    assert p.opened_value is None and p.realized_pnl == 0.0
    assert g.realized == () and g.updated_at is None
    assert g.uncovered[0] == UncoveredPosition("u1", "Asian", "why")


def test_save_is_atomic(tmp_path, monkeypatch):
    first = _updated_book()
    p = save_scenario_grid(first, tmp_path / "g.npz")
    before = p.read_bytes()

    def boom(handle, **arrays):
        handle.write(b"partial")
        raise RuntimeError("disk full")

    monkeypatch.setattr(np, "savez_compressed", boom)
    with pytest.raises(RuntimeError):
        save_scenario_grid(_updated_book(), p)
    assert p.read_bytes() == before
    _assert_books_equal(first, load_scenario_grid(p))
    assert [f.name for f in tmp_path.iterdir()] == ["g.npz"]


def test_save_keeps_the_target_mode_and_new_files_are_0644(tmp_path):
    p = save_scenario_grid(_updated_book(), tmp_path / "new.npz")
    assert (p.stat().st_mode & 0o777) == 0o644
    os.chmod(p, 0o640)
    save_scenario_grid(_updated_book(), p)
    assert (p.stat().st_mode & 0o777) == 0o640
