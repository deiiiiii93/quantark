"""Pending-update marker: a saved grid's sidecar that says an update is being solved (or failed), so the screens can
say the book they show is not yet the book that was booked; and the writer that updates a saved grid with it."""
import json
import os
import shutil

import pytest

from quantark.execution import build_scenario_grid, update_scenario_grid, update_scenario_grid_file
from quantark.execution.scenario_grid import builder as builder_mod
from quantark.execution.scenario_grid import load_scenario_grid
from quantark.execution.scenario_grid import pending as pending_mod
from quantark.execution.scenario_grid.pending import (PendingUpdate, clear_pending, pending_path, read_pending,
                                                      write_pending)
from quantark.execution.scenario_grid.update import UpdateProgress
from quantark.util.exceptions import ValidationError

from execution.test_scenario_grid_update import AT, S1, _portfolio, _sb2, _sb2_history, _spec_for, _with_fixings


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    spec = _spec_for()
    path = tmp_path_factory.mktemp("grid") / "grid.npz"
    build_scenario_grid(_portfolio(), spec).save(path)
    return spec, path


@pytest.fixture()
def artifact(saved, tmp_path):
    spec, path = saved
    copy = tmp_path / "grid.npz"
    shutil.copyfile(path, copy)
    return spec, copy


def _marker(**kw):
    base = dict(state="pending", at=AT, started=1000.0, heartbeat=1004.0, pid=4242, host="desk-1",
                underlyings=("IDX",), total=2, done=1, solving="sb2", error=None, label="10:30 bookings")
    base.update(kw)
    return PendingUpdate(**base)


# --- the marker ----------------------------------------------------------------------------------------------------

def test_a_marker_round_trips_beside_its_artifact_and_a_missing_one_is_none(tmp_path):
    artifact = tmp_path / "grid.npz"
    assert pending_path(artifact) == tmp_path / "grid.npz.pending.json"
    assert read_pending(artifact) is None
    write_pending(artifact, _marker())
    assert read_pending(artifact) == _marker()
    assert [p.name for p in tmp_path.iterdir()] == ["grid.npz.pending.json"]          # no temp file left behind
    clear_pending(artifact)
    clear_pending(artifact)                                                          # idempotent
    assert read_pending(artifact) is None


def test_an_unreadable_marker_reads_as_a_failed_update(tmp_path):
    artifact = tmp_path / "grid.npz"
    pending_path(artifact).write_text("{not json", encoding="utf-8")
    got = read_pending(artifact)
    assert got.state == "failed" and "unreadable" in got.error and got.underlyings == ()


def test_stalled_compares_the_heartbeat_with_the_wall_clock():
    p = _marker(heartbeat=1000.0)
    assert not p.stalled(1029.0, after=30.0) and p.stalled(1031.0, after=30.0)
    assert not _marker(state="failed", heartbeat=0.0).stalled(1e9, after=30.0)       # failed is not stalled


# --- progress from the update ---------------------------------------------------------------------------------------

def test_progress_announces_each_solve_before_it_starts_then_the_end(saved):
    spec, path = saved
    book = load_scenario_grid(path)
    seen = []
    update_scenario_grid(book, _portfolio(extra=(_sb2(),)), _with_fixings(spec, sb2=_sb2_history(spec)), at=AT,
                         spots={"IDX": S1}, progress=seen.append)
    assert seen == [UpdateProgress(at=AT, total=1, done=0, underlying="IDX", position_id="sb2", kind="added",
                                   underlyings=("IDX",)),
                    UpdateProgress(at=AT, total=1, done=1, underlying=None, position_id=None, kind="done",
                                   underlyings=("IDX",))]


def test_a_resize_only_update_reports_no_progress(saved):
    spec, path = saved
    seen = []
    update_scenario_grid(load_scenario_grid(path), _portfolio({"call": 9.0, "put": -4.0, "sb": -3.0}), spec, at=AT,
                         spots={"IDX": S1}, progress=seen.append)
    assert seen == []


# --- the writer -----------------------------------------------------------------------------------------------------

def test_the_writer_marks_the_grid_pending_while_it_solves_then_saves_and_clears(artifact, monkeypatch):
    spec, path = artifact
    seen = {}
    solve = builder_mod._solve_position

    def watching(*a, **k):
        seen["marker"] = read_pending(path)
        seen["grid"] = [p.position_id for p in load_scenario_grid(path)["IDX"].positions]
        return solve(*a, **k)

    monkeypatch.setattr(builder_mod, "_solve_position", watching)
    book, report = update_scenario_grid_file(path, _portfolio(extra=(_sb2(),)),
                                             _with_fixings(spec, sb2=_sb2_history(spec)), at=AT, spots={"IDX": S1},
                                             label="sb2 booked")
    marker = seen["marker"]
    assert marker.state == "pending" and marker.at == AT and marker.underlyings == ("IDX",)
    assert (marker.total, marker.done, marker.solving, marker.label) == (1, 0, "sb2", "sb2 booked")
    assert marker.pid == os.getpid() and marker.heartbeat >= marker.started
    assert seen["grid"] == ["call", "put", "sb"]                                     # the screens still see the old grid
    assert read_pending(path) is None and report.underlyings["IDX"].added == ("sb2",)
    assert [p.position_id for p in load_scenario_grid(path)["IDX"].positions] == ["call", "put", "sb", "sb2"]
    assert [p.position_id for p in book["IDX"].positions] == ["call", "put", "sb", "sb2"]


def test_a_resize_only_writer_never_marks_the_grid(artifact, monkeypatch):
    spec, path = artifact
    writes = []
    monkeypatch.setattr(pending_mod, "write_pending", lambda *a, **k: writes.append(a))
    update_scenario_grid_file(path, _portfolio({"call": 9.0, "put": -4.0, "sb": -3.0}), spec, at=AT,
                              spots={"IDX": S1})
    assert writes == [] and read_pending(path) is None
    assert load_scenario_grid(path)["IDX"].updated_at == AT


def test_a_failed_update_leaves_a_failed_marker_and_the_grid_untouched_until_one_succeeds(artifact):
    spec, path = artifact
    before = path.read_bytes()
    with pytest.raises(ValidationError):
        update_scenario_grid_file(path, _portfolio({"call": 9.0, "put": -4.0, "sb": -3.0}), spec, at=AT, spots={},
                                  label="resize call")
    marker = read_pending(path)
    assert marker.state == "failed" and "spot" in marker.error and marker.label == "resize call"
    assert marker.at == AT and path.read_bytes() == before
    update_scenario_grid_file(path, _portfolio({"call": 9.0, "put": -4.0, "sb": -3.0}), spec, at=AT,
                              spots={"IDX": S1})
    assert read_pending(path) is None


def test_the_marker_is_json_a_desk_tool_can_read(tmp_path):
    artifact = tmp_path / "grid.npz"
    write_pending(artifact, _marker())
    raw = json.loads(pending_path(artifact).read_text(encoding="utf-8"))
    assert raw["state"] == "pending" and raw["at"] == AT.isoformat() and raw["solving"] == "sb2"


def test_the_heartbeat_moves_while_a_solve_runs(artifact, monkeypatch):
    import time

    spec, path = artifact
    beats = []
    solve = builder_mod._solve_position

    def slow(*a, **k):
        for _ in range(6):
            time.sleep(0.05)
            marker = read_pending(path)
            beats.append(marker.heartbeat)
        return solve(*a, **k)

    monkeypatch.setattr(builder_mod, "_solve_position", slow)
    update_scenario_grid_file(path, _portfolio(extra=(_sb2(),)), _with_fixings(spec, sb2=_sb2_history(spec)), at=AT,
                              spots={"IDX": S1}, heartbeat=0.02)
    assert len(set(beats)) >= 3 and beats == sorted(beats)
    assert read_pending(path) is None                          # the last beat never outlives the save


def test_saving_a_book_over_the_artifact_removes_a_stale_marker(artifact):
    """A rebuild (any save of a book over the artifact) replaces what a failed or stalled update was about."""
    spec, path = artifact
    write_pending(path, _marker(state="failed", error="ValidationError: no spot"))
    rebuilt = load_scenario_grid(path)
    rebuilt.save(path)
    assert read_pending(path) is None
    other = path.with_name("other.npz")
    write_pending(path, _marker())
    rebuilt.save(other)                                         # a save elsewhere leaves this artifact's marker
    assert read_pending(path) is not None and read_pending(other) is None
