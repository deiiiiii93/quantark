"""Scenario-grid screen and its book source (T6, spec AC5 swap parts, alerts)."""
import dataclasses
import http.client
import json
import os
import time
from datetime import timedelta

import pytest

from workstation.synthetic import at, idx_grid, make_book, smile_grid

from quantark.execution.scenario_grid.artifact import save_scenario_grid
from quantark.execution.scenario_grid.query import query
from quantark.util.exceptions import ValidationError
from quantark.workstation import ManualFeed, PriceBoard, ScreenContext, serve
from quantark.workstation.screens.scenario_grid.screen import ScenarioGridScreen
from quantark.workstation.screens.scenario_grid.source import ArtifactWatcher

NOW = at(0, 10, 10)


def _save(book, path, bump=0):
    save_scenario_grid(book, path)
    stamp = time.time() + bump
    os.utime(path, (stamp, stamp))          # a distinct mtime even on a coarse filesystem clock
    return path


@pytest.fixture()
def artifact(tmp_path, book):
    return _save(book, tmp_path / "book.npz")


# --- the watcher ----------------------------------------------------------------------------------------------------

def test_watcher_loads_on_start_and_reports_version_one(artifact):
    watcher = ArtifactWatcher(artifact)
    book, version = watcher.current()
    assert sorted(book.grids) == ["IDX", "SMILE"] and version == 1 and watcher.error is None


def test_watcher_refuses_a_missing_or_corrupt_first_artifact(tmp_path):
    with pytest.raises(ValidationError):
        ArtifactWatcher(tmp_path / "nope.npz")
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not a grid")
    with pytest.raises(ValidationError):
        ArtifactWatcher(bad)


def test_a_new_file_is_loaded_only_once_it_is_stable(artifact):
    watcher = ArtifactWatcher(artifact)
    _save(make_book(IDX=idx_grid()), artifact, bump=5)
    watcher.poll_once()
    assert watcher.current()[1] == 1                       # first sighting: wait for it to settle
    watcher.poll_once()
    book, version = watcher.current()
    assert version == 2 and sorted(book.grids) == ["IDX"]


def test_a_partial_write_is_not_loaded_and_a_corrupt_file_keeps_the_old_book(artifact):
    watcher = ArtifactWatcher(artifact)
    data = artifact.read_bytes()
    artifact.write_bytes(data[: len(data) // 3])            # mid-write
    os.utime(artifact, (time.time() + 5, time.time() + 5))
    watcher.poll_once()
    assert watcher.current()[1] == 1 and watcher.error is None
    watcher.poll_once()                                     # stable but corrupt: refused, old book kept
    book, version = watcher.current()
    assert version == 1 and sorted(book.grids) == ["IDX", "SMILE"] and watcher.error
    _save(make_book(IDX=idx_grid()), artifact, bump=10)    # the writer finishes: retried, loaded, error cleared
    watcher.poll_once()
    watcher.poll_once()
    assert watcher.current()[1] == 2 and watcher.error is None


def test_a_vanished_file_keeps_the_book_and_says_so(artifact):
    watcher = ArtifactWatcher(artifact)
    artifact.unlink()
    watcher.poll_once()
    assert watcher.current()[1] == 1 and "missing" in watcher.error


# --- the screen without a socket ------------------------------------------------------------------------------------

class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def _screen(path, clock):
    screen = ScenarioGridScreen(path, interval=3600)
    screen.start(ScreenContext(clock=clock, notify=lambda: None))
    return screen


def test_screen_contract_basics(artifact):
    screen = _screen(artifact, Clock(NOW))
    try:
        assert screen.name == "scenario-grid" and screen.mnemonic == "SGRID" and screen.version() == 1
        view = screen.validate_view(screen.default_view())
        assert view["selected"] == "IDX" and view["stop"] == "now"
        with pytest.raises(ValidationError):
            screen.validate_view({"selected": "NOPE"})
        prices = PriceBoard()
        prices.update({"IDX": 101.3, "SMILE": 99.7}, NOW)
        data = screen.snapshot(prices, view, NOW)
        idx = next(u for u in data["underlyings"] if u["name"] == "IDX")
        assert idx["exposure"]["pv"] == query(make_book().grids["IDX"], 101.3, NOW).pv
        assert data["artifact"]["version"] == 1 and data["artifact"]["error"] is None
        assert "QA.register" in screen.script() and screen.styles()
    finally:
        screen.stop()


class Swapping:
    """A book source that swaps on every read: a screen must read book and version as one pair."""

    def __init__(self):
        self.books = [make_book(IDX=idx_grid()), make_book()]
        self.calls = 0

    def current(self):
        self.calls += 1
        k = self.calls % 2
        return self.books[k], k + 1


def test_snapshot_and_panel_read_the_book_and_its_version_as_one_pair():
    screen = ScenarioGridScreen(Swapping())
    screen.start(ScreenContext(clock=Clock(NOW), notify=lambda: None))
    prices = PriceBoard()
    prices.update({"IDX": 101.3, "SMILE": 99.7}, NOW)
    for _ in range(4):
        data = screen.snapshot(prices, {}, NOW)
        names = [u["name"] for u in data["underlyings"]]
        assert names == (["IDX"] if data["artifact"]["version"] == 1 else ["IDX", "SMILE"])
    shown = [screen.panel("SMILE/gate", {}) for _ in range(4)]      # SMILE exists only in version 2
    assert sum(s is None for s in shown) == 2 and all("GATE" in s for s in shown if s is not None)


def _keys(alerts):
    return {a.key: a for a in alerts}


def test_alerts_cover_prices_gate_and_previous_session(artifact):
    clock = Clock(NOW)
    screen = _screen(artifact, clock)
    try:
        prices = PriceBoard()
        prices.update({"IDX": 101.3}, NOW - timedelta(seconds=30))
        alerts = _keys(screen.alerts(prices, NOW))
        assert alerts["price:IDX"].severity == "warn" and "stale" in alerts["price:IDX"].text
        assert "no price" in alerts["price:SMILE"].text
        assert "1 failed the gate" in alerts["coverage:IDX"].text and "1 uncovered" in alerts["coverage:IDX"].text
        assert "coverage:SMILE" not in alerts and "previous-session" not in alerts
        prices.update({"IDX": 150.0, "SMILE": 99.7}, NOW)
        alerts = _keys(screen.alerts(prices, NOW))
        assert "outside" in alerts["price:IDX"].text and "price:SMILE" not in alerts
        prices.update({"IDX": 101.3, "SMILE": 99.7}, at(1, 10))
        clock.t = at(1, 10)
        alerts = _keys(screen.alerts(prices, at(1, 10)))
        assert alerts["previous-session"].severity == "warn" and "price:IDX" not in alerts
    finally:
        screen.stop()


def test_a_load_failure_is_an_error_alert_until_it_clears(artifact):
    screen = _screen(artifact, Clock(NOW))
    try:
        artifact.write_bytes(b"garbage")
        os.utime(artifact, (time.time() + 5, time.time() + 5))
        screen.source.poll_once()
        screen.source.poll_once()
        alerts = _keys(screen.alerts(PriceBoard(), NOW))
        assert alerts["load"].severity == "error" and "failed to load" in alerts["load"].text
        _save(make_book(), artifact, bump=10)
        screen.source.poll_once()
        screen.source.poll_once()
        assert "load" not in _keys(screen.alerts(PriceBoard(), NOW))
    finally:
        screen.stop()


def _marker(**kw):
    from quantark.execution.scenario_grid.pending import PendingUpdate

    base = dict(state="pending", at=at(0, 10, 30), started=1000.0, heartbeat=1010.0, pid=4242, host="desk-1",
                underlyings=("IDX",), total=2, done=1, solving="sb2", label="10:30 bookings")
    base.update(kw)
    return PendingUpdate(**base)


def test_a_pending_update_is_an_alert_with_its_progress_until_the_marker_goes(artifact):
    from quantark.execution.scenario_grid.pending import clear_pending, write_pending

    watcher = ArtifactWatcher(artifact, interval=3600, wall_clock=lambda: 1018.0, stall_after=30.0)
    screen = ScenarioGridScreen(watcher)
    screen.start(ScreenContext(clock=Clock(NOW), notify=lambda: None))
    try:
        assert "grid-update" not in _keys(screen.alerts(PriceBoard(), NOW))
        write_pending(artifact, _marker())
        alert = _keys(screen.alerts(PriceBoard(), NOW))["grid-update"]
        assert alert.severity == "warn"
        for text in ("10:30:00", "10:30 bookings", "solving sb2 (2 of 2)", "18 s", "IDX", "before"):
            assert text in alert.text, text
        clear_pending(artifact)
        assert "grid-update" not in _keys(screen.alerts(PriceBoard(), NOW))
    finally:
        screen.stop()


@pytest.mark.parametrize("marker, word", [(dict(state="failed", error="ValidationError: no spot"), "FAILED"),
                                          (dict(heartbeat=900.0), "stalled")])
def test_a_failed_or_stalled_update_is_an_error(artifact, marker, word):
    from quantark.execution.scenario_grid.pending import write_pending

    watcher = ArtifactWatcher(artifact, interval=3600, wall_clock=lambda: 1018.0, stall_after=30.0)
    screen = ScenarioGridScreen(watcher)
    screen.start(ScreenContext(clock=Clock(NOW), notify=lambda: None))
    try:
        write_pending(artifact, _marker(**marker))
        alert = _keys(screen.alerts(PriceBoard(), NOW))["grid-update"]
        assert alert.severity == "error" and word in alert.text
        assert ("no spot" in alert.text) if word == "FAILED" else ("118 s" in alert.text and "4242" in alert.text)
    finally:
        screen.stop()


def test_hostile_names_reach_alerts_as_plain_text(tmp_path):
    name = "<img src=x onerror=alert(1)>"
    path = _save(make_book(**{name: idx_grid(name=name)}), tmp_path / "h.npz")
    screen = _screen(path, Clock(NOW))
    try:
        alerts = _keys(screen.alerts(PriceBoard(), NOW))
        assert alerts[f"price:{name}"].text.startswith(name)          # data; the page sets it with textContent
    finally:
        screen.stop()


# --- over a real socket ---------------------------------------------------------------------------------------------

class Stream:
    def __init__(self, handle, tab):
        self.conn = http.client.HTTPConnection("127.0.0.1", handle.port, timeout=10)
        self.conn.request("GET", f"/stream?tab={tab}", headers={"Host": f"127.0.0.1:{handle.port}"})
        self.response = self.conn.getresponse()

    def next(self, predicate=lambda m: True, timeout=10.0):
        deadline = time.monotonic() + timeout
        data = []
        while time.monotonic() < deadline:
            line = self.response.fp.readline().decode()
            if not line:
                break
            line = line.rstrip("\n")
            if line.startswith("data: "):
                data.append(line[6:])
            elif line == "" and data:
                message = json.loads("\n".join(data))
                data = []
                if predicate(message):
                    return message
        raise AssertionError("no matching message")

    def close(self):
        self.conn.close()


def _post_view(handle, tab, view):
    conn = http.client.HTTPConnection("127.0.0.1", handle.port, timeout=5)
    body = json.dumps({"tab": tab, "screen": "scenario-grid", "view": view})
    conn.request("POST", "/view", body=body, headers={"Host": f"127.0.0.1:{handle.port}",
                                                      "X-Workstation-Token": handle.token,
                                                      "Content-Type": "application/json"})
    response = conn.getresponse()
    payload = json.loads(response.read() or b"null")
    conn.close()
    return response.status, payload


def test_a_swap_that_drops_things_resets_the_view_and_a_corrupt_file_keeps_serving(artifact):
    screen = ScenarioGridScreen(artifact, interval=0.05)
    handle = serve([screen], ManualFeed({"IDX": 101.3, "SMILE": 99.7}), clock=lambda: NOW, poll_interval=0.05)
    try:
        stream = Stream(handle, "t1")
        first = stream.next(lambda m: m["data"] is not None)
        assert [u["name"] for u in first["data"]["underlyings"]] == ["IDX", "SMILE"]
        status, body = _post_view(handle, "t1", {"selected": "SMILE", "states": {"IDX": {"sb1": "ki"}},
                                                 "stop": "2026-09-15T13:45:00+08:00"})
        assert status == 200 and body["view"]["selected"] == "SMILE"
        stream.next(lambda m: m["data"] and m["data"]["view"]["selected"] == "SMILE")
        idx = idx_grid()
        smaller = dataclasses.replace(idx, positions=idx.positions[1:])    # sb1 gone, SMILE gone, 13:45 gone
        _save(make_book(IDX=smaller), artifact, bump=5)
        swapped = stream.next(lambda m: m["data"] and m["data"]["artifact"]["version"] == 2)
        view = swapped["data"]["view"]
        assert view["selected"] == "IDX" and view["states"] == {} and view["stop"] == "now"
        assert [u["name"] for u in swapped["data"]["underlyings"]] == ["IDX"] and "error" not in swapped
        artifact.write_bytes(b"corrupt")
        os.utime(artifact, (time.time() + 10, time.time() + 10))
        broken = stream.next(lambda m: any(a["key"] == "load" for a in m["alerts"]))
        assert broken["data"]["artifact"]["version"] == 2 and broken["data"]["underlyings"][0]["exposure"]
        stream.close()
    finally:
        handle.close()
