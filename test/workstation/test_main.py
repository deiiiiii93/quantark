"""``python -m quantark.workstation``: argument errors and serving a saved artifact."""
import numpy as np
import pytest

from quantark.execution.scenario_grid.artifact import load_scenario_grid, save_scenario_grid
from quantark.util.exceptions import ValidationError
from quantark.workstation import ManualFeed, serve
from quantark.workstation.__main__ import main, serve_artifact, wait_for_snapshot
from quantark.workstation.screen import Screen
from workstation.synthetic import make_book


@pytest.fixture()
def artifact(tmp_path):
    return save_scenario_grid(make_book(), tmp_path / "book.npz")


def test_missing_artifact_exits_nonzero_with_a_message(tmp_path, capsys):
    code = main([str(tmp_path / "nope.npz")])
    err = capsys.readouterr().err
    assert code != 0
    assert "nope.npz" in err
    assert "Traceback" not in err


def test_unreadable_artifact_exits_nonzero(tmp_path, capsys):
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not an npz")
    assert main([str(bad)]) != 0
    assert "Traceback" not in capsys.readouterr().err


def test_bad_port_is_an_argument_error(artifact):
    with pytest.raises(SystemExit) as exc:
        main([str(artifact), "--port", "x"])
    assert exc.value.code != 0


def test_serve_artifact_delivers_a_snapshot_labelled_as_a_simulation(artifact):
    handle = serve_artifact(artifact, poll_interval=0.05)
    try:
        assert handle.url.startswith("http://127.0.0.1:")
        message = wait_for_snapshot(handle, timeout=30.0)
        assert message["data"] is not None
        assert message["feed"]["source"] == "replay" and message["feed"]["simulated_clock"] is True
    finally:
        handle.close()


def test_manual_mode_takes_typed_prices_on_the_wall_clock(artifact):
    from datetime import datetime, timezone

    handle = serve_artifact(artifact, manual=True, poll_interval=0.05)
    try:
        message = wait_for_snapshot(handle, timeout=30.0)
        assert message["feed"]["source"] == "manual" and message["feed"]["simulated_clock"] is False
        shown = datetime.fromisoformat(message["now"])
        assert abs((shown - datetime.now(timezone.utc)).total_seconds()) < 60
        assert all(u["price"]["state"] == "no_price" for u in message["data"]["underlyings"])
    finally:
        handle.close()


def test_the_command_warns_that_the_default_feed_is_simulated(artifact, capsys, monkeypatch):
    import quantark.workstation.__main__ as entry

    monkeypatch.setattr(entry, "run_until_interrupt", lambda handle: handle.close())
    assert main([str(artifact)]) == 0
    out = capsys.readouterr().out
    assert "SIMULATED" in out and "--manual" in out
    assert main([str(artifact), "--manual"]) == 0
    assert "SIMULATED" not in capsys.readouterr().out


def test_walk_stays_inside_each_spot_axis(artifact):
    from quantark.workstation.__main__ import random_walk_series
    book = load_scenario_grid(artifact)
    series = random_walk_series(book, length=500, seed=1)
    assert set(series) == set(book.grids)
    for name, values in series.items():
        lo, hi = book.grids[name].spots[0], book.grids[name].spots[-1]
        assert len(values) == 500
        assert np.all((np.asarray(values) >= lo) & (np.asarray(values) <= hi))
        assert values[0] == book.grids[name].spot0


def test_walk_loops_without_a_jump(artifact):
    from quantark.workstation.__main__ import random_walk_series
    book = load_scenario_grid(artifact)
    for values in random_walk_series(book, length=500, seed=1).values():
        steps = np.abs(np.diff(np.asarray(values)))
        assert abs(values[0] - values[-1]) <= steps.max()          # the replay wraps to its start smoothly


class Named(Screen):
    name, mnemonic = "other", "OTHER"

    def default_view(self):
        return {}

    def validate_view(self, view):
        return {}

    def snapshot(self, prices, view, now):
        return {"screen": self.name}


class First(Named):
    name, mnemonic = "first", "FIRST"


def test_wait_for_snapshot_can_read_a_named_screen():
    handle = serve([First(), Named()], ManualFeed(), poll_interval=0.05)
    try:
        assert wait_for_snapshot(handle, timeout=10.0)["screen"] == "first"
        message = wait_for_snapshot(handle, timeout=10.0, tab="t2", screen="other")
        assert message["screen"] == "other" and message["data"] == {"screen": "other"}
        with pytest.raises(ValidationError):
            wait_for_snapshot(handle, timeout=10.0, tab="t3", screen="nope")
    finally:
        handle.close()
