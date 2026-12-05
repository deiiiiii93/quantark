"""``python -m quantark.workstation``: argument errors and serving a saved artifact."""
import numpy as np
import pytest

from quantark.execution.scenario_grid.artifact import load_scenario_grid, save_scenario_grid
from quantark.workstation.__main__ import main, serve_artifact, wait_for_snapshot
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


def test_serve_artifact_delivers_a_snapshot(artifact):
    handle = serve_artifact(artifact, poll_interval=0.05)
    try:
        assert handle.url.startswith("http://127.0.0.1:")
        message = wait_for_snapshot(handle, timeout=30.0)
        assert message["data"] is not None
    finally:
        handle.close()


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
