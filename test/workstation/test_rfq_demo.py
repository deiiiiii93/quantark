"""``python -m quantark.workstation --rfq`` and the RFQ workstation demo (spec AC10, AC10b)."""
import json
import os
import pathlib
import subprocess
import sys

from datetime import datetime, timezone

import pytest

from quantark.rfq.catalog import PRODUCT_SPECS
from quantark.util.exceptions import ValidationError
from quantark.workstation.__main__ import main, serve_artifact, serve_rfq, wait_for_snapshot
from quantark.workstation.prices import PriceBoard
from quantark.workstation.screens.rfq import RFQScreen
from workstation.synthetic import make_book

REPO_ROOT = pathlib.Path(__file__).parents[2]


@pytest.fixture()
def artifact(tmp_path):
    from quantark.execution.scenario_grid.artifact import save_scenario_grid
    return save_scenario_grid(make_book(), tmp_path / "book.npz")


def _served(monkeypatch):
    import quantark.workstation.__main__ as entry
    seen = []

    def fake(handle):
        seen.append(handle)
        handle.close()

    monkeypatch.setattr(entry, "run_until_interrupt", fake)
    return seen


def test_rfq_alone_serves_on_a_manual_feed_and_the_real_clock(tmp_path):
    handle = serve_rfq(tmp_path / "b.json", poll_interval=0.05)
    try:
        message = wait_for_snapshot(handle, timeout=30.0)
        assert message["screen"] == "rfq"
        assert message["feed"]["source"] == "manual" and message["feed"]["simulated_clock"] is False
        assert message["data"]["simulated"] is False
    finally:
        handle.close()


def test_rfq_beside_a_simulated_artifact_refuses_a_blank_spot(artifact, tmp_path):
    rfq = RFQScreen(tmp_path / "b.json")
    handle = serve_artifact(artifact, poll_interval=0.05, extra_screens=[rfq])
    try:
        message = wait_for_snapshot(handle, timeout=30.0, tab="r", screen="rfq")
        assert message["data"]["simulated"] is True
        values = dict(PRODUCT_SPECS["european_vanilla_option"].example, spot="")
        with pytest.raises(ValidationError, match="simulated"):
            rfq.act("submit", {"product_type": "european_vanilla_option", "values": values},
                    PriceBoard(), datetime.now(timezone.utc))
    finally:
        handle.close()


def test_the_command_serves_rfq_alone(tmp_path, monkeypatch, capsys):
    seen = _served(monkeypatch)
    assert main(["--rfq", str(tmp_path / "b.json")]) == 0
    assert [s.name for s in seen[0]._ws.hub.screens] == ["rfq"]
    out = capsys.readouterr().out
    assert "SIMULATED" not in out and "b.json" in out


def test_the_command_serves_both_screens_and_warns(artifact, tmp_path, monkeypatch, capsys):
    seen = _served(monkeypatch)
    assert main([str(artifact), "--rfq", str(tmp_path / "b.json")]) == 0
    assert [s.name for s in seen[0]._ws.hub.screens] == ["scenario-grid", "rfq"]
    out = capsys.readouterr().out
    assert "SIMULATED" in out and "type spot" in out


def test_the_command_needs_an_artifact_or_rfq(capsys):
    assert main([]) == 2
    assert "artifact" in capsys.readouterr().err


def test_an_unreadable_blotter_exits_nonzero(tmp_path, capsys):
    bad = tmp_path / "b.json"
    bad.write_text("{nope")
    assert main(["--rfq", str(bad)]) == 2
    err = capsys.readouterr().err
    assert "blotter" in err and "Traceback" not in err


def test_the_rfq_demo_check_runs():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO_ROOT), env.get("PYTHONPATH")) if p)
    result = subprocess.run([sys.executable, str(REPO_ROOT / "example" / "workstation" / "rfq_workstation_demo.py"),
                             "--check"], capture_output=True, text=True, timeout=600, env=env)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert any(line.startswith("OK http://127.0.0.1:") for line in lines), result.stdout
    assert sum(line.startswith("RFQ ") for line in lines) == len(PRODUCT_SPECS)
    assert all(" solved " in line for line in lines if line.startswith("RFQ ")), result.stdout
