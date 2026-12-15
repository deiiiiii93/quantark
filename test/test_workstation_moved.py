"""The workstation is a package of its own, ``quantark-workstation``: what is left here says so and nothing else."""
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SAID = ("quantark-workstation", "pip install quantark-workstation", "import quantark_workstation")


def _run(*args, cwd=None):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [cwd and str(cwd), str(ROOT)]))}
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, timeout=120, env=env)


@pytest.mark.parametrize("name", ["quantark.workstation", "quantark.workstation.screens.hedge",
                                  "quantark.workstation.__main__"])
def test_an_old_import_says_where_the_workstation_went(name):
    with pytest.raises(ImportError) as caught:
        importlib.import_module(name)
    assert all(text in str(caught.value) for text in SAID)


@pytest.mark.parametrize("args", [(), ("book.npz", "--manual"), ("--rfq", "rfq_blotter.json")])
def test_the_old_command_says_so_and_ends(args):
    done = _run("-m", "quantark.workstation", *args)
    assert done.returncode == 2 and done.stdout == ""
    assert all(text in done.stderr for text in SAID)
    assert "Traceback" not in done.stderr and "Error while finding" not in done.stderr


def test_another_command_that_imports_it_gets_the_error(tmp_path):
    """Its package may catch the ImportError: the program goes on."""
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "__init__.py").write_text(
        "try:\n    import quantark.workstation\nexcept ImportError:\n    pass\n", encoding="utf-8")
    (tmp_path / "other" / "__main__.py").write_text("print('went on')\n", encoding="utf-8")
    done = _run("-m", "other", cwd=tmp_path)
    assert (done.returncode, done.stdout.strip()) == (0, "went on"), done.stderr


def test_nothing_else_is_left():
    assert [p.name for p in (ROOT / "quantark" / "workstation").rglob("*.py")] == ["__init__.py"]
    for folder in ("test", "example", "docs"):
        assert not list((ROOT / folder / "workstation").rglob("*.py"))
