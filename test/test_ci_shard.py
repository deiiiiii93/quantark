"""Tests for the duration-balanced CI sharding plugin (test/ci_shard.py)."""

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from ci_shard import _parse_shard, load_durations, select_shard


@dataclass(frozen=True)
class _Item:
    nodeid: str


def _items():
    items = []
    for m in range(6):
        for t in range(10):
            items.append(_Item(f"test/test_m{m}.py::test_{t}"))
    items.append(_Item("test/test_big.py::test_huge"))
    return items


DURATIONS = {"test/test_big.py::test_huge": 100.0, "test/test_m0.py::test_3": 20.0}
DEFAULT = 1.0


@pytest.mark.parametrize("n", [1, 2, 3, 7, 12])
def test_shards_partition_the_items(n):
    items = _items()
    shards = [select_shard(items, k, n, DURATIONS, DEFAULT) for k in range(1, n + 1)]
    flat = [i for s in shards for i in s]
    assert len(flat) == len(set(flat)) == len(items)
    assert set(flat) == set(items)


def test_selection_is_deterministic():
    items = _items()
    assert select_shard(items, 2, 3, DURATIONS, DEFAULT) == select_shard(list(items), 2, 3, DURATIONS, DEFAULT)


def test_longest_unit_runs_first_in_its_shard():
    items = _items()
    owner = next(
        s for s in (select_shard(items, k, 3, DURATIONS, DEFAULT) for k in (1, 2, 3))
        if _Item("test/test_big.py::test_huge") in s
    )
    assert owner[0].nodeid == "test/test_big.py::test_huge"


def test_a_modules_tests_stay_in_collection_order_within_a_shard():
    items = _items()
    for k in (1, 2, 3):
        shard = select_shard(items, k, 3, DURATIONS, DEFAULT)
        for m in range(6):
            mine = [i for i in shard if i.nodeid.startswith(f"test/test_m{m}.py")]
            assert mine == [i for i in items if i in mine]


def test_shards_are_balanced():
    items = _items()
    loads = [
        sum(DURATIONS.get(i.nodeid, DEFAULT) for i in select_shard(items, k, 2, DURATIONS, DEFAULT))
        for k in (1, 2)
    ]
    # 179 s total (59 x 1 s, 20 s, 100 s): the best split is 100 / 79.
    assert sorted(loads) == [79.0, 100.0]


@pytest.mark.parametrize("spec", ["0/3", "4/3", "3", "a/b"])
def test_bad_shard_specs_are_refused(spec):
    with pytest.raises(ValueError):
        _parse_shard(spec)


def test_shipped_durations_file_loads(tmp_path):
    durations, default = load_durations()
    assert default > 0 and all(v >= 0 for v in durations.values())
    path = tmp_path / "d.json"
    path.write_text(json.dumps({"default": 0.5, "durations": {"a::b": 2.0}}))
    assert load_durations(str(path)) == ({"a::b": 2.0}, 0.5)


def test_slow_test_trace_reaches_the_log_once_and_the_worker_continues(tmp_path):
    (tmp_path / "test_probe.py").write_text(
        "import time\n"
        "def test_slow():\n"
        "    time.sleep(0.4)\n"
        "def test_next():\n"
        "    pass\n"
    )
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "ci_shard", "-n1", "--max-worker-restart=0",
         "--trace-after=0.1", "-q", "test_probe.py"],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(Path(__file__).parent)},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60,
    )
    assert run.returncode == 0, run.stdout
    assert run.stdout.count("Still running after 0.1s: test_probe.py::test_slow") == 1
    assert "in test_slow" in run.stdout
    assert "2 passed" in run.stdout


def test_merge_unions_shards_and_keeps_an_exact_default(tmp_path):
    from ci_shard import _write, merge

    a, b, out = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "out.json"
    _write(str(a), {"x::1": 2.0, "x::2": 0.01, "x::3": 0.03}, small_count=0, small_total=0.0)
    _write(str(b), {"y::1": 5.0, "y::2": 0.02, "x::1": 9.0}, small_count=0, small_total=0.0)
    assert merge(str(out), [str(a), str(b)]) == 2
    durations, default = load_durations(str(out))
    assert durations == {"x::1": 2.0, "y::1": 5.0}  # the first file wins an overlap
    assert default == pytest.approx(0.02)  # mean of 0.01, 0.03, 0.02

