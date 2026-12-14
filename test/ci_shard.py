"""Duration-balanced test sharding for CI.

The full suite is ~9 worker-hours on a GitHub-hosted runner, so CI splits it
into shards that run as parallel jobs. Four options, all no-ops by default:

``--shard=K/N``
    Run only shard ``K`` (1-based) of ``N``. Tests are packed into shards by
    their recorded duration (longest-processing-time first), so every shard
    finishes at about the same time. The packing unit is a whole module, or a
    contiguous run of a large module's tests, so module-scoped fixtures are not
    rebuilt in every shard. Every xdist worker computes the same selection
    because collection order is deterministic.

``--max-recorded-duration=SECONDS``
    Deselect tests whose recorded duration is at least ``SECONDS``. The
    compatibility jobs (the non-primary Python versions) use it to skip the
    heavy numerics tests, which run once on the primary version instead. The
    light tests of a heavy module stay, so a module fixture they share with a
    deselected heavy test is still built (a few study modules pay ~1 min).

``--store-durations=PATH``
    Record every test's setup + call + teardown time to ``PATH`` as JSON, in
    the format read back from ``test/ci_durations.json``. Every CI test job
    stores one and uploads it as a ``durations-*`` artifact.

``--trace-after=SECONDS``
    Print the running test and its stacks once after the threshold. A Python
    timer takes the GIL before walking frames. The native timer used by
    faulthandler_timeout can hang mid-dump on busy workers. A native call
    holding the GIL delays this diagnostic until it releases the GIL.

``test/ci_durations.json`` holds GitHub-runner seconds, merged from the
artifacts of a push run's 3.12 shards, which between them run every test
once. Refresh it after large test changes::

    gh run download <run-id> -p 'durations-test-*' -D /tmp/durations
    python test/ci_shard.py merge test/ci_durations.json /tmp/durations/*/*.json

Use runner timings, not a laptop's: CI runs the pure-Python mesh kernel and
pays more per test, so local timings misjudge both the balance and the
``--max-recorded-duration`` threshold, which is in the file's units. Tests
absent from the file count as its ``default`` duration, which keeps new tests
in every job's selection until the file is refreshed.
"""

from __future__ import annotations

import faulthandler
import heapq
import json
import os
import threading
import time
from collections import defaultdict

import pytest

DURATIONS_FILE = os.path.join(os.path.dirname(__file__), "ci_durations.json")
# Entries below this are left out of the shipped file to keep it small; they
# are represented by the file's ``default`` (their mean).
STORE_MIN_SECONDS = 0.05
# Each shard is filled from about this many units, so one big unit cannot
# unbalance it.
UNITS_PER_SHARD = 8


def pytest_addoption(parser):
    group = parser.getgroup("ci_shard", "duration-balanced CI sharding")
    group.addoption("--shard", default=None, metavar="K/N",
                    help="run only shard K (1-based) of N, balanced by recorded duration")
    group.addoption("--max-recorded-duration", type=float, default=None, metavar="SECONDS",
                    help="deselect tests whose recorded duration is at least SECONDS")
    group.addoption("--store-durations", default=None, metavar="PATH",
                    help="write per-test durations (setup+call+teardown) to PATH as JSON")
    group.addoption("--trace-after", type=float, default=0, metavar="SECONDS",
                    help="dump worker stacks once when a test runs past this many seconds")


def _parse_shard(spec):
    try:
        k, n = (int(x) for x in spec.split("/"))
    except ValueError:
        raise ValueError(f"--shard expects K/N, got {spec!r}") from None
    if not 1 <= k <= n:
        raise ValueError(f"--shard {spec!r}: need 1 <= K <= N")
    return k, n


def load_durations(path=DURATIONS_FILE):
    """Return ``(durations, default)`` from a durations JSON file."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data["durations"], float(data["default"])


def _units(items, durations, default, cap):
    """Split items into packing units: a module, or contiguous runs of one."""
    by_module = defaultdict(list)
    for item in items:  # dict preserves collection order of first appearance
        by_module[_module(item)].append(item)
    units = []
    for module_items in by_module.values():
        run, run_time = [], 0.0
        for item in module_items:
            t = durations.get(item.nodeid, default)
            if run and run_time + t > cap:
                units.append((run_time, run))
                run, run_time = [], 0.0
            run.append(item)
            run_time += t
        if run:
            units.append((run_time, run))
    return units


def _module(item):
    return item.nodeid.split("::", 1)[0]


def select_shard(items, k, n, durations, default):
    """Return the items of shard ``k`` of ``n`` (1-based), LPT-balanced.

    The shard's units come back longest first (each unit's tests stay in
    collection order), so xdist starts the longest tests at once instead of
    leaving one to finish long after the rest of the shard.
    """
    total = sum(durations.get(i.nodeid, default) for i in items)
    cap = max(total / (n * UNITS_PER_SHARD), 1e-9)
    units = _units(items, durations, default, cap)
    # Longest first; ties broken by the first nodeid so every process agrees.
    units.sort(key=lambda u: (-u[0], u[1][0].nodeid))
    heap = [(0.0, s) for s in range(n)]
    chosen = []
    for unit_time, unit_items in units:
        load, shard = heapq.heappop(heap)
        if shard == k - 1:
            chosen.extend(unit_items)
        heapq.heappush(heap, (load + unit_time, shard))
    return chosen


def pytest_configure(config):
    path = config.getoption("store_durations")
    # Under xdist only the controller (no ``workerinput``) sees every report.
    if path and not hasattr(config, "workerinput"):
        config.pluginmanager.register(_DurationRecorder(path), "ci_shard_recorder")
    seconds = config.getoption("trace_after")
    if seconds > 0:
        stderr = os.dup(2)
        config.add_cleanup(lambda: os.close(stderr))
        config.pluginmanager.register(_SlowTestTrace(seconds, stderr), "ci_slow_test_trace")


class _SlowTestTrace:
    def __init__(self, seconds, stderr):
        self.seconds = seconds
        self.stderr = stderr

    def _dump(self, nodeid):
        os.write(self.stderr, f"\nStill running after {self.seconds:g}s: {nodeid}\n".encode())
        faulthandler.dump_traceback(file=self.stderr)

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(self, item):
        timer = threading.Timer(self.seconds, self._dump, args=(item.nodeid,))
        timer.daemon = True
        timer.start()
        try:
            yield
        finally:
            timer.cancel()
            timer.join()


@pytest.hookimpl(trylast=True)  # after -m / -k deselection, so shards balance what runs
def pytest_collection_modifyitems(config, items):
    shard = config.getoption("shard")
    max_duration = config.getoption("max_recorded_duration")
    if shard is None and max_duration is None:
        return
    durations, default = load_durations()
    keep = list(items)
    if max_duration is not None:
        keep = [i for i in keep if durations.get(i.nodeid, default) < max_duration]
    if shard is not None:
        k, n = _parse_shard(shard)
        keep = select_shard(keep, k, n, durations, default)
    kept = {id(i) for i in keep}
    deselected = [i for i in items if id(i) not in kept]
    if deselected:
        config.hook.pytest_deselected(items=deselected)
    items[:] = keep


class _DurationRecorder:
    """Sum setup + call + teardown per test and write them out.

    The file is also rewritten every ``FLUSH_SECONDS`` while tests run, so a
    job killed at its time limit still leaves the timings of what finished.
    """

    FLUSH_SECONDS = 60.0

    def __init__(self, path):
        self.path = path
        self.seconds = defaultdict(float)
        self.last_flush = time.monotonic()

    def pytest_runtest_logreport(self, report):
        self.seconds[report.nodeid] += report.duration
        if report.when == "teardown" and time.monotonic() - self.last_flush > self.FLUSH_SECONDS:
            self.flush()

    def pytest_sessionfinish(self):
        self.flush()

    def flush(self):
        self.last_flush = time.monotonic()
        if self.seconds:
            _write(self.path, dict(self.seconds), small_count=0, small_total=0.0)


def _write(path, seconds, small_count, small_total):
    """Write ``seconds`` in the durations format, folding small entries into ``default``.

    ``small_count`` / ``small_total`` carry small entries already folded away
    (by an earlier write), so merged files keep an exact mean.
    """
    kept = {k: round(v, 3) for k, v in sorted(seconds.items()) if v >= STORE_MIN_SECONDS}
    small = [v for v in seconds.values() if v < STORE_MIN_SECONDS]
    small_count += len(small)
    small_total += sum(small)
    default = round(small_total / small_count, 4) if small_count else STORE_MIN_SECONDS
    data = {"default": default, "durations": kept,
            "small_count": small_count, "small_total": round(small_total, 3)}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=0, sort_keys=True)
        fh.write("\n")


def merge(out_path, in_paths):
    """Merge stored durations files (disjoint shards; on overlap the first wins)."""
    seconds, small_count, small_total = {}, 0, 0.0
    for path in in_paths:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        for nodeid, t in data["durations"].items():
            seconds.setdefault(nodeid, t)
        small_count += data.get("small_count", 0)
        small_total += data.get("small_total", 0.0)
    _write(out_path, seconds, small_count, small_total)
    return len(seconds)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 4 or sys.argv[1] != "merge":
        sys.exit("usage: python test/ci_shard.py merge OUT.json IN.json [IN.json ...]")
    print(f"{merge(sys.argv[2], sys.argv[3:])} timed tests -> {sys.argv[2]}")
