"""Workstation speed (spec AC10): snapshot build time and price -> push latency on a saved artifact.

Not collected by pytest (no ``test_`` prefix). Build the 100-position artifact once with
``test/execution/benchmark_scenario_grid.py``'s book (save it outside the repo), then run from the repo root:

    python test/workstation/benchmark_workstation.py ARTIFACT [--n 200] [--json out.json]

Both arms run back to back in one process (one machine window):

- snapshot: ``build_snapshot`` for three views (NOW in Split; a pinned close read AFTER; Blotter with the first
  underlying open), ``--n`` times each after one warm-up call; milliseconds.
- push: a real server on 127.0.0.1 with a ``ManualFeed``; each sample POSTs ``/price`` with a new price and times
  until the stream delivers the snapshot carrying that price. Samples are 0.3 s apart, so the hub's push throttle
  (at most 4 pushes a second per tab) and its 1 s refresh tick are part of what is measured, as a trader sees them.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import platform
import queue
import statistics
import threading
import time
from datetime import timedelta
from pathlib import Path


def _summary(values_ms):
    values = sorted(values_ms)
    p95 = values[min(len(values) - 1, int(round(0.95 * (len(values) - 1))))]
    return {"n": len(values), "median_ms": round(statistics.median(values), 3), "p95_ms": round(p95, 3),
            "max_ms": round(values[-1], 3)}


def snapshot_arm(book, n):
    from quantark.workstation import PriceBoard
    from quantark.workstation.screens.scenario_grid.horizon import horizon_model
    from quantark.workstation.screens.scenario_grid.view import build_snapshot

    name = sorted(book.grids)[0]
    grid = book.grids[name]
    now = max(g.built_at for g in book.grids.values()) + timedelta(minutes=10)
    board = PriceBoard()
    board.update({n_: float(g.spot0) * 1.003 for n_, g in book.grids.items()}, now)
    h = horizon_model(book, now)
    views = {"now_split": {}, "blotter_open": {"layout": "blotter", "open": [name]}}
    if h.closes:
        views["close_after"] = {"set": "closes", "stop": h.closes[0].id, "side": "after"}
    out = {}
    for label, view in views.items():
        build_snapshot(book, board, view, now)                         # warm-up: lookup caches
        times = []
        for _ in range(n):
            tick = time.perf_counter()
            build_snapshot(book, board, view, now)
            times.append((time.perf_counter() - tick) * 1e3)
        out[label] = _summary(times)
    out["positions"] = len(grid.positions)
    return out, now


def push_arm(path, book, now, n):
    from quantark.workstation import ManualFeed, serve
    from quantark.workstation.screens.scenario_grid import ScenarioGridScreen

    name = sorted(book.grids)[0]
    spot0 = float(book.grids[name].spot0)
    handle = serve([ScenarioGridScreen(path, interval=3600)], ManualFeed({k: float(g.spot0)
                                                                      for k, g in book.grids.items()}),
                   clock=lambda: now, poll_interval=1.0)
    seen: "queue.Queue[tuple]" = queue.Queue()
    stop = threading.Event()

    def reader():
        conn = http.client.HTTPConnection("127.0.0.1", handle.port, timeout=30)
        conn.request("GET", "/stream?tab=bench", headers={"Host": f"127.0.0.1:{handle.port}"})
        response = conn.getresponse()
        data = []
        while not stop.is_set():
            line = response.fp.readline()
            if not line:
                break
            line = line.decode().rstrip("\n")
            if line.startswith("data: "):
                data.append(line[6:])
            elif line == "" and data:
                received = time.perf_counter()
                message = json.loads("\n".join(data))
                data = []
                if message.get("data"):
                    row = next(u for u in message["data"]["underlyings"] if u["name"] == name)
                    seen.put((received, row["price"]["price"]))
        conn.close()

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    try:
        while True:                                                    # first snapshot: the tab is live
            if seen.get(timeout=60)[1] is not None:
                break
        latencies = []
        for i in range(n):
            price = spot0 * (1.0 + 0.0001 * ((i % 40) + 1) * (1 if i % 2 else -1))
            while not seen.empty():
                seen.get_nowait()
            body = json.dumps({"name": name, "price": price})
            conn = http.client.HTTPConnection("127.0.0.1", handle.port, timeout=10)
            sent = time.perf_counter()
            conn.request("POST", "/price", body=body, headers={"Host": f"127.0.0.1:{handle.port}",
                                                               "X-Workstation-Token": handle.token,
                                                               "Content-Type": "application/json"})
            conn.getresponse().read()
            conn.close()
            while True:
                received, got = seen.get(timeout=10)
                if got == price:
                    latencies.append((received - sent) * 1e3)
                    break
            time.sleep(0.3)
        return _summary(latencies)
    finally:
        stop.set()
        handle.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifact")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    from quantark.execution.scenario_grid.artifact import load_scenario_grid

    path = Path(args.artifact)
    book = load_scenario_grid(path)
    snapshot, now = snapshot_arm(book, args.n)
    push = push_arm(path, book, now, args.n)
    grid = book.grids[sorted(book.grids)[0]]
    result = {
        "artifact": str(path), "artifact_bytes": path.stat().st_size, "underlyings": len(book.grids),
        "positions": snapshot.pop("positions"), "columns": len(grid.columns), "spots": len(grid.spots),
        "machine": {"platform": platform.platform(), "machine": platform.machine(), "cpus": os.cpu_count(),
                    "python": platform.python_version()},
        "snapshot_build": snapshot, "price_to_push": push,
    }
    print(json.dumps(result, indent=2))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)


if __name__ == "__main__":
    main()
