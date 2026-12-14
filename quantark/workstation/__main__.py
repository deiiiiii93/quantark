"""``python -m quantark.workstation [artifact] [--rfq BLOTTER]``: serve a saved scenario-grid artifact, the RFQ screen,
or both, in the browser.

By default the screen shows the artifact at SIMULATED prices: a seeded random walk around each grid's ``spot0``, kept
inside the grid's spot axis, on a clock that starts at the latest build instant (the page's bar says FEED REPLAY and
SIM CLOCK). ``--manual`` serves real prices typed into the bar, on the real clock. For a market feed, call
``quantark.workstation.serve`` with your own feed.

``--rfq BLOTTER`` adds the RFQ screen (option quotes solved to a target price; its blotter is the JSON file BLOTTER,
created when missing). Alone it runs on a manual feed and the real clock, so a price typed into the bar can fill a
blank spot; beside a simulated artifact, every RFQ must carry its own spot.

``quantark.execution`` is imported inside the functions only: the workstation package itself does not depend on it.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from quantark.util.exceptions import ValidationError
from quantark.workstation.feed import ManualFeed, ReplayFeed
from quantark.workstation.server import WorkstationHandle, serve

WALK_STEP = 0.001  # one-poll move: 0.1 % of spot0 (standard deviation)
WALK_LENGTH = 4096


def random_walk_series(book, *, length: int = WALK_LENGTH, seed: int = 0) -> Dict[str, List[float]]:
    """Seeded random walk per underlying: starts at ``spot0``, reflected to stay inside the grid's spot axis.

    The first half walks out and the second half retraces it, so a looping replay wraps without a jump.
    """
    rng = np.random.default_rng(seed)
    out: Dict[str, List[float]] = {}
    forward = length // 2 + 1
    for name, grid in book.grids.items():
        lo, hi = float(grid.spots[0]), float(grid.spots[-1])
        spot = float(grid.spot0)
        values = [spot]
        for step in rng.normal(0.0, WALK_STEP * spot, size=forward - 1):
            spot += float(step)
            if spot > hi:
                spot = 2.0 * hi - spot
            if spot < lo:
                spot = 2.0 * lo - spot
            spot = min(max(spot, lo), hi)
            values.append(spot)
        out[name] = (values + values[-2:0:-1])[:length]
    return out


def serve_artifact(artifact, *, port: int = 0, open_browser: bool = False, poll_interval: float = 1.0,
                   seed: int = 0, manual: bool = False, extra_screens: Sequence = ()) -> WorkstationHandle:
    """Serve the scenario-grid screen of ``artifact``; returns the running handle.

    By default the prices are a simulated random walk and the clock starts at the build instant: the page's bar says
    FEED REPLAY and SIM CLOCK. With ``manual`` the prices are typed into the bar (none until then) and the clock is
    the real time, so a grid built for another session shows no exposure until it is rebuilt. ``extra_screens`` are
    served after the scenario grid, on the same feed and clock.

    Raises:
        ValidationError: the artifact is missing or is not a scenario-grid artifact.
    """
    from quantark.workstation.screens.scenario_grid import ArtifactWatcher, ScenarioGridScreen

    path = Path(artifact)
    if not path.is_file():
        raise ValidationError(f"artifact not found: {path}")
    watcher = ArtifactWatcher(path)                  # the one load; the screen follows this watcher
    book = watcher.current()[0]

    if manual:                                       # real prices typed into the bar, on the real clock
        return serve([ScenarioGridScreen(watcher), *extra_screens], ManualFeed(), port=port,
                     open_browser=open_browser, poll_interval=poll_interval)
    start = max(grid.built_at for grid in book.grids.values())
    began = time.monotonic()

    def clock() -> datetime:
        return start + timedelta(seconds=time.monotonic() - began)

    feed = ReplayFeed(random_walk_series(book, seed=seed))
    return serve([ScenarioGridScreen(watcher), *extra_screens], feed, port=port, clock=clock,
                 open_browser=open_browser, poll_interval=poll_interval, simulated_clock=True)


def serve_rfq(blotter, *, port: int = 0, open_browser: bool = False, poll_interval: float = 1.0) -> WorkstationHandle:
    """Serve the RFQ screen alone on a manual feed and the real clock; its blotter is the JSON file ``blotter``.

    Raises:
        ValidationError: ``blotter`` exists and is not an RFQ blotter.
    """
    from quantark.workstation.screens.rfq import RFQScreen

    return serve([RFQScreen(blotter)], ManualFeed(), port=port, open_browser=open_browser,
                 poll_interval=poll_interval)


def wait_for_snapshot(handle: WorkstationHandle, *, timeout: float = 60.0, tab: str = "check",
                      screen: Optional[str] = None) -> dict:
    """Read the stream of ``handle`` until a message with non-null data arrives; returns that message.

    With ``screen``, the tab is first switched to that screen (``POST /view`` with its default view) and the message
    returned is that screen's.

    Raises:
        ValidationError: no snapshot within ``timeout`` seconds, or the switch to ``screen`` was refused.
    """
    deadline = time.monotonic() + timeout
    conn = http.client.HTTPConnection(handle.host, handle.port, timeout=timeout)
    switched = screen is None
    try:
        conn.request("GET", f"/stream?tab={tab}", headers={"Host": f"{handle.host}:{handle.port}"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValidationError(f"stream answered HTTP {response.status}")
        while time.monotonic() < deadline:
            line = response.readline()
            if not line:
                break
            text = line.decode("utf-8").strip()
            if not text.startswith("data:"):
                continue
            message = json.loads(text[5:])
            if not switched:                             # the tab exists now: move it to the wanted screen
                _post_view(handle, tab, screen)
                switched = True
                continue
            if message.get("data") is not None and (screen is None or message.get("screen") == screen):
                return message
    except (OSError, http.client.HTTPException) as exc:
        raise ValidationError(f"stream failed: {exc}") from exc
    finally:
        conn.close()
    raise ValidationError(f"no snapshot within {timeout:g} s")


def _post_view(handle: WorkstationHandle, tab: str, screen: str) -> None:
    conn = http.client.HTTPConnection(handle.host, handle.port, timeout=10)
    try:
        body = json.dumps({"tab": tab, "screen": screen, "view": None})
        conn.request("POST", "/view", body=body, headers={
            "Host": f"{handle.host}:{handle.port}", "X-Workstation-Token": handle.token,
            "Content-Type": "application/json"})
        response = conn.getresponse()
        answer = response.read()
        if response.status != 200:
            raise ValidationError(f"switching tab {tab!r} to {screen!r}: HTTP {response.status} {answer[:200]!r}")
    finally:
        conn.close()


def run_until_interrupt(handle: WorkstationHandle) -> None:
    """Print the URL and serve until Ctrl-C; closes the handle on the way out."""
    print(f"workstation at {handle.url}  (Ctrl-C to stop)", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("stopping", flush=True)
    finally:
        handle.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point; returns the exit code."""
    parser = argparse.ArgumentParser(prog="python -m quantark.workstation",
                                     description="Serve a saved scenario-grid artifact, the RFQ screen, or both, "
                                                 "in the browser.")
    parser.add_argument("artifact", nargs="?", default=None, help="path to a scenario-grid .npz artifact")
    parser.add_argument("--rfq", metavar="BLOTTER", default=None,
                        help="serve the RFQ screen too, its quote blotter in this JSON file (created when missing)")
    parser.add_argument("--port", type=int, default=0, help="port to bind on 127.0.0.1 (default: a free port)")
    parser.add_argument("--open", action="store_true", help="open the page in the default browser")
    parser.add_argument("--manual", action="store_true",
                        help="type real prices into the page, on the real clock (default: a simulated random walk)")
    args = parser.parse_args(argv)
    if args.artifact is None and args.rfq is None:
        print("error: give a scenario-grid artifact, --rfq BLOTTER, or both", file=sys.stderr)
        return 2
    try:
        if args.artifact is None:
            handle = serve_rfq(args.rfq, port=args.port, open_browser=args.open)
        else:
            extra = []
            if args.rfq is not None:
                from quantark.workstation.screens.rfq import RFQScreen
                extra.append(RFQScreen(args.rfq))
            handle = serve_artifact(args.artifact, port=args.port, open_browser=args.open, manual=args.manual,
                                    extra_screens=extra)
    except ValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.artifact is not None and not args.manual:
        print("SIMULATED prices (a random walk) on a clock starting at the build instant: not live risk. "
              "Use --manual to type real prices on the real clock.", flush=True)
        if args.rfq is not None:
            print("RFQ: feed prices are simulated, so type spot on every RFQ.", flush=True)
    if args.rfq is not None:
        print(f"RFQ blotter: {Path(args.rfq).resolve()}", flush=True)
    run_until_interrupt(handle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
