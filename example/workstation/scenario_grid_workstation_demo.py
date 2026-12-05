"""Scenario grid workstation demo: the SGRID and HEDGE screens in the browser, on a synthetic 4-position book.

The demo needs a scenario-grid artifact. Pass one with --artifact, or let it build the small 4-position book of
example/execution/scenario_grid_demo.py (about half a minute; saved to a temporary directory, never into the repo).
It serves both screens on 127.0.0.1 on one artifact watcher: SGRID (the book's exposure) and HEDGE (futures hedge
tickets, sized by a quantark.hedging strategy). Prices are a seeded random walk of the index plus a synthetic future
"<underlying>F" at a fixed 0.3% discount; the hedge ledger lives in the temporary directory and opens two lots short
of the strategy's target, so a ticket shows at once. Synthetic data only: nothing here is a market price.

Run:  python example/workstation/scenario_grid_workstation_demo.py [--artifact PATH] [--port N] [--open] [--check]
--check serves, reads one snapshot from each screen, prints "OK <url>" and a HEDGE line, and exits (the example test).
Docs: docs/workstation/README.md
"""
import argparse
import importlib.util
import tempfile
import time
from datetime import timedelta
from pathlib import Path

from quantark.hedging import ProportionalFuturesDeltaHedgeStrategy
from quantark.workstation import ReplayFeed, serve
from quantark.workstation.__main__ import random_walk_series, run_until_interrupt, wait_for_snapshot
from quantark.workstation.screens.hedge import HedgeContract, HedgeLedger, HedgeScreen
from quantark.workstation.screens.scenario_grid import ArtifactWatcher, ScenarioGridScreen

BUILD_EXAMPLE = Path(__file__).resolve().parents[1] / "execution" / "scenario_grid_demo.py"
BASIS = -0.003          # the synthetic future trades 0.3% under the index
MULTIPLIER = 1.0        # currency per index point per contract: the demo book is small


def build_artifact(out_dir: Path) -> Path:
    """Build the 4-position book of the execution example (loaded by path, its ``main`` does the build and save)."""
    spec = importlib.util.spec_from_file_location("scenario_grid_demo_build", BUILD_EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(out_dir)
    return out_dir / "scenario_grid.npz"


def serve_demo(artifact: Path, ledger_dir: Path, *, port: int = 0, open_browser: bool = False,
               poll_interval: float = 1.0):
    """Serve SGRID + HEDGE on ``artifact`` with a simulated index walk and its synthetic future."""
    watcher = ArtifactWatcher(artifact)
    book = watcher.current()[0]
    series = random_walk_series(book, seed=0)
    contracts, opening = [], {}
    for name, grid in sorted(book.grids.items()):
        future = f"{name}F"
        series[future] = [s * (1.0 + BASIS) for s in series[name]]
        contract = HedgeContract(name, future, MULTIPLIER, ProportionalFuturesDeltaHedgeStrategy(delta_threshold=1.0))
        spot0 = float(grid.spot0)
        target = contract.target(grid.query(spot0, grid.built_at).delta, spot0, spot0 * (1.0 + BASIS))
        opening[future] = (float(target - 2), spot0 * (1.0 + BASIS))   # two lots short: a ticket shows at once
        contracts.append(contract)
    start = max(grid.built_at for grid in book.grids.values())
    ledger = HedgeLedger(ledger_dir / "hedge_ledger.json", opened_at=start,
                         multipliers={c.contract: MULTIPLIER for c in contracts}, opening=opening)
    began = time.monotonic()

    def clock():
        return start + timedelta(seconds=time.monotonic() - began)

    return serve([ScenarioGridScreen(watcher), HedgeScreen(watcher, contracts, ledger)], ReplayFeed(series),
                 port=port, clock=clock, open_browser=open_browser, poll_interval=poll_interval,
                 simulated_clock=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--artifact", type=Path, default=None, help="a saved scenario-grid .npz (default: build one)")
    parser.add_argument("--port", type=int, default=0, help="port on 127.0.0.1 (default: a free port)")
    parser.add_argument("--open", action="store_true", help="open the page in the default browser")
    parser.add_argument("--check", action="store_true", help="serve, read one snapshot of each screen, print OK, exit")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="scenario_grid_workstation_demo_") as tmp:
        artifact = args.artifact if args.artifact is not None else build_artifact(Path(tmp))
        handle = serve_demo(artifact, Path(tmp), port=args.port, open_browser=args.open and not args.check,
                            poll_interval=0.2 if args.check else 1.0)
        if args.check:
            try:
                wait_for_snapshot(handle)
                hedge = wait_for_snapshot(handle, tab="check-hedge", screen="hedge")
                print(f"OK {handle.url}")
                for row in hedge["data"]["rows"]:      # book_lots must be a number: None fails the format (A11)
                    print(f"HEDGE {row['name']} {row['contract']}: book {row['book_lots']:+.1f} held {row['held']:g} "
                          f"target {row['target']} ticket {row['ticket']} ({row['ticket_reason']})")
            finally:
                handle.close()
        else:
            print("SIMULATED prices (an index random walk and a synthetic future): not live risk.", flush=True)
            run_until_interrupt(handle)


if __name__ == "__main__":
    main()
