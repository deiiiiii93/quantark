"""Scenario grid workstation demo: the scenario-grid screen in the browser, on a synthetic 4-position book.

The demo needs a scenario-grid artifact. Pass one with --artifact, or let it build the small 4-position book of
example/execution/scenario_grid_demo.py (about half a minute; saved to a temporary directory, never into the repo).
It then serves the screen on 127.0.0.1 with a random-walk price around the spot. Synthetic data only.

Run:  python example/workstation/scenario_grid_workstation_demo.py [--artifact PATH] [--port N] [--open] [--check]
--check serves, reads one snapshot from the stream, prints "OK <url>" and exits (used by the example test).
Docs: docs/workstation/README.md
"""
import argparse
import importlib.util
import tempfile
from pathlib import Path

from quantark.workstation.__main__ import run_until_interrupt, serve_artifact, wait_for_snapshot

BUILD_EXAMPLE = Path(__file__).resolve().parents[1] / "execution" / "scenario_grid_demo.py"


def build_artifact(out_dir: Path) -> Path:
    """Build the 4-position book of the execution example (loaded by path, its ``main`` does the build and save)."""
    spec = importlib.util.spec_from_file_location("scenario_grid_demo_build", BUILD_EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(out_dir)
    return out_dir / "scenario_grid.npz"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--artifact", type=Path, default=None, help="a saved scenario-grid .npz (default: build one)")
    parser.add_argument("--port", type=int, default=0, help="port on 127.0.0.1 (default: a free port)")
    parser.add_argument("--open", action="store_true", help="open the page in the default browser")
    parser.add_argument("--check", action="store_true", help="serve, read one snapshot, print OK, exit")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="scenario_grid_workstation_demo_") as tmp:
        artifact = args.artifact if args.artifact is not None else build_artifact(Path(tmp))
        handle = serve_artifact(artifact, port=args.port, open_browser=args.open and not args.check,
                                poll_interval=0.2 if args.check else 1.0)
        if args.check:
            try:
                wait_for_snapshot(handle)
                print(f"OK {handle.url}")
            finally:
                handle.close()
        else:
            run_until_interrupt(handle)


if __name__ == "__main__":
    main()
