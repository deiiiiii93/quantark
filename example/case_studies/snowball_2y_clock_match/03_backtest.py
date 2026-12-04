"""Stage 3: the paired daily backtest, 13 inceptions x 2 input sets (both arms inside each run).

Resumable: a run whose JSON exists under the output directory is skipped. ``--quick`` runs
2 inceptions x 40 closes into ``OUTPUT_DIR/runs_quick`` (smoke). Long runs:
``nohup caffeinate -i -m -s python 03_backtest.py``; kill a stuck pool by its process group.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s2cm import INPUT_SETS, OUTPUT_DIR, RUNS_DIR  # noqa: E402
from s2cm.runner import run_all  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--input-set", choices=INPUT_SETS, action="append", dest="input_sets")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    out_dir = args.out_dir or (OUTPUT_DIR / "runs_quick" if args.quick else RUNS_DIR)
    t0 = time.perf_counter()
    results = run_all(args.input_sets or list(INPUT_SETS), args.workers, out_dir, quick=args.quick,
                      log=lambda m: print(m, flush=True))
    failed = [r for r in results if not r["ok"]]
    print(f"{len(results) - len(failed)} ok, {len(failed)} failed in {time.perf_counter() - t0:.0f}s -> {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
