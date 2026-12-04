"""Stage 2: static decomposition at every inception, both input sets -> ``results/static.json``.

One cell = one inception x input set (both arms inside). Cells run on spawn workers
(``--workers``, default 4); the theta strip runs for the constant set only (spec D13),
the market set gets the one-day theta.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s2cm import INPUT_SETS, RESULTS_DIR  # noqa: E402
from s2cm.inputs import by_day, inception_days, load_inputs  # noqa: E402
from s2cm.static import ENGINE_PARAMS, REFINED_PARAMS, static_cell  # noqa: E402


def run_cell(args):
    inception, input_set, s0, quotes = args
    t0 = time.perf_counter()
    cell = static_cell(inception, input_set, s0, quotes, strip=(input_set == "constant"))
    cell["seconds"] = time.perf_counter() - t0
    return cell


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "static.json")
    ap.add_argument("--limit", type=int, default=None, help="first N inceptions only (smoke)")
    args = ap.parse_args()

    days = by_day(load_inputs())
    incs = inception_days(days)[: args.limit]
    jobs = [(d, s, days[d].spot, days[d].quotes[s]) for d in incs for s in INPUT_SETS]
    cells = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(run_cell, j): j for j in jobs}
        for f in as_completed(futures):
            cell = f.result()
            cells.append(cell)
            print(f"{cell['inception']} {cell['input_set']:8s} coupon {cell['coupon']:.4f} "
                  f"pv cal {cell['arms']['cal']['pv']:+12.1f} {cell['seconds']:.0f}s", flush=True)
    cells.sort(key=lambda c: (c["inception"], c["input_set"]))
    out = {
        "engine_params": asdict(ENGINE_PARAMS),
        "refined_params": asdict(REFINED_PARAMS),
        "wall_seconds": time.perf_counter() - t0,
        "cells": cells,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, default=str))
    print(f"wrote {args.out} ({len(cells)} cells, {out['wall_seconds']:.0f}s)")


if __name__ == "__main__":
    main()
