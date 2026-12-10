"""Generate ``test/data/autocall_path_reference.json`` (see ``test/autocall_path_reference.py``).

Each market's paths are simulated once, in chunks, and every contract of that market is scored on them.
Run from the repo root: ``python test/data/gen_autocall_path_reference.py [n_paths] [out_path]``.
"""
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import autocall_path_reference as ref  # noqa: E402

SEED = 20261210
CHUNK = 50_000


def main(n_paths: int, out_path: Path) -> None:
    by_market = defaultdict(list)
    for contract, market in ref.CELLS:
        by_market[market].append(contract)
    cells = {}
    for m_index, (market_name, contracts) in enumerate(sorted(by_market.items())):
        market = ref.MARKETS[market_name]
        rng = np.random.default_rng([SEED, m_index])
        acc = {c: [0.0, 0.0, 0] for c in contracts}
        left = n_paths
        while left > 0:
            size = min(CHUNK, left)
            size -= size % 2
            paths = ref.simulate(market, size, rng)
            h = size // 2
            for c in contracts:
                v = ref.payoff(ref.CONTRACTS[c], market, paths)
                pair = 0.5 * (v[:h] + v[h:])
                a = acc[c]
                a[0] += pair.sum()
                a[1] += (pair * pair).sum()
                a[2] += h
            left -= size
        for c, (s, sq, pairs) in acc.items():
            mean = s / pairs
            se = math.sqrt(max(sq / pairs - mean * mean, 0.0) / pairs)
            cells[f"{c}|{market_name}"] = {"value": mean, "se": se}
            print(f"{c:24s} {market_name:12s} {mean:12.6f} +- {se:.6f}", flush=True)
    source = Path(ref.__file__).read_bytes()
    out = {
        "provenance": {"generator": "test/data/gen_autocall_path_reference.py", "seed": SEED, "n_paths": n_paths,
                       "antithetic": True, "reference_module_sha256": hashlib.sha256(source).hexdigest()},
        "cells": cells,
    }
    out_path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else ref.REFERENCE_JSON
    main(n, target)
