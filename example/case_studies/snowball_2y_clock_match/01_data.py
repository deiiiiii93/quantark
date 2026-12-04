"""Stage 1: daily source quotes for both input sets from the tail-stability chain.

Reads ``example/output/snowball_2y_tail_stability/daily_chain.pkl`` (READ-ONLY; build it with
that study's ``01_data.py``) and writes ``OUTPUT_DIR/inputs.pkl`` plus a one-line summary.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s2cm import INPUTS_PATH  # noqa: E402
from s2cm.inputs import build_inputs, inception_days, save_inputs  # noqa: E402


def main() -> None:
    inputs = build_inputs()
    save_inputs(inputs)
    days = [x.day for x in inputs]
    incs = inception_days(days)
    vols = sorted(x.quotes["market"].vol for x in inputs)
    qs = sorted(x.quotes["market"].q for x in inputs)
    print(f"{len(inputs)} days {days[0]} -> {days[-1]}; {len(incs)} inceptions {incs[0]} .. {incs[-1]}")
    print(f"market vol (per trading year) median {vols[len(vols) // 2]:.4f} [{vols[0]:.4f}, {vols[-1]:.4f}]; "
          f"q median {qs[len(qs) // 2]:.4f} [{qs[0]:.4f}, {qs[-1]:.4f}]")
    print(f"wrote {INPUTS_PATH}")


if __name__ == "__main__":
    main()
