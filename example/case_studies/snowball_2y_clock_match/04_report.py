"""Stage 4: measures over the finished runs + ``static.json`` -> ``backtest.json`` and ``report.html``.

Works on a partial run set: missing runs are listed in the report, never invented. No pricing.

    python 04_report.py                                   # RUNS_DIR, results/static.json -> results/
    python 04_report.py --runs-dir <dir> --out-dir <dir>  # e.g. the --quick smoke runs
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from s2cm import OUTPUT_DIR, RESULTS_DIR, RUNS_DIR  # noqa: E402
from s2cm.html import render  # noqa: E402
from s2cm.measures import build, load_runs  # noqa: E402


def _display_path(p: Path) -> str:
    """Repo-relative form of a path under ``OUTPUT_DIR`` (no machine path in a tracked file)."""
    try:
        return str(Path("example/output") / OUTPUT_DIR.name / p.resolve().relative_to(OUTPUT_DIR.resolve()))
    except ValueError:
        return p.name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--static", type=Path, default=RESULTS_DIR / "static.json")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()

    static = json.loads(args.static.read_text())
    runs = load_runs(args.runs_dir)
    data = build(runs, static, runs_dir=_display_path(args.runs_dir))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "backtest.json").write_text(json.dumps(data, indent=1, allow_nan=False))
    (args.out_dir / "report.html").write_text(render(data), encoding="utf-8")
    meta = data["meta"]
    print(f"{meta['n_runs']} of {meta['n_expected']} runs ({len(meta['missing'])} missing) -> "
          f"{args.out_dir / 'backtest.json'}, {args.out_dir / 'report.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
