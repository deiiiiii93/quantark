"""Report measures over the finished runs and ``static.json`` (spec AC8, D11-D16): no pricing.

Every function is pure and returns plain dicts (JSON-ready, ``None`` where a statistic is
undefined -- never NaN). P&L is in bp of notional (``CNY / NOTIONAL * 1e4``). Run rows are
the runner's (``s2cm.runner``): ``pnl`` is DESK side (the desk is short the note), ``theta``
is the HOLDER-side true theta of the step from that close to the next trading day
(``theta_to``), ``pv`` / ``delta`` / ``gamma`` are holder side.

Conventions:

- theta by day type: a close's theta is filed under the step it rolls to
  (``day_type(day, theta_to)``); a dead close (``theta_to is None``) carries no theta.
- daily P&L by day type: a close's P&L is filed under the step INTO it (its ``day_type``);
  day 0 (the sale, ``-PV_0``) is excluded from every daily statistic.
- std is the sample std (``ddof = 1``) of the pooled daily samples of all runs.
- the terminal measure (D15) counts completed runs only (KO or maturity before the data end).
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_zero

from . import ARMS, INPUT_SETS, NOTIONAL
from .clocks import day_type

DAY_TYPES = ("regular", "weekend", "holiday")
#: D12 moneyness bins on S/S0 (not-knocked-in notes), lower edges inclusive, plus the knocked-in bin.
BINS = ("near_ki", "mid", "near_ko", "above_ko", "knocked_in")
BIN_LABEL = {"near_ki": "[0.75, 0.80) near KI", "mid": "[0.80, 0.95)", "near_ko": "[0.95, 1.00) near KO",
             "above_ko": "≥ 1.00", "knocked_in": "knocked in", "all": "all live closes"}
KI_LEVEL = 0.75
#: Attribution components of the daily desk P&L (D11), each a function of one arm row.
COMPONENTS: Dict[str, Callable[[Mapping[str, Any]], float]] = {
    "spot": lambda a: a["note_spot"] + a["hedge_spot"],
    "theta": lambda a: a["note_theta"],
    "note_rest": lambda a: a["note_rest"],
    "hedge_rest": lambda a: a["hedge_rest"],
    "cost": lambda a: -a["cost"],
    "total": lambda a: a["pnl"],
}
COMPLETED = ("ko", "maturity")


def bp(cny: float, notional: float = NOTIONAL) -> float:
    """CNY of one note as bp of its notional."""
    return float(cny) / float(notional) * 1e4


def _d(s: str) -> date:
    return date.fromisoformat(s)


def stats(xs: Iterable[float]) -> Dict[str, Any]:
    """``n, mean, median, std (ddof 1), mean_abs``; ``None`` where undefined."""
    v = np.asarray([float(x) for x in xs], dtype=float)
    n = int(v.size)
    if n and not np.all(np.isfinite(v)):
        raise ValidationError("a non-finite sample reached the report measures")
    return {
        "n": n,
        "mean": float(v.mean()) if n else None,
        "median": float(np.median(v)) if n else None,
        "std": float(v.std(ddof=1)) if n > 1 else None,
        "mean_abs": float(np.abs(v).mean()) if n else None,
    }


def _ratio(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None or is_zero(b):
        return None
    return float(a) / float(b)


def _alive(a: Mapping[str, Any]) -> bool:
    """A live close carries a theta to the next trading day; the KO / maturity close does not."""
    return a.get("theta_to") is not None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_runs(runs_dir: Path) -> List[Dict[str, Any]]:
    """Every finished run JSON (``{input_set}__{inception}.json``) in ``runs_dir``; ``.tmp`` files skipped."""
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return []
    out = []
    for p in sorted(runs_dir.glob("*__*.json")):
        out.append(json.loads(p.read_text()))
    return out


def run_key(input_set: str, inception: str) -> str:
    return f"{input_set}__{inception}"


# ---------------------------------------------------------------------------
# Headline 1: theta by day type
# ---------------------------------------------------------------------------


def _theta_summary(samples: Sequence[tuple]) -> Dict[str, Any]:
    """``samples``: ``(step type, theta bp, calendar days of the step)`` -> by type, ratios, shares."""
    by_type = {t: stats(th for k, th, _ in samples if k == t) for t in DAY_TYPES}
    reg = by_type["regular"]["mean"]
    ratio = {t: _ratio(by_type[t]["mean"], reg) for t in ("weekend", "holiday")}
    total = sum(th for _, th, _ in samples)
    off = [(th, g) for k, th, g in samples if k != "regular"]
    cal_days = sum(g for _, _, g in samples)
    share = {
        "theta": _ratio(sum(th for th, _ in off), total),
        "calendar_days": _ratio(sum(g for _, g in off), cal_days),
        "trading_days": _ratio(len(off), len(samples)),
    }
    return {"by_type": by_type, "ratio": ratio, "share": share, "n": len(samples),
            "total_bp": float(total) if samples else None}


def theta_by_day_type(runs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """True backtest theta (D11b) per arm, filed under the step each close rolls to."""
    out = {}
    for arm in ARMS:
        samples = []
        for run in runs:
            n = run.get("notional", NOTIONAL)
            for r in run["days"]:
                a = r[arm]
                if not _alive(a):
                    continue
                d0, d1 = _d(r["day"]), _d(a["theta_to"])
                samples.append((day_type(d0, d1), bp(a["theta"], n), (d1 - d0).days))
        out[arm] = _theta_summary(samples)
    return out


def strip_theta_by_day_type(cells: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """The static strip (D13, constant set): each row's theta under its own step type."""
    out = {}
    for arm in ARMS:
        samples = []
        for c in cells:
            rows = (c.get("strip") or {}).get(arm) or []
            for prev, r in zip(rows, rows[1:]):
                samples.append((r["day_type"], bp(r["theta"]), (_d(r["day"]) - _d(prev["day"])).days))
        out[arm] = _theta_summary(samples)
    return out


def pnl_by_day_type(runs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Daily desk P&L (bp, days >= 1) per arm under the step into each close."""
    out: Dict[str, Any] = {}
    for arm in ARMS:
        out[arm] = {t: stats(bp(r[arm]["pnl"], run.get("notional", NOTIONAL))
                             for run in runs for r in run["days"][1:] if r["day_type"] == t)
                    for t in DAY_TYPES}
    return out


# ---------------------------------------------------------------------------
# Headline 2: daily hedged P&L std, attribution, turnover, terminal
# ---------------------------------------------------------------------------


def _daily(run: Mapping[str, Any], arm: str, f=lambda a: a["pnl"]) -> List[float]:
    n = run.get("notional", NOTIONAL)
    return [bp(f(r[arm]), n) for r in run["days"][1:]]


def pnl_std(runs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Pooled daily std per arm, per-inception paired ratio td/cal, paired-difference std, attribution, turnover."""
    pooled = {arm: stats(x for run in runs for x in _daily(run, arm)) for arm in ARMS}
    per_inc = []
    for run in sorted(runs, key=lambda r: r["inception"]):
        s = {arm: stats(_daily(run, arm)) for arm in ARMS}
        diff = [t - c for c, t in zip(_daily(run, "cal"), _daily(run, "td"))]
        per_inc.append({"inception": run["inception"], "status": run["status"], "n": s["cal"]["n"],
                        "std_cal": s["cal"]["std"], "std_td": s["td"]["std"],
                        "ratio": _ratio(s["td"]["std"], s["cal"]["std"]), "diff_std": stats(diff)["std"]})
    paired = [r for r in per_inc if r["ratio"] is not None]
    diff_all = [t - c for run in runs for c, t in zip(_daily(run, "cal"), _daily(run, "td"))]
    attribution = {arm: {k: stats(x for run in runs for x in _daily(run, arm, f)) for k, f in COMPONENTS.items()}
                   for arm in ARMS}
    turnover = {}
    for arm in ARMS:
        lots = [sum(abs(r[arm]["traded"]) for r in run["days"]) for run in runs]
        cost = [sum(bp(r[arm]["cost"], run.get("notional", NOTIONAL)) for r in run["days"]) for run in runs]
        n_days = sum(len(run["days"]) for run in runs)
        turnover[arm] = {"lots": float(sum(lots)), "cost_bp": float(sum(cost)),
                         "lots_per_run": float(np.mean(lots)) if lots else None,
                         "cost_bp_per_run": float(np.mean(cost)) if cost else None,
                         "lots_per_day": _ratio(sum(lots), n_days)}
    return {
        "n_days": pooled["cal"]["n"],
        "pooled_std": {arm: pooled[arm]["std"] for arm in ARMS},
        "pooled_mean": {arm: pooled[arm]["mean"] for arm in ARMS},
        "pooled_ratio": _ratio(pooled["td"]["std"], pooled["cal"]["std"]),
        "per_inception": per_inc,
        "n_paired": len(paired),
        "n_td_lower": sum(1 for r in paired if r["ratio"] < 1.0),
        "diff_std": stats(diff_all)["std"],
        "diff_mean": stats(diff_all)["mean"],
        "attribution": attribution,
        "turnover": turnover,
    }


def terminal(runs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """D15: per completed run and arm, sum of daily desk P&L from day 0 inclusive (bp)."""
    rows = []
    for run in sorted(runs, key=lambda r: r["inception"]):
        if run["status"] not in COMPLETED:
            continue
        n = run.get("notional", NOTIONAL)
        tot = {arm: bp(sum(r[arm]["pnl"] for r in run["days"]), n) for arm in ARMS}
        rows.append({"inception": run["inception"], "status": run["status"], "end_day": run.get("end_day"),
                     "cal": tot["cal"], "td": tot["td"], "diff": tot["td"] - tot["cal"]})
    return {
        "n_complete": len(rows),
        "n_truncated": sum(1 for r in runs if r["status"] not in COMPLETED),
        "rows": rows,
        **{arm: stats(r[arm] for r in rows) for arm in ARMS},
        "diff": stats(r["diff"] for r in rows),
    }


# ---------------------------------------------------------------------------
# Headline 3: PV / fair coupon / P(KI)
# ---------------------------------------------------------------------------


def static_gaps(cells: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Per input set and inception: the cal - td gaps at inception (static stage) and each arm's refinement change."""
    out: Dict[str, Any] = {}
    for s in INPUT_SETS:
        rows = []
        for c in sorted((c for c in cells if c["input_set"] == s), key=lambda c: c["inception"]):
            cal, td = c["arms"]["cal"], c["arms"]["td"]
            rows.append({
                "inception": c["inception"], "coupon": c["coupon"],
                "pv_bp": {a: bp(c["arms"][a]["pv"]) for a in ARMS},
                "pv_gap_bp": bp(cal["pv"] - td["pv"]),
                "refine_bp": {a: bp(c["arms"][a]["refined"]["pv"] - c["arms"][a]["pv"]) for a in ARMS},
                "own_coupon": {a: c["arms"][a]["own_coupon"] for a in ARMS},
                "coupon_gap_bp": (cal["own_coupon"] - td["own_coupon"]) * 1e4,
                "p_ki": {a: c["arms"][a]["p_ki"] for a in ARMS},
                "p_ko": {a: c["arms"][a]["p_ko"] for a in ARMS},
                "p_ki_gap": cal["p_ki"] - td["p_ki"],
                "p_ko_gap": cal["p_ko"] - td["p_ko"],
                "vega_bp": {a: bp(c["arms"][a]["vega"]) for a in ARMS},
                "theta_1d_bp": {a: bp(c["arms"][a]["theta_1d"]) for a in ARMS},
                "theta_1d_day_type": td["theta_1d_day_type"],
            })
        out[s] = {"rows": rows,
                  "summary": {k: stats(r[k] for r in rows) for k in ("pv_gap_bp", "coupon_gap_bp", "p_ki_gap",
                                                                     "p_ko_gap")},
                  "max_abs_refine_bp": max((abs(r["refine_bp"][a]) for r in rows for a in ARMS), default=None)}
    return out


def daily_pv_gap(runs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Backtest PV gap ``cal - td`` (bp) on every live close, per run and pooled."""
    def gaps(run):
        n = run.get("notional", NOTIONAL)
        return [bp(r["cal"]["pv"] - r["td"]["pv"], n) for r in run["days"] if _alive(r["cal"])]

    per = []
    for run in sorted(runs, key=lambda r: r["inception"]):
        g = gaps(run)
        per.append({"inception": run["inception"], **stats(g),
                    "series": [[r["day"], x] for r, x in zip((r for r in run["days"] if _alive(r["cal"])), g)]})
    return {"pooled": stats(x for run in runs for x in gaps(run)), "per_inception": per}


# ---------------------------------------------------------------------------
# Headline 4: delta / gamma gap by moneyness
# ---------------------------------------------------------------------------


def moneyness_bin(ratio: float, knocked_in: bool) -> str:
    """D12 bin of ``S / S0``; a not-knocked-in note below the KI level cannot exist (fails closed)."""
    if knocked_in:
        return "knocked_in"
    if ratio < KI_LEVEL:
        raise ValidationError(f"S/S0 = {ratio:.4f} below the KI level on a note that has not knocked in")
    if ratio < 0.80:
        return "near_ki"
    if ratio < 0.95:
        return "mid"
    if ratio < 1.00:
        return "near_ko"
    return "above_ko"


def greek_gaps(runs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Daily ``td - cal`` gaps on live closes: cash delta (% notional), IM lots, cash gamma per 1% (% notional)."""
    samples: Dict[str, List[tuple]] = {b: [] for b in BINS + ("all",)}
    for run in runs:
        n, s0 = run.get("notional", NOTIONAL), run["s0"]
        for r in run["days"]:
            cal, td = r["cal"], r["td"]
            if not _alive(cal):
                continue
            if cal["knocked_in"] != td["knocked_in"]:
                raise ValidationError(f"{r['day']}: the arms disagree on the KI state")
            s = r["spot"]
            x = ((td["delta"] - cal["delta"]) * s / n * 100.0,
                 td["lots"] - cal["lots"],
                 (td["gamma"] - cal["gamma"]) * s * s * 0.01 / n * 100.0)
            samples[moneyness_bin(s / s0, cal["knocked_in"])].append(x)
            samples["all"].append(x)
    return {b: {"n": len(v), "delta_pct": stats(x[0] for x in v), "lots": stats(x[1] for x in v),
                "gamma_pct": stats(x[2] for x in v)} for b, v in samples.items()}


# ---------------------------------------------------------------------------
# D16: instrument fit
# ---------------------------------------------------------------------------


def instrument_fit(runs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Per arm: far-IM model minus close and MO ATM straddle model minus settlement (index points), every close."""
    return {arm: {k: stats(r[arm][k] for run in runs for r in run["days"]) for k in ("far_fit", "mo_fit")}
            for arm in ARMS}


# ---------------------------------------------------------------------------
# Everything
# ---------------------------------------------------------------------------


def build(runs: Sequence[Mapping[str, Any]], static: Mapping[str, Any], runs_dir: str = "") -> Dict[str, Any]:
    """All measures per input set, plus run coverage (missing runs are listed, never invented)."""
    cells = static.get("cells", [])
    expected = sorted({run_key(c["input_set"], c["inception"]) for c in cells})
    found = {run_key(r["input_set"], r["inception"]) for r in runs}
    status: Dict[str, Dict[str, int]] = {}
    sets: Dict[str, Any] = {}
    gaps = static_gaps(cells)
    for s in INPUT_SETS:
        rs = [r for r in runs if r["input_set"] == s]
        status[s] = dict(Counter(r["status"] for r in rs))
        strip_cells = [c for c in cells if c["input_set"] == s and c.get("strip")]
        theta = {"backtest": theta_by_day_type(rs)}
        if strip_cells:                      # the strip exists for the constant set only (D13)
            theta["strip"] = strip_theta_by_day_type(strip_cells)
        sets[s] = {
            "n_runs": len(rs),
            "inceptions": sorted(r["inception"] for r in rs),
            "theta": theta,
            "pnl_by_type": pnl_by_day_type(rs),
            "pnl": pnl_std(rs),
            "terminal": terminal(rs),
            "static": gaps[s],
            "daily_pv_gap": daily_pv_gap(rs),
            "greeks": greek_gaps(rs),
            "fit": instrument_fit(rs),
        }
    strip_paths = {c["inception"]: c["strip"] for c in cells if c["input_set"] == "constant" and c.get("strip")}
    return {
        "meta": {
            "runs_dir": str(runs_dir),
            "n_runs": len(runs),
            "n_expected": len(expected),
            "missing": [k for k in expected if k not in found],
            "unexpected": sorted(found - set(expected)),
            "status": status,
            "notional": NOTIONAL,
            "last_day": max((r["days"][-1]["day"] for r in runs if r["days"]), default=None),
            "engine_params": static.get("engine_params"),
            "refined_params": static.get("refined_params"),
        },
        "sets": sets,
        "strip_paths": strip_paths,
        "static_cells": [{k: c[k] for k in ("inception", "input_set", "s0", "coupon", "quotes", "maturity") if k in c}
                         for c in cells],
    }
