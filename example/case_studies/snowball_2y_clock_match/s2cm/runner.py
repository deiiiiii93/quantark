"""The paired daily backtest (spec D8-D12, D14-D16, AC6, AC7).

One run = one inception x input set; BOTH arms walk the same closes inside it. Each
close, per arm: re-match the arm's scalars to the remaining life, step the note's
lifecycle on the arm's env, price it ex-cash with central +-1% spot bumps, hedge the
holder delta in the far IM through the arm's own ``dF/dS``, and book the desk P&L::

    pnl_t = -(PV_t - PV_{t-1}) - cash_t + fut_pnl_t - cost_t      (day 0: -PV_0 - cost_0)

True theta (D11b): ``theta_t = PV' + cash' - PV_t`` from a shadow copy of the arm's
lifecycle stepped to the next SSE trading day at frozen spot ``S_t`` and frozen source
quotes (re-matched there) -- the 4th price per arm per close.

Two-leg attribution (D11): ``note_spot = -(Delta_{t-1} dS + Gamma_{t-1} dS^2 / 2)``,
``note_theta = -theta_{t-1}``, ``note_rest`` = the rest of ``-dPV - cash`` (market-input
moves + higher order);
``hedge_spot = lots_{t-1} * 200 * dFdS_{t-1} * dS``, ``hedge_rest`` = the rest of the
variation margin (basis). Instrument fit (D16): ``far_fit = S * dFdS - F_close`` and
``mo_fit`` = the ATM straddle on the arm's vol and clock minus its settlement.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import resource
import sys
import time
import traceback
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from quantark.param.vol.marketquotes import black_price
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_close, safe_exp

from . import ARMS, IM_MULT, NOTIONAL, RUNS_DIR
from .clocks import ArmInputs, clock_time, day_type, futures_dfds, make_env, next_trading_day
from .hedge import FuturesBook, target_lots
from .inputs import DayInputs, MoQuote, inception_days, load_inputs
from .note import NoteDay, NoteLife, build_note, build_terms, price, solve_coupon
from .static import SPOT_BUMP_REL, arm_env, engine as base_engine

#: Arms must book the same lifecycle cash (AC2): one cent on a 10m note.
CASH_MATCH_ABS_TOL = 1e-9 * NOTIONAL

#: ``--quick``: inceptions x closes of the smoke run.
QUICK_INCEPTIONS = 2
QUICK_DAYS = 40


def _mo_fit(arm: str, inputs: ArmInputs, d: date, spot: float, mo: MoQuote) -> float:
    """ATM straddle on the arm's own forward, vol and clock minus its settlement (index points)."""
    t = clock_time(arm, d, mo.expiry)
    fwd = spot * float(safe_exp((inputs.r - inputs.q) * t))
    df = float(safe_exp(-inputs.r * t))
    model = (black_price(fwd, mo.strike, t, inputs.vol, df, True)
             + black_price(fwd, mo.strike, t, inputs.vol, df, False))
    return model - (mo.call + mo.put)


def _env_on(arm: str, quotes, d: date, maturity: date, spot: float, held: Optional[ArmInputs]):
    """``arm_env`` before maturity; ON the maturity date (no life left, T = 0) the last matched
    scalars ``held``. The note settles and dies there, so they feed only the diagnostics."""
    if d < maturity:
        return arm_env(arm, quotes, d, maturity, spot)
    if held is None:
        raise ValidationError(f"{arm}: no matched scalars to carry onto the maturity date {d}")
    return held, make_env(arm, held, d, spot)


def _arm_close(eng, life: NoteLife, arm: str, quotes, d: date, maturity: date, spot: float,
               di: DayInputs, held: Optional[ArmInputs] = None) -> Tuple[NoteDay, Dict[str, Any]]:
    inputs, env = _env_on(arm, quotes, d, maturity, spot, held)
    nd = life.step(d, spot, env)
    out: Dict[str, Any] = {"vol": inputs.vol, "q": inputs.q, "r": inputs.r, "cash": nd.cash,
                           "knocked_in": nd.knocked_in}
    if nd.alive:
        pv = price(eng, nd, env, life.lifecycle)
        h = SPOT_BUMP_REL * spot
        up = float(eng.price(nd.product, _env_on(arm, quotes, d, maturity, spot + h, held)[1],
                             lifecycle_state=life.lifecycle))
        dn = float(eng.price(nd.product, _env_on(arm, quotes, d, maturity, spot - h, held)[1],
                             lifecycle_state=life.lifecycle))
        out.update(pv=pv, delta=(up - dn) / (2.0 * h), gamma=(up - 2.0 * pv + dn) / (h * h))
    else:
        out.update(pv=0.0, delta=0.0, gamma=0.0)
    dfds = futures_dfds(arm, inputs, d, di.far_expiry)
    out.update(dfds=dfds, far_fit=spot * dfds - di.far_close, mo_fit=_mo_fit(arm, inputs, d, spot, di.mo))
    return nd, out


def _theta(eng, life: NoteLife, arm: str, quotes, d: date, maturity: date, spot: float,
           pv: float) -> Tuple[float, date]:
    """Holder theta of the step to the next trading day at frozen spot and quotes (spec D11b)."""
    nxt = next_trading_day(d)
    shadow = deepcopy(life)
    today = _env_on(arm, quotes, d, maturity, spot, None)[0]
    _, env = _env_on(arm, quotes, nxt, maturity, spot, today)
    nd = shadow.step(nxt, spot, env)
    return price(eng, nd, env, shadow.lifecycle) + nd.cash - pv, nxt


def run_path(inception: date, input_set: str, seq: Sequence[DayInputs], engine=None,
             coupon: Optional[float] = None) -> Dict[str, Any]:
    """Walk ``seq`` (its first close must be ``inception``) until the note dies or ``seq`` ends."""
    if not seq or seq[0].day != inception:
        raise ValidationError(f"the run must start on its inception {inception}")
    eng = base_engine() if engine is None else engine
    terms = build_terms(inception)
    s0 = seq[0].spot
    prices = 0
    if coupon is None:
        _, env_td = arm_env("td", seq[0].quotes[input_set], inception, terms.maturity, s0)
        coupon = solve_coupon(terms, s0, env_td, eng)
        prices += 3
    note = build_note(coupon, s0, terms)
    lives = {arm: NoteLife(note, inception) for arm in ARMS}
    books = {arm: FuturesBook() for arm in ARMS}
    rows: List[Dict[str, Any]] = []
    prev: Dict[str, Dict[str, Any]] = {}
    status, end_day = "truncated", None
    for i, di in enumerate(seq):
        d = di.day
        if d > terms.maturity:
            break
        quotes = di.quotes[input_set]
        row: Dict[str, Any] = {"day": d.isoformat(), "day_type": day_type(seq[i - 1].day, d) if i else None,
                               "spot": di.spot, "far_code": di.far_code, "far_close": di.far_close}
        alive = {}
        for arm in ARMS:
            held = ArmInputs(arm, prev[arm]["vol"], prev[arm]["q"], prev[arm]["r"]) if prev else None
            nd, a = _arm_close(eng, lives[arm], arm, quotes, d, terms.maturity, di.spot, di, held)
            alive[arm] = nd
            prices += 3 if nd.alive else 0
            if nd.alive:
                a["theta"], theta_to = _theta(eng, lives[arm], arm, quotes, d, terms.maturity, di.spot, a["pv"])
                a["theta_to"] = theta_to.isoformat()
                prices += 1
            else:
                a["theta"], a["theta_to"] = 0.0, None
            a["lots"] = target_lots(a["delta"], a["dfds"]) if nd.alive else 0.0
            a["fut_pnl"], trades, a["cost"] = books[arm].step(di.far_code, a["lots"], di.im_closes)
            a["traded"] = sum(abs(q) for q in trades.values())
            if i == 0:
                a["pnl"] = -a["pv"] - a["cost"]
                a.update(note_spot=0.0, note_theta=0.0, note_rest=-a["pv"], hedge_spot=0.0, hedge_rest=0.0)
            else:
                p = prev[arm]
                if p["theta_to"] != d.isoformat():
                    raise ValidationError(f"{d}: yesterday's theta rolled to {p['theta_to']}, not to today "
                                          "(a missing trading day in the data)")
                ds = di.spot - seq[i - 1].spot
                note_leg = -(a["pv"] - p["pv"]) - a["cash"]
                a["note_spot"] = -(p["delta"] * ds + 0.5 * p["gamma"] * ds * ds)
                a["note_theta"] = -p["theta"]
                a["note_rest"] = note_leg - a["note_spot"] - a["note_theta"]
                a["hedge_spot"] = p["lots"] * IM_MULT * p["dfds"] * ds
                a["hedge_rest"] = a["fut_pnl"] - a["hedge_spot"]
                a["pnl"] = note_leg + a["fut_pnl"] - a["cost"]
            row[arm] = a
        cal, td = alive["cal"], alive["td"]
        if cal.alive != td.alive or not is_close(cal.cash, td.cash, rel_tol=1e-12, abs_tol=CASH_MATCH_ABS_TOL):
            raise ValidationError(f"{d}: the arms disagree on the lifecycle (alive {cal.alive}/{td.alive}, "
                                  f"cash {cal.cash}/{td.cash})")
        rows.append(row)
        prev = {arm: row[arm] for arm in ARMS}
        if not cal.alive:
            status, end_day = cal.end_reason, d.isoformat()
            break
    return {
        "inception": inception.isoformat(),
        "input_set": input_set,
        "coupon": coupon,
        "s0": s0,
        "notional": NOTIONAL,
        "maturity": terms.maturity.isoformat(),
        "status": status,
        "end_day": end_day,
        "days": rows,
        "prices": prices,
    }


# ---------------------------------------------------------------------------
# Resumable spawn pool (spec D14)
# ---------------------------------------------------------------------------


def run_file(out_dir: Path, inception: date, input_set: str) -> Path:
    return Path(out_dir) / f"{input_set}__{inception.isoformat()}.json"


def run_one(job: Tuple[date, str, str, Optional[int]]) -> Dict[str, Any]:
    """Worker: one run, written atomically; returns a summary (never raises)."""
    inception, input_set, out_dir, max_days = job
    t0 = time.perf_counter()
    try:
        days = load_inputs()
        seq = [x for x in days if x.day >= inception]
        if max_days is not None:
            seq = seq[:max_days]
        run = run_path(inception, input_set, seq)
        run["seconds"] = time.perf_counter() - t0
        run["seconds_per_price"] = run["seconds"] / max(run["prices"], 1)
        # ru_maxrss: bytes on macOS, KiB on Linux
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        run["peak_rss_mb"] = rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024
        path = run_file(Path(out_dir), inception, input_set)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(run, default=str))
        tmp.replace(path)
        return {"job": f"{input_set}/{inception}", "ok": True, "status": run["status"], "days": len(run["days"]),
                "seconds": run["seconds"], "seconds_per_price": run["seconds_per_price"],
                "peak_rss_mb": run["peak_rss_mb"]}
    except Exception:  # noqa: BLE001 -- reported to the driver, which fails the stage
        return {"job": f"{input_set}/{inception}", "ok": False, "error": traceback.format_exc()}


def run_all(input_sets: Sequence[str], workers: int, out_dir: Path = RUNS_DIR, quick: bool = False,
            log=print) -> List[Dict[str, Any]]:
    """Every pending (inception, input set) job on ``workers`` spawn processes; finished runs are skipped."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    incs = inception_days(x.day for x in load_inputs())
    max_days = None
    if quick:
        incs, max_days = incs[:QUICK_INCEPTIONS], QUICK_DAYS
    jobs = [(d, s, str(out_dir), max_days) for d in incs for s in input_sets
            if not run_file(out_dir, d, s).exists()]
    log(f"{len(jobs)} pending runs ({len(incs) * len(input_sets) - len(jobs)} already done) on {workers} workers")
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(run_one, j) for j in jobs]
        for f in as_completed(futures):
            r = f.result()
            results.append(r)
            if r["ok"]:
                log(f"{r['job']}: {r['status']} after {r['days']} closes, {r['seconds']:.0f}s "
                    f"({r['seconds_per_price']:.2f} s/price, peak {r['peak_rss_mb']:.0f} MB)")
            else:
                log(f"{r['job']}: FAILED\n{r['error']}")
    return results
