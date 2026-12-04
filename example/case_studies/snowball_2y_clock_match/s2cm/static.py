"""Static decomposition at inception (spec AC5, D8, D10, D10b, D13).

Per inception x input set x arm: PV at the shared (TD-solved) coupon, the arm's own fair
coupon, P(KI) and P(KO) (QUAD V2 event statistics), delta and gamma (central +-1% spot),
vega (source vol +-1 point, re-matched), one-day theta (next SSE trading day, frozen spot
and source quotes, re-matched), the same PV / delta / gamma at the refined resolution, and
the cumulative variance / drift / log-discount at each KO date. The theta strip walks the
note at frozen spot through every trading day before the first KO date.

All values are holder-side CNY for one note of ``NOTIONAL``.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from typing import Any, Dict, List, Optional

from quantark.asset.equity.engine.quad import SnowballQuadEngineV2
from quantark.asset.equity.param import QuadV2Params
from quantark.priceenv.date_axis import env_time
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_zero

from . import ARMS, SourceQuotes
from .clocks import (
    TRADING_DAYS, ArmInputs, as_datetime, clock_time, day_type, make_env, match, totals, variance_profile,
)
from .note import NoteLife, Terms, build_note, build_terms, price, solve_coupon

ENGINE_PARAMS = QuadV2Params()
#: Twice the mesh density of the default (spec D10b).
REFINED_PARAMS = QuadV2Params(cells_per_sd=4.0)
SPOT_BUMP_REL = 0.01
VOL_BUMP = 0.01

_ENGINES: Dict[str, SnowballQuadEngineV2] = {}


def engine(kind: str = "base") -> SnowballQuadEngineV2:
    """One cached engine per resolution (``base`` / ``refined``) per process."""
    if kind not in _ENGINES:
        params = {"base": ENGINE_PARAMS, "refined": REFINED_PARAMS}[kind]
        _ENGINES[kind] = SnowballQuadEngineV2(params=params)
    return _ENGINES[kind]


def arm_env(arm: str, quotes: SourceQuotes, day: date, maturity: date, spot: float):
    """``(ArmInputs, env)`` of the arm on ``day``, re-matched to ``maturity``."""
    inputs = match(totals(quotes, day, maturity), arm, day, maturity)
    return inputs, make_env(arm, inputs, day, spot)


def spot_greeks(eng, product, arm: str, quotes: SourceQuotes, day: date, maturity: date, spot: float,
                lifecycle_state=None) -> Dict[str, float]:
    """PV, delta (per index point, one note) and gamma from central +-1% spot bumps."""
    h = SPOT_BUMP_REL * spot

    def pv(s: float) -> float:
        _, env = arm_env(arm, quotes, day, maturity, s)
        return float(eng.price(product, env, lifecycle_state=lifecycle_state))

    base, up, dn = pv(spot), pv(spot + h), pv(spot - h)
    return {"pv": base, "delta": (up - dn) / (2.0 * h), "gamma": (up - 2.0 * base + dn) / (h * h)}


def vega(eng, product, arm: str, quotes: SourceQuotes, day: date, maturity: date, spot: float) -> float:
    """Holder CNY per source vol point: both arms take the same total-variance bump (spec D10)."""
    def pv(vol: float) -> float:
        _, env = arm_env(arm, replace(quotes, vol=vol), day, maturity, spot)
        return float(eng.price(product, env))

    return (pv(quotes.vol + VOL_BUMP) - pv(quotes.vol - VOL_BUMP)) / 2.0


def event_probabilities(eng, product, env) -> Dict[str, float]:
    st = eng.calculate_event_stats(product, env)
    return {
        "p_ki": float(st.knock_in.probability),
        "p_ko": float(sum(st.observations.probability)),
        "p_maturity_no_ki": float(st.maturity.probability),
        "p_ki_settlement": float(st.ki_settlement.probability),
        "event_pv": float(st.pv),
    }


def clock_profile(arm: str, inputs: ArmInputs, env, day: date, dates) -> List[Dict[str, Any]]:
    """Cumulative variance (from the env), drift ``(r-q)T`` and log-DF ``-rT`` on the arm's clock."""
    var = variance_profile(env, dates)
    out = []
    for x, w in zip(dates, var):
        t = clock_time(arm, day, x)
        if t != env_time(env, as_datetime(x)):
            raise ValidationError(f"{arm}: study time of {x} differs from the env axis")
        out.append({"date": x.isoformat(), "t": t, "variance": w, "drift": (inputs.r - inputs.q) * t,
                    "log_df": -inputs.r * t})
    return out


def theta_strip(eng, terms: Terms, coupon: float, s0: float, quotes: SourceQuotes,
                max_steps: Optional[int] = None) -> Dict[str, List[Dict[str, Any]]]:
    """PV per arm on each SSE trading day from inception to (excluding) the first KO date.

    Frozen spot ``s0`` and frozen source quotes, re-matched each day (spec D13). Row 0 is
    the inception; each later row carries ``theta = PV_t - PV_{t-1}`` and the step's
    ``day_type``. At ``s0`` no KI fires (75% barrier) and no KO date is reached.
    """
    lo, hi = as_datetime(terms.inception), as_datetime(terms.ko_dates[0])
    days = [terms.inception] + [x.date() for x in TRADING_DAYS if lo < x < hi]
    if max_steps is not None:
        days = days[: max_steps + 1]
    note = build_note(coupon, s0, terms)
    out: Dict[str, List[Dict[str, Any]]] = {}
    for arm in ARMS:
        life = NoteLife(note, terms.inception)
        rows: List[Dict[str, Any]] = []
        for i, d in enumerate(days):
            inputs, env = arm_env(arm, quotes, d, terms.maturity, s0)
            nd = life.step(d, s0, env)
            if not nd.alive or not is_zero(nd.cash) or nd.knocked_in:
                raise ValidationError(f"theta strip: an event fired on {d} at frozen spot")
            pv = price(eng, nd, env, life.lifecycle)
            row = {"day": d.isoformat(), "pv": pv, "vol": inputs.vol, "q": inputs.q, "r": inputs.r,
                   "day_type": None, "theta": None}
            if i:
                row["day_type"] = day_type(days[i - 1], d)
                row["theta"] = pv - rows[-1]["pv"]
            rows.append(row)
        out[arm] = rows
    return out


def static_cell(inception: date, input_set: str, s0: float, quotes: SourceQuotes,
                strip: bool = True) -> Dict[str, Any]:
    """Everything AC5 lists for one inception and input set."""
    terms = build_terms(inception)
    base, refined = engine("base"), engine("refined")
    _, env_td = arm_env("td", quotes, inception, terms.maturity, s0)
    coupon = solve_coupon(terms, s0, env_td, base)
    note = build_note(coupon, s0, terms)
    one_day_all = theta_strip(base, terms, coupon, s0, quotes, max_steps=1)
    arms: Dict[str, Any] = {}
    for arm in ARMS:
        inputs, env = arm_env(arm, quotes, inception, terms.maturity, s0)
        g = spot_greeks(base, note, arm, quotes, inception, terms.maturity, s0)
        g_ref = spot_greeks(refined, note, arm, quotes, inception, terms.maturity, s0)
        one_day = one_day_all[arm]
        arms[arm] = {
            "inputs": {"vol": inputs.vol, "q": inputs.q, "r": inputs.r},
            **g,
            "vega": vega(base, note, arm, quotes, inception, terms.maturity, s0),
            "own_coupon": coupon if arm == "td" else solve_coupon(terms, s0, env, base),
            **event_probabilities(base, note, env),
            "theta_1d": one_day[1]["theta"],
            "theta_1d_day_type": one_day[1]["day_type"],
            "refined": g_ref,
            "profile": clock_profile(arm, inputs, env, inception, terms.ko_dates),
        }
    cell: Dict[str, Any] = {
        "inception": inception.isoformat(),
        "input_set": input_set,
        "s0": s0,
        "maturity": terms.maturity.isoformat(),
        "quotes": {"vol": quotes.vol, "q": quotes.q, "r": quotes.r},
        "coupon": coupon,
        "arms": arms,
    }
    if strip:
        cell["strip"] = theta_strip(base, terms, coupon, s0, quotes)
    return cell
