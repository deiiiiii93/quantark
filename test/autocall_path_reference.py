"""Independent path-wise references for the autocallable variants built in 0.20 (spec 2026-12-10).

A plain numpy daily-close Monte Carlo, written without any quantark engine code: exact log-normal steps of one
business day (252 a year) under a flat rate, a flat volatility and a piecewise-flat dividend yield (the law a
``LOG_LINEAR_DF`` dividend curve declares). Every observation is a daily close; knock-out dates are every 21st day.

The payoffs (cash per contract, initial price 100, principal included in every branch, discounted at the flat rate):

* ``snowball``: a knock-out on observation k pays principal + coupon * t_k at t_k; else a knock-in on any day pays
  principal + participation * min(S_T - K, 0) floored at -floor * S0, at T; else principal + rebate * T at T.
* ``ki_termination``: a knock-in on a day strictly before the first knock-out ends the note and pays the knock-in
  amount on THAT day's close, at that day; a knock-out on the same day wins.
* ``ki_fixed_loss``: as ``ki_termination`` with a fixed knock-in amount principal * (1 - loss).
* ``ki_rebate``: knocked in and not out pays principal + k * T * 1{S_T <= K} (always when K is None); else rebate or
  coupon as the snowball, no principal loss.
* ``conditional``: a close at or below the trigger switches the knock-out level and coupon, from the first knock-out
  date on or after the trigger day (that day included), and the rebate; the knock-in is the snowball's.
* ``booster``: no knock-in. A knock-out on observation k pays principal + p * (B_k - S0); at maturity
  principal + p * (B_N - S0) - p * (B_1 - S_T)^+ - (1 - p) * (S0 - S_T)^+.

Pinned values live in ``test/data/autocall_path_reference.json`` (generator: ``test/data/gen_autocall_path_reference.py``).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

DAYS_PER_YEAR = 252
KO_EVERY = 21
S0 = 100.0
RATE = 0.02
VOL = 0.22
FLAT_Q = 0.06
#: piecewise-flat forward dividend yield: (end time, forward) segments
TERM_Q = ((0.5, 0.08), (math.inf, 0.05))

REFERENCE_JSON = Path(__file__).parent / "data" / "autocall_path_reference.json"


@dataclass(frozen=True)
class Market:
    years: int
    term_q: bool
    spot: float = S0

    @property
    def days(self) -> int:
        return self.years * DAYS_PER_YEAR

    def q_forward(self, t0: float, t1: float) -> float:
        """Average forward dividend yield over [t0, t1]."""
        if not self.term_q:
            return FLAT_Q
        return (cumulative_q(t1) - cumulative_q(t0)) / (t1 - t0)

    def dividend_pillars(self) -> Tuple[List[float], List[float]]:
        """(times, zero yields) of a LOG_LINEAR_DF curve with this law."""
        times = [0.5, float(self.years)]
        return times, [cumulative_q(t) / t for t in times]


def cumulative_q(t: float) -> float:
    total, start = 0.0, 0.0
    for end, fwd in TERM_Q:
        span = min(t, end) - start
        if span <= 0.0:
            break
        total += fwd * span
        start = end
    return total


MARKETS: Dict[str, Market] = {
    "1y_flat": Market(1, False),
    "1y_term": Market(1, True),
    "2y_flat": Market(2, False),
    "2y_term": Market(2, True),
    "1y_flat_s85": Market(1, False, 85.0),
}


@dataclass(frozen=True)
class Contract:
    """One contract's terms, in absolute levels (S0 = 100) and per-annum rates."""

    kind: str
    ko_barrier: Tuple[float, ...] = (103.0,)   # one level, or one per knock-out date
    coupon: float = 0.18
    rebate: float = 0.18
    ki_barrier: Optional[float] = 75.0
    strike: float = 100.0
    participation: float = 1.0
    floor: Optional[float] = None              # loss floor as a fraction of S0 (PARTIAL protection)
    loss: float = 0.0                          # ki_fixed_loss
    ki_rebate: float = 0.0                     # ki_rebate (per annum)
    ki_rebate_strike: Optional[float] = None
    trigger: Optional[float] = None            # conditional
    conditional_ko_barrier: Tuple[float, ...] = ()
    conditional_coupon: float = 0.0
    conditional_rebate: float = 0.0
    triggered: bool = False
    booster_participation: float = 0.0

    def ko_levels(self, n_obs: int) -> np.ndarray:
        return _levels(self.ko_barrier, n_obs)


def _levels(levels, n_obs: int) -> np.ndarray:
    arr = np.asarray(levels, dtype=float)
    if arr.size == 1:
        return np.full(n_obs, float(arr[0]))
    if arr.size < n_obs:
        raise ValueError(f"{arr.size} levels for {n_obs} observations")
    return arr[:n_obs]


#: a stepped booster barrier: 110 for the first six months then 1 point lower every month, floored at 100
_BOOSTER_STEP = tuple(max(110.0 - max(k - 5, 0), 100.0) for k in range(24))

CONTRACTS: Dict[str, Contract] = {
    "snowball": Contract("snowball"),
    "ki_termination": Contract("ki_termination", floor=0.30),
    "ki_fixed_loss": Contract("ki_fixed_loss", loss=0.20),
    "ki_rebate": Contract("ki_rebate", ko_barrier=(100.0,), coupon=0.053, rebate=0.04, ki_barrier=80.0,
                          ki_rebate=0.005, ki_rebate_strike=90.0),
    "ki_rebate_always": Contract("ki_rebate", ko_barrier=(100.0,), coupon=0.053, rebate=0.04, ki_barrier=80.0,
                                 ki_rebate=0.005, ki_rebate_strike=None),
    "conditional": Contract("conditional", trigger=85.0, conditional_ko_barrier=(100.0,), conditional_coupon=0.08,
                            conditional_rebate=0.08),
    "conditional_triggered": Contract("conditional", trigger=85.0, conditional_ko_barrier=(100.0,),
                                      conditional_coupon=0.08, conditional_rebate=0.08, triggered=True),
    "booster": Contract("booster", ko_barrier=(110.0,), ki_barrier=None, booster_participation=0.5),
    "booster_step": Contract("booster", ko_barrier=_BOOSTER_STEP, ki_barrier=None, booster_participation=0.6),
}

#: (contract, market) cells pinned by the generator
CELLS: Tuple[Tuple[str, str], ...] = (
    *(("snowball", m) for m in ("1y_flat", "2y_term")),
    *(("ki_termination", m) for m in MARKETS),
    *(("ki_fixed_loss", m) for m in ("1y_flat", "2y_term")),
    *(("ki_rebate", m) for m in ("1y_flat", "2y_term")),
    *(("ki_rebate_always", m) for m in ("1y_flat", "2y_term")),
    *(("conditional", m) for m in ("1y_flat", "1y_term", "2y_flat", "2y_term")),
    ("conditional_triggered", "1y_flat"),
    *(("booster", m) for m in ("1y_flat", "2y_term")),
    *(("booster_step", m) for m in ("1y_flat", "2y_term")),
)


# ---------------------------------------------------------------------------------------------------------------------
def simulate(market: Market, n_paths: int, rng: np.random.Generator) -> np.ndarray:
    """Antithetic daily closes, shape (n_paths, days + 1); column 0 is today's spot."""
    half = n_paths // 2
    days = market.days
    dt = 1.0 / DAYS_PER_YEAR
    drift = np.array([(RATE - market.q_forward(i * dt, (i + 1) * dt) - 0.5 * VOL * VOL) * dt for i in range(days)])
    z = rng.standard_normal((half, days))
    z = np.concatenate([z, -z], axis=0)
    log_s = np.cumsum(drift[None, :] + VOL * math.sqrt(dt) * z, axis=1)
    out = np.empty((2 * half, days + 1))
    out[:, 0] = market.spot
    out[:, 1:] = market.spot * np.exp(log_s)
    return out


def _first_index(mask: np.ndarray) -> np.ndarray:
    """Index of the first True per row, or the row length when none."""
    any_ = mask.any(axis=1)
    return np.where(any_, mask.argmax(axis=1), mask.shape[1])


def payoff(contract: Contract, market: Market, paths: np.ndarray) -> np.ndarray:
    """Discounted cash per path."""
    days = market.days
    dt = 1.0 / DAYS_PER_YEAR
    T = days * dt
    ko_days = np.arange(KO_EVERY, days + 1, KO_EVERY)
    n_obs = ko_days.size
    ko_times = ko_days * dt
    df = lambda t: np.exp(-RATE * t)                       # noqa: E731
    s_ko = paths[:, ko_days]
    s_T = paths[:, -1]
    daily = paths[:, 1:]                                   # day d (1-based) is column d - 1
    principal = S0
    n = paths.shape[0]
    value = np.zeros(n)

    def ki_day() -> np.ndarray:
        """First knock-in day (1-based), days + 1 when none."""
        if contract.ki_barrier is None:
            return np.full(n, days + 1)
        return _first_index(daily <= contract.ki_barrier) + 1

    def v1(spot: np.ndarray) -> np.ndarray:
        down = contract.participation * np.minimum(spot - contract.strike, 0.0)
        if contract.floor is not None:
            down = np.maximum(down, -contract.floor * S0)
        return principal + down

    if contract.kind == "conditional":
        levels = contract.ko_levels(n_obs)
        cond = _levels(contract.conditional_ko_barrier, n_obs)
        trig_day = np.zeros(n, dtype=int) if contract.triggered else _first_index(daily <= contract.trigger) + 1
        post = ko_days[None, :] >= trig_day[:, None]       # schedule 2 in force from the trigger day, included
        hit = np.where(post, s_ko >= cond[None, :], s_ko >= levels[None, :])
        k = _first_index(hit)
        out = k < n_obs
        kk = np.minimum(k, n_obs - 1)
        rate = np.where(post[np.arange(n), kk], contract.conditional_coupon, contract.coupon)
        value[out] = (principal + S0 * rate[out] * ko_times[kk[out]]) * df(ko_times[kk[out]])
        ki = ki_day() <= days
        triggered = trig_day <= days
        rebate = np.where(triggered, contract.conditional_rebate, contract.rebate)
        alive = ~out
        value[alive & ki] = v1(s_T[alive & ki]) * df(T)
        rest = alive & ~ki
        value[rest] = (principal + S0 * rebate[rest] * T) * df(T)
        return value

    levels = contract.ko_levels(n_obs)
    k = _first_index(s_ko >= levels[None, :])
    out = k < n_obs
    kk = np.minimum(k, n_obs - 1)
    t_ko = ko_times[kk]

    if contract.kind == "booster":
        p = contract.booster_participation
        value[out] = (principal + p * (levels[kk[out]] - S0)) * df(t_ko[out])
        alive = ~out
        sT = s_T[alive]
        value[alive] = (principal + p * (levels[-1] - S0) - p * np.maximum(levels[0] - sT, 0.0)
                        - (1.0 - p) * np.maximum(S0 - sT, 0.0)) * df(T)
        return value

    coupon_cash = principal + S0 * contract.coupon * t_ko
    d_ki = ki_day()
    if contract.kind in ("ki_termination", "ki_fixed_loss"):
        ko_day = np.where(out, ko_days[kk], days + 1)
        ko_first = out & (ko_day <= d_ki)                   # same day: the knock-out wins
        value[ko_first] = coupon_cash[ko_first] * df(t_ko[ko_first])
        term = ~ko_first & (d_ki <= days)
        s_ki = daily[np.arange(n)[term], d_ki[term] - 1]   # the knock-in day's own close
        amount = principal * (1.0 - contract.loss) if contract.kind == "ki_fixed_loss" else v1(s_ki)
        value[term] = amount * df(d_ki[term] * dt)
        rest = ~ko_first & ~term
        value[rest] = (principal + S0 * contract.rebate * T) * df(T)
        return value

    value[out] = coupon_cash[out] * df(t_ko[out])
    alive = ~out
    ki = alive & (d_ki <= days)
    rest = alive & ~ki
    if contract.kind == "snowball":
        value[ki] = v1(s_T[ki]) * df(T)
    elif contract.kind == "ki_rebate":
        pays = np.ones(ki.sum(), dtype=bool) if contract.ki_rebate_strike is None else s_T[ki] <= contract.ki_rebate_strike
        value[ki] = (principal + S0 * contract.ki_rebate * T * pays) * df(T)
    else:
        raise ValueError(contract.kind)
    value[rest] = (principal + S0 * contract.rebate * T) * df(T)
    return value


def estimate(contract: Contract, market: Market, n_paths: int, seed: int, chunk: int = 50_000) -> Tuple[float, float]:
    """(mean, standard error) in memory-bounded chunks; antithetic pairs are averaged before the error."""
    rng = np.random.default_rng(seed)
    sums = sq = 0.0
    pairs = 0
    left = n_paths
    while left > 0:
        size = min(chunk, left)
        size -= size % 2
        v = payoff(contract, market, simulate(market, size, rng))
        h = size // 2
        pair = 0.5 * (v[:h] + v[h:])
        sums += pair.sum()
        sq += (pair * pair).sum()
        pairs += h
        left -= size
    mean = sums / pairs
    var = sq / pairs - mean * mean
    return float(mean), float(math.sqrt(max(var, 0.0) / pairs))


def pinned(contract: str, market: str) -> Tuple[float, float]:
    """The pinned (value, standard error) of one cell."""
    data = json.loads(REFERENCE_JSON.read_text())
    row = data["cells"][f"{contract}|{market}"]
    return row["value"], row["se"]


#: grid engines agree with a pinned cell within 3 reference standard errors plus this (cash per S0 = 100 notional)
GRID_BIAS = 0.03


def check_grid(price: float, contract: str, market: str) -> None:
    ref, se = pinned(contract, market)
    bound = 3.0 * se + GRID_BIAS
    assert abs(price - ref) <= bound, f"{contract}|{market}: {price} vs reference {ref} (bound {bound})"


def check_mc(price: float, se_mc: float, contract: str, market: str) -> None:
    ref, se = pinned(contract, market)
    bound = 3.0 * math.sqrt(se_mc * se_mc + se * se)
    assert abs(price - ref) <= bound, f"{contract}|{market}: MC {price} ± {se_mc} vs reference {ref} ± {se}"
