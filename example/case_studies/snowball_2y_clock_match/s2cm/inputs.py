"""Daily source quotes per input set, from the tail-stability chain (spec D4, D5).

- **constant**: ``CONSTANT`` every day.
- **market**: ``r = RATE``; ``vol`` = the longest MO series' ATM Black vol re-quoted per
  trading year through the total variance at the MO expiry
  (``vol_src^2 * t_td(MO) = vol_black^2 * t_cal(MO)``); ``q = r - far_carry`` with
  ``far_carry = ln(F_far / S) / t_cal(far)`` (the chain's own field).

The chain's ``DayChain`` objects are read, never written.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple

from quantark.util.numerical import safe_sqrt

from . import CHAIN_PATH, CONSTANT, INPUTS_PATH, RATE, SourceQuotes, StudyDataError
from .clocks import t_td

#: First inception quarter and last (inclusive), spec D7.
FIRST_INCEPTION = date(2023, 10, 1)
LAST_INCEPTION = date(2026, 12, 31)


@dataclass(frozen=True)
class MoQuote:
    """The longest MO series' ATM pair (CFFEX settlements) and its Black vol on ACT/365."""

    series: str
    expiry: date
    strike: float
    forward: float
    call: float
    put: float
    black_vol: float


@dataclass(frozen=True)
class DayInputs:
    """One close: spot, the IM closes, the far contract and the source quotes per input set."""

    day: date
    spot: float
    far_code: str
    far_expiry: date
    far_close: float
    im_closes: Dict[str, float]
    im_expiries: Dict[str, date]
    mo: MoQuote
    quotes: Dict[str, SourceQuotes] = field(default_factory=dict)


def day_inputs(dc) -> DayInputs:
    """``DayInputs`` of one ``s2ts.chain.DayChain``."""
    mo = dc.mo
    tt = t_td(dc.day, mo.expiry)
    if not tt > 0.0 or not mo.tenor > 0.0:
        raise StudyDataError(f"{dc.day}: MO {mo.series} has no remaining life")
    vol_td = float(safe_sqrt(mo.vol * mo.vol * mo.tenor / tt))
    market = SourceQuotes(vol=vol_td, q=RATE - float(dc.far_carry), r=RATE)
    far = dc.im[-1]
    return DayInputs(
        day=dc.day,
        spot=float(dc.spot),
        far_code=far.code,
        far_expiry=far.expiry,
        far_close=float(far.close),
        im_closes={q.code: float(q.close) for q in dc.im},
        im_expiries={q.code: q.expiry for q in dc.im},
        mo=MoQuote(mo.series, mo.expiry, float(mo.strike), float(mo.forward), float(mo.call), float(mo.put),
                   float(mo.vol)),
        quotes={"constant": CONSTANT, "market": market},
    )


def inception_days(days: Iterable[date]) -> List[date]:
    """First available day of each calendar quarter in [FIRST_INCEPTION, LAST_INCEPTION]."""
    firsts: Dict[Tuple[int, int], date] = {}
    for d in days:
        if not FIRST_INCEPTION <= d <= LAST_INCEPTION:
            continue
        key = (d.year, (d.month - 1) // 3)
        if key not in firsts or d < firsts[key]:
            firsts[key] = d
    return sorted(firsts.values())


def build_inputs(chain_path: Path = CHAIN_PATH) -> List[DayInputs]:
    """Every chain day's inputs (the chain pickle is the tail-stability study's own output)."""
    from s2ts.chain import load_chain  # noqa: PLC0415  (s2ts is put on sys.path by the package)

    chains = load_chain(chain_path)
    out = [day_inputs(dc) for dc in chains]
    for a, b in zip(out, out[1:]):
        if not a.day < b.day:
            raise StudyDataError(f"chain days out of order: {a.day} then {b.day}")
    return out


def save_inputs(inputs: List[DayInputs], path: Path = INPUTS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(inputs, fh)
    tmp.replace(path)


# The pickle is this study's own output (01_data.py), never untrusted input.
def load_inputs(path: Path = INPUTS_PATH) -> List[DayInputs]:
    if not Path(path).exists():
        raise StudyDataError(f"{path} missing; run 01_data.py")
    with Path(path).open("rb") as fh:
        return pickle.load(fh)


def by_day(inputs: Iterable[DayInputs]) -> Mapping[date, DayInputs]:
    return {x.day: x for x in inputs}
