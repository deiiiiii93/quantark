"""2Y snowball: calendar clock vs trading clock, fair-matched.

Package name ``s2cm`` is unique on purpose (several studies own a ``_common.py``).
Spec: ``.ship/2026-12-04-snowball-2y-clock-match/spec.md`` (untracked run directory).

Two arms price the same dated note: **cal** (ACT/365 engine axis, r / q / vol per
calendar year) and **td** (SSE BUS/244 engine axis, r / q / vol per trading year).
Every valuation day the arms are re-matched so total variance, total carry and the
discount to the note's final fixing are equal (``clocks.match``).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from quantark.util.calendar import CalendarType, create_calendar
from quantark.util.exceptions import MarketDataError

STUDY_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = STUDY_DIR / "results"
#: The tail-stability study: its ``s2ts`` package unpickles the shared daily chain.
S2TS_DIR = STUDY_DIR.parent / "snowball_2y_tail_stability"
if str(S2TS_DIR) not in sys.path:
    sys.path.insert(0, str(S2TS_DIR))

#: Untracked outputs (gitignored via ``example/output/``).
OUTPUT_DIR = Path("/Users/fuxinyao/quant-ark/example/output/snowball_2y_clock_match")
#: The tail-stability study's daily chain (2023-05 -> 2026-11-06) -- READ-ONLY here.
CHAIN_PATH = Path("/Users/fuxinyao/quant-ark/example/output/snowball_2y_tail_stability/daily_chain.pkl")
INPUTS_PATH = OUTPUT_DIR / "inputs.pkl"
RUNS_DIR = OUTPUT_DIR / "runs"

INDEX_CODE = "000852.SH"
NOTIONAL = 10_000_000.0
IM_MULT = 200.0          # CNY per index point per IM lot
TD_YEAR = 244.0          # SSE trading days per year
CAL_YEAR = 365.0         # ACT/365
RATE = 0.014             # flat r, quoted per calendar year
ARMS = ("cal", "td")
INPUT_SETS = ("constant", "market")

#: One SSE calendar for every clock fraction, schedule and TD environment. The range must
#: cover the last maturity (2028-10): a narrower ``year_range`` silently turns holidays
#: outside it into trading days. 2027-28 holidays in the bundled CSV are projected.
SSE = create_calendar(CalendarType.CHINA_SSE, year_range=(2023, 2029))


@dataclass(frozen=True)
class SourceQuotes:
    """Market quotes before the clock match: ``vol`` per trading year, ``q`` and ``r`` per calendar year."""

    vol: float
    q: float
    r: float


#: The constant input set (spec D4).
CONSTANT = SourceQuotes(vol=0.25, q=0.08, r=RATE)


class StudyDataError(MarketDataError):
    """A market-data row the study needs is missing or malformed (fail closed)."""
