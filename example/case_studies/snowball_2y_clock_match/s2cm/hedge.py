"""The far-IM hedge ledger (spec D9): pure bookkeeping, no pricing.

The desk is short the note; a holder delta ``Delta`` (CNY per index point) is replicated
by ``+Delta / (dF/dS * 200)`` IM lots, ``dF/dS`` from the arm's own clock. One position:
the longest listed IM; it rolls the first day a longer contract appears (the old
contract is marked at that day's close, then closed). Variation margin settles daily,
so a future carries no value; fills at the CFFEX close, cost 1 bp of traded notional.
"""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

from quantark.util.numerical import is_zero

from . import IM_MULT, StudyDataError

#: IM cost: 1 bp of traded notional.
IM_COST_RATE = 1e-4


def target_lots(holder_delta: float, dfds: float) -> float:
    """Fractional IM lots replicating ``holder_delta`` (CNY per index point)."""
    return float(holder_delta) / (float(dfds) * IM_MULT)


class FuturesBook:
    """Positions ``{code: lots}`` and their last marks."""

    def __init__(self) -> None:
        self.positions: Dict[str, float] = {}
        self.marks: Dict[str, float] = {}

    def step(self, far_code: str, target: float, closes: Mapping[str, float]) -> Tuple[float, Dict[str, float], float]:
        """Mark at today's ``closes``, then trade to ``{far_code: target}``.

        Returns ``(fut_pnl, trades, cost)``: the overnight variation margin of the
        positions held into today, the signed lots traded per contract, the cost.
        """
        pnl = 0.0
        for code, lots in self.positions.items():
            if code not in closes:
                raise StudyDataError(f"no close for held contract {code}")
            pnl += lots * IM_MULT * (closes[code] - self.marks[code])
        wanted = {} if is_zero(target) else {far_code: float(target)}
        trades: Dict[str, float] = {}
        for code in sorted(set(self.positions) | set(wanted)):
            qty = wanted.get(code, 0.0) - self.positions.get(code, 0.0)
            if not is_zero(qty):
                if code not in closes:
                    raise StudyDataError(f"no close to trade {code}")
                trades[code] = qty
        cost = sum(IM_COST_RATE * abs(q) * closes[c] * IM_MULT for c, q in trades.items())
        self.positions = dict(wanted)
        self.marks = {c: float(closes[c]) for c in self.positions}
        return float(pnl), trades, float(cost)
