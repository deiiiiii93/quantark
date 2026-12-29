"""
Historical replay for autocallable products: the PnL distribution of historical shocks applied to today's state.

Event statistics come from the engines (``engine.calculate_event_stats``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

from quantark.util.exceptions import ValidationError


@dataclass(frozen=True)
class ShockPnLDistribution:
    """PnL distribution from factor shocks applied to today's state."""

    pnl: np.ndarray

    def summary(self) -> Dict[str, float]:
        if self.pnl.size == 0:
            return {"count": 0.0}
        quantiles = np.quantile(self.pnl, [0.01, 0.05, 0.5, 0.95, 0.99])
        return {
            "count": float(self.pnl.size),
            "mean": float(np.mean(self.pnl)),
            "std": float(np.std(self.pnl, ddof=1)) if self.pnl.size > 1 else 0.0,
            "p01": float(quantiles[0]),
            "p05": float(quantiles[1]),
            "p50": float(quantiles[2]),
            "p95": float(quantiles[3]),
            "p99": float(quantiles[4]),
        }


class AutocallablePathAnalyzer:
    """Reprices today's note under historical spot and dividend-yield moves."""

    def historical_shock_pnl(
        self,
        base_price: float,
        price_fn,
        *,
        spot_series: Sequence[float],
        q_series: Sequence[float],
        horizon_steps: int = 1,
    ) -> ShockPnLDistribution:
        """
        Historical simulation by applying historical shocks to today's state.

        Inputs:
        - spot_series: historical spot levels S_t
        - q_series: historical flat dividend yields q_t
        """
        spot = np.asarray(spot_series, dtype=float)
        q = np.asarray(q_series, dtype=float)
        if spot.shape != q.shape:
            raise ValidationError(
                f"spot_series and q_series must have same length, got {spot.shape} vs {q.shape}"
            )
        if spot.size <= horizon_steps:
            return ShockPnLDistribution(pnl=np.array([], dtype=float))

        spot_mult = spot[horizon_steps:] / spot[:-horizon_steps]
        q_shift = q[horizon_steps:] - q[:-horizon_steps]

        pnl = np.zeros(spot_mult.size, dtype=float)
        for i in range(spot_mult.size):
            shocked_price = float(price_fn(float(spot_mult[i]), float(q_shift[i])))
            pnl[i] = shocked_price - base_price
        return ShockPnLDistribution(pnl=pnl)
