"""How far a local-vol diffusion travels: the prices a given number of standard deviations from the spot."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from quantark.volmodels.localvol.surface import LocalVolSurface

#: nodes of the distance integral on each side
_REACH_NODES = 201


def local_vol_reach(surface: LocalVolSurface, spot: float, tau: float, drift: float,
                    num_std: float) -> Tuple[float, float]:
    """The prices ``num_std`` local-vol standard deviations below and above ``spot`` over ``tau`` years.

    The distance from ln S to x is |integral of dx / sigma(x)| / sqrt(tau), sigma^2 the time average of the local
    variance over [0, tau]. ``drift`` (r - q) moves the edge it points at further out. Beyond the strike grid the
    surface is flat, so the last vol carries on.
    """
    x0, k = np.log(spot), np.log(surface.strike_grid)
    target = num_std * np.sqrt(tau)

    def edge(sign: int, x_end: float) -> float:
        span = max(sign * (x_end - x0), 0.0)                     # 0: the spot is already past the surface's last strike
        y = np.linspace(0.0, span, _REACH_NODES) if span > 0.0 else np.zeros(1)
        slowness = 1.0 / np.sqrt(np.asarray(surface.time_avg_var(np.exp(x0 + sign * y), 0.0, tau), dtype=float))
        run = np.concatenate(([0.0], np.cumsum(0.5 * np.diff(y) * (slowness[1:] + slowness[:-1]))))
        if target <= run[-1]:
            far = float(np.interp(target, run, y))
        else:
            far = float(y[-1] + (target - run[-1]) / slowness[-1])
        return x0 + sign * (far + max(sign * drift * tau, 0.0))

    return float(np.exp(edge(-1, float(k[0])))), float(np.exp(edge(1, float(k[-1]))))
