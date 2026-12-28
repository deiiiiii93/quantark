"""The finer default grid of short vanillas (up to a quarter of a year).

Near expiry the value turns within hours around the strike, which the presets' steps per day and price points do not
resolve. American puts and Europeans share the rule: more price points, and the last business day split into quarters
with its final quarter halved twice. Each interval between two nodes receives the preset day density, so splitting
adds steps without adding events or damping.
"""
from __future__ import annotations

import math
from dataclasses import replace

from quantark.asset.equity.param import PDEParams
from quantark.util.numerical import is_zero, same_instant

from .grid import GridRequest
from .grid.time import time_fill

#: the longest time to expiry refined, in years on the environment's clock
MAX_TENOR = 0.25
_LAST_DAY_SPLITS = (0.75, 0.5, 0.25, 0.125, 0.0625)


def refine_short_vanilla(request: GridRequest, tau: float, params: PDEParams, *, min_steps: int = 0,
                         always_split: bool = False) -> GridRequest:
    """``request`` refined for a vanilla with ``tau`` years left.

    An explicit number of points in ``params.grid`` keeps the price axis, an explicit number of steps the time axis. A
    refinement that would exceed the grid's step limit is not made. ``min_steps``: at least about this many time steps
    over the whole life, by equal extra intervals (a life of a few days gets few steps from a density per day).
    ``always_split``: split the last day on explicit steps too.
    """
    if tau > MAX_TENOR:
        return request
    override = params.grid
    if override is None or override.points is None:
        request = replace(request, min_points=1600 if params.accuracy == "high" else 800)
    explicit_steps = override is not None and (override.steps_per_day is not None or override.time_steps is not None)
    if explicit_steps and not always_split:
        return request
    window = min(tau, 1.0 / request.day_count)
    extra = tuple(tau - window * fraction for fraction in _LAST_DAY_SPLITS)
    if same_instant(extra[-1], tau):
        return request
    config = params.resolved_grid()
    if min_steps > 0 and not explicit_steps:
        per_day = float(config.steps_per_day)
        if max(1.0, tau * request.day_count) * per_day < min_steps:
            intervals = math.ceil(min_steps / per_day)
            if not is_zero(tau / intervals):
                extra += tuple(tau * k / intervals for k in range(1, intervals))
    refined = replace(request, extra_times=(*request.extra_times, *extra))
    return refined if time_fill(refined, config) <= config.max_steps else request
