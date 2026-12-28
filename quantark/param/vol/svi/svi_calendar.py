"""Raw-SVI expiries that cross are refitted so that total variance rises with expiry.

Quotes free of calendar arbitrage can still give slice fits that cross where there are no quotes: each wing follows
the slope of its own few strikes. One expiry then keeps its free fit (the anchor); each later one is refitted to its
own quotes above its earlier neighbour, each earlier one below its later neighbour, and only where the two still
cross. The refit is the slice fitter's own least squares under its own no-arbitrage constraints, with the neighbour as
one more. Which expiry should stay depends on the surface, so the anchors are tried in turn.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from quantark.util.exceptions import NumericalError

from .svi_fit import DENSE_Y, SVIParams, SVISliceFit, _constrained_polish, _refit_starts, _Slice, _value

CALENDAR_TOL = -1e-8          # min allowed w(y,T2)-w(y,T1) on the dense grid (spec WP4.2)
#: the most a refit may add to a slice's weighted RMS error, in vol points
MAX_FIT_LOSS = 0.1
#: an anchor that costs no slice more than this is taken without trying the others
_GOOD_FIT_LOSS = 0.01
#: a refitted slice's total variance rises from its neighbour's by at least this share of what a flat vol would add
#: between the two expiries (expiries that only touch leave no forward variance for a local vol); the second share is
#: tried only when the first does not fit the quotes within ``MAX_FIT_LOSS``
_MIN_RISES = (0.1, 1e-3)
#: arbitrage-free starts of a refit, beside the slice's present fit
_STARTS = 6

Quotes = Tuple[np.ndarray, np.ndarray, np.ndarray]


def _gap(low: SVISliceFit, high: SVISliceFit) -> float:
    return float((high.params.total_variance(DENSE_Y) - low.params.total_variance(DENSE_Y)).min())


def _rms_vol_points(quotes: Quotes, fit: SVISliceFit) -> float:
    y, w, weights = quotes
    miss = np.sqrt(np.maximum(fit.params.total_variance(y), 0.0) / fit.expiry_t) - np.sqrt(w / fit.expiry_t)
    return 100.0 * float(np.sqrt(np.average(miss * miss, weights=weights)))


def _refit(quotes: Quotes, fit: SVISliceFit, side: float, neighbour: SVISliceFit,
           min_rise: float) -> Optional[SVISliceFit]:
    """The slice's best arbitrage-free fit above (``side`` +1) or below (-1) ``neighbour``; ``None``: not reached."""
    y, w, weights = quotes
    s = _Slice.of(y, w, weights / float(weights.sum()))
    p = fit.params
    rise = min_rise * abs(fit.expiry_t / neighbour.expiry_t - 1.0)
    band = (side, neighbour.params.total_variance(DENSE_Y) * (1.0 + side * rise))
    starts = [np.array([p.a, p.b, p.rho, p.m, p.sigma])] + _refit_starts(s)[:_STARTS]
    found = [_constrained_polish(s, start, band, tolerance=-0.5 * CALENDAR_TOL) for start in starts]
    found = [each for each in found if each is not None]
    if not found:
        return None
    params = SVIParams(*[float(v) for v in min(found, key=_value)[0]])
    miss = params.total_variance(y) - w
    return SVISliceFit(params=params, expiry_t=fit.expiry_t, rmse=float(np.sqrt(np.mean(miss * miss))),
                       n_quotes=fit.n_quotes, refit_applied=True, calendar_refit=True)


def _sweep(slices: Sequence[Quotes], fits: Sequence[SVISliceFit], anchor: int,
           min_rise: float) -> Optional[List[SVISliceFit]]:
    tied = list(fits)
    for i in range(anchor + 1, len(tied)):
        if _gap(tied[i - 1], tied[i]) < CALENDAR_TOL:
            tied[i] = _refit(slices[i], tied[i], 1.0, tied[i - 1], min_rise)
            if tied[i] is None:
                return None
    for i in range(anchor - 1, -1, -1):
        if _gap(tied[i], tied[i + 1]) < CALENDAR_TOL:
            tied[i] = _refit(slices[i], tied[i], -1.0, tied[i + 1], min_rise)
            if tied[i] is None:
                return None
    return tied


def tie_expiries(slices: Sequence[Quotes], fits: Sequence[SVISliceFit]) -> List[SVISliceFit]:
    """``fits`` (ascending expiries) with every calendar crossing on the dense grid removed.

    ``slices`` holds each fit's ``(log-moneyness, total variance, weights)``. Fits that do not cross are returned as
    they are. Anchors are tried first, last, then the ones between; the first that costs no slice more than 0.01 vol
    point of weighted RMS error is taken, else the one with the smallest worst cost.

    Raises:
        NumericalError: no anchor keeps every slice within ``MAX_FIT_LOSS`` of its free fit; the message names the
            crossing expiries and the cost of the best anchor.
    """
    crossing = [(a, b) for a, b in zip(fits, fits[1:]) if _gap(a, b) < CALENDAR_TOL]
    if not crossing:
        return list(fits)
    free = [_rms_vol_points(quotes, fit) for quotes, fit in zip(slices, fits)]
    last = len(fits) - 1
    best, least = None, float("inf")
    for min_rise in _MIN_RISES:
        for anchor in (0, last, *range(1, last)):
            tied = _sweep(slices, fits, anchor, min_rise)
            if tied is None:
                continue
            loss = max(_rms_vol_points(quotes, fit) - own for quotes, fit, own in zip(slices, tied, free))
            if loss < least:
                best, least = tied, loss
            if least <= _GOOD_FIT_LOSS:
                break
        if least <= MAX_FIT_LOSS:
            break
    if best is None or least > MAX_FIT_LOSS:
        pairs = ", ".join(f"T={a.expiry_t:g} and T={b.expiry_t:g}" for a, b in crossing)
        needed = ("no arbitrage-free refit was found" if best is None else
                  f"removing it costs a slice {least:.3f} vol point of fit, more than {MAX_FIT_LOSS:g} vol point")
        raise NumericalError(f"calendar arbitrage between {pairs}: {needed}")
    return best
