"""Rate-curve helpers for term-structure-consistent IR exposure (#3).

- The roll-down forward curve (a base curve *as seen from* a future time ``t0``,
  ``DF(tau) = DF_base(t0+tau)/DF_base(t0)``) is the params operation ``RateCurve.rolled(t0)``
  (spec 0.19.0 A13; it replaced this module's 0.18 forward-curve class). Used by the as-of
  repricer so a trade valued at a future node sees the correct forward rates, not the
  original curve re-anchored.

- ``key_rate_bumped_curve`` shifts ONE pillar's zero rate of a pillar curve by an
  absolute amount, holding the others — the SA-CVA IR delta key-rate bump. Flat curves
  have no per-tenor pillars, so they are rejected (a flat curve cannot produce regulatory
  per-tenor factors — exactly the documented IR-delta precondition).
"""
from __future__ import annotations

from quantark.param.rrf.rate_curve import RateCurve, is_pillar_curve
from quantark.util.exceptions import ValidationError

# SA-CVA interest-rate delta vertices (MAR50.55, reduced set).
IR_DELTA_TENORS = (1.0, 2.0, 5.0, 10.0, 30.0)


def key_rate_bumped_curve(curve: RateCurve, tenor: float, bump: float) -> RateCurve:
    """Return a copy of ``curve`` with the pillar at ``tenor`` shifted by ``bump`` (an
    absolute zero-rate shift), all other pillars held: the params ``pillar_bumped`` (spec 0.19.0
    C3). The curve must be a pillar curve (``ZeroCurve``: ``pillars`` + ``with_pillars``, so the
    bumped curve keeps its interpolation) and contain that tenor EXACTLY — no silent
    nearest-pillar snapping (``pillar_bumped`` alone would accept a 1e-12 match)."""
    if not is_pillar_curve(curve):
        raise ValidationError(
            "key-rate IR delta requires a pillar curve (ZeroCurve); "
            "a flat curve has no per-tenor pillars to bump")
    tenors = [t for t, _ in curve.pillars]
    if sum(1 for t in tenors if t == tenor) != 1:
        raise ValidationError(
            f"curve has no unique pillar at tenor {tenor}; pillars are {tenors}")
    return curve.pillar_bumped(tenor, bump)
