"""Key-rate (pillar) bump of an interpolated zero curve (spec WP3.3).

Bumps exactly one pillar's zero rate; between pillars the curve's own
interpolation produces the decay to neighboring pillars ("triangle" under
linear interpolation), and the curve's flat extrapolation carries the end
pillars outward. Returns a new curve of the same class; the input curve is
not mutated.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from quantark.param.rrf.rate_curve import RateCurve, validated_knot_tenors
from quantark.util.exceptions import ValidationError

_PILLAR_MATCH_ATOL = 1e-12  # pillar lookup is exact-by-construction


def key_rate_bumped_zero_curve(curve, pillar_tenor: float, bump: float):
    pillars = getattr(curve, "pillars", None)
    if not pillars:
        raise ValidationError(
            "key_rate_bumped_zero_curve needs a pillar curve (ZeroCurve-style, "
            "with pillars)"
        )
    tenors = np.array([p[0] for p in pillars], dtype=float)
    hits = np.where(
        np.isclose(tenors, float(pillar_tenor), rtol=0.0, atol=_PILLAR_MATCH_ATOL)
    )[0]
    if hits.size != 1:
        raise ValidationError(
            f"pillar {pillar_tenor} is not a node of the curve "
            f"(nodes: {tenors.tolist()})"
        )
    i = int(hits[0])
    new_pillars = [
        (t, r + float(bump)) if j == i else (t, r)
        for j, (t, r) in enumerate(pillars)
    ]
    # Curves that know how to rebuild themselves keep their configuration
    # (interpolation / extrapolation / clock anchor); the legacy pillar classes
    # take the constructor path unchanged.
    with_pillars = getattr(curve, "with_pillars", None)
    if callable(with_pillars):
        return with_pillars(new_pillars)
    return type(curve)(
        new_pillars,
        node_roles=getattr(curve, "node_roles", None),
        last_observable_tenor=getattr(curve, "last_observable_tenor", None),
    )


class KeyRateShiftedCurve(RateCurve):
    """``base`` with the zero rates around one key tenor moved: ``z(t) = z_base(t) + shift * w(t)``.

    ``w`` is the triangle of ``key_tenor`` among ``key_tenors``: 1 at the key tenor, falling linearly to 0 at its two
    neighbours, and held at 1 before the first and after the last key tenor. At every ``t`` the triangles of all key
    tenors add up to 1, so the shifts of a whole ladder add up to the parallel shift.

    The key tenors need not be nodes of ``base``, and ``base`` may be any rate curve (flat, pillar, rolled or on a
    trading clock; ``t`` is read on that curve's own axis). ``key_rate_bumped_zero_curve`` moves a pillar of a pillar
    curve instead, and keeps the curve's class. This one exists to price a bumped scenario, and offers no pillars.
    """

    def __init__(self, base: RateCurve, key_tenors: Sequence[float], key_tenor: float, shift: float):
        ladder = validated_knot_tenors(key_tenors)
        if float(key_tenor) not in ladder:
            raise ValidationError(f"key tenor {key_tenor} is not one of {ladder}")
        if not math.isfinite(shift):
            raise ValidationError(f"shift must be finite, got {shift}")
        self.base = base
        self.key_tenors = tuple(ladder)
        self.key_tenor = float(key_tenor)
        self.shift = float(shift)
        self._weights = [1.0 if tenor == self.key_tenor else 0.0 for tenor in ladder]

    def zero_shift_at(self, time_to_maturity: float) -> float:
        """The move of the zero rate at ``time_to_maturity``."""
        return self.shift * float(np.interp(float(time_to_maturity), self.key_tenors, self._weights))

    def get_rate(self, time_to_maturity: float) -> float:
        return self.base.get_rate(time_to_maturity) + self.zero_shift_at(time_to_maturity)

    def get_discount_factor(self, time_to_maturity: float) -> float:
        return self.base.get_discount_factor(time_to_maturity) * math.exp(
            -self.zero_shift_at(time_to_maturity) * time_to_maturity)
