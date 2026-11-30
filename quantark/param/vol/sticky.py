"""Spot-shock surface conventions for equity smiles (spec WP4.4).

``shocked_surface`` returns the surface to price with AFTER a spot move
``s_base -> s_shocked``, per convention:

- STICKY_STRIKE: the surface is unchanged in K (held fixed: vol at each
  absolute strike). Returns the input surface itself.
- STICKY_MONEYNESS: the smile rides the spot (held fixed: vol at each
  moneyness K/S): sigma'(K) = sigma(K * s_base / s_shocked).
- STICKY_DELTA: rejected in this iteration — the moneyness re-anchor is NOT
  sticky delta (true sticky delta preserves Black delta and needs a
  per-expiry delta-strike solver); refusing beats silently mislabeling.
"""
from __future__ import annotations

from quantark.util.enum.greek_conventions import GreekConvention
from quantark.util.exceptions import ValidationError


class _StickyMoneynessView:
    """get_vol-compatible re-anchored view; everything else delegates."""

    def __init__(self, base, s_base: float, s_shocked: float):
        if s_base <= 0.0 or s_shocked <= 0.0:
            raise ValidationError("spots must be positive")
        self._base = base
        self._s_base = float(s_base)
        self._s_shocked = float(s_shocked)
        self._ratio = float(s_base) / float(s_shocked)

    def with_time_map(self, time_map):
        """Re-anchor the wrapped base, KEEPING the moneyness rescale.

        ``__getattr__`` would otherwise delegate this to the clock wrapper,
        whose ``with_time_map`` returns a plain wrapper and silently drops the
        spot shock (Kimi review 2026-09-03). A view over a non-wrapped base has
        no time map, so the delegation still raises there.
        """
        return _StickyMoneynessView(
            self._base.with_time_map(time_map), self._s_base, self._s_shocked
        )

    def get_vol(self, strike, time_to_maturity, spot=None):
        try:
            return self._base.get_vol(
                float(strike) * self._ratio, time_to_maturity, spot
            )
        except TypeError:
            # base surface without the spot argument (e.g. SVIVolSurface)
            return self._base.get_vol(
                float(strike) * self._ratio, time_to_maturity
            )

    # ---- params operations (spec 0.19.0 A1 / C3). Defined here so ``__getattr__`` does not forward them to
    # the base and silently drop the moneyness re-anchor.

    def _over(self, base) -> "_StickyMoneynessView":
        return _StickyMoneynessView(base, self._s_base, self._s_shocked)

    def adjusted(self, shift: float = 0.0, scale: float = 1.0) -> "_StickyMoneynessView":
        """The view over ``base.adjusted(shift, scale)``: ``get_vol(K) = adjusted_base(K * s_base / s_shocked)``,
        bitwise the shift / scale wrappers around the view when the base carries identity fields."""
        return self._over(self._base.adjusted(shift=shift, scale=scale))

    def parallel_shifted(self, shift: float) -> "_StickyMoneynessView":
        """``adjusted(shift=shift)`` (what wrapping the view in the shift wrapper read)."""
        return self.adjusted(shift=shift)

    def scaled(self, factor: float) -> "_StickyMoneynessView":
        """``adjusted(scale=factor)`` (what wrapping the view in the scale wrapper read)."""
        return self.adjusted(scale=factor)

    def rolled(self, dt: float):
        """The view seen ``dt`` later (a ``RolledVolSurface`` over the view)."""
        from quantark.param.vol.rolled_surface import RolledVolSurface

        return RolledVolSurface(self, dt)

    def with_skew_smile(self, skew: float = 0.0, smile: float = 0.0):
        """A skew / smile scenario surface over the view."""
        from quantark.param.vol.skew_smile_surface import SkewSmileVolSurface

        return SkewSmileVolSurface(self, skew, smile)

    # time-only pillar operations commute with the strike re-anchor: re-wrap the base's result
    def pillar_bumped(self, tenor: float, bump: float) -> "_StickyMoneynessView":
        return self._over(self._base.pillar_bumped(tenor, bump))

    def with_node_values(self, values) -> "_StickyMoneynessView":
        return self._over(self._base.with_node_values(values))

    def with_pillar_inserted(self, tenor: float, vol: float) -> "_StickyMoneynessView":
        return self._over(self._base.with_pillar_inserted(tenor, vol))

    def with_knots(self, tenors) -> "_StickyMoneynessView":
        return self._over(self._base.with_knots(tenors))

    def forward_bucket_bumped(self, start: float, end: float, bump: float) -> "_StickyMoneynessView":
        return self._over(self._base.forward_bucket_bumped(start, end, bump))

    # ---- capabilities (C6 / A3): a re-anchored view is not a declared deterministic market (QUAD V2 did not
    # recognise it); its knots are the base's (continuous-KI read ``times`` through ``__getattr__``).

    def deterministic_variance(self) -> bool:
        return False

    def knots(self):
        probe = getattr(self._base, "knots", None)
        return tuple(probe()) if callable(probe) else ()

    def total_variance_law(self):
        return None

    def __getattr__(self, name):
        return getattr(self._base, name)


def shocked_surface(surface, s_base: float, s_shocked: float,
                    convention: GreekConvention):
    if convention is GreekConvention.STICKY_STRIKE:
        return surface
    if convention is GreekConvention.STICKY_MONEYNESS:
        return _StickyMoneynessView(surface, s_base, s_shocked)
    if convention is GreekConvention.STICKY_DELTA:
        raise ValidationError(
            "sticky delta is out of scope in this iteration; it requires a "
            "per-expiry delta-strike solver (the moneyness re-anchor is not "
            "sticky delta) — use STICKY_MONEYNESS or STICKY_STRIKE"
        )
    raise ValidationError(f"unsupported spot-shock convention: {convention!r}")
