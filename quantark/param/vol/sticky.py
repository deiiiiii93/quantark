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

import math

from quantark.util.enum.greek_conventions import GreekConvention
from quantark.util.exceptions import ValidationError


class _StickyMoneynessView:
    """get_vol-compatible re-anchored view; everything else delegates.

    Post-view adjustment (spec 0.19.0 A1 / D13): ``adjusted`` / ``parallel_shifted`` / ``scaled`` return the view
    with its own ``iv_scale`` / ``iv_shift`` applied AFTER the re-anchored read, ``vol = base(K * s_base /
    s_shocked) * iv_scale + iv_shift`` -- exactly the removed 0.18 shift / scale wrappers placed around the view,
    whatever the base (a trading-clock base included: adjusting the base would move a clock wrapper's
    TRADING-quoted inner instead). Like those wrappers, an adjusted view reads only through ``get_vol``: it does
    not delegate the base's attributes (clock ``inner`` / ``time_map``, the exact total-variance protocol, model
    data), so no consumer can unwrap it to the UNADJUSTED base.
    """

    def __init__(self, base, s_base: float, s_shocked: float, *, iv_scale: float = 1.0, iv_shift: float = 0.0):
        from quantark.param.vol.vol_surface import _validated_iv_fields

        if s_base <= 0.0 or s_shocked <= 0.0:
            raise ValidationError("spots must be positive")
        self._base = base
        self._s_base = float(s_base)
        self._s_shocked = float(s_shocked)
        self._ratio = float(s_base) / float(s_shocked)
        self._iv_scale, self._iv_shift = _validated_iv_fields(iv_scale, iv_shift)

    @property
    def _view_adjusted(self) -> bool:
        return not (self._iv_scale == 1.0 and self._iv_shift == 0.0)

    # Read-only: the total adjustment between the base's MODEL vol and this view's reads, so ``_iv_identity`` /
    # ``require_unadjusted_model_surface`` see an adjusted view as adjusted. An unadjusted view reports its
    # base's fields (what attribute delegation answered before); an adjusted one composes base then view
    # (``(m * s_b + h_b) * s_v + h_v``).
    @property
    def iv_scale(self) -> float:
        base_scale = float(getattr(self._base, "iv_scale", 1.0))
        if not self._view_adjusted:
            return base_scale
        return base_scale * self._iv_scale

    @property
    def iv_shift(self) -> float:
        base_shift = float(getattr(self._base, "iv_shift", 0.0))
        if not self._view_adjusted:
            return base_shift
        return base_shift * self._iv_scale + self._iv_shift

    def with_time_map(self, time_map):
        """Re-anchor the wrapped base, KEEPING the moneyness rescale.

        ``__getattr__`` would otherwise delegate this to the clock wrapper,
        whose ``with_time_map`` returns a plain wrapper and silently drops the
        spot shock (Kimi review 2026-09-03). A view over a non-wrapped base has
        no time map, so the delegation still raises there.
        """
        return self._over(self._base.with_time_map(time_map))

    def get_vol(self, strike, time_to_maturity, spot=None):
        try:
            vol = self._base.get_vol(
                float(strike) * self._ratio, time_to_maturity, spot
            )
        except TypeError:
            # base surface without the spot argument (e.g. SVIVolSurface)
            vol = self._base.get_vol(
                float(strike) * self._ratio, time_to_maturity
            )
        if not self._view_adjusted:
            return vol
        from quantark.param.vol.vol_surface import _apply_iv

        return _apply_iv(vol, self._iv_scale, self._iv_shift)

    # ---- params operations (spec 0.19.0 A1 / C3). Defined here so ``__getattr__`` does not forward them to
    # the base and silently drop the moneyness re-anchor.

    def _over(self, base) -> "_StickyMoneynessView":
        return _StickyMoneynessView(base, self._s_base, self._s_shocked,
                                    iv_scale=self._iv_scale, iv_shift=self._iv_shift)

    def adjusted(self, shift: float = 0.0, scale: float = 1.0) -> "_StickyMoneynessView":
        """The view with the adjustment composed onto its own fields (``new_iv_scale = iv_scale * scale``,
        ``new_iv_shift = iv_shift * scale + shift``): from an unadjusted view, bitwise the removed shift / scale
        wrappers around the view, for any base."""
        from quantark.param.vol.vol_surface import _validated_iv_fields

        shift_f, scale_f = float(shift), float(scale)
        if not math.isfinite(shift_f):
            raise ValidationError(f"shift must be finite, got {shift}")
        if not math.isfinite(scale_f) or scale_f <= 0.0:
            raise ValidationError(f"scale must be finite and > 0, got {scale}")
        new_scale, new_shift = _validated_iv_fields(self._iv_scale * scale_f, self._iv_shift * scale_f + shift_f)
        return _StickyMoneynessView(self._base, self._s_base, self._s_shocked,
                                    iv_scale=new_scale, iv_shift=new_shift)

    def parallel_shifted(self, shift: float) -> "_StickyMoneynessView":
        """``adjusted(shift=shift)`` (what wrapping the view in the shift wrapper read)."""
        return self.adjusted(shift=shift)

    def scaled(self, factor: float) -> "_StickyMoneynessView":
        """``adjusted(scale=factor)`` (what wrapping the view in the scale wrapper read)."""
        return self.adjusted(scale=factor)

    def describe(self):
        """The view itself: a re-anchored smile is not its base's value (``__getattr__`` would otherwise forward
        the base's description and fingerprint the view as the unshocked base)."""
        return self

    def rolled(self, dt: float):
        """The view seen ``dt`` later (a ``RolledVolSurface`` over the view)."""
        from quantark.param.vol.rolled_surface import RolledVolSurface

        return RolledVolSurface(self, dt)

    def with_skew_smile(self, skew: float = 0.0, smile: float = 0.0):
        """A skew / smile scenario surface over the view."""
        from quantark.param.vol.skew_smile_surface import SkewSmileVolSurface

        return SkewSmileVolSurface(self, skew, smile)

    # time-only pillar operations commute with the strike re-anchor: re-wrap the base's result (a view-level
    # scale would scale the bump: refused, as on the params pillar classes)
    def _pillar_base(self, op: str):
        if self._iv_scale != 1.0:
            raise ValidationError(
                f"{op} on a sticky view with iv_scale={self._iv_scale!r} would scale the bump; "
                "bump the unscaled view and re-apply the scale"
            )
        return self._base

    def pillar_bumped(self, tenor: float, bump: float) -> "_StickyMoneynessView":
        return self._over(self._pillar_base("pillar_bumped").pillar_bumped(tenor, bump))

    def with_node_values(self, values) -> "_StickyMoneynessView":
        return self._over(self._pillar_base("with_node_values").with_node_values(values))

    def with_pillar_inserted(self, tenor: float, vol: float) -> "_StickyMoneynessView":
        return self._over(self._pillar_base("with_pillar_inserted").with_pillar_inserted(tenor, vol))

    def with_knots(self, tenors) -> "_StickyMoneynessView":
        return self._over(self._pillar_base("with_knots").with_knots(tenors))

    def forward_bucket_bumped(self, start: float, end: float, bump: float) -> "_StickyMoneynessView":
        if self._view_adjusted:
            raise ValidationError(
                "forward_bucket_bumped needs the pillar form; an adjusted (iv_scale / iv_shift) view has none"
            )
        return self._over(self._base.forward_bucket_bumped(start, end, bump))

    # ---- capabilities (C6 / A3): a re-anchored view is not a declared deterministic market (QUAD V2 did not
    # recognise it); its knots are the base's (continuous-KI read ``times`` through ``__getattr__``), none under a
    # view-level scale (the removed scale wrapper exposed none).

    def deterministic_variance(self) -> bool:
        return False

    def knots(self):
        if self._iv_scale != 1.0:
            return ()
        probe = getattr(self._base, "knots", None)
        return tuple(probe()) if callable(probe) else ()

    def total_variance_law(self):
        return None

    @property
    def is_smile(self) -> bool:
        return bool(getattr(self._base, "is_smile", False))

    def __getattr__(self, name):
        state = self.__dict__
        if "_base" not in state:          # under construction (copy / pickle): nothing to delegate to yet
            raise AttributeError(name)
        if not (state["_iv_scale"] == 1.0 and state["_iv_shift"] == 0.0):
            raise AttributeError(
                f"an adjusted sticky-moneyness view reads only through get_vol; it does not expose {name!r}"
            )
        return getattr(state["_base"], name)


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
