"""Market-risk bump helpers for SA-CVA sensitivities (spec §3.4).

One-sided relative bumps for equity/FX spot and volatility (MAR50.63/50.70):
``s_cva = (CVA(x·(1+shift)) − CVA(x)) / shift`` with ``shift`` the divisor below.
Bumps clone the pricing environment (spot quote / vol surface) so the base trade
objects are untouched and re-runs share common random numbers (same MC seed).
"""

from dataclasses import replace

from quantark.param import SpotQuote
from quantark.util.exceptions import ValidationError

# relative shift sizes / divisors (MAR50.63): 1% for equity/FX/commodity spot & all vega
EQUITY_SPOT_SHIFT = 0.01
EQUITY_VOL_SHIFT = 0.01


def bump_spot_env(env, factor):
    """Clone ``env`` with spot scaled by ``factor`` (e.g. 1.01 for a +1% bump)."""
    if env.spot_quote is None:
        raise ValidationError("cannot bump spot: env has no spot_quote")
    new_spot = SpotQuote(spot=float(env.spot) * float(factor),
                         asset_name=getattr(env.spot_quote, "asset_name", None))
    return replace(env, spot_quote=new_spot)


def bump_vol_env(env, factor):
    """Clone ``env`` with the whole vol surface scaled by ``factor``: the params ``adjusted(scale=factor)``
    (``get_vol = base.get_vol * factor``, the arithmetic of this module's removed 0.18 scale wrapper; spec 0.19.0
    A1). A trading-clock surface scales its trading-quoted inner (re-exposed through the same map)."""
    if env.vol_surface is None:
        raise ValidationError("cannot bump vol: env has no vol_surface")
    if not (factor > 0):
        raise ValidationError("vol scale factor must be > 0")
    return replace(env, vol_surface=env.vol_surface.adjusted(scale=float(factor)))
