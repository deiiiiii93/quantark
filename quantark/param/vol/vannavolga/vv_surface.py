"""
Vanna-Volga FX volatility surface.

Adapts the Vanna-Volga construction to the quant-ark ``VolatilitySurface``
interface. The surface is a *single-expiry* FX smile keyed to an ``FXEnv``
market snapshot and ATM/RR/BF quotes. ``get_vol`` returns the VV-adjusted
implied volatility at a strike by computing the VV-adjusted vanilla price and
inverting Black-Scholes/Garman-Kohlhagen.

Like ``FlatVolSurface`` / ``TermVolSurface``, the ``spot`` and (here)
``time_to_maturity`` arguments of ``get_vol`` are advisory: the smile is a fixed
market object evaluated at its stored ``FXEnv``. The free variable is the strike.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, Tuple

import numpy as np

from quantark.param.vol.vol_surface import (
    VolatilitySurface,
    _apply_iv,
    _iv_repr_suffix,
    _validated_iv_fields,
)
from quantark.util.exceptions import NumericalError, ValidationError

from .bs_fx import GKInput, greeks_gk, price_gk
from .market_conventions import DeltaConvention, FXEnv
from .smile_builder import SmileQuotes
from .vv_core import compute_omega, vv_adjustment_matrix

# Bracket for Black-Scholes implied-vol inversion.
_VOL_LOW = 1e-4
_VOL_HIGH = 5.0
# Convergence tolerance on the vol bracket width (in vol units).
_VOL_INVERSION_TOL = 1e-12
# Relative-to-spot BS vega below which the implied-vol inversion is ill-posed
# (extreme moneyness, vol-insensitive price) and the VV smile is capped at ATM.
_DEGENERATE_VEGA_FLOOR = 1e-8


@dataclass
class VannaVolgaVolSurface(VolatilitySurface):
    """
    Single-expiry Vanna-Volga FX smile.

    Attributes:
        env: FX market snapshot (spot, domestic/foreign rates, tau).
        quotes: ATM vol, 25d risk-reversal, 25d butterfly (2-vol).
        conv: Delta convention used to locate 25d strikes.
        premium_included_atm: Whether the ATM strike is premium-included.
        iv_scale, iv_shift: post-interpolation adjustment ``vol = vv_vol * iv_scale + iv_shift`` (spec
            0.19.0 A1), identity by default; carried through ``rebound`` / ``with_quotes``. The quotes stay
            the unadjusted model: an engine that reads them directly must account for non-identity fields.
    """

    is_smile: ClassVar[bool] = True

    env: FXEnv
    quotes: SmileQuotes
    conv: DeltaConvention = DeltaConvention.SPOT
    premium_included_atm: bool = False
    iv_scale: float = 1.0
    iv_shift: float = 0.0
    _omega: np.ndarray = field(init=False, repr=False)

    _has_iv_fields: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if self.quotes.sigma_atm <= 0.0:
            raise ValidationError("sigma_atm must be positive")
        if self.env.tau <= 0.0:
            raise ValidationError("tau must be positive")
        self.conv = DeltaConvention(self.conv)
        self.iv_scale, self.iv_shift = _validated_iv_fields(self.iv_scale, self.iv_shift)
        omega, _ = compute_omega(
            self.env, self.quotes, self.conv, premium_included_atm=self.premium_included_atm
        )
        self._omega = omega

    def rebound(
        self, spot: float, rd: float, rf: float, tau: float
    ) -> "VannaVolgaVolSurface":
        """Return a new surface re-anchored to a different market snapshot.

        The intrinsic smile data (quotes, delta convention, premium flag) is
        preserved; only the FXEnv anchor changes. Immutable: the original
        surface is left untouched. This is how the risk chain re-anchors the
        smile under spot/rate bumps (sticky-delta).

        Convention: GreekConvention.STICKY_DELTA — the smile is re-anchored to
        the new market snapshot (vol at fixed delta/moneyness is held).
        """
        return VannaVolgaVolSurface(
            env=FXEnv(spot=spot, rd=rd, rf=rf, tau=tau),
            quotes=self.quotes,
            conv=self.conv,
            premium_included_atm=self.premium_included_atm,
            iv_scale=self.iv_scale,
            iv_shift=self.iv_shift,
        )

    def with_quotes(self, quotes: SmileQuotes) -> "VannaVolgaVolSurface":
        """Return a new surface with shifted ATM/RR/BF quotes (vega bump).

        The market anchor is preserved; only the three quotes change. This is
        the full-quote vega path used by the chain's vol-bump helpers.

        Convention: full-quote vega bump (parallel/quote-wise), orthogonal to
        the spot re-anchoring done by rebound().
        """
        return VannaVolgaVolSurface(
            env=self.env,
            quotes=quotes,
            conv=self.conv,
            premium_included_atm=self.premium_included_atm,
            iv_scale=self.iv_scale,
            iv_shift=self.iv_shift,
        )

    def quote_vols_shifted(self, change: float, floor: float) -> "VannaVolgaVolSurface":
        """The smile with its three ABSOLUTE quote vols -- ATM, 25-delta call, 25-delta put -- each moved by
        ``change`` and floored at ``floor``, then ATM / RR / BF rebuilt (``rr25 = s25c - s25p``,
        ``bf25_2vol = (s25c + s25p) / 2 - atm``); anchor, convention and ``iv_scale`` / ``iv_shift`` kept
        (``with_quotes``). An additive parallel move of the quotes: flooring each vol (not only ATM with RR / BF
        held) keeps a derived wing vol positive under a large negative move, which ``SmileQuotes`` would reject.
        The quotes are the unadjusted model, so ``change`` moves the model vols, not the adjusted output."""
        q = self.quotes
        sigma_25p, sigma_25c = q.sigma_25d()
        atm = max(floor, q.sigma_atm + change)
        s25c = max(floor, sigma_25c + change)
        s25p = max(floor, sigma_25p + change)
        return self.with_quotes(
            SmileQuotes(
                sigma_atm=atm,
                rr25=s25c - s25p,
                bf25_2vol=0.5 * (s25c + s25p) - atm,
            )
        )

    def _vv_price(self, strike: float) -> Tuple[float, float]:
        """VV-adjusted call price at the strike and the BS vega (at ATM vol)."""
        sigma_atm = self.quotes.sigma_atm
        g = greeks_gk(
            True, GKInput(self.env.spot, strike, self.env.rd, self.env.rf, sigma_atm, self.env.tau)
        )
        adjustment = vv_adjustment_matrix(g["vega"], g["vanna"], g["volga"], self._omega)
        base = price_gk(
            True, GKInput(self.env.spot, strike, self.env.rd, self.env.rf, sigma_atm, self.env.tau)
        )
        return base + adjustment, g["vega"]

    def _implied_vol(self, strike: float, target_price: float) -> float:
        """Invert the GK call price to an implied vol via bisection.

        Convergence is on the volatility bracket width, not on an absolute price
        residual: for deep OTM/ITM strikes the option price itself can be far
        below machine epsilon, so an absolute-price stop would accept almost any
        small vol. The price is monotonic in vol, so bracketing the sign change
        and shrinking the vol interval recovers the true implied vol.
        """

        def call_price(vol: float) -> float:
            return price_gk(
                True, GKInput(self.env.spot, strike, self.env.rd, self.env.rf, vol, self.env.tau)
            )

        lo, hi = _VOL_LOW, _VOL_HIGH
        f_lo = call_price(lo) - target_price
        f_hi = call_price(hi) - target_price
        if np.sign(f_lo) == np.sign(f_hi):
            raise NumericalError(
                f"VV implied vol for strike {strike} not bracketed in "
                f"[{_VOL_LOW}, {_VOL_HIGH}] (target price {target_price})"
            )
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            f_mid = call_price(mid) - target_price
            if np.sign(f_mid) == np.sign(f_lo):
                lo, f_lo = mid, f_mid
            else:
                hi, f_hi = mid, f_mid
            if (hi - lo) < _VOL_INVERSION_TOL:
                break
        return 0.5 * (lo + hi)

    def get_vol(self, strike: float, time_to_maturity: float, spot: float) -> float:
        """
        VV-adjusted implied volatility at the strike.

        Args:
            strike: Strike price (the smile's free variable).
            time_to_maturity: Advisory (smile is single-expiry; uses stored tau).
            spot: Advisory (uses the stored FXEnv spot).

        Returns:
            Black-Scholes/GK implied volatility (annualized).
        """
        strike = float(strike)
        if strike <= 0.0:
            raise ValidationError(f"strike must be positive, got {strike}")
        target, vega = self._vv_price(strike)
        # Implied-vol inversion is only well-posed where the price is sensitive to
        # vol, i.e. vega is non-negligible. At extreme moneyness vega -> 0 (deep
        # OTM prices underflow; deep ITM prices sit at intrinsic), the inversion
        # is ill-conditioned, and the VV smile is known to break down. There we
        # cap at the ATM vol (exact for a flat smile, whose correction is zero).
        if vega < self.env.spot * _DEGENERATE_VEGA_FLOOR:
            vol = self.quotes.sigma_atm
        else:
            vol = float(self._implied_vol(strike, target))
        if self.iv_scale == 1.0 and self.iv_shift == 0.0:
            return vol
        return _apply_iv(vol, self.iv_scale, self.iv_shift)

    def parallel_shifted(self, shift: float) -> "VannaVolgaVolSurface":
        """No native form: ``adjusted(shift=shift)`` (the shift wrapper's arithmetic, spec A1)."""
        return self.adjusted(shift=shift)

    def __repr__(self) -> str:
        return (
            f"VannaVolgaVolSurface(atm={self.quotes.sigma_atm:.4f}, "
            f"rr25={self.quotes.rr25:.4f}, bf25={self.quotes.bf25_2vol:.4f}{_iv_repr_suffix(self)})"
        )


def is_vanna_volga_surface(surface) -> bool:
    """True for a single-expiry ``VannaVolgaVolSurface`` (with or without adjustment fields): a smile built from
    ATM / RR / BF quotes whose quote operations (``with_quotes``, ``quote_vols_shifted``, ``rebound``) the risk
    stack calls. ``None`` and the term-structure VV surface are not one. Consumers ask this instead of testing the
    class (spec A15)."""
    return isinstance(surface, VannaVolgaVolSurface)


__all__ = ["VannaVolgaVolSurface", "is_vanna_volga_surface"]
