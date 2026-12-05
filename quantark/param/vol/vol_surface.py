"""
Volatility surface representations.

Spec 0.19.0 (params redesign) adds, on every params vol class:

- the post-interpolation adjustment fields ``iv_scale`` / ``iv_shift`` (amendment A1):
  ``vol = model_vol * iv_scale + iv_shift``, the exact arithmetic of the removed 0.18 parallel-shift
  wrapper and the report / sacva scale wrappers; identity by default, in which case the model vol is
  returned untouched;
- the operations of §C3 (``adjusted``, ``scaled``, ``rolled``, ``with_skew_smile``; pillar operations on
  the pillar classes);
- the capabilities of §C6 / A3 (``deterministic_variance``, ``knots``, ``total_variance_law``), declared
  exactly for today's exactness sets.
"""

import copy
import dataclasses
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, List, Optional, Sequence, Tuple

from quantark.param.capabilities import CumulativeLaw
from quantark.param.extrapolation import VolExtrapolation, VolInterpolation
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import safe_divide, safe_sqrt, validate_positive
import numpy as np

#: Pillar lookup is exact by construction (the key-rate rule, ``quantark.param.rrf.key_rate``).
_PILLAR_MATCH_ATOL = 1e-12
#: The law of a constant vol: total variance linear in T, no knots.
_FLAT_LAW = CumulativeLaw((), 1)


# ----------------------------------------------------------------------------- A1 adjustment fields

def _validated_iv_fields(iv_scale: float, iv_shift: float) -> Tuple[float, float]:
    """``(iv_scale, iv_shift)`` as floats; the scale must be finite and ``> 0``, the shift finite."""
    scale, shift = float(iv_scale), float(iv_shift)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValidationError(f"iv_scale must be finite and > 0, got {iv_scale}")
    if not math.isfinite(shift):
        raise ValidationError(f"iv_shift must be finite, got {iv_shift}")
    return scale, shift


def _refuse_iv_scale_bump(surface, op: str) -> None:
    """A node bump edits the MODEL values, which a non-identity ``iv_scale`` would then scale: refuse
    (a shift-only surface is fine, the shift is added after the bump)."""
    if surface.iv_scale != 1.0:
        raise ValidationError(
            f"{op} on a {type(surface).__name__} with iv_scale={surface.iv_scale!r} would scale the bump; "
            "bump the unscaled surface and re-apply the scale"
        )


def _iv_identity(surface) -> bool:
    """True when a surface carries no (or identity) adjustment fields."""
    return getattr(surface, "iv_scale", 1.0) == 1.0 and getattr(surface, "iv_shift", 0.0) == 0.0


def require_unadjusted_model_surface(surface, consumer: str) -> None:
    """Refuse a surface carrying ``iv_scale`` / ``iv_shift`` adjustment fields (spec A1) where ``consumer``
    reads the model's own data (SABR parameters, Vanna-Volga quotes, a grid's ``iv_grid``) instead of
    ``get_vol``: it would silently price the UNADJUSTED model. Before 0.19.0 such a surface was a wrapper
    these consumers refused by type; this keeps that refusal. No-op for an unadjusted surface or any other
    type (the consumer's own type check still applies)."""
    from quantark.util.exceptions import MarketDataError

    if surface is not None and not _iv_identity(surface):
        raise MarketDataError(
            f"{consumer} reads the {type(surface).__name__}'s model data directly and cannot apply its "
            f"adjustment fields (iv_scale={getattr(surface, 'iv_scale', 1.0)!r}, "
            f"iv_shift={getattr(surface, 'iv_shift', 0.0)!r}); pass an unadjusted surface or use an engine "
            "that prices through get_vol"
        )


def _apply_iv(vol, iv_scale: float, iv_shift: float):
    """``vol * iv_scale + iv_shift`` (scalar or ndarray), positive-checked.

    Scalar: ``float(vol) * iv_scale`` is the removed report / sacva scale wrappers' product and ``+ iv_shift``
    the removed parallel-shift wrapper's sum, so a scale-then-shift pair reproduces the nested wrappers bitwise.
    A result ``<= 0`` (or NaN) raises ``ValidationError`` (the shift wrapper raised on ``<= 0``; the report
    scale wrapper's ``validate_positive`` additionally refused ``(0, 1e-10]``). Arrays are element-wise.
    """
    if np.ndim(vol) == 0:
        v = float(vol)
        if iv_scale != 1.0:
            v = v * iv_scale
        if iv_shift != 0.0:
            v = v + iv_shift
        if not v > 0.0:
            raise ValidationError(
                f"Adjusted volatility must be positive, got {v} (iv_scale {iv_scale}, iv_shift {iv_shift})"
            )
        return v
    out = np.asarray(vol, dtype=float)
    if iv_scale != 1.0:
        out = out * iv_scale
    if iv_shift != 0.0:
        out = out + iv_shift
    if not np.all(out > 0.0):
        raise ValidationError(
            f"Adjusted volatility must be positive (iv_scale {iv_scale}, iv_shift {iv_shift})"
        )
    return out


def _iv_repr_suffix(surface) -> str:
    """``""`` with identity fields (so the custom reprs are unchanged), else the two fields."""
    if _iv_identity(surface):
        return ""
    return f", iv_scale={surface.iv_scale!r}, iv_shift={surface.iv_shift!r}"


def _deterministic_of(surface) -> bool:
    probe = getattr(surface, "deterministic_variance", None)
    if callable(probe):
        return bool(probe())
    return getattr(surface, "quad_v2_deterministic_variance", False) is True


def _knots_of(surface) -> Tuple[float, ...]:
    probe = getattr(surface, "knots", None)
    return tuple(probe()) if callable(probe) else ()


def _law_of(surface) -> Optional[CumulativeLaw]:
    probe = getattr(surface, "total_variance_law", None)
    return probe() if callable(probe) else None


def _validated_tenors(tenors: Sequence[float]) -> List[float]:
    from quantark.param.rrf.rate_curve import validated_knot_tenors

    return validated_knot_tenors(tenors)


def _pillar_index(pillars: Sequence[float], tenor: float, what: str) -> int:
    """Index of the pillar matching ``tenor`` exactly (atol 1e-12); otherwise ``ValidationError``."""
    hits = np.where(np.isclose(np.asarray(pillars, dtype=float), float(tenor), rtol=0.0,
                               atol=_PILLAR_MATCH_ATOL))[0]
    if hits.size == 0:
        raise ValidationError(f"{tenor} is not a {what} of the surface ({what}s: {list(pillars)})")
    return int(hits[0])


class VolFamilyOperations:
    """Operations (spec C3) and capabilities (C6 / A3) shared by every params vol class.

    Mixed into :class:`BlackImpliedVolSurface` and into ``SVIVolSurface`` (which is not a
    ``BlackImpliedVolSurface``). Classes with the A1 fields set ``_has_iv_fields = True``.

    Capability rule for the adjustment fields (today's exactness sets, A3): a shift-only adjustment is the
    removed 0.18 parallel-shift wrapper (deterministic iff the model is; knots kept, as
    ``continuous_ki_support`` unwrapped it; a law only when the model's is the constant-vol law, as intraday
    read it); a scale is the removed report / sacva scale wrapper: no knots (continuous-KI recognised no scale
    wrapper, so the V1 / PDE / MC refinement grids stay bitwise). Since 0.19.1 (follow-ups T9) any adjustment keeps
    the model's DETERMINISM (``model * scale + shift`` is strike-independent and deterministic in time exactly when
    the model is), and a constant-vol model keeps the constant-vol law under any adjustment
    (``(sigma * scale + shift)^2 T`` is linear in T): QUAD V2 prices the report's scaled vol grids exactly.
    """

    #: True on classes carrying the ``iv_scale`` / ``iv_shift`` fields (A1).
    _has_iv_fields: ClassVar[bool] = False

    # ------------------------------------------------------------------ operations

    def adjusted(self, shift: float = 0.0, scale: float = 1.0):
        """This surface with the post-interpolation adjustment composed on (spec A1).

        ``new_iv_scale = iv_scale * scale``, ``new_iv_shift = iv_shift * scale + shift``, so the result reads
        ``(model * iv_scale + iv_shift) * scale + shift``. Rounding note: with identity fields before the call
        (the migration case) the result is bitwise the explicit wrappers; composing onto existing fields
        folds the arithmetic into two numbers, which differs from a chain of nested wrappers at rounding
        level (e.g. two shifts add before they reach the vol). Nothing is mutated.

        A class without the fields (a subclass outside the params family, a test double) raises
        ``ValidationError``: the 0.18 parallel-shift wrapper class is removed (spec 0.19.0 D13) and no
        wrapper is invented in its place.
        """
        shift_f, scale_f = float(shift), float(scale)
        if not math.isfinite(shift_f):
            raise ValidationError(f"shift must be finite, got {shift}")
        if not math.isfinite(scale_f) or scale_f <= 0.0:
            raise ValidationError(f"scale must be finite and > 0, got {scale}")
        if not self._has_iv_fields:
            raise ValidationError(
                f"{type(self).__name__} carries no iv_scale / iv_shift fields: it cannot be shifted or scaled "
                "(declare the fields, spec 0.19.0 A1; D13 removed the wrapper)"
            )
        new_scale, new_shift = _validated_iv_fields(self.iv_scale * scale_f, self.iv_shift * scale_f + shift_f)
        out = copy.copy(self)
        for name, value in vars(out).items():  # the copy must not share mutable containers with the original
            if isinstance(value, (list, dict, set, np.ndarray)):
                object.__setattr__(out, name, copy.copy(value))
        object.__setattr__(out, "iv_scale", new_scale)
        object.__setattr__(out, "iv_shift", new_shift)
        return out

    def scaled(self, factor: float):
        """Every implied vol multiplied by ``factor``.

        Native where the class has a native form (flat / term / grid / clock wrappers override); otherwise
        ``adjusted(scale=factor)``, the removed report / sacva scale wrappers' arithmetic.
        """
        return self.adjusted(scale=factor)

    def rolled(self, dt: float):
        """The surface seen ``dt`` later on its own time axis: ``w'(u) = w(u + dt) - w(dt)`` (spec A13).

        Returns a :class:`~quantark.param.vol.rolled_surface.RolledVolSurface`, the exact arithmetic of
        intraday's removed 0.18 roll wrapper.
        """
        from quantark.param.vol.rolled_surface import RolledVolSurface

        return RolledVolSurface(self, dt)

    def with_skew_smile(self, skew: float = 0.0, smile: float = 0.0):
        """Scenario surface ``vol + skew * m + smile * m^2``, ``m = ln(K / S)`` (``is_smile`` True).

        Returns a :class:`~quantark.param.vol.skew_smile_surface.SkewSmileVolSurface`, the exact arithmetic
        of the report's scenario surface.
        """
        from quantark.param.vol.skew_smile_surface import SkewSmileVolSurface

        return SkewSmileVolSurface(self, skew, smile)

    def flattened(self, tenor: Optional[float] = None, strike: Optional[float] = None,
                  spot: Optional[float] = None) -> "FlatVolSurface":
        """The flat surface at this surface's implied vol at ``(strike, tenor)``:
        ``FlatVolSurface(get_vol(strike, tenor, spot))`` (adjustment fields folded into the level). ``tenor`` is
        required; a smile surface also needs ``strike`` and ``spot`` (a strike-independent one reads its ATM
        term vol, strike and spot ignored). A flat surface overrides it (itself, or its folded level)."""
        if tenor is None:
            raise ValidationError(f"flattened on a {type(self).__name__} needs the tenor to read the vol at")
        if getattr(self, "is_smile", False) and (strike is None or spot is None):
            raise ValidationError(
                f"flattened on a smile surface ({type(self).__name__}) needs the strike and the spot"
            )
        vol = self.get_vol(0.0 if strike is None else strike, tenor, 0.0 if spot is None else spot)
        return FlatVolSurface(volatility=float(vol))

    def describe(self):
        """The surface's fingerprintable VALUE identity (what execution fingerprints): two surfaces with the
        same description are the same market. The default is the object itself (a fingerprinter
        canonicalises a value dataclass, else reports it unfingerprintable); classes with a compact value form
        override (a flat vol is its float, a default-menu term vol its pillars)."""
        return self

    # ------------------------------------------------------------------ capabilities (C6 / A3)

    def deterministic_variance(self) -> bool:
        """Strike-independent and deterministic in time (replaces QUAD V2's type list and
        ``quad_v2_deterministic_variance``). The adjustment fields keep the model's answer (see class doc)."""
        return bool(self._model_deterministic_variance())

    def knots(self) -> Tuple[float, ...]:
        """Maturities where the total-variance law may change (what refinement grids collect today)."""
        if getattr(self, "iv_scale", 1.0) != 1.0:
            return ()
        return tuple(self._model_knots())

    def total_variance_law(self) -> Optional[CumulativeLaw]:
        """The declared law of ``w(T) = sigma(T)^2 T`` (degree / knots), or None when no law is declared."""
        law = self._model_total_variance_law()
        if law is None or _iv_identity(self):
            return law
        if law == _FLAT_LAW:
            return _FLAT_LAW                    # (sigma * k + s)^2 T stays linear only where sigma is constant
        return None

    # hooks: the model's answers, before the adjustment fields
    def _model_deterministic_variance(self) -> bool:
        # the legacy QUAD V2 declaration (intraday's rolled surface, test doubles) is still honoured
        return getattr(self, "quad_v2_deterministic_variance", False) is True

    def _model_knots(self) -> Tuple[float, ...]:
        return ()

    def _model_total_variance_law(self) -> Optional[CumulativeLaw]:
        return None


class BlackImpliedVolSurface(ABC, VolFamilyOperations):
    """
    Abstract base class for Black/GK *implied* volatility surfaces.

    This is a EUROPEAN MARGINAL pricing object: get_vol(K, T, spot) returns the
    single Black-Scholes/Garman-Kohlhagen implied volatility for one strike and
    maturity. It is NOT a stochastic process and carries no path / forward-smile
    dynamics. Engines that diffuse a process (MC/PDE) must not treat a smile
    surface's strike vol as if it defined dynamics — see
    quantark.param.vol.collapse_guard.

    Attributes:
        is_smile: True when get_vol varies with strike (a skew/smile is present).
            Constant or ATM-only term-structure surfaces leave this False.
    """

    is_smile: ClassVar[bool] = False

    @abstractmethod
    def get_vol(self, strike: float, time_to_maturity: float, spot: float) -> float:
        """
        Get implied volatility for given strike and maturity.

        Args:
            strike: Strike price
            time_to_maturity: Time to maturity in years
            spot: Current spot price

        Returns:
            Implied volatility (annualized)
        """
        pass

    def parallel_shifted(self, shift: float) -> "BlackImpliedVolSurface":
        """This surface with ``shift`` added to every implied vol; the SHAPE
        (term structure, smile) is preserved.

        The one primitive for vol bumps (vega, vanna, volga, ...): replacing a
        surface with ``FlatVolSurface(sigma(K, T) + shift)`` drops the term
        structure and the skew of the bumped state. Subclasses that can express
        the shift in their own parameters override this (a flat surface stays
        flat with the legacy floats, a grid stays a GridVolSurface for the
        local-vol engines that isinstance-gate on it); the default is
        :meth:`adjusted` (the ``iv_shift`` field, spec 0.19.0 A1 / D13; a class
        without the fields raises ``ValidationError``).
        """
        return self.adjusted(shift=shift)


@dataclass
class FlatVolSurface(BlackImpliedVolSurface):
    """
    Flat (constant) volatility surface.

    Returns the same volatility regardless of strike and maturity.
    Suitable for Black-Scholes models with constant volatility.

    Attributes:
        volatility: Constant annualized volatility
        iv_scale, iv_shift: post-interpolation adjustment (spec A1), identity by default.
    """

    volatility: float
    iv_scale: float = 1.0
    iv_shift: float = 0.0

    _has_iv_fields: ClassVar[bool] = True

    def __post_init__(self) -> None:
        """Validate volatility."""
        if not isinstance(self.volatility, (int, float)):
            raise ValidationError(f"Volatility must be numeric, got {self.volatility}")
        validate_positive(float(self.volatility), name="volatility")
        if self.volatility > 5.0:  # 500% vol - sanity check
            raise ValidationError(
                f"Volatility seems unreasonably high: {self.volatility}"
            )
        self.iv_scale, self.iv_shift = _validated_iv_fields(self.iv_scale, self.iv_shift)

    def get_vol(self, strike: float, time_to_maturity: float, spot: float) -> float:
        """
        Return constant volatility.

        Args:
            strike: Strike price (ignored)
            time_to_maturity: Time to maturity (ignored)
            spot: Spot price (ignored)

        Returns:
            Constant volatility (``volatility * iv_scale + iv_shift`` when adjusted)
        """
        if self.iv_scale == 1.0 and self.iv_shift == 0.0:
            return self.volatility
        return _apply_iv(self.volatility, self.iv_scale, self.iv_shift)

    def parallel_shifted(self, shift: float) -> "FlatVolSurface":
        """``FlatVolSurface(volatility + shift)``; with adjustment fields, ``adjusted(shift=shift)``."""
        if self.iv_scale == 1.0 and self.iv_shift == 0.0:
            return FlatVolSurface(self.volatility + shift)
        return self.adjusted(shift=shift)

    def scaled(self, factor: float) -> "FlatVolSurface":
        """``FlatVolSurface(volatility * factor)`` (the report's native scaling); with adjustment fields,
        ``adjusted(scale=factor)``."""
        if self.iv_scale == 1.0 and self.iv_shift == 0.0:
            return FlatVolSurface(volatility=float(self.volatility) * factor)
        return self.adjusted(scale=factor)

    @property
    def node_values(self) -> Tuple[float, ...]:
        """The one stored level, before the adjustment fields: a flat surface is a one-node curve (spec A11)."""
        return (float(self.volatility),)

    def with_node_values(self, values: Sequence[float]) -> "FlatVolSurface":
        """The same surface at a new stored level (exactly one value); the adjustment fields are kept and a
        non-identity ``iv_scale`` is refused, as on :meth:`TermVolSurface.with_node_values` (spec A11)."""
        _refuse_iv_scale_bump(self, "with_node_values")
        vals = [float(v) for v in values]
        if len(vals) != 1:
            raise ValidationError(f"a flat surface has one node; with_node_values got {len(vals)} values")
        return dataclasses.replace(self, volatility=vals[0])

    def flattened(self, tenor: Optional[float] = None, strike: Optional[float] = None,
                  spot: Optional[float] = None) -> "FlatVolSurface":
        """This flat surface with its adjustment folded into the level: ``FlatVolSurface(get_vol)`` (the
        effective vol a level stress acts on); the surface itself when the fields are at identity. The
        arguments are not needed (a flat vol is the same at every strike and tenor)."""
        if self.iv_scale == 1.0 and self.iv_shift == 0.0:
            return self
        return FlatVolSurface(volatility=_apply_iv(self.volatility, self.iv_scale, self.iv_shift))

    def describe(self):
        """The vol as a float; an adjusted surface ``("iv_adjusted", vol, iv_scale, iv_shift)`` (never the same
        description as its unadjusted base)."""
        if self.iv_scale == 1.0 and self.iv_shift == 0.0:
            return float(self.volatility)
        return ("iv_adjusted", float(self.volatility), float(self.iv_scale), float(self.iv_shift))

    def with_knots(
        self,
        tenors: Sequence[float],
        extrapolation: VolExtrapolation = VolExtrapolation.FLAT_TOTAL_IMPLIED_VOL,
    ) -> "TermVolSurface":
        """This flat vol re-expressed as a :class:`TermVolSurface` with pillars at ``tenors`` (spec A10 /
        D10; the spec's ``with_pillars(tenors)``), every pillar at the flat vol, adjustment fields kept.

        Bitwise the flat vol at/below the first and at/above the last pillar; between pillars the
        total-variance interpolation returns ``sqrt(sigma^2 T / T)``, equal to sigma up to rounding (measured
        max 2.8e-17 at sigma 0.2, 1.1e-16 at sigma 0.8). A :class:`TermVolSurface` needs at least two pillars.
        """
        knots = _validated_tenors(tenors)
        if len(knots) < 2:
            raise ValidationError(
                f"a TermVolSurface needs at least 2 pillars; with_knots got {list(tenors)!r}"
            )
        vol = float(self.volatility)
        return TermVolSurface(
            times=list(knots), vols=[vol] * len(knots), extrapolation=extrapolation,
            iv_scale=self.iv_scale, iv_shift=self.iv_shift,
        )

    def forward_bucket_bumped(
        self, start: float, end: float, bump: float, horizon: Optional[float] = None
    ) -> "TermVolSurface":
        """Forward vol over ``(start, end]`` raised by ``bump`` (spec A9 / D11 — exact for a flat vol).

        The flat vol is converted to pillars at the bucket ends plus ``horizon`` (the product maturity) with a
        ``FLAT_FORWARD_VOL`` long end, then :meth:`TermVolSurface.forward_bucket_bumped` applies. Without
        ``horizon`` and with ``start == 0`` there is a single pillar: ``ValidationError``. Without ``horizon``
        the bucket's end is the last pillar, so the flat-forward long end continues the BUMPED forward past
        it; pass ``horizon`` to bound the bump.
        """
        tenors = {float(end)}
        if float(start) > 0.0:
            tenors.add(float(start))
        if horizon is not None:
            tenors.add(float(horizon))
        if len(tenors) < 2:
            raise ValidationError(
                "forward_bucket_bumped on a flat vol needs at least 2 pillars: pass horizon (the product "
                "maturity) for a bucket starting at 0"
            )
        base = self.with_knots(sorted(tenors), extrapolation=VolExtrapolation.FLAT_FORWARD_VOL)
        return base.forward_bucket_bumped(start, end, bump)

    def _model_deterministic_variance(self) -> bool:
        # exact type only (QUAD V2's _validate_market): a subclass may be strike-dependent; it falls back to
        # the legacy ``quad_v2_deterministic_variance is True`` declaration
        if type(self) is FlatVolSurface:
            return True
        return getattr(self, "quad_v2_deterministic_variance", False) is True

    def _model_total_variance_law(self) -> Optional[CumulativeLaw]:
        return _FLAT_LAW if type(self) is FlatVolSurface else None

    def __repr__(self):
        return f"FlatVolSurface(vol={self.volatility:.2%}{_iv_repr_suffix(self)})"


@dataclass(frozen=True)
class TermVolSurface(BlackImpliedVolSurface):
    """ATM term-vol curve (strike ignored) with an interpolation and a long-end extrapolation (spec C2).

    Defaults (``LINEAR_TOTAL_VARIANCE`` + ``FLAT_TOTAL_IMPLIED_VOL``) are bitwise the removed 0.18
    term-structure vol class (C5: ``TermVolSurface(t, v)`` replaces it): ``w = vols^2 * times`` interpolated by
    ``np.interp``,
    ``sigma = sqrt(max(w, 0) / t)``, the pillar VOL held flat at/below the first and at/above the last pillar,
    scalar and ndarray times.

    Menu:
        interpolation: ``LINEAR_TOTAL_VARIANCE`` (default) or ``LINEAR_VOL`` (``np.interp`` on the vols).
        extrapolation: ``FLAT_TOTAL_IMPLIED_VOL`` (default; the last pillar vol held beyond the last pillar)
            or ``FLAT_FORWARD_VOL``: beyond the last pillar ``w(T) = w_n + f (T - T_n)`` with
            ``f = (w_n - w_{n-1}) / (T_n - T_{n-1})`` the average forward variance of the last segment (node
            total variances ``w_i = vol_i^2 T_i``; the rule of ``extrapolated_total_variance``), and
            ``sigma = sqrt(w / T)``; a negative ``f`` raises ``ValidationError`` at construction. Below the
            first pillar both schemes hold the first pillar vol.

    Attributes:
        times, vols: pillars (strictly increasing positive times, at least 2) and their implied vols.
        node_roles, last_observable_tenor: store-only metadata (spec WP3.2), as on the removed class.
        iv_scale, iv_shift: post-interpolation adjustment (spec A1), identity by default.
    """

    times: list[float]
    vols: list[float]
    interpolation: VolInterpolation = VolInterpolation.LINEAR_TOTAL_VARIANCE
    extrapolation: VolExtrapolation = VolExtrapolation.FLAT_TOTAL_IMPLIED_VOL
    node_roles: Optional[list] = None
    last_observable_tenor: Optional[float] = None
    iv_scale: float = 1.0
    iv_shift: float = 0.0

    _has_iv_fields: ClassVar[bool] = True

    def __post_init__(self) -> None:
        # frozen (market data is immutable): own the lists so no caller / operation result shares them
        object.__setattr__(self, "times", list(self.times))
        object.__setattr__(self, "vols", list(self.vols))
        if self.node_roles is not None:
            object.__setattr__(self, "node_roles", list(self.node_roles))
        if len(self.times) != len(self.vols):
            raise ValidationError("times and vols must have the same length.")
        if len(self.times) < 2:
            raise ValidationError("times must have at least 2 points.")
        if any(t <= 0 for t in self.times):
            raise ValidationError("times must be positive.")
        if any(self.times[i] >= self.times[i + 1] for i in range(len(self.times) - 1)):
            raise ValidationError("times must be strictly increasing.")
        for v in self.vols:
            validate_positive(float(v), name="volatility")
        if not isinstance(self.interpolation, VolInterpolation):
            raise ValidationError(f"interpolation must be a VolInterpolation, got {self.interpolation!r}")
        if not isinstance(self.extrapolation, VolExtrapolation):
            raise ValidationError(f"extrapolation must be a VolExtrapolation, got {self.extrapolation!r}")
        if self.extrapolation is VolExtrapolation.FLAT_FORWARD_VOL and self._last_forward_variance() < 0.0:
            raise ValidationError(
                "negative forward variance at the long end (calendar arbitrage in the input surface); "
                "FLAT_FORWARD_VOL cannot continue it"
            )
        scale, shift = _validated_iv_fields(self.iv_scale, self.iv_shift)
        object.__setattr__(self, "iv_scale", scale)
        object.__setattr__(self, "iv_shift", shift)

    # ------------------------------------------------------------------ pricing

    def get_vol(self, strike: float, time_to_maturity, spot: float):
        """Term vol at ``time_to_maturity`` (scalar or ndarray); strike and spot are ignored."""
        out = self._model_vol(time_to_maturity)
        if self.iv_scale == 1.0 and self.iv_shift == 0.0:
            return out
        return _apply_iv(out, self.iv_scale, self.iv_shift)

    def _last_forward_variance(self) -> float:
        t_pen, t_last = float(self.times[-2]), float(self.times[-1])
        v_pen, v_last = float(self.vols[-2]), float(self.vols[-1])
        return (v_last * v_last * t_last - v_pen * v_pen * t_pen) / (t_last - t_pen)

    def _model_vol(self, time_to_maturity):
        t = np.asarray(time_to_maturity, dtype=float)
        times = np.asarray(self.times, dtype=float)
        vols = np.asarray(self.vols, dtype=float)
        if self.interpolation is VolInterpolation.LINEAR_TOTAL_VARIANCE:
            total_variances = vols * vols * times
            interp_tv = np.interp(t, times, total_variances)
            with np.errstate(divide="ignore", invalid="ignore"):
                out = np.sqrt(np.maximum(interp_tv, 0.0) / np.where(t > 0.0, t, 1.0))
        else:
            out = np.interp(t, times, vols)
        out = np.where(t <= times[0], vols[0], out)
        if self.extrapolation is VolExtrapolation.FLAT_TOTAL_IMPLIED_VOL:
            out = np.where(t >= times[-1], vols[-1], out)
        else:
            t_last, v_last = float(times[-1]), float(vols[-1])
            w_last = v_last * v_last * t_last
            fwd = self._last_forward_variance()
            beyond = t > t_last
            with np.errstate(divide="ignore", invalid="ignore"):
                ext = np.sqrt((w_last + fwd * (t - t_last)) / np.where(beyond, t, 1.0))
            out = np.where(t == t_last, v_last, out)
            out = np.where(beyond, ext, out)
        if t.ndim == 0:
            return float(out)
        return out

    def _model_total_variance(self, t: float) -> float:
        """Model ``w(t)`` (scalar, ``t > 0``) under this curve's interpolation and extrapolation."""
        times = [float(x) for x in self.times]
        vols = [float(v) for v in self.vols]
        if t <= times[0]:
            return vols[0] * vols[0] * t
        if t <= times[-1]:
            if self.interpolation is VolInterpolation.LINEAR_TOTAL_VARIANCE:
                return float(np.interp(t, times, [v * v * x for v, x in zip(vols, times)]))
            v = float(np.interp(t, times, vols))
            return v * v * t
        if self.extrapolation is VolExtrapolation.FLAT_TOTAL_IMPLIED_VOL:
            return vols[-1] * vols[-1] * t
        return vols[-1] * vols[-1] * times[-1] + self._last_forward_variance() * (t - times[-1])

    # ------------------------------------------------------------------ operations (C3 / A10 / A11)

    def parallel_shifted(self, shift: float) -> "TermVolSurface":
        """Every node vol shifted by ``shift`` (as the removed class; menu and metadata kept); with
        adjustment fields, ``adjusted(shift=shift)``."""
        if self.iv_scale == 1.0 and self.iv_shift == 0.0:
            return dataclasses.replace(self, times=list(self.times), vols=[float(v) + shift for v in self.vols])
        return self.adjusted(shift=shift)

    def scaled(self, factor: float) -> "TermVolSurface":
        """Every node vol multiplied by ``factor`` (the report's native scaling); with adjustment fields,
        ``adjusted(scale=factor)``."""
        if self.iv_scale == 1.0 and self.iv_shift == 0.0:
            return dataclasses.replace(self, times=list(self.times), vols=[float(v) * factor for v in self.vols])
        return self.adjusted(scale=factor)

    @property
    def node_values(self) -> Tuple[float, ...]:
        """The pillar vols (before the adjustment fields), spec A11."""
        return tuple(float(v) for v in self.vols)

    def pillar_bumped(self, tenor: float, bump: float) -> "TermVolSurface":
        """The node vol at ``tenor`` (exact match, atol 1e-12) raised by ``bump``; any other tenor raises
        ``ValidationError``. Bitwise ``bump_term_vol_node`` (bucketed vega's node bump)."""
        _refuse_iv_scale_bump(self, "pillar_bumped")
        i = _pillar_index(self.times, tenor, "pillar")
        vols = [float(v) for v in self.vols]
        vols[i] += float(bump)
        return dataclasses.replace(self, times=list(self.times), vols=vols)

    def with_node_values(self, values: Sequence[float]) -> "TermVolSurface":
        """The same pillars with new node vols (one per pillar)."""
        _refuse_iv_scale_bump(self, "with_node_values")
        vals = [float(v) for v in values]
        if len(vals) != len(self.times):
            raise ValidationError(f"with_node_values needs {len(self.times)} values, got {len(vals)}")
        return dataclasses.replace(self, times=list(self.times), vols=vals)

    def with_pillar_inserted(self, tenor: float, vol: float) -> "TermVolSurface":
        """A new pillar ``(tenor, vol)``; a tenor that already is a pillar raises ``ValidationError``.
        ``node_roles`` (per pillar) are dropped."""
        tenor = _validated_tenors([tenor])[0]
        if np.any(np.isclose(np.asarray(self.times, dtype=float), tenor, rtol=0.0, atol=_PILLAR_MATCH_ATOL)):
            raise ValidationError(f"{tenor} is already a pillar of the surface (pillars: {list(self.times)})")
        return self._with_merged([tenor], [float(vol)])

    def with_knots(self, tenors: Sequence[float]) -> "TermVolSurface":
        """The same curve with pillars added at ``tenors`` (vols read from the curve) — spec A10's
        ``with_pillars(tenors)``, named ``with_knots`` as on the rate family.

        Curve-preserving up to rounding for both interpolations (measured max |dvol| 5.6e-17 linear total
        variance, 2.8e-17 linear vol on the test grid), and beyond the last pillar for both long ends —
        except ``LINEAR_VOL`` + ``FLAT_FORWARD_VOL``: its long end is the last segment's forward variance,
        which a knot after the second-to-last pillar would change, so that is refused. Tenors that already
        are pillars add nothing (the surface itself is returned when nothing is added). ``node_roles``
        are dropped when a pillar is added.
        """
        times = np.asarray(self.times, dtype=float)
        new = [t for t in _validated_tenors(tenors)
               if not np.any(np.isclose(times, t, rtol=0.0, atol=_PILLAR_MATCH_ATOL))]
        if not new:
            return self
        if (self.interpolation is VolInterpolation.LINEAR_VOL
                and self.extrapolation is VolExtrapolation.FLAT_FORWARD_VOL
                and new[-1] > float(self.times[-2])):
            raise ValidationError(
                "with_knots on linear_vol + flat_forward_vol: a knot after the second-to-last pillar would "
                "move the long end (it continues the last segment's forward variance)"
            )
        return self._with_merged(new, [self._model_vol(t) for t in new])

    def forward_bucket_bumped(self, start: float, end: float, bump: float) -> "TermVolSurface":
        """Forward vol over ``(start, end]`` raised by ``bump`` (spec C3 / A9 / D11).

        Exact only for ``LINEAR_TOTAL_VARIANCE`` (the interpolation is linear in the cumulative quantity);
        ``LINEAR_VOL`` raises ``ValidationError`` naming the scheme. An adjusted surface (``iv_scale`` /
        ``iv_shift``) has no pillar form for the bump and raises too.

        Pillars are inserted at ``start`` (when ``> 0``) and ``end``, with total variances read from the
        curve (beyond the last pillar from its long-end rule). On every segment inside the bucket the forward
        variance ``f`` becomes ``(sqrt(f) + bump)^2``; every other forward on ``[0, last pillar]`` is
        unchanged, so every later node total variance moves by the variance the bucket added. Beyond the new
        last pillar the curve's own long-end rule applies to the bumped curve: ``FLAT_TOTAL_IMPLIED_VOL``
        holds the (bumped) last vol, ``FLAT_FORWARD_VOL`` continues the last segment's forward (the bumped
        one when the bucket ends at the last pillar). Node vols are ``sqrt(w / t)``; pillars before the
        bucket keep their vols exactly. A negative forward variance in the bucket, a forward vol turned
        negative, or a non-positive total variance raises ``ValidationError``.
        """
        if self.interpolation is not VolInterpolation.LINEAR_TOTAL_VARIANCE:
            raise ValidationError(
                f"forward_bucket_bumped is exact only for linear_total_variance interpolation; this surface "
                f"interpolates {self.interpolation.value} (spec D11)"
            )
        if not (self.iv_scale == 1.0 and self.iv_shift == 0.0):
            raise ValidationError(
                "forward_bucket_bumped needs the pillar form; an adjusted (iv_scale / iv_shift) surface has none"
            )
        start, end, bump = float(start), float(end), float(bump)
        if not (math.isfinite(start) and math.isfinite(end) and math.isfinite(bump)):
            raise ValidationError("start, end and bump must be finite")
        if start < 0.0 or end <= start:
            raise ValidationError(f"forward bucket needs 0 <= start < end, got ({start}, {end}]")
        times = [float(t) for t in self.times]
        vols = [float(v) for v in self.vols]

        def snapped(x: float) -> float:
            hits = np.where(np.isclose(np.asarray(times), x, rtol=0.0, atol=_PILLAR_MATCH_ATOL))[0]
            return times[int(hits[0])] if hits.size else x

        start, end = (snapped(start) if start > 0.0 else 0.0), snapped(end)
        node = {t: (v, v * v * t) for t, v in zip(times, vols)}
        knots = sorted(set(times) | {x for x in (start, end) if x > 0.0})
        w_old = [node[t][1] if t in node else self._model_total_variance(t) for t in knots]

        w_new: List[float] = []
        added = 0.0
        prev_t, prev_w, prev_new = 0.0, 0.0, 0.0
        for t, w in zip(knots, w_old):
            if prev_t >= start and t <= end:                    # segment (prev_t, t] inside the bucket
                fwd = (w - prev_w) / (t - prev_t)
                if fwd < 0.0:
                    raise ValidationError(f"negative forward variance {fwd!r} on ({prev_t}, {t}] in the bucket")
                sigma_f = math.sqrt(fwd) + bump
                if sigma_f < 0.0:
                    raise ValidationError(
                        f"bump {bump} turns the forward vol on ({prev_t}, {t}] negative ({sigma_f})"
                    )
                nw = prev_new + sigma_f * sigma_f * (t - prev_t)
                added = nw - w
            else:
                nw = w + added
            w_new.append(nw)
            prev_t, prev_w, prev_new = t, w, nw

        new_vols: List[float] = []
        for t, w, nw in zip(knots, w_old, w_new):
            if nw <= 0.0:
                raise ValidationError(f"the bump leaves a non-positive total variance {nw!r} at {t}")
            if nw == w:
                new_vols.append(node[t][0] if t in node else self._model_vol(t))
            else:
                new_vols.append(math.sqrt(nw / t))
        return dataclasses.replace(
            self, times=knots, vols=new_vols,
            node_roles=self.node_roles if len(knots) == len(times) else None,
        )

    def _with_merged(self, tenors: Sequence[float], vols: Sequence[float]) -> "TermVolSurface":
        merged = sorted(zip([float(t) for t in self.times] + list(tenors),
                            [float(v) for v in self.vols] + list(vols)))
        return dataclasses.replace(
            self, times=[t for t, _ in merged], vols=[v for _, v in merged], node_roles=None
        )

    def describe(self):
        """The default menu, unadjusted: ``(times, vols)`` (the 0.18 term vol summary bytes); any other menu or an
        adjusted surface is a different value, described as the object."""
        if (self.iv_scale == 1.0 and self.iv_shift == 0.0
                and self.interpolation is VolInterpolation.LINEAR_TOTAL_VARIANCE
                and self.extrapolation is VolExtrapolation.FLAT_TOTAL_IMPLIED_VOL):
            return (tuple(float(t) for t in self.times), tuple(float(v) for v in self.vols))
        return self

    # ------------------------------------------------------------------ capabilities (A3)

    def _model_deterministic_variance(self) -> bool:
        if type(self) is TermVolSurface:
            return True
        return getattr(self, "quad_v2_deterministic_variance", False) is True

    def _model_knots(self) -> Tuple[float, ...]:
        return tuple(float(t) for t in self.times)

    def _model_total_variance_law(self) -> Optional[CumulativeLaw]:
        # declared for the removed 0.18 term-structure class's scheme only (A3: today's exactness set)
        if (type(self) is not TermVolSurface
                or self.interpolation is not VolInterpolation.LINEAR_TOTAL_VARIANCE
                or self.extrapolation is not VolExtrapolation.FLAT_TOTAL_IMPLIED_VOL):
            return None
        return CumulativeLaw(tuple(float(t) for t in self.times), 1)

    def __repr__(self):
        menu = ""
        if self.interpolation is not VolInterpolation.LINEAR_TOTAL_VARIANCE:
            menu += f", interpolation={self.interpolation.value}"
        if self.extrapolation is not VolExtrapolation.FLAT_TOTAL_IMPLIED_VOL:
            menu += f", extrapolation={self.extrapolation.value}"
        return "TermVolSurface(points=%d%s%s)" % (len(self.times), menu, _iv_repr_suffix(self))


@dataclass
class GridVolSurface(BlackImpliedVolSurface):
    """Market implied-volatility surface on a strike x maturity grid.

    Interpolation: linear in total variance w(T)=sigma^2*T across maturities; linear in
    strike at each maturity (``strike_interpolation`` reserved for future schemes). Flat
    extrapolation (clamp to nearest edge) on both axes. This is MARKET DATA (implied vols),
    the input to the Dupire builder; it is NOT a derived local-vol surface.

    Attributes:
        strikes: strictly increasing strike grid (length nK >= 2).
        maturities: strictly increasing maturity grid in years (length nT >= 2).
        iv_grid: implied vols, shape (nT, nK), axis 0 = maturity, axis 1 = strike.
        strike_interpolation: only "linear" supported in v1.
        iv_scale, iv_shift: post-interpolation adjustment of ``get_vol`` (spec A1), identity by default.
            ``iv_grid`` stays the UNADJUSTED market grid: a consumer reading the cells directly (the Dupire
            builder) must account for non-identity fields.
    """

    is_smile: ClassVar[bool] = True  # market smile data (strike-varying)

    strikes: list[float]
    maturities: list[float]
    iv_grid: np.ndarray
    strike_interpolation: str = "linear"
    iv_scale: float = 1.0
    iv_shift: float = 0.0

    _has_iv_fields: ClassVar[bool] = True

    def __post_init__(self) -> None:
        self.strikes = [float(k) for k in self.strikes]
        self.maturities = [float(t) for t in self.maturities]
        self.iv_grid = np.asarray(self.iv_grid, dtype=float)
        nT, nK = len(self.maturities), len(self.strikes)
        if nK < 2 or nT < 2:
            raise ValidationError("GridVolSurface needs >= 2 strikes and >= 2 maturities")
        if self.iv_grid.shape != (nT, nK):
            raise ValidationError(
                f"iv_grid shape {self.iv_grid.shape} must equal (nT, nK)=({nT}, {nK})"
            )
        if not all(np.isfinite(k) and k > 0 for k in self.strikes):
            raise ValidationError("strikes must be finite and positive")
        if not all(np.isfinite(t) for t in self.maturities):
            raise ValidationError("maturities must be finite")
        if any(self.strikes[i] >= self.strikes[i + 1] for i in range(nK - 1)):
            raise ValidationError("strikes must be strictly increasing")
        if any(self.maturities[i] >= self.maturities[i + 1] for i in range(nT - 1)):
            raise ValidationError("maturities must be strictly increasing")
        if any(t <= 0 for t in self.maturities):
            raise ValidationError("maturities must be positive")
        if not np.all(np.isfinite(self.iv_grid)) or np.any(self.iv_grid <= 0):
            raise ValidationError("iv_grid must be finite and strictly positive")
        if self.strike_interpolation != "linear":
            raise ValidationError("only 'linear' strike_interpolation is supported in v1")
        self.iv_scale, self.iv_shift = _validated_iv_fields(self.iv_scale, self.iv_shift)

    def get_vol(self, strike: float, time_to_maturity: float, spot: float) -> float:
        vol = self._model_vol(strike, time_to_maturity)
        if self.iv_scale == 1.0 and self.iv_shift == 0.0:
            return vol
        return _apply_iv(vol, self.iv_scale, self.iv_shift)

    def _model_vol(self, strike: float, time_to_maturity: float) -> float:
        k, t = float(strike), float(time_to_maturity)
        if not (np.isfinite(k) and np.isfinite(t)):
            raise ValidationError("strike and time_to_maturity must be finite")
        strikes = np.asarray(self.strikes)
        mats = np.asarray(self.maturities)
        k_clamped = min(max(k, strikes[0]), strikes[-1])
        vols_by_T = np.array(
            [float(np.interp(k_clamped, strikes, self.iv_grid[i])) for i in range(mats.size)]
        )
        if t <= mats[0]:
            return float(vols_by_T[0])
        if t >= mats[-1]:
            return float(vols_by_T[-1])
        w = float(np.interp(t, mats, vols_by_T ** 2 * mats))
        return float(safe_sqrt(safe_divide(w, t)))

    def parallel_shifted(self, shift: float) -> "GridVolSurface":
        """Every cell shifted; stays a GridVolSurface (the Dupire builders and the
        local-vol engines isinstance-gate on the type). With adjustment fields, ``adjusted(shift=shift)``."""
        if self.iv_scale == 1.0 and self.iv_shift == 0.0:
            return dataclasses.replace(self, iv_grid=self.iv_grid + shift)
        return self.adjusted(shift=shift)

    def scaled(self, factor: float) -> "GridVolSurface":
        """Every cell multiplied by ``factor`` (native: ``iv_grid`` stays consistent for the local-vol
        builders); with adjustment fields, ``adjusted(scale=factor)``. Equal to the report's scale wrapper
        up to rounding (linear interpolation commutes with the factor; measured max 1.1e-16)."""
        if self.iv_scale == 1.0 and self.iv_shift == 0.0:
            return dataclasses.replace(self, iv_grid=self.iv_grid * factor)
        return self.adjusted(scale=factor)

    def pillar_bumped(self, maturity: float, bump: float) -> "GridVolSurface":
        """The maturity row at ``maturity`` (exact match, atol 1e-12) raised by ``bump`` in every strike
        column (spec A6 / A10); any other maturity raises ``ValidationError``."""
        _refuse_iv_scale_bump(self, "pillar_bumped")
        i = _pillar_index(self.maturities, maturity, "maturity")
        grid = self.iv_grid.copy()
        grid[i, :] = grid[i, :] + float(bump)
        return dataclasses.replace(self, iv_grid=grid)

    @property
    def node_values(self) -> np.ndarray:
        """The stored implied-vol cells (a copy, shape ``(nT, nK)``), before the adjustment fields (spec A11)."""
        return np.array(self.iv_grid, dtype=float, copy=True)

    def with_node_values(self, values) -> "GridVolSurface":
        """The same strikes and maturities with new cells (shape ``(nT, nK)``); the adjustment fields are kept
        and a non-identity ``iv_scale`` is refused (it would scale the edit), as on the term class."""
        _refuse_iv_scale_bump(self, "with_node_values")
        grid = np.asarray(values, dtype=float)
        if grid.shape != self.iv_grid.shape:
            raise ValidationError(f"with_node_values needs shape {self.iv_grid.shape}, got {grid.shape}")
        return dataclasses.replace(self, iv_grid=grid)

    # capabilities: a grid is a smile (not deterministic); refinement grids never collected its maturities
    # (continuous-KI read ``times``), so knots() is ``()``. Its pillars for bucketed vega are ``maturities``.

    def __repr__(self):
        return f"GridVolSurface(nK={len(self.strikes)}, nT={len(self.maturities)}{_iv_repr_suffix(self)})"


def is_flat_vol_surface(surface) -> bool:
    """True for a ``FlatVolSurface`` (with or without adjustment fields): a one-node surface whose level the risk
    stack's flat stresses and scenarios edit (``node_values`` / ``with_node_values`` / ``flattened``). ``None`` is
    not one. Consumers ask this instead of testing the class (spec A15)."""
    return isinstance(surface, FlatVolSurface)


def is_grid_vol_surface(surface) -> bool:
    """True for a ``GridVolSurface`` (with or without adjustment fields): market implied vols on a strike x maturity
    grid whose pillars, for bucketed vega, are its maturities (one row bumped at a time, spec A6). ``None`` is not
    one (spec A15)."""
    return isinstance(surface, GridVolSurface)


def is_term_vol_surface(surface) -> bool:
    """True for a ``TermVolSurface`` (any menu, with or without adjustment fields): the ATM pillar term structure
    the risk stack's node stresses edit. ``None`` is not one (spec A15)."""
    return isinstance(surface, TermVolSurface)


# Backward-compatible alias. The abstraction was renamed to make explicit that
# it is a Black/GK *implied-vol marginal* surface, not a stochastic process.
# Deprecated: import BlackImpliedVolSurface instead.
VolatilitySurface = BlackImpliedVolSurface
