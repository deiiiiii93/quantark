"""
Risk-free rate curve representations.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple, TYPE_CHECKING
import math

from quantark.param.capabilities import CumulativeLaw
from quantark.util.exceptions import ValidationError

if TYPE_CHECKING:  # pragma: no cover
    from quantark.param.curve.zero_curve import ZeroCurve
    from quantark.param.rrf.rolled_curve import RolledRateCurve


def plain_shift_df(base_df: Callable[[float], float], shift: float, time_to_maturity: float) -> float:
    """``base_df(T) * exp(-shift * T)``: the post-interpolation zero shift, exactly the arithmetic of the
    0.18 parallel-shift wrapper's discount factor (``T < 0`` raises ``ValidationError``)."""
    if time_to_maturity < 0:
        raise ValidationError(
            f"Time to maturity must be non-negative, got {time_to_maturity}"
        )
    df_base = base_df(time_to_maturity)
    return df_base * math.exp(-shift * time_to_maturity)


def plain_shift_rate(base_rate: Callable[[float], float], base_df: Callable[[float], float], shift: float,
                     time_to_maturity: float) -> float:
    """The zero rate of a zero-shifted curve, exactly as the 0.18 parallel-shift wrapper's ``get_rate``:
    ``base_rate(T) + shift`` at ``T <= 0``, else ``-ln DF / T`` of :func:`plain_shift_df`."""
    if time_to_maturity <= 0:
        return base_rate(time_to_maturity) + shift
    df = plain_shift_df(base_df, shift, time_to_maturity)
    return -math.log(df) / time_to_maturity


def validated_knot_tenors(tenors: Sequence[float]) -> List[float]:
    """Sorted distinct knot tenors; each must be finite and ``> 0`` (``ValidationError`` otherwise)."""
    out = sorted({float(t) for t in tenors})
    if not out:
        raise ValidationError("at least one knot tenor is required")
    if any(not math.isfinite(t) or t <= 0.0 for t in out):
        raise ValidationError(f"knot tenors must be finite and > 0, got {list(tenors)!r}")
    return out


class RateCurve(ABC):
    """
    Abstract base class for risk-free rate curves.
    
    Rate curves provide risk-free interest rates as a function of maturity.
    """
    
    @abstractmethod
    def get_rate(self, time_to_maturity: float) -> float:
        """
        Get risk-free rate for given maturity.
        
        Args:
            time_to_maturity: Time to maturity in years
            
        Returns:
            Annualized risk-free rate (continuously compounded)
        """
        pass
    
    @abstractmethod
    def get_discount_factor(self, time_to_maturity: float) -> float:
        """
        Get discount factor for given maturity.
        
        Args:
            time_to_maturity: Time to maturity in years
            
        Returns:
            Discount factor exp(-r*T)
        """
        pass
    
    def get_forward_rate(self, t1: float, t2: float) -> float:
        """
        Calculate forward rate between two times.
        
        Args:
            t1: Start time (years)
            t2: End time (years)
            
        Returns:
            Forward rate from t1 to t2
        """
        if t2 <= t1:
            raise ValidationError(f"t2 ({t2}) must be greater than t1 ({t1})")
        
        df1 = self.get_discount_factor(t1)
        df2 = self.get_discount_factor(t2)
        
        return -math.log(df2 / df1) / (t2 - t1)

    def parallel_shifted(self, shift: float) -> "RateCurve":
        """This curve with every continuously-compounded zero rate moved by
        ``shift``: DF(T) -> DF(T) * exp(-shift * T), the SHAPE is preserved.

        The one primitive for rate bumps (rho, DV01, convexity): replacing a
        term curve with ``FlatRateCurve(r(T*) + shift)`` differs from the base
        by r(T*) - r(t) + shift at every other t and measures a curve
        reshaping, not a rate move. Subclasses that can express the shift in
        their own parameters override this (a flat curve stays flat, with the
        legacy floats); the default is :meth:`adjusted` (the ``zero_shift``
        field, spec 0.19.0 A1 / D13: there is no wrapper class any more).
        """
        return self.adjusted(shift)

    def is_identically_zero(self) -> bool:
        """True only when this rate curve is exactly zero at every tenor, so it means the same thing on any clock.

        A ``BUSINESS_DAYS`` environment accepts such a curve without a quoting declaration. The default is
        False (declare it); a subclass returns True only from an exact ``== 0.0`` test, never a tolerance.
        """
        return False

    def adjusted(self, shift: float = 0.0) -> "RateCurve":
        """This curve with a post-interpolation zero shift: ``DF(T) * exp(-shift * T)``.

        The family members carry the shift as a ``zero_shift`` field (``FlatRateCurve``, ``ZeroCurve``,
        ``RolledRateCurve``; shifts accumulate) or adjust their inner (``TradingClockRateCurve``). A subclass
        with no native form raises ``ValidationError``: the 0.18 parallel-shift wrapper class is removed
        (spec 0.19.0 D13), and no wrapper is invented in its place.
        """
        raise ValidationError(
            f"{type(self).__name__} has no native zero shift: implement adjusted() (and parallel_shifted() if "
            "the shift has a native form) on the curve class (spec 0.19.0 D13 removed the wrapper)"
        )

    def rolled(self, dt: float) -> "RolledRateCurve":
        """This curve seen ``dt`` years later: ``DF'(t) = DF(t + dt) / DF(dt)`` (see ``RolledRateCurve``)."""
        from quantark.param.rrf.rolled_curve import RolledRateCurve

        return RolledRateCurve(self, dt)

    def flattened(self, tenor: float) -> "FlatRateCurve":
        """The flat curve at this curve's zero rate at ``tenor``: ``FlatRateCurve(get_rate(tenor))`` (a
        ``zero_shift`` folded into the level). What the risk stack's flat rate stresses and scenarios start from."""
        return FlatRateCurve(self.get_rate(tenor))

    def resampled_on(self, vertices: Sequence[float]) -> "ZeroCurve":
        """This curve RE-EXPRESSED on ``vertices``: ``ZeroCurve(LINEAR_ZERO, FLAT_ZERO_RATE)`` whose pillar at each
        vertex is ``get_rate(vertex)``.

        A re-expression, not a curve-preserving copy: the result equals this curve AT the vertices only; between
        them it interpolates linearly in the zero rate and beyond the ends it holds the end zero rates flat,
        whatever this curve's own scheme. Everything ``get_rate`` folds in is sampled into the pillar levels and
        nothing else is carried: a ``zero_shift`` (the result's is 0.0), a trading-clock wrapper's time map (the
        vertices are read on this curve's own axis and the result is a plain numeric-axis curve), a roll, node
        roles and the valuation date (``None``). This is the vertex curve of the SIMM IR key-rate delta (its
        ``pillar_bumped(vertex, ±1bp)`` legs); vertices follow the ``ZeroCurve`` rules (distinct, ``>= 0``).
        """
        from quantark.param.curve.interpolation import CurveInterpolation
        from quantark.param.curve.zero_curve import ZeroCurve
        from quantark.param.extrapolation import RateExtrapolation

        rates = [self.get_rate(t) for t in vertices]
        return ZeroCurve(list(zip(vertices, rates)), CurveInterpolation.LINEAR_ZERO, RateExtrapolation.FLAT_ZERO_RATE)

    def describe(self):
        """The curve's fingerprintable VALUE identity (what execution fingerprints).

        A flat curve is its rate (a float); a pillar curve (``pillars`` + ``with_pillars``) is its class,
        ``(tenor, rate)`` pillars, scheme and clock anchor -- the rates alone would read two curves with the same
        rates at different tenors as equal; a non-zero ``zero_shift`` wraps that as ``("zero_shift", description,
        shift)``, so a bumped curve differs from its base and from another bump size. Anything else is the object
        itself (a fingerprinter canonicalises a value dataclass, else reports it unfingerprintable -- never
        "unchanged").
        """
        shift = getattr(self, "zero_shift", 0.0)
        if isinstance(shift, (int, float)) and shift != 0.0:
            return ("zero_shift", self._unadjusted_description(), float(shift))
        return self._unadjusted_description()

    def _unadjusted_description(self):
        if isinstance(self, FlatRateCurve):
            return float(self.rate)
        # pillar SHAPE (``pillars`` + ``with_pillars``), the shift excluded (``describe`` wraps it)
        if hasattr(self, "pillars") and callable(getattr(self, "with_pillars", None)):
            anchor = getattr(self, "valuation_date", None)
            return (type(self).__qualname__,
                    tuple((float(t), float(r)) for t, r in self.pillars),
                    str(getattr(getattr(self, "interpolation", None), "value", "")),
                    str(getattr(getattr(self, "extrapolation", None), "value", "")),
                    anchor.isoformat() if anchor is not None else None)
        return self

    def knots(self) -> Tuple[float, ...]:
        """Times where this curve's law may change (pillar times for a pillar curve); ``()`` by default."""
        return ()

    def log_discount_law(self) -> Optional[CumulativeLaw]:
        """The declared law of ``-ln DF(T)``, or ``None`` when none is declared (the default)."""
        return None


@dataclass
class FlatRateCurve(RateCurve):
    """
    Flat (constant) rate curve.
    
    Returns the same rate regardless of maturity.
    
    Attributes:
        rate: Constant annualized risk-free rate (continuously compounded)
        zero_shift: post-interpolation zero shift (default 0.0, the identity), applied exactly as the
            removed 0.18 parallel-shift wrapper: ``DF(T) * exp(-zero_shift * T)``. Set by :meth:`adjusted`.
    """
    rate: float
    zero_shift: float = 0.0

    def __post_init__(self):
        """Validate rate - allow negative rates but warn if extreme."""
        if self.rate < -0.10:  # -10% rate - sanity check
            raise ValidationError(f"Rate seems unreasonably low: {self.rate}")
        if self.rate > 0.50:  # 50% rate - sanity check
            raise ValidationError(f"Rate seems unreasonably high: {self.rate}")
        if not math.isfinite(self.zero_shift):
            raise ValidationError(f"zero_shift must be finite, got {self.zero_shift}")

    def get_rate(self, time_to_maturity: float) -> float:
        """
        Return constant rate.

        Args:
            time_to_maturity: Time to maturity (ignored unless ``zero_shift`` is set)

        Returns:
            Constant risk-free rate (with ``zero_shift``: the shifted curve's zero rate)
        """
        if self.zero_shift == 0.0:
            return self.rate
        return plain_shift_rate(self._base_rate, self._base_df, self.zero_shift, time_to_maturity)

    def get_discount_factor(self, time_to_maturity: float) -> float:
        """
        Calculate discount factor.

        Args:
            time_to_maturity: Time to maturity in years

        Returns:
            Discount factor exp(-r*T) (times exp(-zero_shift*T) when shifted)
        """
        if self.zero_shift == 0.0:
            if time_to_maturity < 0:
                raise ValidationError(f"Time to maturity must be non-negative, got {time_to_maturity}")
            return math.exp(-self.rate * time_to_maturity)
        return plain_shift_df(self._base_df, self.zero_shift, time_to_maturity)

    def _base_rate(self, time_to_maturity: float) -> float:
        return self.rate

    def _base_df(self, time_to_maturity: float) -> float:
        if time_to_maturity < 0:
            raise ValidationError(f"Time to maturity must be non-negative, got {time_to_maturity}")
        return math.exp(-self.rate * time_to_maturity)

    def parallel_shifted(self, shift: float) -> "FlatRateCurve":
        """A flat curve at ``rate + shift`` (the legacy floats); ``zero_shift`` is kept."""
        if self.zero_shift == 0.0:
            return FlatRateCurve(self.rate + shift)
        return FlatRateCurve(self.rate + shift, zero_shift=self.zero_shift)

    def adjusted(self, shift: float = 0.0) -> "FlatRateCurve":
        """This curve with ``shift`` added to ``zero_shift`` (shifts accumulate; ``rate`` untouched)."""
        return FlatRateCurve(self.rate, zero_shift=self.zero_shift + float(shift))

    @property
    def node_values(self) -> Tuple[float, ...]:
        """The one stored level (before ``zero_shift``): a flat curve is a one-node curve (spec A11)."""
        return (float(self.rate),)

    def with_node_values(self, values: Sequence[float]) -> "FlatRateCurve":
        """The same curve at a new stored rate (exactly one value); ``zero_shift`` is kept (spec A11)."""
        vals = [float(v) for v in values]
        if len(vals) != 1:
            raise ValidationError(f"a flat curve has one node; with_node_values got {len(vals)} values")
        return FlatRateCurve(vals[0], zero_shift=self.zero_shift)

    def flattened(self, tenor: float) -> "FlatRateCurve":
        """Itself without a ``zero_shift``; else the flat curve at the shifted zero rate at ``tenor``."""
        if self.zero_shift == 0.0:
            return self
        return super().flattened(tenor)

    def with_knots(self, tenors: Sequence[float]) -> "ZeroCurve":
        """This flat curve as a pillar curve on ``tenors`` (spec D10 / A10).

        Returns ``ZeroCurve(LINEAR_ZERO, FLAT_ZERO_RATE)`` with every pillar at ``rate`` and the same
        ``zero_shift``. That configuration reproduces this curve bitwise for ``T >= 0``: the zero rate is
        returned as stored (``r + w * 0.0 == r``) and ``DF = exp(-rate * T)`` is the same expression.
        Its declared law is the pillar law ``(tenors, 2)``, not the flat ``((), 1)``.
        """
        from quantark.param.curve.interpolation import CurveInterpolation
        from quantark.param.curve.zero_curve import ZeroCurve
        from quantark.param.extrapolation import RateExtrapolation

        return ZeroCurve(
            [(t, self.rate) for t in validated_knot_tenors(tenors)],
            interpolation=CurveInterpolation.LINEAR_ZERO,
            extrapolation=RateExtrapolation.FLAT_ZERO_RATE,
            zero_shift=self.zero_shift,
        )

    def log_discount_law(self) -> Optional[CumulativeLaw]:
        """``-ln DF = (rate + zero_shift) T``: degree 1, no knots (this exact class only)."""
        if type(self) is not FlatRateCurve:
            return None
        return CumulativeLaw((), 1)

    def is_identically_zero(self) -> bool:
        # exact by contract; a subclass may override the rate, so only this class itself vouches for it
        return type(self) is FlatRateCurve and self.rate == 0.0 and self.zero_shift == 0.0

    def __repr__(self):
        if self.zero_shift == 0.0:
            return f"FlatRateCurve(rate={self.rate:.2%})"
        return f"FlatRateCurve(rate={self.rate:.2%}, zero_shift={self.zero_shift:.4%})"


# --------------------------------------------------------------------------- curve kinds


def is_pillar_curve(curve) -> bool:
    """True for a curve that exposes ``pillars`` and rebuilds itself with ``with_pillars``.

    This is the protocol the risk stack (stress applicators, FX VaR revaluation,
    SA-CVA IR delta, PnL-explain bucketing, execution fingerprints) dispatches on:
    ``quantark.param.curve.ZeroCurve`` (which since 0.19.0 also holds the legacy linear / log-linear / cubic
    configurations).
    A flat curve or a wrapper is not a pillar curve, and neither is a curve carrying a non-zero
    ``zero_shift`` (spec A1): its ``pillars`` exclude the shift, so a consumer that reads or rebuilds the
    pillar rates would drop it -- exactly as the removed 0.18 parallel-shift wrapper was not one.
    """
    return (
        curve is not None
        and hasattr(curve, "pillars")
        and callable(getattr(curve, "with_pillars", None))
        and getattr(curve, "zero_shift", 0.0) == 0.0
    )


def is_flat_rate_curve(curve) -> bool:
    """True for a ``FlatRateCurve``, with or without a ``zero_shift`` (a constant zero rate: its forward curve
    is itself; the zero-shifted flat curve is what the removed parallel-shift wrapper over a flat curve
    became). ``None`` is not a flat curve."""
    return isinstance(curve, FlatRateCurve)
