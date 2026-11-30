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
    """``base_df(T) * exp(-shift * T)``: the post-interpolation zero shift, exactly the arithmetic of
    ``ParallelShiftRateCurve.get_discount_factor`` (``T < 0`` raises ``ValidationError``)."""
    if time_to_maturity < 0:
        raise ValidationError(
            f"Time to maturity must be non-negative, got {time_to_maturity}"
        )
    df_base = base_df(time_to_maturity)
    return df_base * math.exp(-shift * time_to_maturity)


def plain_shift_rate(base_rate: Callable[[float], float], base_df: Callable[[float], float], shift: float,
                     time_to_maturity: float) -> float:
    """The zero rate of a zero-shifted curve, exactly as ``ParallelShiftRateCurve.get_rate``:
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
        legacy floats); the default wraps in ``ParallelShiftRateCurve``.
        """
        return ParallelShiftRateCurve(self, shift)

    def is_identically_zero(self) -> bool:
        """True only when this rate curve is exactly zero at every tenor, so it means the same thing on any clock.

        A ``BUSINESS_DAYS`` environment accepts such a curve without a quoting declaration. The default is
        False (declare it); a subclass returns True only from an exact ``== 0.0`` test, never a tolerance.
        """
        return False

    def adjusted(self, shift: float = 0.0) -> "RateCurve":
        """This curve with a post-interpolation zero shift: ``DF(T) * exp(-shift * T)``.

        The family members carry the shift as a ``zero_shift`` field (``FlatRateCurve``, ``ZeroCurve``,
        ``RolledRateCurve``; shifts accumulate). This default wraps in ``ParallelShiftRateCurve``, which
        is what every explicit-wrapper call site builds today.
        """
        return ParallelShiftRateCurve(self, shift)

    def rolled(self, dt: float) -> "RolledRateCurve":
        """This curve seen ``dt`` years later: ``DF'(t) = DF(t + dt) / DF(dt)`` (see ``RolledRateCurve``)."""
        from quantark.param.rrf.rolled_curve import RolledRateCurve

        return RolledRateCurve(self, dt)

    def knots(self) -> Tuple[float, ...]:
        """Times where this curve's law may change (pillar times for a pillar curve); ``()`` by default."""
        return ()

    def log_discount_law(self) -> Optional[CumulativeLaw]:
        """The declared law of ``-ln DF(T)``, or ``None`` when none is declared (the default)."""
        return None


class ParallelShiftRateCurve(RateCurve):
    """
    Parallel shift wrapper for a base rate curve.

    Applies a constant additive shift to continuously-compounded rates.
    Equivalent to shifting discount factors by exp(-shift * T):
        DF_shift(T) = DF_base(T) * exp(-shift * T)
    """

    def __init__(self, base_curve: RateCurve, shift: float):
        if base_curve is None:
            raise ValidationError("base_curve is required")
        self.base_curve = base_curve
        self.shift = shift

    def get_discount_factor(self, time_to_maturity: float) -> float:
        if time_to_maturity < 0:
            raise ValidationError(
                f"Time to maturity must be non-negative, got {time_to_maturity}"
            )
        df_base = self.base_curve.get_discount_factor(time_to_maturity)
        return df_base * math.exp(-self.shift * time_to_maturity)

    def get_rate(self, time_to_maturity: float) -> float:
        if time_to_maturity <= 0:
            return self.base_curve.get_rate(time_to_maturity) + self.shift
        df = self.get_discount_factor(time_to_maturity)
        return -math.log(df) / time_to_maturity

    def knots(self) -> Tuple[float, ...]:
        """The base curve's knots (this exact class only, as the consumers unwrap it today)."""
        knots = getattr(self.base_curve, "knots", None)
        if type(self) is not ParallelShiftRateCurve or knots is None:
            return ()
        return knots()

    def log_discount_law(self) -> Optional[CumulativeLaw]:
        """The base curve's law: ``+ shift * T`` keeps its knots and degree (this exact class only)."""
        law = getattr(self.base_curve, "log_discount_law", None)
        if type(self) is not ParallelShiftRateCurve or law is None:
            return None
        return law()

    def __repr__(self):
        return f"ParallelShiftRateCurve(shift={self.shift:.2%}, base={self.base_curve!r})"


@dataclass
class FlatRateCurve(RateCurve):
    """
    Flat (constant) rate curve.
    
    Returns the same rate regardless of maturity.
    
    Attributes:
        rate: Constant annualized risk-free rate (continuously compounded)
        zero_shift: post-interpolation zero shift (default 0.0, the identity), applied exactly as the
            removed ``ParallelShiftRateCurve``: ``DF(T) * exp(-zero_shift * T)``. Set by :meth:`adjusted`.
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


class InterpolatedRateCurve(RateCurve):
    """
    Base class for interpolated rate curves.
    
    Stores rate pillars (time, rate pairs) and interpolates between them.
    
    Attributes:
        pillars: List of (time, rate) tuples, sorted by time
    """
    
    def __init__(
        self,
        pillars: List[Tuple[float, float]],
        node_roles=None,
        last_observable_tenor: Optional[float] = None,
    ):
        """
        Initialize interpolated rate curve.

        Args:
            pillars: List of (time_to_maturity, rate) tuples
            node_roles: Optional per-pillar NodeRole metadata (spec WP3.2).
                Purely informational; consumed by risk reports.
            last_observable_tenor: Optional last market-observable tenor.

        Raises:
            ValidationError: If pillars are invalid
        """
        if not pillars:
            raise ValidationError("Must provide at least one pillar")

        # Sort pillars by time
        self.pillars = sorted(pillars, key=lambda x: x[0])

        # Validate pillars
        for i, (time, rate) in enumerate(self.pillars):
            if time < 0:
                raise ValidationError(f"Pillar {i}: time must be non-negative, got {time}")
            if i > 0 and time == self.pillars[i-1][0]:
                raise ValidationError(f"Duplicate time pillar at {time}")

        # Node-provenance metadata (store-only; no pricing behavior change)
        self.node_roles = node_roles
        self.last_observable_tenor = last_observable_tenor

    def with_pillars(self, pillars: List[Tuple[float, float]]) -> "InterpolatedRateCurve":
        """A curve of the same class on ``pillars``; ``last_observable_tenor`` is kept,
        ``node_roles`` only when the pillar count is unchanged (they are per pillar)."""
        same_count = len(pillars) == len(self.pillars)
        return self.__class__(
            list(pillars),
            node_roles=self.node_roles if same_count else None,
            last_observable_tenor=self.last_observable_tenor,
        )

    @property
    def tenors(self) -> List[float]:
        """Pillar times (sorted)."""
        return [p[0] for p in self.pillars]

    def knots(self) -> Tuple[float, ...]:
        """The raw pillar times (a ``T = 0`` pillar included)."""
        return tuple(float(p[0]) for p in self.pillars)

    @property
    def rates(self) -> List[float]:
        """Pillar rates (sorted by time)."""
        return [p[1] for p in self.pillars]

    def _find_bracketing_pillars(self, time: float) -> Tuple[int, int]:
        """
        Find indices of pillars that bracket the given time.
        
        Returns:
            Tuple of (left_index, right_index)
            If time is outside range, returns appropriate boundary indices.
        """
        if time <= self.pillars[0][0]:
            return (0, 0)  # Flat extrapolation on left
        
        if time >= self.pillars[-1][0]:
            return (len(self.pillars)-1, len(self.pillars)-1)  # Flat extrapolation on right
        
        # Binary search for bracketing pillars
        left = 0
        right = len(self.pillars) - 1
        
        while right - left > 1:
            mid = (left + right) // 2
            if self.pillars[mid][0] <= time:
                left = mid
            else:
                right = mid
        
        return (left, right)
    
    def __repr__(self):
        return f"{self.__class__.__name__}(pillars={len(self.pillars)})"


class LinearRateCurve(InterpolatedRateCurve):
    """
    Linear interpolated rate curve.
    
    Performs linear interpolation on rates between pillars.
    Uses flat extrapolation outside the pillar range.
    """
    
    def get_rate(self, time_to_maturity: float) -> float:
        """
        Get rate using linear interpolation.
        
        Args:
            time_to_maturity: Time to maturity in years
            
        Returns:
            Interpolated rate
        """
        if time_to_maturity < 0:
            raise ValidationError(f"Time to maturity must be non-negative, got {time_to_maturity}")
        
        left_idx, right_idx = self._find_bracketing_pillars(time_to_maturity)
        
        # Flat extrapolation
        if left_idx == right_idx:
            return self.pillars[left_idx][1]
        
        # Linear interpolation
        t1, r1 = self.pillars[left_idx]
        t2, r2 = self.pillars[right_idx]
        
        # Linear interpolation formula
        weight = (time_to_maturity - t1) / (t2 - t1)
        rate = r1 + weight * (r2 - r1)
        
        return rate
    
    def get_discount_factor(self, time_to_maturity: float) -> float:
        """
        Get discount factor.
        
        Args:
            time_to_maturity: Time to maturity in years
            
        Returns:
            Discount factor exp(-r*T)
        """
        rate = self.get_rate(time_to_maturity)
        return math.exp(-rate * time_to_maturity)

    def log_discount_law(self) -> Optional[CumulativeLaw]:
        """``-ln DF = r(T) T`` with ``r`` linear between pillars: degree 2 (this exact class only)."""
        if type(self) is not LinearRateCurve:
            return None
        return CumulativeLaw(self.knots(), 2)


class LogLinearRateCurve(InterpolatedRateCurve):
    """
    Log-linear interpolated rate curve.
    
    Performs linear interpolation on log(discount factors) between pillars.
    This ensures smooth forward rates and is the market standard for
    discount curve interpolation.
    """
    
    def get_discount_factor(self, time_to_maturity: float) -> float:
        """
        Get discount factor using log-linear interpolation.
        
        Args:
            time_to_maturity: Time to maturity in years
            
        Returns:
            Interpolated discount factor
        """
        if time_to_maturity < 0:
            raise ValidationError(f"Time to maturity must be non-negative, got {time_to_maturity}")
        
        if time_to_maturity == 0:
            return 1.0
        
        left_idx, right_idx = self._find_bracketing_pillars(time_to_maturity)
        
        # Calculate discount factors at pillars
        t1, r1 = self.pillars[left_idx]
        df1 = math.exp(-r1 * t1) if t1 > 0 else 1.0
        
        # Flat extrapolation
        if left_idx == right_idx:
            if t1 == 0:
                return math.exp(-r1 * time_to_maturity)
            # Flat forward rate extrapolation
            return df1 * math.exp(-r1 * (time_to_maturity - t1))
        
        # Log-linear interpolation
        t2, r2 = self.pillars[right_idx]
        df2 = math.exp(-r2 * t2)
        
        # Linear interpolation on log(DF)
        log_df1 = math.log(df1)
        log_df2 = math.log(df2)
        
        weight = (time_to_maturity - t1) / (t2 - t1)
        log_df = log_df1 + weight * (log_df2 - log_df1)
        
        return math.exp(log_df)
    
    def get_rate(self, time_to_maturity: float) -> float:
        """
        Get rate from discount factor.
        
        Args:
            time_to_maturity: Time to maturity in years
            
        Returns:
            Zero rate
        """
        if time_to_maturity <= 0:
            if len(self.pillars) > 0:
                return self.pillars[0][1]
            return 0.0
        
        df = self.get_discount_factor(time_to_maturity)
        return -math.log(df) / time_to_maturity

    def log_discount_law(self) -> Optional[CumulativeLaw]:
        """``ln DF`` linear between pillars: degree 1 (this exact class only)."""
        if type(self) is not LogLinearRateCurve:
            return None
        return CumulativeLaw(self.knots(), 1)


class CubicSplineRateCurve(InterpolatedRateCurve):
    """
    Cubic spline interpolated rate curve.
    
    Uses natural cubic spline interpolation on rates.
    Provides smooth first and second derivatives.
    """
    
    def __init__(
        self,
        pillars: List[Tuple[float, float]],
        node_roles=None,
        last_observable_tenor: Optional[float] = None,
    ):
        """Initialize and compute spline coefficients."""
        super().__init__(
            pillars,
            node_roles=node_roles,
            last_observable_tenor=last_observable_tenor,
        )
        self._compute_spline_coefficients()
    
    def _compute_spline_coefficients(self):
        """
        Compute natural cubic spline coefficients.
        
        For each interval [x_i, x_{i+1}], the spline is:
        S_i(x) = a_i + b_i*(x-x_i) + c_i*(x-x_i)^2 + d_i*(x-x_i)^3
        """
        n = len(self.pillars)
        
        if n < 2:
            # Not enough points for spline, treat as constant
            self.coefficients = [(self.pillars[0][1], 0, 0, 0)]
            return
        
        # Extract times and rates
        times = [p[0] for p in self.pillars]
        rates = [p[1] for p in self.pillars]
        
        # Compute intervals
        h = [times[i+1] - times[i] for i in range(n-1)]
        
        # Set up tridiagonal system for second derivatives
        # Natural spline: second derivative is 0 at endpoints
        alpha = [0] * n
        for i in range(1, n-1):
            alpha[i] = (3.0/h[i]) * (rates[i+1] - rates[i]) - (3.0/h[i-1]) * (rates[i] - rates[i-1])
        
        # Solve tridiagonal system
        l = [1.0] * n
        mu = [0.0] * n
        z = [0.0] * n
        
        for i in range(1, n-1):
            l[i] = 2.0 * (times[i+1] - times[i-1]) - h[i-1] * mu[i-1]
            mu[i] = h[i] / l[i]
            z[i] = (alpha[i] - h[i-1] * z[i-1]) / l[i]
        
        # Back substitution
        c = [0.0] * n
        b = [0.0] * (n-1)
        d = [0.0] * (n-1)
        
        for j in range(n-2, -1, -1):
            c[j] = z[j] - mu[j] * c[j+1]
            b[j] = (rates[j+1] - rates[j]) / h[j] - h[j] * (c[j+1] + 2.0*c[j]) / 3.0
            d[j] = (c[j+1] - c[j]) / (3.0 * h[j])
        
        # Store coefficients (a, b, c, d) for each interval
        self.coefficients = []
        for i in range(n-1):
            self.coefficients.append((rates[i], b[i], c[i], d[i]))
    
    def get_rate(self, time_to_maturity: float) -> float:
        """
        Get rate using cubic spline interpolation.
        
        Args:
            time_to_maturity: Time to maturity in years
            
        Returns:
            Interpolated rate
        """
        if time_to_maturity < 0:
            raise ValidationError(f"Time to maturity must be non-negative, got {time_to_maturity}")
        
        left_idx, right_idx = self._find_bracketing_pillars(time_to_maturity)
        
        # Flat extrapolation
        if left_idx == right_idx:
            return self.pillars[left_idx][1]
        
        # Cubic spline evaluation
        a, b, c, d = self.coefficients[left_idx]
        t0 = self.pillars[left_idx][0]
        dt = time_to_maturity - t0
        
        rate = a + b*dt + c*dt*dt + d*dt*dt*dt
        
        return rate
    
    def get_discount_factor(self, time_to_maturity: float) -> float:
        """
        Get discount factor.
        
        Args:
            time_to_maturity: Time to maturity in years
            
        Returns:
            Discount factor exp(-r*T)
        """
        rate = self.get_rate(time_to_maturity)
        return math.exp(-rate * time_to_maturity)


# --------------------------------------------------------------------------- curve kinds


def is_pillar_curve(curve) -> bool:
    """True for a curve that exposes ``pillars`` and rebuilds itself with ``with_pillars``.

    This is the protocol the risk stack (stress applicators, FX VaR revaluation,
    SA-CVA IR delta, PnL-explain bucketing, execution fingerprints) dispatches on:
    ``InterpolatedRateCurve`` and its subclasses, and ``quantark.param.curve.ZeroCurve``.
    A flat curve or a wrapper is not a pillar curve, and neither is a curve carrying a non-zero
    ``zero_shift`` (spec A1): its ``pillars`` exclude the shift, so a consumer that reads or rebuilds the
    pillar rates would drop it -- exactly as the removed ``ParallelShiftRateCurve`` wrapper was not one.
    """
    return (
        curve is not None
        and hasattr(curve, "pillars")
        and callable(getattr(curve, "with_pillars", None))
        and getattr(curve, "zero_shift", 0.0) == 0.0
    )


def is_flat_rate_curve(curve) -> bool:
    """True for a ``FlatRateCurve``, or a ``ParallelShiftRateCurve`` over one (a constant
    zero rate: its forward curve is itself). ``None`` is not a flat curve."""
    if isinstance(curve, FlatRateCurve):
        return True
    if isinstance(curve, ParallelShiftRateCurve):
        return is_flat_rate_curve(curve.base_curve)
    return False
