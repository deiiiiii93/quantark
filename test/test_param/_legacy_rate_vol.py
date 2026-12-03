"""Frozen pre-0.19.0 rate / vol classes: the arithmetic references of the rate- and vol-family bitwise tests.

Params redesign 0.19.0 (task T7) removed these classes from ``quantark``; the T1 / T2 / T4 / T7 tests pin the new
params objects bitwise against them, so their code is kept here VERBATIM as it stood at deletion (5e77ec4e). Only
the base classes differ: ``_LegacyRateCurve`` / ``_LegacyVolSurface`` restore the removed base defaults
(``parallel_shifted`` / ``adjusted`` wrapping in the removed shift wrappers), and the import lines. Sources:

- ``quantark/param/rrf/rate_curve.py``: ``ParallelShiftRateCurve``, ``InterpolatedRateCurve``,
  ``LinearRateCurve``, ``LogLinearRateCurve``, ``CubicSplineRateCurve``;
- ``quantark/param/curve/zero_curve.py``: ``AnchoredParallelShiftRateCurve``;
- ``quantark/param/vol/vol_surface.py``: ``ParallelShiftVolSurface``, ``TermStructureVolSurface``;
- ``quantark/asset/equity/report/term_structure.py``: ``ScaledVolSurface`` (here ``ReportScaledVolSurface``),
  ``SkewSmileVolSurface`` (here ``ReportSkewSmileVolSurface``);
- ``quantark/sacva/exposure/curves.py``: ``ForwardRateCurve``;
- ``quantark/sacva/sensitivities/shifts.py``: ``ScaledVolSurface`` (here ``SacvaScaledVolSurface``);
- ``quantark/intraday/roll.py``: ``ShiftedRateCurve``, ``ShiftedTradingVolSurface``.

Test-only, exempt from the removed-name grep guard (ruled for ``_legacy_carry.py`` likewise).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from math import log, sqrt
from typing import ClassVar, List, Optional, Tuple

import numpy as np

from quantark.param.capabilities import CumulativeLaw
from quantark.param.rrf.rate_curve import RateCurve
from quantark.param.vol.vol_surface import (
    _FLAT_LAW,
    BlackImpliedVolSurface,
    TermVolSurface,
    _deterministic_of,
    _knots_of,
    _law_of,
)
from quantark.util.exceptions import NumericalError, ValidationError
from quantark.util.numerical import safe_log, validate_positive

VolatilitySurface = BlackImpliedVolSurface

#: ``quantark.intraday.roll._INSTANT`` (1 / SECONDS_PER_YEAR) and its calendar-arbitrage tolerance.
_INSTANT = 1.0 / (365.0 * 86400.0)
_CALENDAR_ARBITRAGE_TOL = 1e-12


class _LegacyRateCurve(RateCurve):
    """The removed ``RateCurve`` defaults: ``parallel_shifted`` / ``adjusted`` wrap in ``ParallelShiftRateCurve``."""

    def parallel_shifted(self, shift: float) -> "RateCurve":
        return ParallelShiftRateCurve(self, shift)

    def adjusted(self, shift: float = 0.0) -> "RateCurve":
        return ParallelShiftRateCurve(self, shift)


class _LegacyVolSurface(BlackImpliedVolSurface):
    """The removed vol defaults: ``parallel_shifted`` wraps in ``ParallelShiftVolSurface``; a class without the
    adjustment fields ``adjusted`` to a pure shift wraps likewise and refuses a scale."""

    def parallel_shifted(self, shift: float) -> "BlackImpliedVolSurface":
        return ParallelShiftVolSurface(self, shift)

    def adjusted(self, shift: float = 0.0, scale: float = 1.0):
        if float(scale) != 1.0:
            raise ValidationError(f"{type(self).__name__} carries no iv_scale field; it cannot be scaled")
        return ParallelShiftVolSurface(self, float(shift))



# --- quantark/param/rrf/rate_curve.py
class ParallelShiftRateCurve(_LegacyRateCurve):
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


# --- quantark/param/rrf/rate_curve.py
class InterpolatedRateCurve(_LegacyRateCurve):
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


# --- quantark/param/rrf/rate_curve.py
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


# --- quantark/param/rrf/rate_curve.py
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


# --- quantark/param/rrf/rate_curve.py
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


# --- quantark/param/curve/zero_curve.py
class AnchoredParallelShiftRateCurve(ParallelShiftRateCurve):
    """:class:`ParallelShiftRateCurve` that keeps the base curve's ``valuation_date``
    anchor (so the one-clock-per-run check still fires on a bumped dated curve) and
    accepts arrays of times (the scalar path is the 1-element array path)."""

    def __init__(self, base_curve: RateCurve, shift: float, valuation_date: Optional[datetime]):
        super().__init__(base_curve, shift)
        self.valuation_date = valuation_date

    def get_discount_factor(self, time_to_maturity):  # type: ignore[override]
        t = np.asarray(time_to_maturity, dtype=float)
        if np.any(t < 0):
            raise ValidationError(f"Time to maturity must be non-negative, got {time_to_maturity}")
        df = np.asarray(self.base_curve.get_discount_factor(t), dtype=float) * np.exp(-self.shift * t)
        return float(df) if np.ndim(time_to_maturity) == 0 else df

    def get_rate(self, time_to_maturity):  # type: ignore[override]
        t = np.asarray(time_to_maturity, dtype=float)
        rate = np.asarray(self.base_curve.get_rate(t), dtype=float) + self.shift
        return float(rate) if np.ndim(time_to_maturity) == 0 else rate

    def parallel_shifted(self, shift: float) -> RateCurve:
        return AnchoredParallelShiftRateCurve(self.base_curve, self.shift + float(shift), self.valuation_date)

    def __repr__(self) -> str:
        return f"AnchoredParallelShiftRateCurve(shift={self.shift:.2%}, base={self.base_curve!r})"


# --- quantark/param/vol/vol_surface.py
class ParallelShiftVolSurface(_LegacyVolSurface):
    """Parallel shift wrapper: ``get_vol = base.get_vol + shift``.

    ``is_smile`` follows the base. The exact total-variance protocol is NOT
    exposed: a term sampler reads the shifted vol through ``get_vol``.
    """

    def __init__(self, base: BlackImpliedVolSurface, shift: float):
        if base is None:
            raise ValidationError("base surface is required")
        self.base = base
        self.shift = float(shift)

    @property
    def is_smile(self) -> bool:  # type: ignore[override]
        return bool(getattr(self.base, "is_smile", False))

    def get_vol(self, strike: float, time_to_maturity: float, spot: float) -> float:
        vol = float(self.base.get_vol(strike, time_to_maturity, spot)) + self.shift
        if vol <= 0.0:
            raise ValidationError(
                f"Shifted volatility must be positive, got {vol} "
                f"(base {vol - self.shift}, shift {self.shift})"
            )
        return vol

    # capabilities: QUAD V2 recursed into the base; continuous-KI unwrapped it for knots; intraday declared
    # the constant-vol law only over a constant base.
    def _model_deterministic_variance(self) -> bool:
        return _deterministic_of(self.base)

    def _model_knots(self) -> Tuple[float, ...]:
        return _knots_of(self.base)

    def _model_total_variance_law(self) -> Optional[CumulativeLaw]:
        if type(self) is not ParallelShiftVolSurface:
            return None
        return _FLAT_LAW if _law_of(self.base) == _FLAT_LAW else None

    def __repr__(self):
        return f"ParallelShiftVolSurface(shift={self.shift:+.4f}, base={self.base!r})"


# --- quantark/param/vol/vol_surface.py
@dataclass
class TermStructureVolSurface(_LegacyVolSurface):
    """
    Term-structure volatility surface (ATM by maturity).

    Provides a time-dependent volatility via total variance interpolation on maturity.
    Strike is ignored (ATM term structure). Replaced by :class:`TermVolSurface` (spec 0.19.0 C2), whose
    defaults are bitwise this class; removed in the vol switch task.

    Attributes:
        times: Increasing maturities (year fractions).
        vols: Implied volatilities for each maturity.
    """

    times: list[float]
    vols: list[float]
    node_roles: Optional[list] = None          # spec WP3.2, store-only
    last_observable_tenor: Optional[float] = None

    def __post_init__(self) -> None:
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

    def get_vol(self, strike: float, time_to_maturity, spot: float):
        """Term vol via total-variance interpolation; scalar or ndarray times.

        Endpoint behavior: at/below the first pillar and at/above the last,
        the pillar VOL is returned flat (matching the scalar code path).
        """
        t = np.asarray(time_to_maturity, dtype=float)
        times = np.asarray(self.times, dtype=float)
        vols = np.asarray(self.vols, dtype=float)
        total_variances = vols * vols * times
        interp_tv = np.interp(t, times, total_variances)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.sqrt(np.maximum(interp_tv, 0.0) / np.where(t > 0.0, t, 1.0))
        out = np.where(t <= times[0], vols[0], out)
        out = np.where(t >= times[-1], vols[-1], out)
        if t.ndim == 0:
            return float(out)
        return out

    def parallel_shifted(self, shift: float) -> "TermStructureVolSurface":
        return TermStructureVolSurface(
            times=list(self.times), vols=[float(v) + shift for v in self.vols]
        )

    def scaled(self, factor: float) -> "TermStructureVolSurface":
        """Node vols multiplied by ``factor`` (exactly the report's native scaling)."""
        return TermStructureVolSurface(times=list(self.times), vols=[float(v) * factor for v in self.vols])

    def adjusted(self, shift: float = 0.0, scale: float = 1.0) -> "TermVolSurface":
        """The same curve as a :class:`TermVolSurface` (bitwise) carrying the adjustment fields."""
        return TermVolSurface(
            times=list(self.times), vols=list(self.vols), node_roles=self.node_roles,
            last_observable_tenor=self.last_observable_tenor,
        ).adjusted(shift=shift, scale=scale)

    def _model_deterministic_variance(self) -> bool:
        if type(self) is TermStructureVolSurface:
            return True
        return getattr(self, "quad_v2_deterministic_variance", False) is True

    def _model_knots(self) -> Tuple[float, ...]:
        return tuple(float(t) for t in self.times)

    def _model_total_variance_law(self) -> Optional[CumulativeLaw]:
        if type(self) is not TermStructureVolSurface:
            return None
        return CumulativeLaw(tuple(float(t) for t in self.times), 1)

    def __repr__(self):
        return "TermStructureVolSurface(points=%d)" % len(self.times)


# --- quantark/asset/equity/report/term_structure.py
@dataclass(frozen=True)
class ReportScaledVolSurface(_LegacyVolSurface):
    base: VolatilitySurface
    scale: float

    def __post_init__(self) -> None:
        validate_positive(float(self.scale), name="scale")

    def get_vol(self, strike: float, time_to_maturity: float, spot: float) -> float:
        base_vol = float(self.base.get_vol(strike, time_to_maturity, spot))
        scaled = base_vol * float(self.scale)
        validate_positive(scaled, name="volatility")
        return scaled


# --- quantark/asset/equity/report/term_structure.py
@dataclass(frozen=True)
class ReportSkewSmileVolSurface(_LegacyVolSurface):
    is_smile: ClassVar[bool] = True

    base: VolatilitySurface
    skew: float = 0.0
    smile: float = 0.0

    def get_vol(self, strike: float, time_to_maturity: float, spot: float) -> float:
        base_vol = float(self.base.get_vol(strike, time_to_maturity, spot))
        moneyness = safe_log(float(strike) / float(spot))
        bumped = base_vol + float(self.skew) * moneyness + float(self.smile) * (
            moneyness * moneyness
        )
        validate_positive(bumped, name="volatility")
        return bumped


# --- quantark/sacva/exposure/curves.py
class ForwardRateCurve(_LegacyRateCurve):
    """Base curve seen from time ``t0`` (year-fraction from the base valuation date).

    ``DF(tau) = DF_base(t0 + tau) / DF_base(t0)``; the zero rate is derived from it. For a
    flat base curve this is numerically identical to the base curve, so wrapping is safe.
    """

    def __init__(self, base_curve: RateCurve, t0: float):
        if base_curve is None:
            raise ValidationError("base_curve is required")
        if not (t0 >= 0) or not math.isfinite(t0):
            raise ValidationError(f"t0 must be finite and >= 0, got {t0}")
        self.base_curve = base_curve
        self.t0 = float(t0)
        self._df0 = float(base_curve.get_discount_factor(self.t0))
        if not (self._df0 > 0):
            raise ValidationError("base discount factor at t0 must be positive")

    def get_discount_factor(self, time_to_maturity: float) -> float:
        if time_to_maturity < 0:
            raise ValidationError(
                f"Time to maturity must be non-negative, got {time_to_maturity}")
        df = float(self.base_curve.get_discount_factor(self.t0 + time_to_maturity))
        return df / self._df0

    def get_rate(self, time_to_maturity: float) -> float:
        # The forward zero rate is z(tau) = -ln(DF(tau))/tau for tau>0; its tau->0 limit is
        # the instantaneous forward f(0,t0) = -d/dT ln P(0,T)|_{t0}, which the base curve
        # does not expose exactly. Repricers query strictly positive tenors, so refuse
        # tau<=0 rather than return a wrong (spot-zero) rate.
        if time_to_maturity <= 0:
            raise ValidationError(
                "ForwardRateCurve.get_rate requires time_to_maturity > 0 (the tau=0 "
                "instantaneous forward is not exactly available from the base curve)")
        return -math.log(self.get_discount_factor(time_to_maturity)) / time_to_maturity

    def __repr__(self):
        return f"ForwardRateCurve(t0={self.t0:g}, base={self.base_curve!r})"


# --- quantark/sacva/sensitivities/shifts.py
class SacvaScaledVolSurface(_LegacyVolSurface):
    """Multiplicative wrapper: ``get_vol = factor · base.get_vol`` (relative vega bump)."""

    def __init__(self, base: VolatilitySurface, factor: float):
        if not (factor > 0):
            raise ValidationError("vol scale factor must be > 0")
        self.base = base
        self.factor = float(factor)

    def get_vol(self, strike: float, time_to_maturity: float, spot: float) -> float:
        return self.factor * self.base.get_vol(strike, time_to_maturity, spot)


# --- quantark/intraday/roll.py
@dataclass(frozen=True)
class ShiftedRateCurve(_LegacyRateCurve):
    """The same curve seen ``shift`` years later: DF'(t) = DF(t + shift) / DF(shift)."""

    inner: RateCurve
    shift: float

    def get_discount_factor(self, time_to_maturity: float) -> float:
        return float(self.inner.get_discount_factor(float(time_to_maturity) + self.shift)) / self._df_shift()

    def get_rate(self, time_to_maturity: float) -> float:
        t = float(time_to_maturity)
        if t <= 0.0:
            return -log(self.get_discount_factor(_INSTANT)) / _INSTANT      # instantaneous forward at the roll date
        return -log(self.get_discount_factor(t)) / t

    def parallel_shifted(self, shift: float) -> "ShiftedRateCurve":
        # zero rates of the inner moved by s: DF'(t) picks up exp(-s t), a parallel shift of this curve too
        return ShiftedRateCurve(self.inner.parallel_shifted(shift), self.shift)

    def _df_shift(self) -> float:
        return float(self.inner.get_discount_factor(self.shift)) if self.shift > 0.0 else 1.0


# --- quantark/intraday/roll.py
@dataclass(frozen=True)
class ShiftedTradingVolSurface(_LegacyVolSurface):
    """A trading-time-quoted surface seen ``delta_u`` of trading time later; total variance preserving."""

    inner: BlackImpliedVolSurface
    delta_u: float
    is_smile: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "is_smile", bool(getattr(self.inner, "is_smile", False)))

    @property
    def quad_v2_deterministic_variance(self) -> bool:
        from quantark.param.vol.vol_surface import FlatVolSurface
        return type(self.inner) in (FlatVolSurface, TermStructureVolSurface) or \
            getattr(self.inner, "quad_v2_deterministic_variance", False) is True

    def _w(self, strike: float, u: float, spot: float) -> float:
        if u <= 0.0:
            return 0.0
        v = float(self.inner.get_vol(strike, u, spot))
        return v * v * u

    def get_vol(self, strike: float, time_to_maturity: float, spot: float) -> float:
        u = float(time_to_maturity)
        if u <= 0.0:
            u = _INSTANT
        forward = self._w(strike, u + self.delta_u, spot) - self._w(strike, self.delta_u, spot)
        if forward < -_CALENDAR_ARBITRAGE_TOL:
            raise NumericalError(f"negative forward variance {forward!r} after the roll: calendar arbitrage in the inner surface")
        return sqrt(max(forward, 0.0) / u)

    def parallel_shifted(self, shift: float) -> "ShiftedTradingVolSurface":
        return ShiftedTradingVolSurface(self.inner.parallel_shifted(shift), self.delta_u)
