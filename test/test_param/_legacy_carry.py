"""Frozen pre-0.19.0 carry classes: the arithmetic references of the carry-family bitwise tests.

Params redesign 0.19.0 (task T5) removed these classes from ``quantark``; the T3 tests pin the new params classes
bitwise against them, so their code is kept here VERBATIM (only the base class -- a local stand-in for the removed
``DividendYield`` / ``BasisYield`` ABCs -- and the import lines differ). Test-only: never placed in a
``PricingEnvironment`` (which accepts params family objects only, D18). T6 decides whether to keep or freeze them.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union  # noqa: F401

import numpy as np

from quantark.param.carry.carry_curve import CarryCurve
from quantark.param.extrapolation import CarryExtrapolation
from quantark.util.exceptions import ValidationError




class DividendYield(ABC):
    """
    Abstract base class for dividend yields.
    
    Dividend yields can be continuous or discrete.
    """
    
    @abstractmethod
    def get_yield(self, time_to_maturity: float) -> float:
        """
        Get dividend yield for given maturity.
        
        Args:
            time_to_maturity: Time to maturity in years
            
        Returns:
            Annualized dividend yield (continuously compounded)
        """
        pass

    def parallel_shifted(self, shift: float) -> "DividendYield":
        """This yield with ``shift`` added at every tenor; the term SHAPE is
        preserved. Subclasses that can express the shift in their own
        parameters override this (a continuous yield stays continuous with the
        legacy floats); the default wraps in ``ParallelShiftDividendYield``.
        """
        return ParallelShiftDividendYield(self, shift)

    def is_identically_zero(self) -> bool:
        """True only when this yield is exactly zero at every tenor, so it means the same thing on any clock.

        A ``BUSINESS_DAYS`` environment accepts such a curve without a quoting declaration. The default is
        False (declare it); a subclass returns True only from an exact ``== 0.0`` test, never a tolerance.
        """
        return False


@dataclass(frozen=True)
class ParallelShiftDividendYield(DividendYield):
    """Parallel shift wrapper: ``get_yield = base.get_yield + shift`` (array-safe)."""

    base: DividendYield
    shift: float

    def get_yield(self, time_to_maturity):
        return self.base.get_yield(time_to_maturity) + float(self.shift)

    def __repr__(self):
        return f"ParallelShiftDividendYield(shift={self.shift:+.4%}, base={self.base!r})"


@dataclass
class ContinuousDividendYield(DividendYield):
    """
    Continuous dividend yield.
    
    Models dividends as a continuous yield, suitable for index options
    or stocks with frequent dividend payments.
    
    Attributes:
        div_yield: Constant annualized dividend yield (continuously compounded)
    """
    div_yield: float
    
    def __post_init__(self):
        """Validate dividend yield (signed carry allowed, symmetric bound)."""
        if not math.isfinite(self.div_yield):
            raise ValidationError(f"Dividend yield must be finite, got {self.div_yield}")
        # Symmetric sanity bound at 100%: catches unit errors (26.89 vs 0.2689)
        # while accepting contractual borrow/lending carry (融券率) that
        # legitimately exceeds 20% on OTC trades. Matches the term-structure
        # class's own magnitude bound.
        if abs(self.div_yield) > 1.0:
            raise ValidationError(
                f"Dividend yield magnitude seems unreasonably high: {self.div_yield}"
            )
    
    def get_yield(self, time_to_maturity: float) -> float:
        """
        Return constant dividend yield.
        
        Args:
            time_to_maturity: Time to maturity (ignored)
            
        Returns:
            Constant dividend yield
        """
        return self.div_yield
    
    def parallel_shifted(self, shift: float) -> "ContinuousDividendYield":
        return ContinuousDividendYield(self.div_yield + shift)

    def is_identically_zero(self) -> bool:
        # exact by contract; a subclass may override the yield, so only this class itself vouches for it
        return type(self) is ContinuousDividendYield and self.div_yield == 0.0

    def __repr__(self):
        return f"ContinuousDividendYield(yield={self.div_yield:.2%})"


@dataclass
class TermStructureDividendYield(DividendYield):
    """
    Term-structure dividend yield (by maturity).

    Provides a time-dependent dividend yield via linear interpolation.
    """

    times: list[float]
    yields: list[float]

    def __post_init__(self) -> None:
        if len(self.times) != len(self.yields):
            raise ValidationError("times and yields must have the same length.")
        if len(self.times) < 2:
            raise ValidationError("times must have at least 2 points.")
        if any(t <= 0 for t in self.times):
            raise ValidationError("times must be positive.")
        if any(self.times[i] >= self.times[i + 1] for i in range(len(self.times) - 1)):
            raise ValidationError("times must be strictly increasing.")
        if any(not math.isfinite(y) for y in self.yields):
            raise ValidationError("dividend yields must be finite.")
        if any(abs(y) > 1.0 for y in self.yields):
            raise ValidationError("dividend yield magnitude must be <= 1.0.")

    def get_yield(self, time_to_maturity):
        """Zero carry to maturity; accepts a scalar or an ndarray of times.

        np.interp clips to the endpoint values, which IS the documented flat
        extrapolation — array and scalar paths are exactly equivalent.
        """
        t = np.asarray(time_to_maturity, dtype=float)
        out = np.interp(t, self.times, self.yields)
        if t.ndim == 0:
            return float(out)
        return out

    def parallel_shifted(self, shift: float) -> "TermStructureDividendYield":
        return TermStructureDividendYield(
            times=list(self.times), yields=[float(y) + shift for y in self.yields]
        )

    def __repr__(self):
        return "TermStructureDividendYield(points=%d)" % len(self.times)


@dataclass
class NoDividend(DividendYield):
    """
    Zero dividend yield.
    
    Convenience class for stocks that pay no dividends.
    """
    
    def get_yield(self, time_to_maturity: float) -> float:
        """
        Return zero dividend yield.
        
        Args:
            time_to_maturity: Time to maturity (ignored)
            
        Returns:
            Zero
        """
        return 0.0

    def is_identically_zero(self) -> bool:
        return True

    def parallel_shifted(self, shift: float) -> "ContinuousDividendYield":
        """The legacy bump of a zero yield: a continuous constant."""
        return ContinuousDividendYield(0.0 + shift)

    def __repr__(self):
        return "NoDividend()"


@dataclass(frozen=True)
class CarryInvariantDividendYield(DividendYield):
    """Dividend yield re-derived so the forward F(0,T) is invariant under a
    discount-curve bump (spec WP3.3 desk convention).

    With cumulative carry B(T) = (r(T) - q(T)) * T held fixed, a rate bump
    Delta_r(T) implies q'(T) = q(T) + Delta_r(T) pointwise, so the drift
    r_fwd - q_fwd (and hence every simulated path) is unchanged and the bump
    is pure discounting.
    """

    base: DividendYield
    base_rate_curve: object      # RateCurve before the bump
    bumped_rate_curve: object    # RateCurve after the bump

    def get_yield(self, time_to_maturity):
        t = time_to_maturity
        base_q = self.base.get_yield(t)
        try:
            return base_q + (
                self.bumped_rate_curve.get_rate(t)
                - self.base_rate_curve.get_rate(t)
            )
        except TypeError:
            # array input: evaluate pointwise (RateCurve API is scalar)
            import numpy as np

            arr = np.asarray(t, dtype=float)
            delta = np.array(
                [
                    self.bumped_rate_curve.get_rate(float(x))
                    - self.base_rate_curve.get_rate(float(x))
                    for x in arr.ravel()
                ]
            ).reshape(arr.shape)
            return base_q + delta



class ForwardCarryCurve:
    def __init__(
        self,
        nodes: List[Tuple[float, float]],
        node_roles=None,
        last_observable_tenor: Optional[float] = None,
        extrapolation=None,
    ):

        if not nodes:
            raise ValidationError("ForwardCarryCurve requires at least one node")
        t = np.array([float(n[0]) for n in nodes])
        b = np.array([float(n[1]) for n in nodes])
        if np.any(t <= 0.0):
            raise ValidationError("node tenors must be positive (B(0)=0 implicit)")
        if t.size > 1 and np.any(np.diff(t) <= 0.0):
            raise ValidationError("node tenors must be strictly increasing")
        if not np.all(np.isfinite(b)):
            raise ValidationError("carry values must be finite")
        self._t = np.concatenate([[0.0], t])
        self._b = np.concatenate([[0.0], b])
        self.node_roles = node_roles
        self.last_observable_tenor = (
            float(last_observable_tenor)
            if last_observable_tenor is not None
            else float(t[-1])
        )
        self.extrapolation = (
            extrapolation
            if extrapolation is not None
            else CarryExtrapolation.FLAT_FORWARD_CARRY
        )
        if self.extrapolation not in (
            CarryExtrapolation.FLAT_FORWARD_CARRY,
            CarryExtrapolation.ZERO_FORWARD_CARRY,
        ):
            raise ValidationError(
                "ForwardCarryCurve implements FLAT_FORWARD_CARRY and ZERO_FORWARD_CARRY "
                f"only, got {self.extrapolation!r}; use quantark.param.CarryCurve"
            )

    @property
    def nodes(self) -> List[Tuple[float, float]]:
        return list(zip(self._t[1:].tolist(), self._b[1:].tolist()))

    def carry(self, T) -> float:

        T = float(T)
        if T < 0.0:
            raise ValidationError(f"T must be >= 0, got {T}")
        if T <= self._t[-1]:
            return float(np.interp(T, self._t, self._b))
        if self.extrapolation is CarryExtrapolation.ZERO_FORWARD_CARRY:
            return float(self._b[-1])
        # FLAT_FORWARD_CARRY: last segment slope continues (continuous at
        # the last node by construction)
        slope = (self._b[-1] - self._b[-2]) / (self._t[-1] - self._t[-2])
        return float(self._b[-1] + slope * (T - self._t[-1]))

    def forward(self, s0: float, T: float) -> float:
        return float(s0) * float(np.exp(self.carry(T)))

    def interval_carry(self, t0: float, t1: float) -> float:
        t0, t1 = float(t0), float(t1)
        if t1 < t0:
            raise ValidationError("t1 must be >= t0")
        if t1 == t0:
            # right forward carry dB/dt+ at t0: slope of the containing segment
            idx = int(np.searchsorted(self._t, t0, side="right"))
            idx = min(max(idx, 1), self._t.size - 1)
            return float(
                (self._b[idx] - self._b[idx - 1])
                / (self._t[idx] - self._t[idx - 1])
            )
        return (self.carry(t1) - self.carry(t0)) / (t1 - t0)

    def to_dividend_yield(self, rate_curve):
        """Dividend-yield adapter with q(T)*T = r(T)*T - B(T) POINTWISE.

        Returns a view over this curve and the rate curve (not a resampled
        TermStructureDividendYield): sampling q at nodes and re-interpolating
        q linearly would distort B(T) between and beyond nodes for non-flat
        carry. The view honors this curve's extrapolation scheme and carries
        its node metadata.
        """
        return _CarryImpliedDividendYield(carry_curve=self, rate_curve=rate_curve)

    def extended_with(self, tail: "ForwardCarryCurve") -> "ForwardCarryCurve":
        """Continue this curve past its last node with ``tail``'s FORWARD carry.

        For every node of ``tail`` beyond this curve's last tenor ``T_n`` a
        node ``B(T_n) + B_tail(T_j) - B_tail(T_n)`` is appended: the level
        stays this curve's, only the calendar-spread slope is borrowed, so
        ``tail``'s own level (e.g. an option surface struck off a different
        spot) never enters.  Beyond ``tail``'s last node the last borrowed
        segment's forward carry continues (FLAT_FORWARD_CARRY).  A ``tail``
        that ends at or before ``T_n`` leaves the curve unchanged.
        ``last_observable_tenor`` stays this curve's: the borrowed nodes are
        not observations of this curve's market.
        """
        t_n = float(self._t[-1])
        b_n = float(self._b[-1])
        base = tail.carry(t_n)
        nodes = list(self.nodes)
        for t_j, b_j in tail.nodes:
            if t_j > t_n:
                nodes.append((float(t_j), b_n + float(b_j) - base))

        return ForwardCarryCurve(
            nodes,
            node_roles=self.node_roles,
            last_observable_tenor=self.last_observable_tenor,
            extrapolation=CarryExtrapolation.FLAT_FORWARD_CARRY,
        )

    @classmethod
    def from_index_futures(cls, futures_curve, rate_curve) -> "ForwardCarryCurve":
        """B(T_i) = (r(T_i) - q_i) * T_i from futures-implied yields."""
        qs = futures_curve.implied_yields(rate_curve)
        nodes = [
            (
                float(quote.maturity),
                (float(rate_curve.get_rate(quote.maturity)) - float(q))
                * float(quote.maturity),
            )
            for quote, q in zip(futures_curve.quotes, qs)
        ]
        return cls(nodes)

    @classmethod
    def from_forward_nodes(cls, s0, nodes) -> "ForwardCarryCurve":
        if float(s0) <= 0.0:
            raise ValidationError("s0 must be positive")
        return cls(
            [(float(T), float(np.log(float(F) / float(s0)))) for T, F in nodes]
        )




class _CarryImpliedDividendYield(DividendYield):
    """DividendYield view: q(T) = (r(T)*T - B(T)) / T pointwise.

    Exact for every T (interpolated, node, and extrapolated regions alike);
    array inputs are supported for the grid samplers. Entries at T <= 0 map
    to 0.0 in ARRAY calls only — grid samplers weight by q(T)*T, so the
    T = 0 entry is mathematically irrelevant; scalar calls at T <= 0 raise.
    """

    def __init__(self, carry_curve: ForwardCarryCurve, rate_curve):
        self._carry = carry_curve
        self._rate = rate_curve
        self.node_roles = carry_curve.node_roles
        self.last_observable_tenor = carry_curve.last_observable_tenor

    def get_yield(self, time_to_maturity):
        t = time_to_maturity
        if np.ndim(t) == 0:
            t = float(t)
            if t <= 0.0:
                raise ValidationError(
                    f"carry-implied yield needs T > 0, got {t}"
                )
            return (
                float(self._rate.get_rate(t)) * t - self._carry.carry(t)
            ) / t
        arr = np.asarray(t, dtype=float)
        out = np.zeros_like(arr)
        pos = arr > 0.0
        for idx in np.flatnonzero(pos):
            ti = float(arr.flat[idx])
            out.flat[idx] = (
                float(self._rate.get_rate(ti)) * ti - self._carry.carry(ti)
            ) / ti
        return out



ArrayLike = Union[float, np.ndarray]

#: Long-end rules under which shifting every node yield by ``s`` is the exact ``q + s`` everywhere (the tail
#: continues a forward or holds a level, both of which move by ``s``); ``ZERO_FORWARD_CARRY`` holds ``B`` and cannot.
_NODE_SHIFT_EXACT_TAILS = frozenset(
    {CarryExtrapolation.FLAT_FORWARD_CARRY, CarryExtrapolation.FLAT_CARRY_YIELD}
)



class CarryImpliedDividendYield(DividendYield):
    """``DividendYield`` view: ``q(T) = (r(T)·T - B(T)) / T`` pointwise.

    Exact for every ``T`` (interpolated, node and extrapolated regions alike).
    Scalar calls at ``T <= 0`` raise ``ValidationError``; in ARRAY calls entries at
    ``T <= 0`` map to ``0.0`` — the grid samplers weight by ``q(T)·T``, so that
    entry is mathematically irrelevant (same convention as the legacy
    ``ForwardCarryCurve`` view).
    """

    def __init__(self, carry_curve: CarryCurve, rate_curve) -> None:
        if not isinstance(carry_curve, CarryCurve):
            raise ValidationError("carry_curve must be a CarryCurve")
        if rate_curve is None:
            raise ValidationError("rate_curve is required")
        self.carry_curve = carry_curve
        self.rate_curve = rate_curve
        self.node_roles = carry_curve.node_roles
        self.last_observable_tenor = carry_curve.last_observable_tenor

    def _rates(self, times: np.ndarray) -> np.ndarray:
        """``r(T)`` for every entry, through the curve's own array path when it has one.

        Only a dispatch failure (a scalar-only ``get_rate`` choking on the array:
        ``TypeError`` / ``ValueError``) falls back to per-element scalar calls;
        any other exception is a genuine error and propagates.
        """
        try:
            out = np.asarray(self.rate_curve.get_rate(times), dtype=float)
        except (TypeError, ValueError):
            out = None
        if out is not None and out.shape == times.shape:
            return out
        return np.array([float(self.rate_curve.get_rate(float(t))) for t in times])

    def get_yield(self, time_to_maturity: ArrayLike) -> ArrayLike:  # type: ignore[override]
        arr = np.asarray(time_to_maturity, dtype=float)
        if arr.ndim == 0:
            t = float(arr)
            if t <= 0.0:
                raise ValidationError(f"carry-implied yield needs T > 0, got {t}")
            r = float(self.rate_curve.get_rate(t))
            return (r * t - float(self.carry_curve.carry(t))) / t
        flat = arr.reshape(-1)
        out = np.zeros_like(flat)
        pos = flat > 0.0
        if np.any(pos):
            tp = flat[pos]
            r = self._rates(tp)
            b = np.asarray(self.carry_curve.carry(tp), dtype=float)
            out[pos] = (r * tp - b) / tp
        return out.reshape(arr.shape)

    def parallel_shifted(self, shift: float) -> DividendYield:
        """``q + shift`` everywhere: a node-shifted view under ``FLAT_FORWARD_CARRY``
        or ``FLAT_CARRY_YIELD`` (exact for the linear-operator schemes), else the
        exact wrapper."""
        if self.carry_curve.extrapolation in _NODE_SHIFT_EXACT_TAILS:
            return CarryImpliedDividendYield(
                self.carry_curve.shifted_yield(shift), self.rate_curve
            )
        return ParallelShiftDividendYield(self, float(shift))

    def __repr__(self) -> str:
        return f"CarryImpliedDividendYield(carry={self.carry_curve!r}, rate={self.rate_curve!r})"



class BasisYield(ABC):
    """
    Abstract base class for annualized basis yield.

    Annualized basis yield represents the normalized difference between
    futures price and spot price:

        b = (F - S) / S / T

    In continuous compounding: F = S * exp(b * T)

    For index futures: b ≈ r - q (risk-free rate minus dividend yield)
    """

    @abstractmethod
    def get_basis_yield(self, time_to_maturity: float) -> float:
        """
        Get annualized basis yield for given maturity.

        Args:
            time_to_maturity: Time to maturity in years

        Returns:
            Annualized basis yield (continuously compounded)
        """
        pass

    def calculate_futures_price(
        self,
        spot: float,
        time_to_maturity: float
    ) -> float:
        """
        Calculate theoretical futures price from spot and basis yield.

        Args:
            spot: Current spot price
            time_to_maturity: Time to maturity in years

        Returns:
            Theoretical futures price: F = S * exp(b * T)
        """
        basis = self.get_basis_yield(time_to_maturity)
        return spot * np.exp(basis * time_to_maturity)

    def implied_from_prices(
        self,
        spot: float,
        futures_price: float,
        time_to_maturity: float
    ) -> float:
        """
        Calculate implied annualized basis yield from observed prices.

        Args:
            spot: Current spot price
            futures_price: Observed futures price
            time_to_maturity: Time to maturity in years

        Returns:
            Implied annualized basis yield

        Raises:
            ValidationError: If prices are invalid or time is zero
        """
        if spot <= 0:
            raise ValidationError(f"Spot price must be positive, got {spot}")
        if futures_price <= 0:
            raise ValidationError(f"Futures price must be positive, got {futures_price}")
        if time_to_maturity <= 0:
            raise ValidationError(
                f"Time to maturity must be positive for basis calculation, got {time_to_maturity}"
            )

        # b = ln(F/S) / T
        return np.log(futures_price / spot) / time_to_maturity

    def is_identically_zero(self) -> bool:
        """True only when this basis yield is exactly zero at every tenor, so it means the same thing on any clock.

        A ``BUSINESS_DAYS`` environment accepts such a curve without a quoting declaration. The default is
        False (declare it); a subclass returns True only from an exact ``== 0.0`` test, never a tolerance.
        """
        return False


@dataclass
class FlatBasisYield(BasisYield):
    """
    Constant annualized basis yield.

    Models basis as a constant yield across all maturities, suitable for
    simple futures pricing where the basis is assumed constant.

    Attributes:
        basis_yield: Constant annualized basis yield (continuously compounded)
    """

    basis_yield: float

    def __post_init__(self):
        """Validate basis yield."""
        if not np.isfinite(self.basis_yield):
            raise ValidationError(f"Basis yield must be finite, got {self.basis_yield}")
        # Basis can be negative (when q > r) or positive (when r > q)
        # Reasonable range check: -50% to +50%
        if abs(self.basis_yield) > 0.50:
            raise ValidationError(
                f"Basis yield seems unreasonably high: {self.basis_yield:.2%}"
            )

    def get_basis_yield(self, time_to_maturity: float) -> float:
        """
        Return constant basis yield.

        Args:
            time_to_maturity: Time to maturity (ignored)

        Returns:
            Constant basis yield
        """
        return self.basis_yield

    def is_identically_zero(self) -> bool:
        # exact by contract; a subclass may override the basis, so only this class itself vouches for it
        return type(self) is FlatBasisYield and self.basis_yield == 0.0

    def __repr__(self):
        return f"FlatBasisYield(basis={self.basis_yield:.4f})"


@dataclass
class TermStructureBasisYield(BasisYield):
    """
    Term-structure basis yield (by maturity).

    Provides a time-dependent basis yield via linear interpolation.
    Useful for modeling futures curves with different maturities.

    Attributes:
        times: List of times (in years) for interpolation nodes
        yields: List of basis yields corresponding to each time
    """

    times: list[float]
    yields: list[float]

    def __post_init__(self) -> None:
        if len(self.times) != len(self.yields):
            raise ValidationError("times and yields must have the same length.")
        if len(self.times) < 2:
            raise ValidationError("times must have at least 2 points.")
        if any(t <= 0 for t in self.times):
            raise ValidationError("times must be positive.")
        if any(self.times[i] >= self.times[i + 1] for i in range(len(self.times) - 1)):
            raise ValidationError("times must be strictly increasing.")
        if any(not np.isfinite(y) for y in self.yields):
            raise ValidationError("basis yields must be finite.")

    def get_basis_yield(self, time_to_maturity: float) -> float:
        """
        Get interpolated basis yield.

        Uses linear interpolation between nodes. Extrapolates flat
        outside the defined range.

        Args:
            time_to_maturity: Time to maturity in years

        Returns:
            Interpolated basis yield
        """
        t = float(time_to_maturity)
        if t <= self.times[0]:
            return float(self.yields[0])
        if t >= self.times[-1]:
            return float(self.yields[-1])
        return float(np.interp(t, self.times, self.yields))

    def __repr__(self):
        return f"TermStructureBasisYield(points={len(self.times)})"


@dataclass
class ZeroBasis(BasisYield):
    """
    Zero basis yield.

    Convenience class representing zero basis, meaning futures price
    equals spot price (F = S). This is rarely realistic but useful
    for testing or when basis is negligible.
    """

    def get_basis_yield(self, time_to_maturity: float) -> float:
        """
        Return zero basis yield.

        Args:
            time_to_maturity: Time to maturity (ignored)

        Returns:
            Zero
        """
        return 0.0

    def is_identically_zero(self) -> bool:
        return True

    def __repr__(self):
        return "ZeroBasis()"


def calculate_basis_from_rate_dividend(
    rate: float,
    dividend_yield: float
) -> float:
    """
    Calculate basis yield from rate and dividend yield.

    In the cost-of-carry model: b = r - q

    Args:
        rate: Risk-free interest rate (continuously compounded)
        dividend_yield: Dividend yield (continuously compounded)

    Returns:
        Annualized basis yield
    """
    return rate - dividend_yield


def calculate_dividend_from_rate_basis(
    rate: float,
    basis_yield: float
) -> float:
    """
    Calculate dividend yield from rate and basis yield.

    Rearranging the cost-of-carry model: q = r - b

    Args:
        rate: Risk-free interest rate (continuously compounded)
        basis_yield: Annualized basis yield

    Returns:
        Dividend yield (continuously compounded)
    """
    return rate - basis_yield


def validate_basis_dividend_consistency(
    rate: float,
    dividend_yield: float,
    basis_yield: float,
    tolerance: float = 1e-4
) -> bool:
    """
    Validate that basis, dividend yield, and rate are consistent.

    Checks if: b ≈ r - q (within tolerance)

    Args:
        rate: Risk-free interest rate
        dividend_yield: Dividend yield
        basis_yield: Annualized basis yield
        tolerance: Allowable deviation from the identity

    Returns:
        True if consistent, False otherwise
    """
    expected_basis = rate - dividend_yield
    return abs(basis_yield - expected_basis) <= tolerance



def _as_array(time_to_maturity):
    return np.asarray(time_to_maturity, dtype=float)


class _DisplacedDividendYield(DividendYield):
    """``q(t) = q_base(t) - L(t)/t`` for a log-forward displacement ``L``."""

    def __init__(self, base: DividendYield):
        self._base = base

    # subclasses implement the displacement
    def _displacement(self, t: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def _limit_at_zero(self) -> float:
        """Finite value of ``-L(t)/t`` as ``t -> 0``; defaults to zero."""
        return 0.0

    def get_yield(self, time_to_maturity):
        t = _as_array(time_to_maturity)
        displacement = self._displacement(t)
        increment = np.zeros_like(t)
        np.divide(-displacement, t, out=increment, where=t > 0.0)
        limit = self._limit_at_zero()
        if limit != 0.0:
            increment = np.where(t > 0.0, increment, limit)
        base = self._base.get_yield(t if t.ndim else float(t))
        out = np.asarray(base, dtype=float) + increment
        if t.ndim == 0:
            return float(out)
        return out

    def parallel_shifted(self, shift: float) -> DividendYield:

        return ParallelShiftDividendYield(self, float(shift))


class TailStressedDividendYield(_DisplacedDividendYield):
    """Extra instantaneous carry yield beyond the last listed tenor."""

    def __init__(self, base: DividendYield, last_tenor: float, rate_shift: float):
        super().__init__(base)
        if not math.isfinite(float(last_tenor)) or float(last_tenor) <= 0.0:
            raise ValidationError("last_tenor must be finite and positive")
        if not math.isfinite(float(rate_shift)):
            raise ValidationError("rate_shift must be finite")
        self.last_tenor = float(last_tenor)
        self.rate_shift = float(rate_shift)

    def _displacement(self, t: np.ndarray) -> np.ndarray:
        return -self.rate_shift * np.maximum(t - self.last_tenor, 0.0)

    def __repr__(self) -> str:
        return (
            f"TailStressedDividendYield(lambda={self.rate_shift:+.4%}, "
            f"T_n={self.last_tenor:.4f})"
        )


class ShapeStressedDividendYield(_DisplacedDividendYield):
    """Log-forward bump inside one interval, vanishing at both anchors."""

    def __init__(
        self, base: DividendYield, start: float, end: float, log_forward_shift: float
    ):
        super().__init__(base)
        start, end = float(start), float(end)
        if not math.isfinite(start) or start < 0.0:
            raise ValidationError("shape interval start must be finite and >= 0")
        if not math.isfinite(end) or end <= start:
            raise ValidationError("shape interval must have positive width")
        if not math.isfinite(float(log_forward_shift)):
            raise ValidationError("log_forward_shift must be finite")
        self.start = start
        self.end = end
        self.log_forward_shift = float(log_forward_shift)

    def _displacement(self, t: np.ndarray) -> np.ndarray:
        u = np.zeros_like(t)
        inside = (t > self.start) & (t < self.end)
        np.divide(
            t - self.start, self.end - self.start, out=u, where=inside
        )
        return np.where(inside, self.log_forward_shift * 4.0 * u * (1.0 - u), 0.0)

    def _limit_at_zero(self) -> float:
        # L(t) = eps * 4u(1-u) with u = t/B near zero, so L(t)/t -> 4 eps / B
        # and the yield increment -L/t tends to -4 eps / B.
        if self.start != 0.0:
            return 0.0
        return -4.0 * self.log_forward_shift / self.end

    def __repr__(self) -> str:
        return (
            f"ShapeStressedDividendYield(eps={self.log_forward_shift:+.4%}, "
            f"[{self.start:.4f}, {self.end:.4f}])"
        )


# ---------------------------------------------------------------------------
# Scenario definitions and results
# ---------------------------------------------------------------------------


_INSTANT = 1.0 / (365.0 * 86400.0)



@dataclass(frozen=True)
class ShiftedDividendYield(DividendYield):
    """Cumulative-carry preserving: q'(t) t = q(t + shift)(t + shift) - q(shift) shift."""

    inner: DividendYield
    shift: float

    def get_yield(self, time_to_maturity: float) -> float:
        t = float(time_to_maturity)
        if t <= 0.0:
            t = _INSTANT
        return (self._carry(t + self.shift) - self._carry(self.shift)) / t

    def parallel_shifted(self, shift: float) -> "ShiftedDividendYield":
        return ShiftedDividendYield(self.inner.parallel_shifted(shift), self.shift)

    def _carry(self, t: float) -> float:
        return float(self.inner.get_yield(t)) * t if t > 0.0 else 0.0



@dataclass(frozen=True)
class SignedDividendYield:
    """
    Pricing-environment compatible dividend/carry yield adapter.

    The OTC backtest derives a non-negative implied ``q`` by default. This
    adapter only enforces finiteness so callers can still run explicit signed
    sensitivity scenarios when needed.
    """

    div_yield: float

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.div_yield)):
            raise ValidationError(f"div_yield must be finite, got {self.div_yield}")

    def get_yield(self, time_to_maturity: float) -> float:
        return float(self.div_yield)




@dataclass(frozen=True)
class ClockSignedDividendYield(DividendYield):
    """The replay's flat signed dividend/carry yield as a library ``DividendYield`` (run 7 D3).

    Used on the business-day clock path (``AutocallableEngineConfig.trading_clock``) wherever replay builds a flat
    dividend for an environment: being a ``DividendYield``, the environment can wrap it onto its trading clock under
    the ``CALENDAR_YEAR`` declaration (``SignedDividendYield`` cannot be wrapped). Finiteness is the only check -- no
    library sanity bound, since the implied carry grows near the hedge contract's expiry. The calendar-day path keeps
    ``SignedDividendYield`` (bitwise).
    """

    div_yield: float

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.div_yield)):
            raise ValidationError(f"div_yield must be finite, got {self.div_yield}")

    def get_yield(self, time_to_maturity: float) -> float:
        return float(self.div_yield)

    def parallel_shifted(self, shift: float) -> "ClockSignedDividendYield":
        return ClockSignedDividendYield(float(self.div_yield) + float(shift))

    def is_identically_zero(self) -> bool:
        return float(self.div_yield) == 0.0




def _check_carry_bound(q: float) -> float:
    """Enforce the signed-carry policy bound |q| <= 1.0 on bumped outputs.

    Matches the TermStructureDividendYield node bound so a valid base plus a
    valid bump cannot produce a yield outside the library-wide sanity range.
    """
    if not math.isfinite(q) or abs(q) > 1.0:
        raise ValidationError(
            f"bumped dividend yield magnitude must be <= 1.0, got {q}"
        )
    return q


@dataclass(frozen=True)
class ReportShiftedDividendYield(ParallelShiftDividendYield):
    """The report's parallel yield shift: the ``ParallelShiftDividendYield``
    primitive plus the signed-carry policy bound |q| <= 1 on the output (and
    on the shift itself). Signed: no zero floor (b410a30f)."""

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.shift)) or abs(float(self.shift)) > 1.0:
            raise ValidationError(
                f"shift must be finite with magnitude <= 1.0, got {self.shift}"
            )

    def get_yield(self, time_to_maturity: float) -> float:
        return _check_carry_bound(float(super().get_yield(time_to_maturity)))

    def __repr__(self) -> str:
        return f"ShiftedDividendYield(shift={self.shift:+.4%}, base={self.base!r})"


def bump_term_yield_node(
    term_div: TermStructureDividendYield, node_index: int, bump: float
) -> TermStructureDividendYield:
    """Return a copy of a term dividend curve with one node bumped."""
    if not 0 <= node_index < len(term_div.times):
        raise ValidationError(
            f"node_index {node_index} out of range for {len(term_div.times)} nodes"
        )
    yields = [float(y) for y in term_div.yields]
    yields[node_index] += float(bump)
    return TermStructureDividendYield(times=list(term_div.times), yields=yields)


def futures_dividend_curve(futures_curve, rate_curve) -> TermStructureDividendYield:
    """The pre-0.19.0 ``IndexFuturesCurve.to_dividend_yield_curve``: q frozen at build, linear in nodal q."""
    return TermStructureDividendYield(
        times=[q.maturity for q in futures_curve.quotes],
        yields=futures_curve.implied_yields(rate_curve),
    )


def carry_curve_view(carry_curve: CarryCurve, rate_curve):
    """The pre-0.19.0 ``CarryCurve.to_dividend_yield`` bridge (anchor check; ``q_shift`` wraps the view)."""
    other = getattr(rate_curve, "valuation_date", None)
    if carry_curve.valuation_date is not None and other is not None and other != carry_curve.valuation_date:
        raise ValidationError(
            f"carry curve anchored at {carry_curve.valuation_date:%Y-%m-%d} but the rate curve at "
            f"{other:%Y-%m-%d}: one clock per run"
        )
    if carry_curve.q_shift == 0.0:
        return CarryImpliedDividendYield(carry_curve, rate_curve)
    bare = carry_curve._with_q_shift(0.0)
    return ParallelShiftDividendYield(CarryImpliedDividendYield(bare, rate_curve), carry_curve.q_shift)
