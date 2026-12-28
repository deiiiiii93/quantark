"""Dividend-input carry objects (spec 0.19.0 C4; amendments A1, A3, A4, A7, A9-A11).

``FlatDividendYield`` replaces the 0.18 continuous dividend class / the 0.18 zero-dividend class; ``DividendCurve`` replaces
the 0.18 term dividend class. Both store ``q`` and ignore the rate for their dividend view; a rate bump holds
the dividend. Their default constructions reproduce the removed classes bitwise.

``DividendCurve`` menu, read in DIVIDEND space (level ``q(T)``, cumulative ``C(T) = q(T) T``):

* ``interpolation`` -- every ``CurveInterpolation`` except ``MONOTONE_CONVEX`` (its positivity step assumes
  positive forwards; a forward dividend is signed). ``LINEAR_ZERO`` is linear in ``q`` (``np.interp``, the
  legacy class's arithmetic), flat ``q_1`` below the first pillar; ``LOG_LINEAR_DF`` is linear in ``C``
  through ``C(0) = 0`` (piecewise-constant forward dividend); ``CUBIC_ZERO`` / ``LOG_CUBIC_DF`` are the natural
  splines in ``q`` / ``C`` of the shared ``TermInterpolator``.
* ``extrapolation`` beyond the last pillar ``T_n`` -- ``FLAT_CARRY_YIELD`` holds ``q = q_n`` (today's
  default); ``FLAT_FORWARD_CARRY`` continues the last discrete forward dividend
  ``C(T) = C_n + f_n (T - T_n)``; ``ZERO_FORWARD_CARRY`` holds ``C = C_n`` (zero forward dividend,
  ``q(T) = C_n / T``).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np

from quantark.param.capabilities import CumulativeLaw
from quantark.param.carry.base import (
    ArrayLike,
    Carry,
    CarryInput,
    bucket_increment,
    check_bucket,
    check_knot_insertion,
    finite,
    flat_bucket_pillars,
    new_knots,
    pillar_index,
    require_cumulative_linear,
)
from quantark.param.curve.interpolation import CurveInterpolation, TermInterpolator, long_end_rule
from quantark.param.extrapolation import CarryExtrapolation
from quantark.util.exceptions import ValidationError

_FLAT_LAW = CumulativeLaw((), 1)


@dataclass(frozen=True)
class FlatDividendYield(Carry):
    """Constant continuously compounded dividend yield (dividend input).

    Args:
        div_yield: the yield ``q``; signed (borrow / lending carry is allowed).
        bound: symmetric sanity bound ``|q| <= bound`` (default ``1.0``, the removed
            the 0.18 continuous dividend class's unit-error guard). ``None`` checks finiteness only -- for the implied
            carry of a hedge contract near its expiry (replay / simulation pass ``bound=None``, A7).
        q_shift: post-interpolation shift (A1), identity by default.

    Frozen (market data is immutable): level edits go through ``with_node_values`` / ``parallel_shifted``.
    The bound is checked at construction.
    """

    div_yield: float
    bound: Optional[float] = 1.0
    q_shift: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.div_yield):
            raise ValidationError(f"Dividend yield must be finite, got {self.div_yield}")
        if self.bound is not None:
            b = float(self.bound)
            if not math.isfinite(b) or b <= 0.0:
                raise ValidationError(f"bound must be finite and > 0 (or None), got {self.bound}")
            if abs(self.div_yield) > b:
                raise ValidationError(
                    f"Dividend yield magnitude seems unreasonably high: {self.div_yield}"
                )
        finite(self.q_shift, "q_shift")

    @property
    def input_kind(self) -> CarryInput:
        return CarryInput.DIVIDEND

    def _dividend_view(self, time_to_maturity, rate_curve) -> ArrayLike:
        # scalar: the stored float itself (exactly 0.18 continuous dividend class's reader); array: the same value per entry
        if np.ndim(time_to_maturity) == 0:
            return self.div_yield
        return np.full(np.shape(time_to_maturity), float(self.div_yield))

    def is_identically_zero(self) -> bool:
        # exact by contract; a subclass may override the yield, so only this class itself vouches for it
        return type(self) is FlatDividendYield and self.div_yield == 0.0 and self.q_shift == 0.0

    # ----------------------------------------------------------------- operations

    def parallel_shifted(self, shift: float) -> "FlatDividendYield":
        """``FlatDividendYield(q + shift)`` (the legacy floats of the 0.18 continuous dividend class / the 0.18 zero-dividend class);
        with a non-zero ``q_shift`` (the former wrapper) the shift accumulates in it, as the wrapper chain did."""
        if self.q_shift != 0.0:
            return self.adjusted(shift)
        return FlatDividendYield(self.div_yield + shift, bound=self.bound, q_shift=self.q_shift)

    def pillar_bumped(self, tenor: float, bump: float):
        raise ValidationError(
            "a flat dividend yield has no pillars: convert it with with_knots(tenors) first (spec D10)"
        )

    @property
    def node_values(self) -> Tuple[float, ...]:
        """The one stored level (before ``q_shift``): a flat yield is a one-node curve (spec A11)."""
        return (float(self.div_yield),)

    def with_node_values(self, values: Sequence[float]) -> "FlatDividendYield":
        """The same yield at a new stored level (exactly one value); ``bound`` and ``q_shift`` kept (spec A11)."""
        vals = [float(v) for v in values]
        if len(vals) != 1:
            raise ValidationError(f"a flat dividend yield has one node; with_node_values got {len(vals)} values")
        return dataclasses.replace(self, div_yield=vals[0])

    def flattened(self, tenor: float, rate_curve=None) -> "FlatDividendYield":
        """Itself without a ``q_shift``; else the same yield with the shift folded into the level (its own
        ``bound`` kept)."""
        if self.q_shift == 0.0:
            return self
        return dataclasses.replace(self, div_yield=float(self.dividend_yield(tenor, rate_curve)), q_shift=0.0)

    def describe(self):
        """The constant as a float (no ``q_shift``); else the object."""
        if self.q_shift == 0.0:
            return float(self.div_yield)
        return self

    def with_knots(
        self,
        tenors: Sequence[float],
        interpolation: CurveInterpolation = CurveInterpolation.LINEAR_ZERO,
        extrapolation: CarryExtrapolation = CarryExtrapolation.FLAT_CARRY_YIELD,
    ) -> "DividendCurve":
        """A ``DividendCurve`` with every pillar at ``q`` (spec D10 / A10), ``q_shift`` kept; needs at least two
        tenors and ``|q| <= 1``.

        The default scheme (``LINEAR_ZERO`` + ``FLAT_CARRY_YIELD``) is bitwise flat (``np.interp`` of a constant
        returns it exactly at every time): the pillar form of bucketed rho-q. ``LOG_LINEAR_DF`` +
        ``FLAT_FORWARD_CARRY`` is the cumulative-linear form a forward-bucket bump needs (A9; equal to ``q`` up to
        rounding) -- the representation :meth:`forward_bucket_bumped` converts to.
        """
        from quantark.param.carry.base import validated_tenors

        times = validated_tenors(tenors)
        return DividendCurve(times, [float(self.div_yield)] * len(times), interpolation=interpolation,
                             extrapolation=extrapolation, q_shift=self.q_shift)

    def forward_bucket_bumped(self, start: float, end: float, bump: float,
                              horizon: Optional[float] = None) -> "DividendCurve":
        """Forward dividend raised by ``bump`` on ``(start, end]`` (A9).

        Converts to a ``DividendCurve(LOG_LINEAR_DF, FLAT_FORWARD_CARRY)`` at ``q`` with pillars at the bucket
        ends and ``horizon`` (the product maturity), then bumps. Exact on ``[0, last pillar]``; beyond it the
        last forward continues (which is the bumped one when the bucket ends last). ``start = 0`` without a
        ``horizon`` leaves one pillar and raises.
        """
        start, end, bump = check_bucket(start, end, bump)
        pillars = flat_bucket_pillars(start, end, horizon, minimum=2)
        curve = self.with_knots(pillars, CurveInterpolation.LOG_LINEAR_DF, CarryExtrapolation.FLAT_FORWARD_CARRY)
        return curve.forward_bucket_bumped(start, end, bump)

    # ----------------------------------------------------------------- capabilities

    def dividend_law(self, rate_curve) -> Optional[CumulativeLaw]:
        """``q T`` is linear: ``((), 1)`` (this exact class; ``q_shift`` adds a linear term)."""
        return _FLAT_LAW if type(self) is FlatDividendYield else None

    def __repr__(self) -> str:
        extra = "" if self.bound == 1.0 else f", bound={self.bound!r}"
        if self.q_shift != 0.0:
            extra += f", q_shift={self.q_shift!r}"
        return f"FlatDividendYield(yield={self.div_yield:.2%}{extra})"


@dataclass(frozen=True)
class DividendCurve(Carry):
    """Term dividend yield on pillars ``(times[i], yields[i])`` (dividend input); menu in the module docstring.

    Defaults (``LINEAR_ZERO`` + ``FLAT_CARRY_YIELD``) are the removed 0.18 term dividend class: the
    same validation (>= 2 points, times > 0 strictly increasing, finite yields, ``|q| <= 1``) and the same
    ``np.interp`` arithmetic for scalar and array times.
    """

    times: list
    yields: list
    interpolation: CurveInterpolation = CurveInterpolation.LINEAR_ZERO
    extrapolation: CarryExtrapolation = CarryExtrapolation.FLAT_CARRY_YIELD
    node_roles: Optional[tuple] = None
    last_observable_tenor: Optional[float] = None
    q_shift: float = 0.0
    #: symmetric sanity bound on the pillar yields, as ``FlatDividendYield.bound``; ``None`` for a scenario of a market
    #: curve, whose bump may pass it
    bound: Optional[float] = field(default=1.0, repr=False, compare=False)
    _kernel: Optional[TermInterpolator] = field(default=None, init=False, repr=False, compare=False)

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
        if self.bound is not None and any(abs(y) > self.bound for y in self.yields):
            raise ValidationError(f"dividend yield magnitude must be <= {float(self.bound)}.")
        if not isinstance(self.interpolation, CurveInterpolation):
            raise ValidationError(f"interpolation must be a CurveInterpolation, got {self.interpolation!r}")
        if self.interpolation is CurveInterpolation.MONOTONE_CONVEX:
            raise ValidationError(
                "monotone_convex is not defined for dividend curves: its positivity step assumes positive "
                "forwards, and a forward dividend is signed"
            )
        if not isinstance(self.extrapolation, CarryExtrapolation):
            raise ValidationError(f"extrapolation must be a CarryExtrapolation, got {self.extrapolation!r}")
        finite(self.q_shift, "q_shift")
        if not self._legacy_everywhere:
            object.__setattr__(self, "_kernel", TermInterpolator(
                self.times, self.yields, self.interpolation, long_end_rule(self.extrapolation)))

    @property
    def _legacy_everywhere(self) -> bool:
        return (self.interpolation is CurveInterpolation.LINEAR_ZERO
                and self.extrapolation is CarryExtrapolation.FLAT_CARRY_YIELD)

    @property
    def input_kind(self) -> CarryInput:
        return CarryInput.DIVIDEND

    # ----------------------------------------------------------------- evaluation

    def _dividend_view(self, time_to_maturity, rate_curve) -> ArrayLike:
        t = np.asarray(time_to_maturity, dtype=float)
        if self._legacy_everywhere:
            out = np.interp(t, self.times, self.yields)  # np.interp clips: the flat-q long end
            return float(out) if t.ndim == 0 else out
        kernel = self._kernel
        assert kernel is not None
        if self.interpolation is CurveInterpolation.LINEAR_ZERO:
            # the legacy np.interp port up to the last pillar, the kernel's long end beyond it
            flat = t.reshape(-1)
            out = np.interp(flat, self.times, self.yields)
            beyond = flat > float(self.times[-1])
            if np.any(beyond):
                out[beyond] = np.asarray(kernel.level(flat[beyond]), dtype=float).reshape(-1)
            return float(out[0]) if t.ndim == 0 else out.reshape(t.shape)
        return kernel.level(time_to_maturity)

    def _q(self, t: float) -> float:
        """The dividend view before ``q_shift`` at one time."""
        return float(self._dividend_view(float(t), None))

    # ----------------------------------------------------------------- operations

    def parallel_shifted(self, shift: float) -> "DividendCurve":
        """Every pillar yield moved by ``shift`` (the removed class's node shift; menu and metadata kept); with a
        non-zero ``q_shift`` (the former wrapper) the shift accumulates in it, as the wrapper chain did."""
        if self.q_shift != 0.0:
            return self.adjusted(shift)
        return dataclasses.replace(self, times=list(self.times), yields=[float(y) + shift for y in self.yields])

    @property
    def node_values(self) -> Tuple[float, ...]:
        """The pillar yields (before ``q_shift``)."""
        return tuple(float(y) for y in self.yields)

    def describe(self):
        """The default menu without ``q_shift``: ``(times, yields)`` (the 0.18 term dividend summary); else the
        object."""
        if (self.q_shift == 0.0 and self.interpolation is CurveInterpolation.LINEAR_ZERO
                and self.extrapolation is CarryExtrapolation.FLAT_CARRY_YIELD):
            return (tuple(float(t) for t in self.times), tuple(float(y) for y in self.yields))
        return self

    def with_node_values(self, values: Sequence[float]) -> "DividendCurve":
        """The same pillars with new yields (menu, metadata and ``q_shift`` kept)."""
        vals = [float(v) for v in values]
        if len(vals) != len(self.times):
            raise ValidationError(f"with_node_values needs {len(self.times)} values, got {len(vals)}")
        return dataclasses.replace(self, times=list(self.times), yields=vals)

    def with_pillar_inserted(self, tenor: float, value: float) -> "DividendCurve":
        """A new pillar ``(tenor, value)``; an existing tenor raises. ``node_roles`` are dropped."""
        t = float(tenor)
        if np.any(np.isclose(np.asarray(self.times, dtype=float), t, rtol=0.0, atol=1e-12)):
            raise ValidationError(f"{tenor} is already a pillar of the dividend curve (pillars: {list(self.times)})")
        pairs = sorted(list(zip([float(x) for x in self.times], [float(y) for y in self.yields])) + [(t, float(value))])
        return dataclasses.replace(self, times=[p[0] for p in pairs], yields=[p[1] for p in pairs], node_roles=None)

    def pillar_bumped(self, tenor: float, bump: float) -> "DividendCurve":
        """The yield at the pillar ``tenor`` (atol 1e-12) moved by ``bump`` -- exactly today's
        ``bump_term_yield_node``; anything but a pillar raises."""
        i = pillar_index(self.times, tenor, "dividend curve")
        yields = [float(y) for y in self.yields]
        yields[i] += float(bump)
        return dataclasses.replace(self, times=list(self.times), yields=yields)

    def with_knots(self, tenors: Sequence[float]) -> "DividendCurve":
        """The same curve re-expressed with extra pillars at ``tenors`` (values read from the curve).

        Curve-preserving for ``LINEAR_ZERO`` and ``LOG_LINEAR_DF`` (the refusals in
        ``check_knot_insertion``); cubic schemes raise. Tenors that already are pillars add nothing; with
        nothing to add the curve itself is returned. ``node_roles`` are dropped on insertion.
        """
        added = new_knots(self.times, tenors)
        if not added:
            return self
        check_knot_insertion(self.interpolation, self.extrapolation, added, list(self.times), "dividend curve")
        pairs = sorted(list(zip([float(x) for x in self.times], [float(y) for y in self.yields]))
                       + [(t, self._q(t)) for t in added])
        return dataclasses.replace(self, times=[p[0] for p in pairs], yields=[p[1] for p in pairs], node_roles=None)

    def forward_bucket_bumped(self, start: float, end: float, bump: float) -> "DividendCurve":
        """Forward dividend raised by ``bump`` on ``(start, end]`` (A9 / D11).

        ``LOG_LINEAR_DF`` only (linear in ``C = q T``); every other scheme raises naming it. Knots go in at
        ``start`` (if > 0) and ``end``; each pillar's cumulative gains ``bump * (min(T_i, end) - start)^+``.
        Exact on ``[0, last pillar]`` (forwards outside the bucket unchanged up to rounding); beyond the last
        pillar the curve's own long-end rule applies to the bumped curve.
        """
        start, end, bump = check_bucket(start, end, bump)
        require_cumulative_linear(self.interpolation, "dividend curve")
        knotted = self.with_knots([t for t in (start, end) if t > 0.0])
        yields = []
        for t, q in zip(knotted.times, knotted.yields):
            t, q = float(t), float(q)
            inc = bucket_increment(t, start, end, bump)
            yields.append(q if inc == 0.0 else (q * t + inc) / t)
        return dataclasses.replace(knotted, times=list(knotted.times), yields=yields)

    # ----------------------------------------------------------------- capabilities

    def knots(self) -> Tuple[float, ...]:
        """The pillar times."""
        return tuple(float(t) for t in self.times)

    def dividend_law(self, rate_curve) -> Optional[CumulativeLaw]:
        """The declared law of ``C(T) = q(T) T`` at the pillar times (this exact class only, A3).

        * The default (``LINEAR_ZERO`` + ``FLAT_CARRY_YIELD``): ``q`` linear between pillars and flat outside, so
          ``q T`` is quadratic -- ``(times, 2)``, intraday's law of the removed class.
        * ``LOG_LINEAR_DF`` under every long-end rule: ``C`` is the chord through ``(0, 0)`` and the pillars
          (piecewise-constant forward dividend); beyond the last pillar ``FLAT_FORWARD_CARRY`` continues the last
          forward, ``FLAT_CARRY_YIELD`` holds ``C = q_n T`` and ``ZERO_FORWARD_CARRY`` holds ``C = C_n`` -- linear
          each -- so ``(times, 1)``. This is the form a forward-bucket rho-q bump prices both legs on
          (``FlatDividendYield.with_knots(..., LOG_LINEAR_DF, FLAT_FORWARD_CARRY)``, ``forward_bucket_bumped``).
        * ``q_shift`` adds ``q_shift * T``: same knots, same degree.
        * Every other configuration -> ``None``: ``LINEAR_ZERO`` with a non-default tail is exactly degree 2 but not
          declared (only intraday reads degree 2); the splines are degree 3 (``LOG_CUBIC_DF``) / 4 (``CUBIC_ZERO``)
          between pillars, beyond what any consumer admits.
        """
        if type(self) is not DividendCurve:
            return None
        if self._legacy_everywhere:
            return CumulativeLaw(self.knots(), 2)
        if self.interpolation is CurveInterpolation.LOG_LINEAR_DF:
            return CumulativeLaw(self.knots(), 1)
        return None

    def __repr__(self) -> str:
        cfg = "" if self._legacy_everywhere else f", {self.interpolation.value}, {self.extrapolation.value}"
        shift = f", q_shift={self.q_shift!r}" if self.q_shift != 0.0 else ""
        return f"DividendCurve(points={len(self.times)}{cfg}{shift})"


def is_flat_dividend_yield(div) -> bool:
    """True for a ``FlatDividendYield`` (with or without ``q_shift``): a one-node dividend-input object whose level
    the risk stack's flat stresses, scenarios and solvers edit (``node_values`` / ``with_node_values`` /
    ``flattened``). ``None`` is not one. Consumers ask this instead of testing the class (spec A15)."""
    return isinstance(div, FlatDividendYield)


def futures_quote_carry(*, spot: float, maturity: float, price: float, rate_curve,
                        bound: Optional[float] = 1.0) -> Carry:
    """The carry of ONE futures quote: the flat dividend yield ``q = r(T) - ln(F / S) / T`` at the quote's maturity
    ``T`` under ``rate_curve``, held as ``.carry_invariant(rate_curve, futures_built=True)`` -- the one-node limit of
    the futures builders (``IndexFuturesCurve.to_dividend_yield_curve`` / ``CarryCurve.from_index_futures``).

    Under ``rate_curve`` its dividend view is that flat q (bitwise ``q + 0.0``); under any other rate the forward
    is held (owner ruling 10). ``bound`` is ``FlatDividendYield``'s (``|q| <= 1``; ``None`` for a scenario).
    """
    q = float(rate_curve.get_rate(maturity)) - math.log(price / float(spot)) / maturity
    return FlatDividendYield(q, bound=bound).carry_invariant(rate_curve, futures_built=True)
