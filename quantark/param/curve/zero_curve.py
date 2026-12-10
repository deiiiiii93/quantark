"""Zero curve with configurable interpolation and long-end extrapolation.

Spec: ``.ship/2026-11-05-curve-construction/spec.md`` §Contracts ``zero_curve.py``; 0.19.0 params redesign
C1 / C3 / C6 and amendments A1, A3, A4, A10–A13.

``ZeroCurve`` is a :class:`~quantark.param.rrf.rate_curve.RateCurve` built from
``(T, z)`` pillars (continuously compounded zero rates on the ACT/365F axis),
one :class:`CurveInterpolation` scheme and one
:class:`~quantark.param.extrapolation.RateExtrapolation` long-end rule. It is
the output type of the bootstrappers and plugs into
``PricingEnvironment.rate_curve`` unchanged. The curve is immutable: edits go
through :meth:`with_pillars`, :meth:`parallel_shifted`, :meth:`adjusted` and the
pillar operations, which return new curves with the same configuration and metadata.

Legacy configurations (D17 / A4). With ``extrapolation=FLAT_ZERO_RATE`` and
``LINEAR_ZERO`` / ``LOG_LINEAR_DF`` / ``CUBIC_ZERO`` the curve is the removed 0.18
linear / log-linear / cubic-spline rate curve classes, computed by a private exact port of
their scalar arithmetic (bitwise), and a ``T = 0`` pillar is accepted (A12). Array times are
evaluated element-wise through that scalar port. Migration (CHANGELOG 0.19.0 C5): the linear
class is ``ZeroCurve(p, LINEAR_ZERO, FLAT_ZERO_RATE)``, the log-linear one ``LOG_LINEAR_DF`` and
the cubic-spline one ``CUBIC_ZERO``, each with ``FLAT_ZERO_RATE``.
"""
from __future__ import annotations

import bisect
import copy
import math
from datetime import datetime
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from quantark.param.capabilities import CumulativeLaw
from quantark.param.curve.interpolation import (
    CurveInterpolation,
    TermInterpolator,
    long_end_rule,
)
from quantark.param.extrapolation import RateExtrapolation
from quantark.param.rrf.key_rate import _PILLAR_MATCH_ATOL, key_rate_bumped_zero_curve
from quantark.param.rrf.rate_curve import (
    RateCurve,
    plain_shift_df,
    plain_shift_rate,
    validated_knot_tenors,
)
from quantark.util.exceptions import ValidationError

ArrayLike = Union[float, np.ndarray]

#: Schemes that, with ``FLAT_ZERO_RATE``, are the removed legacy rate curves (exact port, T = 0 accepted).
_LEGACY_SCHEMES = (
    CurveInterpolation.LINEAR_ZERO,
    CurveInterpolation.LOG_LINEAR_DF,
    CurveInterpolation.CUBIC_ZERO,
)
#: Schemes for which inserting a knot at the curve's own value leaves the curve unchanged (A10).
_KNOT_PRESERVING_SCHEMES = (CurveInterpolation.LINEAR_ZERO, CurveInterpolation.LOG_LINEAR_DF)


def _is_legacy_config(interpolation: CurveInterpolation, extrapolation: RateExtrapolation) -> bool:
    return extrapolation is RateExtrapolation.FLAT_ZERO_RATE and interpolation in _LEGACY_SCHEMES


class _LegacyRateKernel:
    """Exact port of the scalar arithmetic of the removed 0.18.1 linear / log-linear / cubic-spline rate
    curve classes (``quantark.param.rrf.rate_curve``). Do not "tidy" the expressions: every operation and its
    order is what makes ``ZeroCurve`` bitwise to them."""

    def __init__(self, pillars: List[Tuple[float, float]], interpolation: CurveInterpolation) -> None:
        self.pillars = list(pillars)  # sorted by time
        self.interpolation = interpolation
        self._times = [p[0] for p in self.pillars]
        if interpolation is CurveInterpolation.CUBIC_ZERO:
            self._compute_spline_coefficients()

    # ----------------------------------------------------------------- pillar bracketing (0.18.1 base class)

    def _find_bracketing_pillars(self, time: float) -> Tuple[int, int]:
        if time <= self.pillars[0][0]:
            return (0, 0)  # Flat extrapolation on left

        if time >= self.pillars[-1][0]:
            return (len(self.pillars)-1, len(self.pillars)-1)  # Flat extrapolation on right

        left = 0
        right = len(self.pillars) - 1

        while right - left > 1:
            mid = (left + right) // 2
            if self.pillars[mid][0] <= time:
                left = mid
            else:
                right = mid

        return (left, right)

    # ----------------------------------------------------------------- natural cubic spline (0.18.1)

    def _compute_spline_coefficients(self) -> None:
        n = len(self.pillars)

        if n < 2:
            self.coefficients = [(self.pillars[0][1], 0, 0, 0)]
            return

        times = [p[0] for p in self.pillars]
        rates = [p[1] for p in self.pillars]

        h = [times[i+1] - times[i] for i in range(n-1)]

        alpha = [0] * n
        for i in range(1, n-1):
            alpha[i] = (3.0/h[i]) * (rates[i+1] - rates[i]) - (3.0/h[i-1]) * (rates[i] - rates[i-1])

        l = [1.0] * n  # noqa: E741 - the legacy name
        mu = [0.0] * n
        z = [0.0] * n

        for i in range(1, n-1):
            l[i] = 2.0 * (times[i+1] - times[i-1]) - h[i-1] * mu[i-1]
            mu[i] = h[i] / l[i]
            z[i] = (alpha[i] - h[i-1] * z[i-1]) / l[i]

        c = [0.0] * n
        b = [0.0] * (n-1)
        d = [0.0] * (n-1)

        for j in range(n-2, -1, -1):
            c[j] = z[j] - mu[j] * c[j+1]
            b[j] = (rates[j+1] - rates[j]) / h[j] - h[j] * (c[j+1] + 2.0*c[j]) / 3.0
            d[j] = (c[j+1] - c[j]) / (3.0 * h[j])

        self.coefficients = []
        for i in range(n-1):
            self.coefficients.append((rates[i], b[i], c[i], d[i]))

    # ----------------------------------------------------------------- rates and discount factors

    def rate(self, time_to_maturity: float) -> float:
        scheme = self.interpolation
        if scheme is CurveInterpolation.LOG_LINEAR_DF:
            if time_to_maturity <= 0:
                if len(self.pillars) > 0:
                    return self.pillars[0][1]
                return 0.0

            df = self.df(time_to_maturity)
            return -math.log(df) / time_to_maturity

        if time_to_maturity < 0:
            raise ValidationError(f"Time to maturity must be non-negative, got {time_to_maturity}")

        left_idx, right_idx = self._find_bracketing_pillars(time_to_maturity)

        if left_idx == right_idx:
            return self.pillars[left_idx][1]

        if scheme is CurveInterpolation.LINEAR_ZERO:
            t1, r1 = self.pillars[left_idx]
            t2, r2 = self.pillars[right_idx]

            weight = (time_to_maturity - t1) / (t2 - t1)
            rate = r1 + weight * (r2 - r1)

            return rate

        a, b, c, d = self.coefficients[left_idx]
        t0 = self.pillars[left_idx][0]
        dt = time_to_maturity - t0

        rate = a + b*dt + c*dt*dt + d*dt*dt*dt

        return rate

    def df(self, time_to_maturity: float) -> float:
        if self.interpolation is not CurveInterpolation.LOG_LINEAR_DF:
            rate = self.rate(time_to_maturity)
            return math.exp(-rate * time_to_maturity)

        if time_to_maturity < 0:
            raise ValidationError(f"Time to maturity must be non-negative, got {time_to_maturity}")

        if time_to_maturity == 0:
            return 1.0

        left_idx, right_idx = self._find_bracketing_pillars(time_to_maturity)

        t1, r1 = self.pillars[left_idx]
        df1 = math.exp(-r1 * t1) if t1 > 0 else 1.0

        if left_idx == right_idx:
            if t1 == 0:
                return math.exp(-r1 * time_to_maturity)
            return df1 * math.exp(-r1 * (time_to_maturity - t1))

        t2, r2 = self.pillars[right_idx]
        df2 = math.exp(-r2 * t2)

        log_df1 = math.log(df1)
        log_df2 = math.log(df2)

        weight = (time_to_maturity - t1) / (t2 - t1)
        log_df = log_df1 + weight * (log_df2 - log_df1)

        return math.exp(log_df)

    def forward(self, time_to_maturity: float) -> float:
        """Right derivative of ``-ln DF`` (the legacy classes had none; same curve, analytic)."""
        if time_to_maturity < 0:
            raise ValidationError(f"Time to maturity must be non-negative, got {time_to_maturity}")
        pillars = self.pillars
        # flat zero rate before the first and from the last pillar on: the forward is that rate
        if len(pillars) == 1 or time_to_maturity < pillars[0][0]:
            return pillars[0][1]
        if time_to_maturity >= pillars[-1][0]:
            return pillars[-1][1]
        j = bisect.bisect_right(self._times, time_to_maturity) - 1  # t_j <= T < t_{j+1}
        (t1, r1), (t2, r2) = pillars[j], pillars[j + 1]
        if self.interpolation is CurveInterpolation.LOG_LINEAR_DF:
            return (r2 * t2 - r1 * t1) / (t2 - t1)
        if self.interpolation is CurveInterpolation.LINEAR_ZERO:
            return self.rate(time_to_maturity) + time_to_maturity * ((r2 - r1) / (t2 - t1))
        a, b, c, d = self.coefficients[j]
        dt = time_to_maturity - t1
        level = a + b*dt + c*dt*dt + d*dt*dt*dt
        return level + time_to_maturity * (b + 2.0*c*dt + 3.0*d*dt*dt)


def _elementwise(time_to_maturity, fn: Callable[[float], float]) -> ArrayLike:
    """Scalar in -> ``float``; array in -> the scalar ``fn`` applied element-wise (same shape)."""
    if np.ndim(time_to_maturity) == 0:
        return float(fn(float(time_to_maturity)))
    arr = np.asarray(time_to_maturity, dtype=float)
    out = np.array([fn(float(x)) for x in arr.reshape(-1)], dtype=float)
    return out.reshape(arr.shape)


class ZeroCurve(RateCurve):
    """Pillar zero curve: ``(T_i, z_i)`` + interpolation scheme + long-end rule.

    Args:
        pillars: ``(time_to_maturity, zero_rate)`` pairs, any order; times must be
            ``> 0`` (``DF(0) = 1`` is implicit) and distinct. The legacy
            configurations (``FLAT_ZERO_RATE`` with ``LINEAR_ZERO`` / ``LOG_LINEAR_DF`` /
            ``CUBIC_ZERO``) also accept a ``T = 0`` pillar, read only at ``T = 0`` by
            ``get_rate`` (log-linear) or as the level's first node (linear / cubic).
        interpolation: scheme for the level ``z(T)`` / cumulative ``z(T)·T``
            (default log-linear in the discount factor).
        extrapolation: behaviour beyond the last pillar (default: the last
            discrete forward continues).
        node_roles: optional per-pillar :class:`~quantark.param.node_roles.NodeRole`
            metadata (informational; aligned with the SORTED pillars).
        last_observable_tenor: optional last market-observable tenor.
        valuation_date: clock anchor of the time axis; ``None`` means a numeric
            (undated) axis. Builders stamp it and refuse to mix anchors.
        zero_shift: post-interpolation zero shift (default 0.0, the identity), applied
            exactly as the removed 0.18 parallel-shift wrapper: ``DF(T)·exp(-zero_shift·T)``.

    Scalar times return ``float``; ``ndarray`` times return an ``ndarray`` of the
    same shape, equal element-wise to the scalar calls.
    """

    def __init__(
        self,
        pillars: Sequence[Tuple[float, float]],
        interpolation: CurveInterpolation = CurveInterpolation.LOG_LINEAR_DF,
        extrapolation: RateExtrapolation = RateExtrapolation.FLAT_FORWARD_RATE,
        node_roles=None,
        last_observable_tenor: Optional[float] = None,
        valuation_date: Optional[datetime] = None,
        zero_shift: float = 0.0,
    ) -> None:
        if not isinstance(interpolation, CurveInterpolation):
            raise ValidationError(
                f"interpolation must be a CurveInterpolation, got {interpolation!r}"
            )
        if not isinstance(extrapolation, RateExtrapolation):
            raise ValidationError(
                f"extrapolation must be a RateExtrapolation, got {extrapolation!r}"
            )
        pairs = [(float(t), float(z)) for t, z in pillars]
        if not pairs:
            raise ValidationError("ZeroCurve needs at least one pillar")
        pairs.sort(key=lambda p: p[0])
        times = np.array([p[0] for p in pairs])
        rates = np.array([p[1] for p in pairs])
        if not np.all(np.isfinite(times)) or not np.all(np.isfinite(rates)):
            raise ValidationError("pillar times and rates must be finite")
        legacy = _is_legacy_config(interpolation, extrapolation)
        if legacy:
            if np.any(times < 0.0):
                raise ValidationError("pillar times must be >= 0")
        elif np.any(times <= 0.0):
            raise ValidationError(
                "pillar times must be > 0 (DF(0) = 1 is implicit; drop the T = 0 pillar)"
            )
        if times.size > 1 and np.any(np.diff(times) <= 0.0):
            dup = times[1:][np.diff(times) <= 0.0][0]
            raise ValidationError(f"duplicate pillar time {dup}")
        if not math.isfinite(float(zero_shift)):
            raise ValidationError(f"zero_shift must be finite, got {zero_shift}")

        self._pillars: Tuple[Tuple[float, float], ...] = tuple(pairs)
        self.interpolation = interpolation
        self.extrapolation = extrapolation
        self.node_roles = node_roles
        self.last_observable_tenor = (
            float(last_observable_tenor) if last_observable_tenor is not None else None
        )
        self.valuation_date = valuation_date
        self._zero_shift = float(zero_shift)
        # False: the shift is the 0.18 plain parallel-shift wrapper's (scalar math.exp); True: the removed
        # anchored wrapper's (numpy, array-aware) -- set only by parallel_shifted of a MONOTONE_CONVEX curve,
        # the one configuration whose parallel_shifted returned that wrapper.
        self._anchored_shift = False
        self._legacy: Optional[_LegacyRateKernel] = (
            _LegacyRateKernel(pairs, interpolation) if legacy else None
        )
        self._interp: Optional[TermInterpolator] = (
            None if legacy else TermInterpolator(times, rates, interpolation, long_end_rule(extrapolation))
        )

    # ----------------------------------------------------------------- pillars

    @property
    def pillars(self) -> List[Tuple[float, float]]:
        """Sorted ``(time, zero_rate)`` pillars (a copy)."""
        return list(self._pillars)

    @property
    def tenors(self) -> List[float]:
        """Pillar times (sorted)."""
        return [p[0] for p in self._pillars]

    @property
    def rates(self) -> List[float]:
        """Pillar zero rates (sorted by time), before ``zero_shift``."""
        return [p[1] for p in self._pillars]

    @property
    def node_values(self) -> Tuple[float, ...]:
        """The pillar zero rates (sorted by time), before ``zero_shift`` (spec A11)."""
        return tuple(p[1] for p in self._pillars)

    @property
    def zero_shift(self) -> float:
        """Post-interpolation zero shift (0.0 = none)."""
        return self._zero_shift

    # ----------------------------------------------------------------- RateCurve API

    def get_rate(self, time_to_maturity: ArrayLike) -> ArrayLike:  # type: ignore[override]
        """Continuously compounded zero rate ``z(T)``; ``z(0)`` is the first pillar level."""
        s = self._zero_shift
        if s == 0.0:
            return self._base_rate(time_to_maturity)
        if self._anchored_shift:
            t = np.asarray(time_to_maturity, dtype=float)
            rate = np.asarray(self._base_rate(t), dtype=float) + s
            return float(rate) if np.ndim(time_to_maturity) == 0 else rate
        return _elementwise(
            time_to_maturity, lambda t: plain_shift_rate(self._base_rate, self._base_df, s, t)
        )

    def get_discount_factor(self, time_to_maturity: ArrayLike) -> ArrayLike:  # type: ignore[override]
        """``DF(T) = exp(-z(T)·T)``; ``DF(0) = 1``; ``T < 0`` raises ``ValidationError``."""
        s = self._zero_shift
        if s == 0.0:
            return self._base_df(time_to_maturity)
        if self._anchored_shift:
            t = np.asarray(time_to_maturity, dtype=float)
            if np.any(t < 0):
                raise ValidationError(f"Time to maturity must be non-negative, got {time_to_maturity}")
            df = np.asarray(self._base_df(t), dtype=float) * np.exp(-s * t)
            return float(df) if np.ndim(time_to_maturity) == 0 else df
        return _elementwise(time_to_maturity, lambda t: plain_shift_df(self._base_df, s, t))

    def instantaneous_forward(self, time_to_maturity: ArrayLike) -> ArrayLike:
        """Right-continuous instantaneous forward rate ``d(z·T)/dT`` (``+ zero_shift``)."""
        if self._legacy is not None:
            base = _elementwise(time_to_maturity, self._legacy.forward)
        else:
            base = self._interp.forward(time_to_maturity)
        if self._zero_shift == 0.0:
            return base
        return base + self._zero_shift

    def _base_rate(self, time_to_maturity: ArrayLike) -> ArrayLike:
        if self._legacy is not None:
            return _elementwise(time_to_maturity, self._legacy.rate)
        return self._interp.level(time_to_maturity)

    def _base_df(self, time_to_maturity: ArrayLike) -> ArrayLike:
        if self._legacy is not None:
            return _elementwise(time_to_maturity, self._legacy.df)
        cumulative = self._interp.cumulative(time_to_maturity)
        if isinstance(cumulative, np.ndarray):
            return np.exp(-cumulative)
        return float(np.exp(-cumulative))

    # ----------------------------------------------------------------- derived curves

    def with_pillars(self, pillars: Sequence[Tuple[float, float]]) -> "ZeroCurve":
        """A new curve on ``pillars`` with this curve's configuration, metadata and ``zero_shift``
        (``node_roles`` are per pillar and survive only an unchanged pillar count)."""
        same_count = len(pillars) == len(self._pillars)
        out = ZeroCurve(
            pillars,
            interpolation=self.interpolation,
            extrapolation=self.extrapolation,
            node_roles=self.node_roles if same_count else None,
            last_observable_tenor=self.last_observable_tenor,
            valuation_date=self.valuation_date,
            zero_shift=self._zero_shift,
        )
        out._anchored_shift = self._anchored_shift
        return out

    def parallel_shifted(self, shift: float) -> RateCurve:
        """Every zero rate moved by ``shift``: ``DF(T) -> DF(T)·exp(-shift·T)``.

        What each configuration returned in 0.18.1, as a ``ZeroCurve``:

        * the four linear-operator schemes (linear interpolation and natural splines
          reproduce constants and linear functions; both long-end rules commute with a
          level shift): the pillars are shifted;
        * the legacy configurations (``FLAT_ZERO_RATE`` with ``LINEAR_ZERO`` /
          ``LOG_LINEAR_DF`` / ``CUBIC_ZERO``): ``zero_shift`` with the plain 0.18
          parallel-shift wrapper arithmetic (the legacy classes' inherited result);
        * ``MONOTONE_CONVEX`` (clips node forwards, not linear in the pillars):
          ``zero_shift`` with the 0.18 anchored parallel-shift wrapper arithmetic
          (array-aware, ``valuation_date`` kept).

        Shifts held in ``zero_shift`` accumulate.
        """
        s = float(shift)
        if self._legacy is not None:
            return self._with_zero_shift(self._zero_shift + s, anchored=False)
        if self.interpolation is CurveInterpolation.MONOTONE_CONVEX:
            return self._with_zero_shift(self._zero_shift + s, anchored=True)
        return self.with_pillars([(t, z + s) for t, z in self._pillars])

    def adjusted(self, shift: float = 0.0) -> "ZeroCurve":
        """This curve with ``shift`` added to ``zero_shift`` (shifts accumulate). Pillars are untouched.

        The arithmetic of the shift already held is kept: a plain (or unshifted) curve takes the 0.18 plain
        parallel-shift wrapper arithmetic; a curve already in the anchored form (``MONOTONE_CONVEX`` after
        :meth:`parallel_shifted`) stays anchored and adds ``shift`` to its anchored shift, so the result is
        ``parallel_shifted(s1 + s2)`` exactly (same field, same arithmetic, still no pillars exposed)."""
        return self._with_zero_shift(self._zero_shift + float(shift), anchored=self._anchored_shift)

    def _with_zero_shift(self, zero_shift: float, anchored: bool) -> "ZeroCurve":
        if not math.isfinite(zero_shift):
            raise ValidationError(f"zero_shift must be finite, got {zero_shift}")
        out = copy.copy(self)
        out._zero_shift = zero_shift
        out._anchored_shift = anchored
        return out

    # ----------------------------------------------------------------- pillar operations (C3 / A10 / A11)

    def _pillar_hits(self, tenor: float) -> np.ndarray:
        tenors = np.array(self.tenors, dtype=float)
        return np.where(np.isclose(tenors, float(tenor), rtol=0.0, atol=_PILLAR_MATCH_ATOL))[0]

    def pillar_bumped(self, tenor: float, bump: float) -> "ZeroCurve":
        """The pillar at ``tenor`` (exact match, the key-rate rule) raised by ``bump``; any other
        tenor raises ``ValidationError``. Identical to ``key_rate_bumped_zero_curve``."""
        return key_rate_bumped_zero_curve(self, tenor, bump)

    def with_node_values(self, values: Sequence[float]) -> "ZeroCurve":
        """The same pillar times with new zero rates (one per pillar, sorted by time)."""
        vals = [float(v) for v in values]
        if len(vals) != len(self._pillars):
            raise ValidationError(
                f"with_node_values needs {len(self._pillars)} values, got {len(vals)}"
            )
        return self.with_pillars([(t, v) for (t, _), v in zip(self._pillars, vals)])

    def with_pillar_inserted(self, tenor: float, value: float) -> "ZeroCurve":
        """A new pillar ``(tenor, value)``; a tenor that already is a pillar raises ``ValidationError``."""
        if self._pillar_hits(tenor).size:
            raise ValidationError(f"{tenor} is already a pillar of the curve (pillars: {self.tenors})")
        return self.with_pillars(list(self._pillars) + [(float(tenor), float(value))])

    def with_knots(self, tenors: Sequence[float]) -> "ZeroCurve":
        """The same curve with knots added at ``tenors`` (values read from the curve) — spec A10's
        ``with_pillars(tenors)``.

        Curve-preserving only where the interpolation is linear in the level (``LINEAR_ZERO``)
        or in the cumulative ``-ln DF`` (``LOG_LINEAR_DF``); other schemes raise
        ``ValidationError``. ``LINEAR_ZERO`` with ``FLAT_FORWARD_RATE`` continues the last
        discrete forward of the last two pillars, so a knot after the second-to-last pillar
        would move the long end: refused. Tenors that already are pillars add nothing.
        """
        new = [t for t in validated_knot_tenors(tenors) if not self._pillar_hits(t).size]
        if not new:
            return self
        if self.interpolation not in _KNOT_PRESERVING_SCHEMES:
            raise ValidationError(
                f"with_knots would move a {self.interpolation.value} curve between pillars; "
                "knot insertion is curve-preserving only for linear_zero and log_linear_df"
            )
        if (
            self.interpolation is CurveInterpolation.LINEAR_ZERO
            and self.extrapolation is RateExtrapolation.FLAT_FORWARD_RATE
            and len(self._pillars) >= 2
            and new[-1] > self._pillars[-2][0]
        ):
            raise ValidationError(
                "with_knots on linear_zero + flat_forward_rate: a knot after the second-to-last pillar "
                f"({self._pillars[-2][0]}) changes the extrapolated forward; got {new}"
            )
        added = [(t, float(self._base_rate(t))) for t in new]
        return self.with_pillars(list(self._pillars) + added)

    # ----------------------------------------------------------------- capabilities (C6 / A3)

    def knots(self) -> Tuple[float, ...]:
        """The raw pillar times (a ``T = 0`` pillar included).

        A ``MONOTONE_CONVEX`` curve shifted by :meth:`parallel_shifted` (the anchored arithmetic) declares
        none: it replaces the removed 0.18 anchored parallel-shift wrapper, which exposed no pillars, so the
        continuous-KI refinement grid of a rate-bumped market stays as it was."""
        if self._anchored_shift:
            return ()
        return tuple(p[0] for p in self._pillars)

    def log_discount_law(self) -> Optional[CumulativeLaw]:
        """The declared law of ``Y(T) = -ln DF(T)`` at the pillar times (this exact class only).

        * ``LOG_LINEAR_DF`` with EITHER long-end rule -> degree 1 (piecewise-constant forward). Between
          ``0`` and the pillars ``Y`` is the chord through ``(0, 0)`` and the pillars (the legacy
          ``FLAT_ZERO_RATE`` port likewise, its ``T = 0`` pillar a knot); beyond the last pillar
          ``FLAT_FORWARD_RATE`` -- the default, and the bootstrappers' output -- continues the last
          discrete forward, ``Y_n + fd_n (T - T_n)``, and ``FLAT_ZERO_RATE`` holds ``z_n``, ``Y = z_n T``:
          linear either way, so the last pillar is the last knot. One pillar is one forward on both sides.
        * ``LINEAR_ZERO`` + ``FLAT_ZERO_RATE`` -> degree 2 (zero rate linear between pillars, flat outside).
        * ``zero_shift`` adds ``zero_shift * T`` (both shift arithmetics): same knots, same degree.
        * Every other configuration -> ``None``: the splines and ``MONOTONE_CONVEX`` are not polynomial of
          degree <= 2 on the pillars, an anchored-shifted curve exposes no knots, and ``LINEAR_ZERO`` +
          ``FLAT_FORWARD_RATE`` (exactly degree 2: quadratic inside, linear beyond) is not declared -- only the
          intraday routes would read a degree-2 rate law, and none asked for it.

        The default configuration declared ``None`` until the 0.19.0 migration's "reproduce today's consumers"
        rule stopped binding: the 0.18 continuous-KI and intraday consumers recognised only the 0.18 log-linear
        CLASS (now ``FLAT_ZERO_RATE``), not ``ZeroCurve``, so the declaration followed the class, not the math.
        """
        if type(self) is not ZeroCurve or self._anchored_shift:
            return None
        if self.interpolation is CurveInterpolation.LOG_LINEAR_DF:
            return CumulativeLaw(self.knots(), 1)
        if (self.interpolation is CurveInterpolation.LINEAR_ZERO
                and self.extrapolation is RateExtrapolation.FLAT_ZERO_RATE):
            return CumulativeLaw(self.knots(), 2)
        return None

    def __repr__(self) -> str:
        shift = f", zero_shift={self._zero_shift!r}" if self._zero_shift != 0.0 else ""
        return (
            f"ZeroCurve(pillars={len(self._pillars)}, interpolation={self.interpolation.value}, "
            f"extrapolation={self.extrapolation.value}{shift})"
        )
