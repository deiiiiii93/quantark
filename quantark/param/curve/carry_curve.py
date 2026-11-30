"""Home of the pre-0.19.0 carry-curve view; ``CarryCurve`` itself moved to :mod:`quantark.param.carry`.

Spec: ``.ship/2026-11-05-curve-construction/spec.md`` §Contracts ``carry_curve.py``; params redesign 0.19.0
(C4, A18): ``CarryCurve`` is now a carry-input :class:`~quantark.param.carry.Carry` defined in
``quantark.param.carry.carry_curve`` and re-exported here so existing imports keep working.
:class:`CarryImpliedDividendYield` -- the live ``DividendYield`` view ``q(T) = r(T) - B(T)/T`` returned by
``CarryCurve.to_dividend_yield`` -- stays here, unchanged, until the carry switch (T5) removes it and the curve
itself goes into ``div_yield``.
"""
from __future__ import annotations

from typing import Union

import numpy as np

from quantark.param.carry.carry_curve import CarryCurve
from quantark.param.div.dividend_yield import DividendYield, ParallelShiftDividendYield
from quantark.param.extrapolation import CarryExtrapolation
from quantark.util.exceptions import ValidationError

ArrayLike = Union[float, np.ndarray]

#: Long-end rules under which shifting every node yield by ``s`` is the exact ``q + s`` everywhere (the tail
#: continues a forward or holds a level, both of which move by ``s``); ``ZERO_FORWARD_CARRY`` holds ``B`` and cannot.
_NODE_SHIFT_EXACT_TAILS = frozenset(
    {CarryExtrapolation.FLAT_FORWARD_CARRY, CarryExtrapolation.FLAT_CARRY_YIELD}
)

__all__ = ["CarryCurve", "CarryImpliedDividendYield"]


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
