"""Re-export of :class:`~quantark.param.carry.CarryCurve` for the curve-construction modules.

Spec: ``.ship/2026-11-05-curve-construction/spec.md`` §Contracts ``carry_curve.py``; params redesign 0.19.0
(C4, A18): ``CarryCurve`` is a carry-input :class:`~quantark.param.carry.Carry` defined in
``quantark.param.carry.carry_curve``; the curve itself goes into ``PricingEnvironment.div_yield`` (there is no
separate dividend view object any more).
"""
from __future__ import annotations

from quantark.param.carry.carry_curve import CarryCurve

__all__ = ["CarryCurve"]
