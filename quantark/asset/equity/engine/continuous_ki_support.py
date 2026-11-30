"""Shared deterministic-GBM coefficient clock for continuous KI.

The engines retain their own spatial kernels and native time density. Known
coefficient knots are mandatory; smooth curves use explicit piecewise-constant
model controls. Exact describes the coefficient model, not numerical accuracy.
"""
import numpy as np

from quantark.param.capabilities import (
    dividend_knots,
    dividend_law,
    log_discount_law,
    rate_knots,
    total_variance_law,
    vol_knots,
)
from quantark.util.exceptions import NumericalError, ValidationError


def _degree_at_most_one(law) -> bool:
    return law is not None and law.degree <= 1


def continuous_coefficient_model(env):
    """``(exact, knots)`` of the env's coefficient model, asked of params (spec C6 / A3).

    Exact iff the rate, dividend and volatility each DECLARE a cumulative law (``-ln DF``, ``q(T) T``,
    ``sigma(T)^2 T``) of degree at most one between knots, i.e. a piecewise-constant coefficient. The knots are
    the union of what each declares (raw times; the caller keeps those inside its window). A dividend view that
    reads a rate is asked under the env's rate (the removed 0.18 forward-carry-curve dividend view answers with its own bound rate).
    """
    rate, div, vol = env.rate_curve, env.div_yield, env.vol_surface
    exact = (_degree_at_most_one(log_discount_law(rate)) and _degree_at_most_one(dividend_law(div, rate))
             and _degree_at_most_one(total_variance_law(vol)))
    knots = {float(t) for t in rate_knots(rate)}
    knots.update(float(t) for t in dividend_knots(div, rate))
    knots.update(float(t) for t in vol_knots(vol))
    return exact, knots


def continuous_time_grid(env, times, params):
    """Known knots plus optional smooth-curve refinement on the engine's clock."""
    times = [float(t) for t in times]
    if not times or any(not np.isfinite(t) or t < 0 for t in times):
        raise ValidationError('continuous KI event times must be finite and nonnegative')
    exact, knots = continuous_coefficient_model(env)
    mode = params.continuous_term_structure
    if not exact and mode == 'exact':
        raise NotImplementedError(
            "continuous KI with these term curves requires continuous_term_structure='piecewise_constant' and a time-refinement qualification"
        )
    horizon = max(times)
    nodes = set(times) | {0.0} | {t for t in knots if 0 < t < horizon}
    maximum = getattr(params, 'max_events', 100_000)
    density = params.continuous_steps_per_year
    if not exact and density:
        base = sorted(nodes)
        predicted = len(nodes)
        for left, right in zip(base[:-1], base[1:]):
            count = max(1, int(np.ceil((right-left)*density)))
            predicted += count - 1
            if predicted > maximum + 1:
                raise NumericalError('continuous KI time subdivision exceeds max_events')
            nodes.update(left + (right-left)*i/count for i in range(1, count))
    if 0.0 not in times:
        nodes.discard(0.0)
    if len(nodes) > maximum:
        raise NumericalError('continuous KI event count exceeds max_events')
    return sorted(nodes), 'piecewise_constant_exact' if exact else 'piecewise_constant_approximation'

