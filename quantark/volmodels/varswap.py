"""Fair strike of a variance swap from an implied-vol smile, by log-contract replication.

Demeterfi-Derman-Kamal-Zou / Carr-Madan: with undiscounted forward prices and F the forward to T,

    K_var^2 = (2 / T) * E[-ln(S_T / F)] = (2 / T) * integral over K of OTM(K) / K^2 dK,

OTM(K) the put below F and the call above. In x = ln(K / F), dK = K dx, so
K_var^2 * T = 2 * integral of OTM(K) / K dx, an integrand in [0, 1) that decays in both wings.
"""

from __future__ import annotations

import math
from typing import Callable, Union

from scipy.integrate import quad
from scipy.special import ndtr

from quantark.util.exceptions import NumericalError, ValidationError
from quantark.util.numerical import Tolerance, is_zero

__all__ = ["variance_swap_fair_strike"]

# The log-moneyness range is grown by 1.25x until the fair vol moves by less than this between two ranges
# (convergence is judged on the result, not on the integrand: a linear-wing smile decays slowly).
_CONVERGENCE_TOL = 1e-10  # in vol (0.20 = 20 points)
_MAX_HALF_RANGE = 48.0  # |ln(K/F)|: strikes from F*1e-21 to F*7e20
_GROWTH = 1.25  # range growth per step; the last step into the cap is then a thin shell
_QUAD_EPS = 1e-13


def _carry_rate(spec, maturity: float, rate_curve=None) -> float:
    if hasattr(spec, "get_rate"):
        return float(spec.get_rate(maturity))
    if hasattr(spec, "dividend_yield"):
        return float(spec.dividend_yield(maturity, rate_curve))
    return float(spec)


def variance_swap_fair_strike(
    surface: Union[Callable[[float], float], object],
    spot: float,
    rate_curve_or_r,
    q_curve_or_q,
    maturity: float,
) -> float:
    """Fair strike of a variance swap of ``maturity`` years, as a vol (0.20, not 20).

    Args:
        surface: the smile at that expiry, either a callable ``f(K / spot) -> implied vol`` (spot
            moneyness, as the workstation's surfaces are) or a quantark vol surface with
            ``get_vol(strike, time_to_maturity, spot)``.
        spot: spot S (positive).
        rate_curve_or_r: continuous rate r (float) or a rate curve (``get_rate(T)``).
        q_curve_or_q: continuous dividend yield q (float) or a dividend/carry curve
            (``dividend_yield(T, rate_curve)``). The forward is F = S * exp((r - q) * T).
        maturity: T in years, positive.

    The fair variance is (2/T) * integral of the undiscounted out-of-the-money Black price over
    K^2 at every strike (puts below F, calls above F), integrated by adaptive quadrature in
    ln(K/F). The range starts at +-4 ATM total-vol widths (at least 1) and grows by 1.25x per step, adding only the
    new shells, until the fair vol changes by less than 1e-10 between two ranges, up to +-48. By
    Lee's moment formula the integral converges for total-variance wing slopes below 2; at or above
    that the range limit is reached and NumericalError is raised.

    Raises:
        ValidationError: spot or maturity not positive, or the smile returns a non-positive or
            non-finite vol at a strike.
        NumericalError: the integral does not converge or the range limit is reached.
    """
    if not (spot > 0 and math.isfinite(spot)):
        raise ValidationError(f"spot must be positive, got {spot}")
    if not (maturity > 0 and math.isfinite(maturity)) or is_zero(maturity):
        raise ValidationError(f"maturity must be positive, got {maturity}")

    r = _carry_rate(rate_curve_or_r, maturity)
    q = _carry_rate(q_curve_or_q, maturity, rate_curve_or_r if hasattr(rate_curve_or_r, "get_rate") else None)
    forward = spot * math.exp((r - q) * maturity)

    if hasattr(surface, "get_vol"):
        def smile(k: float) -> float:
            return surface.get_vol(k, maturity, spot)
    else:
        def smile(k: float) -> float:
            return surface(k / spot)

    def vol_at(strike: float) -> float:
        v = float(smile(strike))
        if not (v > 0 and math.isfinite(v)):
            raise ValidationError(f"implied vol must be positive and finite, got {v} at strike {strike}")
        return v

    def integrand(x: float) -> float:
        """Undiscounted OTM Black price over K, at K = F e^x (put for x < 0, call otherwise)."""
        strike = forward * math.exp(x)
        s = vol_at(strike) * math.sqrt(maturity)
        d1 = -x / s + 0.5 * s
        d2 = d1 - s
        if x >= 0.0:
            return forward / strike * ndtr(d1) - ndtr(d2)
        return ndtr(-d2) - forward / strike * ndtr(-d1)

    def shell(lo: float, hi: float) -> float:
        """Integral over [lo, hi] and the mirrored [-hi, -lo] (lo may be 0: the centre, split at 0)."""
        right = quad(integrand, lo, hi, epsabs=_QUAD_EPS, epsrel=_QUAD_EPS, limit=500)[0]
        left = quad(integrand, -hi, -lo, epsabs=_QUAD_EPS, epsrel=_QUAD_EPS, limit=500)[0]
        return left + right

    half = max(4.0 * vol_at(forward) * math.sqrt(maturity), 1.0)
    total = shell(0.0, half)
    while True:
        if half >= _MAX_HALF_RANGE:
            raise NumericalError(
                f"variance swap integral has not converged by ln(K/F) = +-{_MAX_HALF_RANGE}; "
                "the smile's wing slope is probably at or above Lee's bound of 2"
            )
        new_half = min(_GROWTH * half, _MAX_HALF_RANGE)
        extended = total + shell(half, new_half)
        change = math.sqrt(max(2.0 * extended / maturity, 0.0)) - math.sqrt(max(2.0 * total / maturity, 0.0))
        half, total = new_half, extended
        if abs(change) < _CONVERGENCE_TOL:
            break
    variance = 2.0 * total / maturity
    if not (variance > Tolerance.ZERO and math.isfinite(variance)):
        raise NumericalError(f"fair variance is not positive: {variance}")
    return math.sqrt(variance)
