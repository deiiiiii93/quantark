"""As-of (roll-down) pricing-environment helpers for MC exposure (spec §3.2).

A value surface reprices a trade at a future simulation time ``t`` and a simulated
``spot``. For date-based equity products ``get_maturity`` rolls the remaining tenor
down from ``env.valuation_date`` to ``exercise_date`` (real-API gotcha), so the
as-of env must ADVANCE ``valuation_date`` by ``t`` years — changing the spot alone
leaves the tenor unchanged and mis-prices.

v1 advances the date by whole calendar days (``CALENDAR_DAYS`` / ``ACT_365`` use
``delta.days / 365``); other day-count conventions raise rather than approximate.
"""

from dataclasses import replace
from datetime import timedelta

from quantark.param import SpotQuote
from quantark.param.carry.dividend import is_flat_dividend_yield
from quantark.param.rrf.rate_curve import is_flat_rate_curve
from quantark.util.calendar import DayCountConvention
from quantark.util.exceptions import ValidationError

_DAY_DENOM = {DayCountConvention.CALENDAR_DAYS: 365.0, DayCountConvention.ACT_365: 365.0}


def equity_asof_env(base_env, spot, t):
    """Clone ``base_env`` rolled forward to year-fraction ``t`` with ``spot``.

    Rate and dividend term structures are the FORWARD curves from ``t`` onward (``rolled``);
    the vol surface is kept as it is. Advances ``valuation_date`` by ``round(t * 365)`` days so
    date-based products roll down.
    """
    if base_env.spot_quote is None:
        raise ValidationError("base_env requires a spot_quote for equity roll-down")
    denom = _DAY_DENOM.get(base_env.day_count_convention)
    if denom is None:
        raise ValidationError(
            f"as-of roll-down supports CALENDAR_DAYS/ACT_365 only (v1); got "
            f"{base_env.day_count_convention}")
    if not (t >= 0):
        raise ValidationError("as-of time t must be >= 0")
    days = int(round(float(t) * denom))
    new_val = base_env.valuation_date + timedelta(days=days)
    new_spot = SpotQuote(spot=float(spot),
                         asset_name=getattr(base_env.spot_quote, "asset_name", None))
    out = replace(base_env, valuation_date=new_val, spot_quote=new_spot)
    # For any non-flat curve (ZeroCurve, a clock-wrapped or rolled curve), the env at a future
    # date must see the FORWARD curve (curve from t onward, ``rolled``), not the original curve
    # re-anchored to the new date. Flat curves (zero-shifted ones included) are unaffected:
    # their forward equals themselves, so they are left as they are. A zero-tenor rate query on
    # the rolled curve reads the one-second instantaneous forward (spec 0.19.0 A13).
    curve = getattr(base_env, "rate_curve", None)
    if curve is not None and not is_flat_rate_curve(curve):
        out = replace(out, rate_curve=curve.rolled(float(t)))
    # The dividend rolls by the same rule: q'(tau) tau = q(t + tau)(t + tau) - q(t) t.
    div = getattr(base_env, "div_yield", None)
    if div is not None and not is_flat_dividend_yield(div):
        out = replace(out, div_yield=div.rolled(float(t)))
    return out
