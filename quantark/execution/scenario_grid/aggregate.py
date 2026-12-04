"""Scenario-grid aggregation (spec D10, A13): ``total[m] = sum_i quantity_i x values_i[state_i][m]`` and nothing else.

The engine price is per contract and already carries the contract multiplier,
so a total applies the signed quantity only: no notional rescale, no
multiplier. The sum runs in position order from an exact zero. NaN propagates:
a cell where one position has no value (theta at its event instants) has no
total. A column past a position's maturity holds zeros and adds nothing.
"""
from __future__ import annotations

from typing import Mapping, Optional

import numpy as np

from quantark.util.exceptions import ValidationError

__all__ = ["position_values", "resolve_selection", "selected_slabs", "total"]


def selected_slabs(position, state: Optional[str] = None, arrears: Optional[int] = None):
    """``(values, extra_cash, unit)``: the position's claim is ``values + extra_cash x unit`` (``unit`` None: just
    ``values``). The one place a state key and an arrears count are validated and turned into arrays.

    Raises:
        ValidationError: a state the position does not have; ``arrears`` on a position without arrears slabs, not
            a non-negative whole number, or a changed count on a position whose periods pay unequal coupons.
    """
    state = position.default_state if state is None else state
    if state not in position.states:
        raise ValidationError(f"position {position.position_id!r} has no state {state!r}; available {position.states}")
    values = position.values[state]
    if arrears is None:
        return values, 0.0, None
    if position.arrears_unit is None:
        raise ValidationError(f"position {position.position_id!r} carries no coupon arrears to set")
    if isinstance(arrears, bool) or int(arrears) != arrears or arrears < 0:
        raise ValidationError(f"arrears for {position.position_id!r} must be a non-negative whole number of missed "
                              f"periods, got {arrears!r}")
    if int(arrears) == int(position.arrears_count0):
        return values, 0.0, None
    if not float(position.arrears_period_cash) > 0.0:
        raise ValidationError(f"position {position.position_id!r}: its coupon periods do not pay one equal amount, "
                              "so a count of missed periods has no cash value to set")
    extra_cash = int(arrears) * float(position.arrears_period_cash) - float(position.arrears0)
    return values, extra_cash, position.arrears_unit[state]


def position_values(position, state: Optional[str] = None, arrears: Optional[int] = None) -> np.ndarray:
    """One position's per-contract ``(n_measure, n_col, n_spot)`` array in ``state`` with ``arrears`` missed periods.

    Defaults: the position's default state and the build instant's arrears. Raises as ``selected_slabs``.
    """
    values, extra_cash, unit = selected_slabs(position, state, arrears)
    return values if unit is None else values + extra_cash * unit


def resolve_selection(grid, states: Optional[Mapping[str, str]], arrears: Optional[Mapping[str, int]]):
    """``(states, arrears)`` as dicts after checking every key is a covered position of ``grid``."""
    states, arrears = dict(states or {}), dict(arrears or {})
    known = {p.position_id for p in grid.positions}
    unknown = sorted((set(states) | set(arrears)) - known)
    if unknown:
        raise ValidationError(f"unknown position ids {unknown} for underlying {grid.underlying!r}")
    return states, arrears


def total(grid, states: Optional[Mapping[str, str]] = None, arrears: Optional[Mapping[str, int]] = None) -> np.ndarray:
    """The underlying's ``(n_measure, n_col, n_spot)`` exposure: position-order sum of ``quantity x value``."""
    states, arrears = resolve_selection(grid, states, arrears)
    out = np.zeros((len(grid.measures), len(grid.columns), len(grid.spots)))
    for position in grid.positions:
        out = out + float(position.quantity) * position_values(
            position, states.get(position.position_id), arrears.get(position.position_id))
    return out
