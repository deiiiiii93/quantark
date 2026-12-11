"""Spot slopes of the snowball family's maturity payoffs (``get_maturity_payoff_v0`` / ``get_maturity_payoff_v1``).

Both payoffs are piecewise affine in the spot, so their derivative is the slope of the piece the spot selects. At a kink
(the spot ON a strike or ON the reach of a protection floor) the slope is the flat side's 0: the inequalities are strict,
as ``BasePDESolver._intrinsic_delta`` reads an expired payoff's kink. An engine that reads a scalar value at the maturity
instant (no grid) reads its delta from here.
"""

from __future__ import annotations

from typing import Optional

from quantark.util.enum import ProtectionType


def knocked_in_put_slope(
    spot: float,
    *,
    strike: float,
    participation_rate: float,
    airbag_config,
    is_reverse: bool,
    contract_multiplier: float,
    initial_price: float,
    protection_type: ProtectionType,
    protection_rate: float,
    contract_tenor: Optional[float] = None,
) -> float:
    """``d/dS`` of the knocked-in redemption ``principal + participation x min(raw_diff, 0) x multiplier [x tenor]``
    floored by the protection (``get_maturity_payoff_v1``'s arithmetic).

    ``raw_diff`` is ``S - K`` (``K - S`` on a reverse note); below the airbag barrier (above it, reverse) the airbag's
    participation and strike apply. ``contract_tenor`` is the knock-in leg's annualization factor, ``None`` when the leg
    is not annualized. Non-zero only strictly inside the loss region and strictly above the floor.
    """
    effective_strike = strike
    airbag_barrier = airbag_config.airbag_barrier
    if airbag_barrier is not None and (spot > airbag_barrier if is_reverse else spot < airbag_barrier):
        participation_rate = airbag_config.airbag_participation_rate
        if airbag_config.airbag_strike is not None:
            effective_strike = airbag_config.airbag_strike
    raw_diff = effective_strike - spot if is_reverse else spot - effective_strike
    if not raw_diff < 0.0:
        return 0.0
    slope = participation_rate * contract_multiplier
    downside = participation_rate * raw_diff * contract_multiplier
    if contract_tenor is not None:
        slope *= contract_tenor
        downside *= contract_tenor
    if is_reverse:
        slope = -slope  # raw_diff = K - S falls as the spot rises
    if protection_type == ProtectionType.FULL:
        floor = 0.0
    elif protection_type == ProtectionType.PARTIAL:
        floor = protection_rate * initial_price * contract_multiplier
    else:
        return float(slope)
    return float(slope) if downside > -floor else 0.0


def call_rebate_slope(
    spot: float,
    *,
    call_strike: float,
    call_participation_rate: float,
    contract_multiplier: float,
    is_reverse: bool = False,
    contract_tenor: Optional[float] = None,
) -> float:
    """``d/dS`` of the call-style rebate ``call_participation x multiplier x max(S - K_c, 0) [x tenor]`` (``K_c - S`` on
    a reverse note when the product mirrors it). Non-zero only strictly in the money."""
    in_the_money = spot < call_strike if is_reverse else spot > call_strike
    if not in_the_money:
        return 0.0
    slope = call_participation_rate * contract_multiplier
    if contract_tenor is not None:
        slope *= contract_tenor
    return float(-slope if is_reverse else slope)
