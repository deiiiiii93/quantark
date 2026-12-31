"""The knock-out axis of an un-knocked REBASED KO-reset, from the contract alone (no solve).

Schedule 2 of such a note is a set of offsets from the knock-in, so its knock-outs can fall on every
``knock-in record x offset`` date. The axis lists the distinct ``(schedule, determination, payment)`` instants, schedule
1's first at one time, as the event statistics' termination table does. Cash-leg folding puts one cash amount on each;
the Monte Carlo kernel reads the amount of a path's knock-out through ``post_index[knock-in record, offset]``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from quantark.asset.equity.engine.settlement_support import first_schedule_terminal_timing, resolve_terminal_timing
from quantark.asset.equity.settlement import CashflowKind, SettlementRequest, SettlementResolver
from quantark.util.enum import CouponPayType, ObservationType, PostKOScheduleMode
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import same_instant

__all__ = ["RebasedKnockOutAxis", "rebased_knock_out_axis"]


@dataclass(frozen=True)
class RebasedKnockOutAxis:
    """``slots``: ``(schedule, determination_time, payment_time)`` rows, sorted. ``pre_index[i]``: the row of schedule
    1's record ``i``. ``post_index[k, j]``: the row of schedule 2's record ``j`` after a knock-in on record ``k``
    (``-1`` when the contract has no knock-out after a knock-in)."""

    slots: Tuple[Tuple[str, float, float], ...]
    pre_index: np.ndarray
    post_index: np.ndarray


def _redemption_payment(product, pricing_env, time: float, record) -> float:
    return float(SettlementResolver.resolve_contingent(
        product,
        SettlementRequest(kind=CashflowKind.REDEMPTION, determination_time=float(time),
                          explicit_payment_date=record.settlement_date, explicit_payment_time=record.settlement_time,
                          cashflow_id="ko_reset_rebased"),
        pricing_env).payment_time)


def rebased_knock_out_axis(product, pricing_env) -> RebasedKnockOutAxis:
    """The axis of ``product`` on ``pricing_env``'s clock.

    Raises:
        ValidationError: the contract is not REBASED, its knock-in is monitored continuously, or it is already
            knocked in (its schedule 2 then hangs from a date the contract does not hold).
    """
    config = product.barrier_config
    if product.post_ko_mode != PostKOScheduleMode.REBASED:
        raise ValidationError("rebased_knock_out_axis needs a KO-reset with a REBASED second schedule")
    if bool(getattr(product, "_otc_lifecycle_knocked_in", False)):
        raise ValidationError("A REBASED post-KO schedule needs the knock-in time, which a carried knock-in does not "
                              "hold.")
    if config.ki_observation_type == ObservationType.CONTINUOUS or config.ki_continuous:
        raise ValidationError("Rebased post-KO schedule requires discrete KI monitoring.")
    instant = product.accrual_config.coupon_pay_type == CouponPayType.INSTANT
    pre_maturity = float(product.get_pre_maturity_time(pricing_env))

    pre = product.get_pre_ko_observation_profile(pricing_env)
    if instant:
        pre_keys = [(float(t), _redemption_payment(product, pricing_env, t, rec))
                    for t, rec in zip(pre["observation_times"], pre["records"])]
    else:                                               # EXPIRY: paid with the note that ends with schedule 1
        pay = float(first_schedule_terminal_timing(product, pricing_env, determination_time=pre_maturity).payment_time)
        pre_keys = [(float(t), pay) for t in pre["observation_times"]]

    # the knock-in records that can still knock in: up to the end of schedule 1
    knock_in = product.get_ki_observation_profile(pricing_env)
    source = product.active_ki_source_indices(pricing_env)
    kept = [i for i, t in enumerate(knock_in["observation_times"]) if t <= pre_maturity or same_instant(t, pre_maturity)]
    post = product.get_post_ko_observation_profile(pricing_env)
    offsets = np.asarray(post["observation_times"], dtype=float)
    post_keys = []
    if not config.disable_ko_after_ki and offsets.size:
        placed = product.rebased_schedule_two_times(
            pricing_env, [knock_in["observation_times"][i] for i in kept], [source[i] for i in kept], offsets)
        terminal = None if instant else float(resolve_terminal_timing(product, pricing_env).payment_time)
        paid = {}
        for times in placed:
            row = []
            for j, t in enumerate(times):
                key = (float(t), j)
                if key not in paid:
                    paid[key] = terminal if terminal is not None else _redemption_payment(
                        product, pricing_env, key[0], post["records"][j])
                row.append((key[0], paid[key]))
            post_keys.append(row)

    rows = {("pre", t, p) for t, p in pre_keys} | {("post", t, p) for row in post_keys for t, p in row}
    slots = tuple(sorted(rows, key=lambda slot: (slot[1], slot[0] != "pre", slot[2])))
    index = {slot: i for i, slot in enumerate(slots)}
    post_index = np.full((len(kept), offsets.size), -1, dtype=int)
    for k, row in enumerate(post_keys):
        post_index[k] = [index[("post", t, p)] for t, p in row]
    return RebasedKnockOutAxis(slots, np.array([index[("pre", t, p)] for t, p in pre_keys], dtype=int), post_index)
