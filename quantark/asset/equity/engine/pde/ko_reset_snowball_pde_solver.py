"""
PDE solver for KO-reset Snowball options using the Two-Surface method.

Applies the pre-KI KO schedule to the V0 surface and the post-KI KO schedule
to the V1 surface (ABSOLUTE post-KO mode only).

A separate reset trigger (``product.has_reset_trigger``, spec 2026-12-10 N4) adds a third surface ``VT``: triggered,
not knocked in, on schedule 2, maturing with schedule 1 and paying ``get_maturity_payoff_v0_triggered`` there. The
trigger is observed on the knock-in records: at each one the not-yet-triggered surface takes, in ONE cell-average
projection (``project_piecewise_event``), V1 below the knock-in level, VT between the knock-in and the trigger level
and itself above; VT then knocks in to V1 below the knock-in level (the snowball's knock-in stage). Schedule 2 fires
on VT and V1 before the transition (in force from the trigger observation included, D12b), schedule 1 on V0 after it
(its knock-out wins the instant, D12a). A record whose trigger is its knock-in level takes the plain knock-in stage,
so VT is never entered from it. Without a trigger nothing of this runs: every array is the two-surface solve's.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np

from quantark.asset.equity.engine.pde.core.adapters.ko_reset import KOResetAdapter
from quantark.asset.equity.engine.pde.core.statistics.rows import EdgeRow, RowTerm
from quantark.asset.equity.engine.pde.grid.events import project_piecewise_event
from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
from quantark.asset.equity.engine.settlement_support import (
    first_schedule_payment_time,
    first_schedule_settlement,
)
from quantark.asset.equity.product.option.accrual import leg_annualized
from quantark.asset.equity.product.option.ko_reset_snowball_option import (
    KnockOutResetSnowballOption,
)
from quantark.asset.equity.product.option.observation_schedule import ResolvedObservationRecord
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import CouponPayType, ObservationType, PostKOScheduleMode
from quantark.util.exceptions import PricingError, ValidationError
from quantark.util.numerical import is_close, same_instant


class KOResetSnowballPDESolver(SnowballPDESolver):
    """
    PDE solver for KO-reset Snowball options using the two-surface method.

    - V0 surface uses pre-KI KO schedule
    - V1 surface uses post-KI KO schedule
    """

    # Override class attributes for product type checking
    _supported_product_type: type = KnockOutResetSnowballOption
    _solver_name: str = "KOResetSnowballPDESolver"
    _adapter_class = KOResetAdapter
    #: the not-knocked-in surface fires the pre-KI schedule, the knocked-in one the post-KI schedule
    _fold_alive_schedule = "pre"
    _fold_ki_schedule = "post"

    def __init__(self, params=None):
        super().__init__(params=params)
        self._pre_ko_records_cache: "OrderedDict[Tuple, List[ResolvedObservationRecord]]" = (
            OrderedDict()
        )
        self._post_ko_records_cache: "OrderedDict[Tuple, List[ResolvedObservationRecord]]" = (
            OrderedDict()
        )
        self._pre_ko_observation_indices: Dict[int, ResolvedObservationRecord] = {}
        self._post_ko_observation_indices: Dict[int, ResolvedObservationRecord] = {}
        self._pre_ko_terminal_record: Optional[ResolvedObservationRecord] = None
        #: Time index at which the not-yet-KI surface is seeded, and the
        #: payoff to seed it with. Both stay None when the pre-KI schedule
        #: runs to the full maturity, which is the un-staged case.
        self._v0_seed_idx: Optional[int] = None
        self._v0_seed_values = None
        self._post_ko_terminal_record: Optional[ResolvedObservationRecord] = None
        self._has_pre_terminal_ko: bool = False
        self._has_post_terminal_ko: bool = False
        # same-instant knock-out groups of >= 2 effective records per schedule (0.16.0 D14): step -> the group in
        # contract order (the step's slot holds its first record); the maturity instant's group
        self._pre_ko_groups: Dict[int, Tuple[ResolvedObservationRecord, ...]] = {}
        self._post_ko_groups: Dict[int, Tuple[ResolvedObservationRecord, ...]] = {}
        self._pre_ko_terminal_group: Optional[Tuple[ResolvedObservationRecord, ...]] = None
        self._post_ko_terminal_group: Optional[Tuple[ResolvedObservationRecord, ...]] = None
        # the reset trigger (spec 2026-12-10 N4), per solve: step -> the trigger level of the knock-in record observed
        # there; the triggered surface's staged seed (with ``_v0_seed_idx``); the triggered surface's step rows
        self._trigger_by_tidx: Dict[int, float] = {}
        self._vt_seed_values = None
        self._rows_vt_stash = None

    def _constructor_kwargs(self) -> dict:
        return {"params": self.params}   # no enable_profiling argument

    def _event_stats_product_type(self) -> type:
        return KnockOutResetSnowballOption

    # price() / calculate_greeks() / calculate_event_stats() are SnowballPDESolver's; KOResetAdapter
    # marches them (the statistics as the value's PDE group, spec 3B §5.4, decision 6).

    def _validate_product(self, product: KnockOutResetSnowballOption) -> None:
        super()._validate_product(product)
        if product.post_ko_mode != PostKOScheduleMode.ABSOLUTE:
            raise ValidationError(
                "KOResetSnowballPDESolver only supports PostKOScheduleMode.ABSOLUTE"
            )
        if product.post_barrier_config.ko_observation_type != ObservationType.DISCRETE:
            raise ValidationError("Post-KO monitoring must be discrete for PDE solver.")
        if product.post_barrier_config.ko_observation_schedule is None:
            raise ValidationError("Post-KO observation schedule is required.")

    def _resolve_ko_records(
        self,
        product: KnockOutResetSnowballOption,
        pricing_env: PricingEnvironment,
        config,
    ) -> List[ResolvedObservationRecord]:
        resolved_schedule, rates, schedule_records = product._resolve_ko_schedule(
            config, pricing_env
        )
        first_schedule = config is product.barrier_config
        principal_component = (
            product.initial_price * product.contract_multiplier
            if product.payoff_config.include_principal
            else 0.0
        )
        ko_records: List[ResolvedObservationRecord] = []
        for idx, rec in enumerate(resolved_schedule):
            rate = rates[idx]
            schedule_record = schedule_records[idx]
            accrual_factor = product.compute_ko_accrual_factor(
                rec.observation_time, schedule_record, pricing_env
            )
            coupon_payoff = (
                product.initial_price
                * product.contract_multiplier
                * float(rate)
                * float(accrual_factor)
            )
            payoff = principal_component + coupon_payoff

            settlement_time = rec.settlement_time
            if product.accrual_config.coupon_pay_type == CouponPayType.EXPIRY:
                # EXPIRY pay: with the note's end -- schedule 1's maturity for a first-schedule knock-out (a path
                # never knocked in ends there, spec D30), the product terminal for a second-schedule one
                settlement_time = (
                    self._first_schedule_payment_time(product, pricing_env)
                    if first_schedule
                    else self._terminal_payment_time(product, pricing_env)
                )

            ko_records.append(
                ResolvedObservationRecord(
                    observation_time=rec.observation_time,
                    barrier=rec.barrier,
                    payoff=payoff,
                    settlement_time=settlement_time,
                    # contract order and the statistics' per-record keys of a same-instant pair (0.16.0 D14)
                    observation_date=rec.observation_date,
                )
            )
        return ko_records

    def _get_cached_pre_ko_records(
        self, pricing_env: PricingEnvironment, product: KnockOutResetSnowballOption
    ) -> List[ResolvedObservationRecord]:
        return self._cached_observation_value(
            self._pre_ko_records_cache, "pre_ko", pricing_env, product,
            lambda: self._resolve_ko_records(product, pricing_env, product.barrier_config),
        )

    def _get_cached_post_ko_records(
        self, pricing_env: PricingEnvironment, product: KnockOutResetSnowballOption
    ) -> List[ResolvedObservationRecord]:
        return self._cached_observation_value(
            self._post_ko_records_cache, "post_ko", pricing_env, product,
            lambda: self._resolve_ko_records(product, pricing_env, product.post_barrier_config),
        )

    def _get_cached_ko_records(
        self, pricing_env: PricingEnvironment, product: KnockOutResetSnowballOption
    ) -> List[ResolvedObservationRecord]:
        return self._get_cached_pre_ko_records(pricing_env, product)

    def price_folded(self, product, pricing_env, overlay, *, lifecycle_state=None) -> float:
        """An empty overlay is ``price()``; folding cash legs onto a contract with a reset trigger is not
        implemented (its triggered surface has no overlay branch)."""
        if getattr(product, "has_reset_trigger", False) and not overlay.is_empty:
            # TODO(owner): bind folded cash to the triggered surface (its schedule-2 knock-outs and its maturity at the
            # first-schedule terminal); spec 2026-12-10 A14 refuses the fold in the cash-leg layer.
            raise NotImplementedError(
                "cash-leg folding onto a KnockOutResetSnowballOption with a reset trigger is not implemented on the "
                "PDE engine"
            )
        return super().price_folded(product, pricing_env, overlay, lifecycle_state=lifecycle_state)

    def _calculate_terminal_value(self, product, spot: float, pricing_env: PricingEnvironment) -> float:
        """Zero time to maturity. With a reset trigger, the instant decided by the trigger rules
        (``decide_observations_at_valuation``): a knock-out, else a triggered note not knocked in pays
        ``get_maturity_payoff_v0_triggered``, else the snowball's rule. Without one, the snowball's."""
        if not product.has_reset_trigger:
            return super()._calculate_terminal_value(product, spot, pricing_env)
        carried = bool(getattr(product, "_otc_lifecycle_knocked_in", False))
        decision = product.decide_observations_at_valuation(spot, pricing_env, knocked_in=carried)
        if decision.knocked_out:
            return self._knocked_out_value(product, pricing_env, decision)
        if decision.triggered and not decision.knocked_in:
            redemption = product.get_maturity_payoff_v0_triggered(spot, pricing_env)
        else:
            redemption = product.get_payoff(spot, pricing_env, knocked_in=decision.knocked_in)
        return float(redemption) * self._terminal_delay_df(product, pricing_env)

    def _calculate_terminal_delta(self, product, spot: float, pricing_env: PricingEnvironment) -> float:
        """Spot delta of ``_calculate_terminal_value`` (the same decision): with a reset trigger, 0 for a knock-out,
        the triggered never-knocked-in payoff's slope, else the redemption's; without one, the snowball's."""
        if not product.has_reset_trigger:
            return super()._calculate_terminal_delta(product, spot, pricing_env)
        carried = bool(getattr(product, "_otc_lifecycle_knocked_in", False))
        decision = product.decide_observations_at_valuation(spot, pricing_env, knocked_in=carried)
        if decision.knocked_out:
            return 0.0
        if decision.triggered and not decision.knocked_in:
            slope = product.triggered_payoff_delta(spot, pricing_env)
        else:
            slope = product.get_maturity_payoff_delta(spot, pricing_env, knocked_in=decision.knocked_in)
        return float(slope) * self._terminal_delay_df(product, pricing_env)

    def _decide_variant_at_valuation(self, product, spot, pricing_env, carried):
        """Zero time to maturity: the pending observations of the schedule in force are decided on the spot.

        ``_apply_step_modifications_two_surface`` applies this instant's pre-KI knock-out to the
        not-knocked-in surface and its post-KI knock-out to the knocked-in one before the knock-in moves
        value across, so a fresh knock-in sees the post-KI observation, as the decision applies it. The
        inherited shortcut went straight to the carried state's terminal payoff.
        """
        product.require_alive(pricing_env, carried)
        decision = product.decide_observations_at_valuation(
            spot, pricing_env, knocked_in=carried
        )
        if decision.knocked_out:
            return self._knocked_out_value(product, pricing_env, decision), decision.knocked_in
        return None, decision.knocked_in

    def _valuation_decision(self, product, pricing_env):
        """The decision of the schedule in force (spec 3B decision 15), on a contract still alive: one
        past its first schedule and not knocked in has matured (``require_alive`` raises)."""
        carried = bool(getattr(product, "_otc_lifecycle_knocked_in", False))
        product.require_alive(pricing_env, carried)
        return product.decide_observations_at_valuation(pricing_env.spot, pricing_env, knocked_in=carried)

    def _first_schedule_payment_time(self, product, pricing_env) -> float:
        """When the never-knocked-in note is paid, and under EXPIRY pay a first-schedule knock-out (spec D30): the
        explicit settlement date when booked (spec D33), else schedule 1's maturity plus the terminal delay
        (``first_schedule_payment_time``)."""
        return first_schedule_payment_time(product, pricing_env, self._terminal_timing(product, pricing_env))

    def _first_schedule_settlement(self, product, pricing_env):
        """``first_schedule_settlement``: the payment (and its delay factor) of a note that ends with schedule 1."""
        return first_schedule_settlement(product, pricing_env, self._terminal_timing(product, pricing_env))

    def _ko_settlement_time(self, product, pricing_env, record, regime):
        """A knock-out's payment time: its settlement, or under EXPIRY accrual the end of the note it ends --
        schedule 1's maturity for a ``"pre"`` knock-out (spec D30), the terminal payment for a ``"post"`` one."""
        if product.accrual_config.coupon_pay_type == CouponPayType.EXPIRY:
            if regime == "pre":
                return self._first_schedule_payment_time(product, pricing_env)
            return self._terminal_payment_time(product, pricing_env)
        return record.settlement_time

    def _get_immediate_ko_payoff(self, product, pricing_env) -> float:
        """The 2D (ADI) routes read the knock-out decided at valuation here. Under EXPIRY pay a first-schedule one is
        paid at schedule 1's maturity (``_knocked_out_value``, spec D30); everything else as the snowball reads it."""
        if product.accrual_config.coupon_pay_type == CouponPayType.EXPIRY:
            decision = self._valuation_decision(product, pricing_env)
            if decision.knocked_out and decision.ko_regime == "pre":
                return self._knocked_out_value(product, pricing_env, decision)
        if self._shared_valuation_instant(product, pricing_env):
            # several records of one schedule at the valuation instant (0.16.0 D14): the decision's record pays -- the
            # first in contract order the spot breaches, not the instant's first record
            decision = self._valuation_decision(product, pricing_env)
            if decision.knocked_out:
                return self._knocked_out_value(product, pricing_env, decision)
        return super()._get_immediate_ko_payoff(product, pricing_env)

    def _shared_valuation_instant(self, product, pricing_env) -> bool:
        """Whether a schedule holds two or more knock-out records at the valuation instant."""
        return any(
            sum(1 for rec in records if rec.observation_time is not None and same_instant(rec.observation_time, 0.0))
            >= 2
            for records in (self._get_cached_pre_ko_records(pricing_env, product),
                            self._get_cached_post_ko_records(pricing_env, product)))

    def _knocked_out_value(self, product, pricing_env, decision) -> float:
        """The knock-out the decision fired, pre or post schedule: its contractual cash at its payment."""
        record = decision.ko_record
        settlement_time = self._ko_settlement_time(product, pricing_env, record, decision.ko_regime)
        if settlement_time is not None and settlement_time > 0.0:
            return float(record.payoff) * float(pricing_env.get_discount_factor(settlement_time))
        return float(record.payoff)

    # --- cash-leg folding --------------------------------------------------------------------

    def _fold_ko_records(self, product, pricing_env, tau: float):
        """Both schedules' in-life records: the pre schedule's, then the post schedule's."""
        pre = self._filter_observations_by_tau(self._get_cached_pre_ko_records(pricing_env, product), tau)
        post = self._filter_observations_by_tau(self._get_cached_post_ko_records(pricing_env, product), tau)
        return [("pre", rec) for rec in pre] + [("post", rec) for rec in post]

    def _fold_shared_instants(self, product, tagged):
        """Each schedule's knock-out records sharing an env instant (0.16.0 D10/D14): a group of two or more effective
        records is refused by the binder (each pays its own cash there), a duplicate binds its effective record."""
        out = []
        for schedule in ("pre", "post"):
            records = [rec for tag, rec in tagged if tag == schedule]
            if len(records) >= 2:
                out.extend(SnowballPDESolver._instant_groups(product, records))
        return tuple(out)

    def _fold_no_ki_timing(self, product, pricing_env):
        """The alive branch matures on the first schedule: determined at its maturity, paid on the explicit
        settlement date when booked (spec D33), else the terminal settlement lag later; discounted from there to the
        pre-maturity by its own ratio."""
        settlement = self._first_schedule_settlement(product, pricing_env)
        pre_maturity, payment = settlement.determination_time, settlement.payment_time
        return pre_maturity, payment, self._df_between_times(pricing_env, pre_maturity, payment)

    def _folded_knock_out_cash(self, product, pricing_env, decision, fold) -> float:
        """The folded cash of the record the valuation-date decision fired, on its own schedule, at
        its payment (as ``_knocked_out_value`` discounts its payoff)."""
        bound = self._bind_fold(product, pricing_env, fold)
        record = decision.ko_record
        schedule = "pre" if decision.ko_regime == "pre" else "post"
        amount = bound.ko_amount(schedule, record.observation_time)
        settlement_time = self._ko_settlement_time(product, pricing_env, record, decision.ko_regime)
        if settlement_time is not None and settlement_time > 0.0:
            return float(amount) * float(pricing_env.get_discount_factor(settlement_time))
        return float(amount)

    def _uses_grid_layer(self) -> bool:
        return True

    def _populate_observation_maps(self, product, pricing_env, layout, tau):
        super()._populate_observation_maps(product, pricing_env, layout, tau)
        self._register_post_ko_observations(
            product, pricing_env, tau, step_of=layout.time.step_at
        )
        self._register_same_instant_groups(product, pricing_env, layout, tau)
        self._register_reset_trigger(product, pricing_env, layout, tau)

    def _register_reset_trigger(self, product, pricing_env, layout, tau) -> None:
        """Step -> trigger level of the knock-in record observed there (``resolve_reset_trigger_levels``, one per
        ``resolve_ki_observations`` record), on exactly the steps the knock-in stage runs (``_ki_observation_indices``).
        Empty without a trigger."""
        self._trigger_by_tidx = {}
        if not product.has_reset_trigger or not self._ki_observation_indices:
            return
        if self._ki_shared_steps:
            # TODO(owner): knock-in records sharing an env instant (0.16.0 zero-gap rule) each carry a trigger level:
            # the instant triggers on the widest one and knocks in on the widest knock-in level, a piecewise stage with
            # the statistics' per-record split.
            raise NotImplementedError(
                "knock-in records sharing one instant are not implemented for a KnockOutResetSnowballOption with a "
                "reset trigger on the PDE engine"
            )
        records = product.resolve_ki_observations(pricing_env)
        levels = product.resolve_reset_trigger_levels(pricing_env)
        if len(records) != len(levels):   # pragma: no cover - the product aligns them one to one
            raise PricingError("reset trigger levels do not align with the knock-in records")
        step_of = layout.time.step_at
        for rec, level in zip(records, levels):
            t = rec.observation_time
            if t is None:
                continue
            if is_close(t, 0.0):
                idx = 0
            elif same_instant(t, tau):
                idx = layout.time.actual_steps
            elif 0.0 < t < tau:
                idx = step_of(t)
            else:
                continue
            if idx in self._ki_observation_indices:
                self._trigger_by_tidx[idx] = float(level)
        missing = sorted(set(self._ki_observation_indices) - set(self._trigger_by_tidx))
        if missing:   # pragma: no cover - the two resolutions read the same records
            raise PricingError(f"knock-in observation steps {missing} have no reset trigger level")

    def _register_same_instant_groups(self, product, pricing_env, layout, tau) -> None:
        """The records of one env instant (0.16.0 D14): each schedule's knock-out records sharing an instant are one
        group in contract order (``same_instant_ko_groups``: a record whose region an earlier one's contains is inert),
        the step's slot holding the group's first record (the discrete knock-in records sharing an instant are the
        base solver's: ``_register_ki_instants``, one knock-in at the widest level). Instants of one record keep
        today's maps."""
        self._pre_ko_groups, self._post_ko_groups = {}, {}
        self._pre_ko_terminal_group = self._post_ko_terminal_group = None
        step_of = layout.time.step_at
        for records, slots, groups, schedule in (
                (self._get_cached_pre_ko_records(pricing_env, product), self._pre_ko_observation_indices,
                 self._pre_ko_groups, "pre"),
                (self._get_cached_post_ko_records(pricing_env, product), self._post_ko_observation_indices,
                 self._post_ko_groups, "post")):
            records = self._filter_observations_by_tau(records, tau)
            if len(records) < 2:
                continue
            for _, effective in SnowballPDESolver._instant_groups(product, records):
                if not effective:
                    continue
                group = tuple(effective) if len(effective) >= 2 else None
                t = float(effective[0].observation_time)
                if same_instant(t, tau):
                    if schedule == "pre":
                        self._pre_ko_terminal_record, self._pre_ko_terminal_group = effective[0], group
                        self._ko_terminal_record = effective[0]
                    else:
                        self._post_ko_terminal_record, self._post_ko_terminal_group = effective[0], group
                    continue
                step = 0 if is_close(t, 0.0) else step_of(t)
                slots[step] = effective[0]
                if schedule == "pre":       # the base map the boundary rows read names the same record
                    self._ko_observation_indices[step] = effective[0]
                if group is not None:
                    groups[step] = group

    def _register_post_ko_observations(
        self,
        product: KnockOutResetSnowballOption,
        pricing_env: PricingEnvironment,
        tau: float,
        step_of=None,
        t_vec=None,
    ) -> None:
        """Post-KI (reset) KO index map — exact lookup on the migrated path.

        Also snapshots the pre-KO maps the parent just built (the V0 surface
        fires the pre schedule; V1 fires the post/reset schedule [§11.7]).
        """
        self._pre_ko_observation_indices = dict(self._ko_observation_indices)
        self._pre_ko_terminal_record = self._ko_terminal_record
        self._has_pre_terminal_ko = self._has_terminal_ko

        self._post_ko_observation_indices.clear()
        self._post_ko_terminal_record = None
        self._has_post_terminal_ko = False

        post_records = self._filter_observations_by_tau(
            self._get_cached_post_ko_records(pricing_env, product), tau
        )
        for rec in post_records:
            obs_time = rec.observation_time
            if is_close(obs_time, 0.0):
                self._post_ko_observation_indices[0] = rec
            elif same_instant(obs_time, tau):
                self._post_ko_terminal_record = rec
                self._has_post_terminal_ko = True
            elif 0.0 < obs_time < tau:
                if step_of is not None:
                    idx = step_of(obs_time)
                else:
                    idx = self._aligned_time_index(
                        t_vec, obs_time, "Post-KO observation"
                    )
                self._post_ko_observation_indices[idx] = rec

    def _post_ki_ko_times(
        self, product: KnockOutResetSnowballOption, tau: float
    ) -> List[float]:
        """Post-KI (reset) KO observation times, interior to (0, tau).

        In the two-surface KO-reset PDE the post-KI KO schedule fires on the V1
        (knocked-in) surface; those dates must be grid nodes exactly [§11.7].
        """
        out = []
        post_schedule = product.post_barrier_config.ko_observation_schedule
        if post_schedule is not None and post_schedule.uses_dates():
            # a schedule stated in dates resolves through the prepared environment, as the pre schedule's
            # does (_ko_coupon_align_times): its raw records carry no year fraction (spec 3B F11)
            out += [
                rec.observation_time
                for rec in self._get_cached_post_ko_records(
                    self._grid_request_environment("post knock-out"), product)
            ]
        elif post_schedule is not None:
            out += [
                rec.observation_time
                for rec in post_schedule.records
                if rec.observation_time is not None
            ]
        elif product.post_barrier_config.ko_observation_dates is not None:
            out += list(product.post_barrier_config.ko_observation_dates)
        return sorted({float(t) for t in out if t is not None and 0.0 < float(t) < tau})

    def _ko_coupon_align_times(
        self, product: KnockOutResetSnowballOption, tau: float
    ) -> List[float]:
        """Pre-KI KO ∪ post-KI (reset) KO — both must align exactly [§11.7]."""
        pre = super()._ko_coupon_align_times(product, tau)
        post = self._post_ki_ko_times(product, tau)
        return sorted(set(pre) | set(post))

    def get_critical_points(
        self, product: KnockOutResetSnowballOption, pricing_env: PricingEnvironment
    ) -> List[float]:
        points = super().get_critical_points(product, pricing_env)
        post_barrier = product.post_barrier_config.ko_barrier
        if isinstance(post_barrier, list):
            points.extend([b for b in post_barrier if b > 0])
        elif post_barrier > 0:
            points.append(post_barrier)
        return sorted(set([p for p in points if p > 0]))

    def _get_barriers(self, product: KnockOutResetSnowballOption) -> List[float]:
        barriers = super()._get_barriers(product)
        post_barrier = product.post_barrier_config.ko_barrier
        if isinstance(post_barrier, list):
            barriers.extend(post_barrier)
        elif post_barrier > 0:
            barriers.append(post_barrier)
        return barriers

    def _set_terminal_condition_v0(self, grid, x_vec, s_vec, product, pricing_env) -> None:
        # the pre-KI contract tenor does not depend on spot: resolve its schedule once, not per node
        tenor = product._resolve_pre_contract_tenor(pricing_env)
        payoffs = np.array(
            [product.get_maturity_payoff_v0(s, pricing_env, contract_tenor=tenor) for s in s_vec]
        )
        # seeded at schedule 1's maturity: its payment's delay factor, the terminal's unless an explicit settlement
        # date governs (spec D33)
        settlement = self._first_schedule_settlement(product, pricing_env)
        delay_df = settlement.delay_df if settlement.settlement_date_governs else self._structured_terminal_delay_df
        grid[:, -1] = payoffs * delay_df
        if self._fold is not None:
            grid[:, -1] += self._fold.no_ki * self._fold.no_ki_df

    # --- the reset trigger's third surface (spec 2026-12-10 N4) ------------------------------------------------------

    def _set_terminal_condition_vt(self, grid, x_vec, s_vec, product, pricing_env) -> None:
        """The triggered, never-knocked-in note at schedule 1's maturity: ``get_maturity_payoff_v0_triggered``, paid as
        V0 is (``_set_terminal_condition_v0``'s delay factor). No folded cash: folding a trigger is refused."""
        tenor = product._resolve_pre_contract_tenor(pricing_env)
        payoffs = np.array(
            [product.get_maturity_payoff_v0_triggered(s, pricing_env, contract_tenor=tenor) for s in s_vec]
        )
        settlement = self._first_schedule_settlement(product, pricing_env)
        delay_df = settlement.delay_df if settlement.settlement_date_governs else self._structured_terminal_delay_df
        grid[:, -1] = payoffs * delay_df

    def _set_boundary_conditions_vt(self, grid, x_vec, s_vec, t_idx, tau, product, pricing_env) -> None:
        """The triggered surface's Dirichlet rows (``_boundary_rows_vt``), stashed for the statistics group."""
        lower, upper = self._boundary_rows_vt(t_idx, tau, product, pricing_env, s_vec)
        self._rows_vt_stash = (t_idx, tau, product, pricing_env, lower, upper)
        grid[0, t_idx] = lower.value
        grid[-1, t_idx] = upper.value

    def _boundary_rows_vt(self, t_idx, tau, product, pricing_env, s_vec):
        """VT's rows at ``t_idx`` with their allocation: ``_boundary_rows_v0``'s rule on schedule 2 and the
        post-trigger rebate -- the knock-out edge pays the next schedule-2 record once it lies beyond every schedule-2
        level, the knock-in edge takes the knocked-in row while a knock-in observation remains
        (``_knock_in_side_row``), any other edge the discounted no-event redemption (``_v0_no_event_row``). A trigger
        is standard-direction only (the product refuses ``is_reverse``)."""
        current_time = self._total_tau - tau
        df_to_maturity = self._df_between_times(
            pricing_env, current_time, self._total_tau
        ) * self._structured_terminal_delay_df
        principal_per_contract = product.initial_price * product.contract_multiplier
        principal = principal_per_contract if product.payoff_config.include_principal else 0.0
        rebate = product.effective_post_trigger_rebate_rate * principal_per_contract
        call_rebate = (
            product.payoff_config.call_rebate_enabled
            and product.payoff_config.call_strike is not None
        )
        if leg_annualized(product, "rebate") and not call_rebate:
            rebate *= product.get_contract_tenor(pricing_env)
        edges = {}
        post_barrier = product.post_barrier_config.ko_barrier
        max_post = max(post_barrier) if isinstance(post_barrier, list) else post_barrier
        if s_vec[-1] >= max_post:
            rec = self._next_post_ko_record_at_time(product, pricing_env, current_time, t_idx)
            payoff = float(rec.payoff or 0.0) if rec is not None else 0.0
            unit = (self._cashflow_value_at_time(pricing_env=pricing_env, cashflow=1.0, current_time=current_time,
                                                 settlement_time=rec.settlement_time) if rec is not None else 0.0)
            ko_payoff = payoff * unit if rec is not None else 0.0
            edges["upper"] = EdgeRow(
                ko_payoff, "v0_upper_ko",
                (RowTerm("KO", unit, None if rec is None else float(rec.observation_time), payoff),))
        for edge in ("lower", "upper"):
            if edge not in edges:
                edges[edge] = self._v0_no_event_row(edge, tau, product, pricing_env, s_vec, principal, rebate,
                                                    df_to_maturity, call_rebate)
        return self._knock_in_side_row(t_idx, tau, product, pricing_env, s_vec, edges["lower"], edges["upper"])

    def _next_post_ko_record_at_time(self, product, pricing_env, current_time: float, t_idx: int):
        """``_next_ko_record_at_time`` on schedule 2: the record observed at ``t_idx``, else the next one ahead (the
        last when none is), else ``None``."""
        record = self._post_ko_observation_indices.get(t_idx)
        if record is not None:
            return record
        records = self._get_cached_post_ko_records(pricing_env, product)
        memo = getattr(self, "_next_post_ko_memo", None)
        if memo is None or memo[0] is not records:
            memo = self._next_post_ko_memo = (records, {})
        key = float(current_time)
        if key in memo[1]:
            return memo[1][key]
        future = [rec for rec in records if self._record_is_non_negative_time(rec)]
        found = None
        if future:
            found = next((rec for rec in future if rec.observation_time > current_time
                          or same_instant(rec.observation_time, current_time)), future[-1])
        memo[1][key] = found
        return found

    def _three_surface_events(self, v0, v1, vt, s_vec, t_idx, num_t, current_time, product, pricing_env,
                              breach=None) -> None:
        """``_two_surface_events`` with the triggered surface ``vt`` (value columns or statistics blocks, in place):
        the staged seeds; schedule 2 on the knocked-in and the triggered surfaces (in force from the trigger
        observation included, D12b); at a knock-in record, while the first contract lives, the trigger transition
        (``_trigger_columns``); schedule 1 on the not-triggered surface last (its knock-out wins the instant, D12a:
        the knock-in is discrete with a trigger, so ``_pre_ko_goes_last`` holds)."""
        if self._v0_seed_idx is not None and t_idx == self._v0_seed_idx:
            v0[...] = self._v0_seed_values if breach is None else breach.seed(v0)
            vt[...] = self._vt_seed_values if breach is None else breach.seed_triggered(vt)

        post_record = self._post_ko_observation_indices.get(t_idx)
        if post_record is not None:
            post_group = self._post_ko_groups.get(t_idx) if self._post_ko_groups else None
            for col, name in ((v1, "ki"), (vt, "trig")):
                if post_group is not None:
                    self._ko_group_columns([col], s_vec, t_idx, post_group, product, pricing_env, current_time,
                                           breach=breach, surfaces=(name,))
                else:
                    self._ko_columns([col], s_vec, t_idx, post_record, product, pricing_env, current_time,
                                     breach=breach, surfaces=(name,))

        v0_live = self._v0_seed_idx is None or t_idx <= self._v0_seed_idx
        if v0_live and t_idx in self._ki_observation_indices:
            self._trigger_columns(v0, v1, vt, s_vec, t_idx, num_t, product)

        pre_record = self._pre_ko_observation_indices.get(t_idx)
        if pre_record is not None:
            pre_group = self._pre_ko_groups.get(t_idx) if self._pre_ko_groups else None
            if pre_group is not None:
                self._ko_group_columns([v0], s_vec, t_idx, pre_group, product, pricing_env, current_time,
                                       breach=breach, surfaces=("alive",))
            else:
                self._ko_columns([v0], s_vec, t_idx, pre_record, product, pricing_env, current_time,
                                 breach=breach, surfaces=("alive",))

    def _three_surface_terminal(self, v0, v1, vt, s_vec, num_t, product, pricing_env, staged, breach=None) -> None:
        """The terminal events with a trigger (``KOResetAdapter.terminal``'s order): schedule 2 on V1 and VT, the
        trigger transition at a maturity knock-in record (not when V0 and VT are staged: they ended earlier),
        schedule 1 on V0 last."""
        if self._has_post_terminal_ko and self._post_ko_terminal_record is not None:
            for col, name in ((v1, "ki"), (vt, "trig")):
                self._terminal_ko_single_columns([col], s_vec, product, pricing_env, self._post_ko_terminal_record,
                                                 name, breach=breach)
        if not staged and (num_t - 1) in self._ki_observation_indices:
            self._trigger_columns(v0, v1, vt, s_vec, num_t - 1, num_t, product)
        if self._has_pre_terminal_ko and self._pre_ko_terminal_record is not None:
            self._terminal_ko_single_columns([v0], s_vec, product, pricing_env, self._pre_ko_terminal_record, "alive",
                                             breach=breach)

    def _trigger_columns(self, v0, v1, vt, s_vec, t_idx, num_t, product) -> None:
        """The trigger transition at a knock-in record, in place: V0 takes V1 at or below the knock-in level, VT
        between it and the trigger level, and keeps itself above; then VT knocks in (``_ki_columns``: VT takes V1 at
        or below the knock-in level). V0's three branches are the record's complete event function -- one pass of
        the cell-average projection (``project_piecewise_event``, the same-instant knock-out groups' map) on
        projected steps, the nodal masks (inclusive at the valuation instant) elsewhere; VT enters with its value
        BEFORE its own knock-in, which the composite function reads. A trigger at the record's knock-in level is the
        plain knock-in (``_ki_columns``) on V0."""
        ki_level = self._resolve_ki_barrier_at_tidx(t_idx)
        trigger = self._trigger_by_tidx[t_idx]
        if is_close(trigger, ki_level):
            self._ki_columns(v0, v1, s_vec, t_idx, num_t, product)
        elif self._event_uses_projection(t_idx):
            x_vec = np.log(np.asarray(s_vec, dtype=float))
            v0[...] = project_piecewise_event(x_vec, [float(np.log(ki_level)), float(np.log(trigger))],
                                              [v1, vt, v0])
        else:
            at_valuation = t_idx == 0
            triggered = self._event_nodal_mask(s_vec, trigger, False, False, at_valuation=at_valuation)
            knocked_in = self._event_nodal_mask(s_vec, ki_level, False, False, at_valuation=at_valuation)
            v0[triggered] = vt[triggered]
            v0[knocked_in] = v1[knocked_in]
        self._ki_columns(vt, v1, s_vec, t_idx, num_t, product)

    def _apply_step_modifications_two_surface(
        self,
        grid_v0: np.ndarray,
        grid_v1: np.ndarray,
        x_vec: np.ndarray,
        s_vec: np.ndarray,
        t_idx: int,
        tau: float,
        product: KnockOutResetSnowballOption,
        pricing_env: PricingEnvironment,
    ) -> None:
        self._two_surface_events(grid_v0[:, t_idx], grid_v1[:, t_idx], s_vec, t_idx, grid_v0.shape[1],
                                 self._total_tau - tau, product, pricing_env)

    def _two_surface_events(self, v0, v1, s_vec, t_idx, num_t, current_time, product, pricing_env,
                            breach=None) -> None:
        """The column form of ``_apply_step_modifications_two_surface`` (spec 3B §5.1): the staged seed,
        the pre schedule on the not-knocked-in surface, the post schedule on the knocked-in one, the
        knock-in, in today's order; ``breach`` as ``_ko_columns``, and its ``seed`` fills the staged
        pre-maturity index."""
        if self._v0_seed_idx is not None and t_idx == self._v0_seed_idx:
            v0[...] = self._v0_seed_values if breach is None else breach.seed(v0)

        pre_record = self._pre_ko_observation_indices.get(t_idx)
        # the first-schedule knock-out wins a tie with a discrete knock-in (see _pre_ko_goes_last)
        pre_ko_last = pre_record is not None and self._pre_ko_goes_last()
        pre_group = self._pre_ko_groups.get(t_idx) if self._pre_ko_groups else None

        def pre_knock_out():
            if pre_group is not None:   # a same-instant group: one stage (0.16.0 D14)
                self._ko_group_columns([v0], s_vec, t_idx, pre_group, product, pricing_env, current_time,
                                       breach=breach, surfaces=("alive",))
            else:
                self._ko_columns([v0], s_vec, t_idx, pre_record, product, pricing_env, current_time,
                                 breach=breach, surfaces=("alive",))

        if pre_record is not None and not pre_ko_last:
            pre_knock_out()

        post_record = self._post_ko_observation_indices.get(t_idx)
        if (
            post_record is not None
            and not product.barrier_config.disable_ko_after_ki
        ):
            post_group = self._post_ko_groups.get(t_idx) if self._post_ko_groups else None
            if post_group is not None:
                self._ko_group_columns([v1], s_vec, t_idx, post_group, product, pricing_env, current_time,
                                       breach=breach, surfaces=("ki",))
            else:
                self._ko_columns([v1], s_vec, t_idx, post_record, product, pricing_env, current_time,
                                 breach=breach, surfaces=("ki",))

        v0_live = self._v0_seed_idx is None or t_idx <= self._v0_seed_idx
        if product.has_ki_barrier and v0_live:
            should_apply_ki = (
                self._ki_continuous or t_idx in self._ki_observation_indices
            )
            if should_apply_ki:
                self._ki_columns(v0, v1, s_vec, t_idx, num_t, product)

        if pre_ko_last:
            pre_knock_out()

    def _pre_ko_goes_last(self) -> bool:
        """Whether a first-schedule knock-out is applied after the knock-in sharing its observation.

        For a DISCRETE knock-in, always: the knocked-in surface does not carry that knock-out, so
        copying it into the not-knocked-in surface would let the knock-in win the tie. A continuously
        monitored knock-in breached at a node was touched before the observation, so it did come
        first and the second schedule is already in force there.
        """
        return not self._ki_continuous

    def _apply_ko_jump_single(
        self,
        grid: np.ndarray,
        s_vec: np.ndarray,
        t_idx: int,
        current_time: float,
        product: KnockOutResetSnowballOption,
        pricing_env: PricingEnvironment,
        ko_record: ResolvedObservationRecord,
        surface: str = "alive",
    ) -> None:
        """One surface's knock-out: ``"alive"`` for the pre schedule, ``"ki"`` for the post schedule."""
        self._ko_columns([grid[:, t_idx]], s_vec, t_idx, ko_record, product, pricing_env, current_time,
                         surfaces=(surface,))

    def _apply_terminal_ko_single(
        self,
        grid: np.ndarray,
        s_vec: np.ndarray,
        product: KnockOutResetSnowballOption,
        pricing_env: PricingEnvironment,
        ko_record: ResolvedObservationRecord,
        surface: str = "alive",
    ) -> None:
        """One surface's terminal knock-out: ``"alive"`` for the pre schedule, ``"ki"`` for the post."""
        self._terminal_ko_single_columns([grid[:, -1]], s_vec, product, pricing_env, ko_record, surface)

    def _terminal_ko_single_columns(self, cols, s_vec, product, pricing_env, ko_record, surface, breach=None):
        """``_terminal_ko_columns`` of one schedule's maturity knock-out on ``cols``: its same-instant group when the
        maturity instant holds one (0.16.0 D14), else its record."""
        group = self._pre_ko_terminal_group if surface == "alive" else self._post_ko_terminal_group
        if group is not None:
            self._terminal_ko_group_columns(cols, s_vec, group, product, pricing_env, breach=breach,
                                            surfaces=(surface,))
        else:
            self._terminal_ko_columns(cols, s_vec, ko_record, product, pricing_env, breach=breach,
                                      surfaces=(surface,))

    def __repr__(self) -> str:
        return "KOResetSnowballPDESolver()"
