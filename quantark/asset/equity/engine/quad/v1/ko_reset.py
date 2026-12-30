"""
Quadrature pricing engine for KO-reset Snowball options.

Uses two value surfaces (V_out/V_in) with separate KO schedules:
- V_out uses pre-KI KO observations
- V_in uses post-KI KO observations

A separate reset trigger (``product.has_reset_trigger``, spec 2026-12-10 N4) adds a third state ``v_trig``: triggered,
not knocked in, on schedule 2, maturing with schedule 1 and paying ``get_maturity_payoff_v0_triggered`` there (seeded
with V_out at the first schedule's end, the same settlement factor). The trigger is observed on the knock-in records: at
each one, while the first schedule lives, V_out takes -- in ONE cell-average projection (``_project_quad_piecewise``,
the same-instant knock-out groups' map) -- V_in below the knock-in level, ``v_trig`` between the knock-in and the
trigger level and itself above (``_trigger_transition``); ``v_trig`` then knocks in to V_in (the KI projection).
Schedule 2 fires on V_in and ``v_trig`` before the transition (in force from the trigger observation included, D12b),
schedule 1 on V_out after it (its knock-out wins the instant, D12a). A record whose trigger is its knock-in level takes
the plain knock-in, so ``v_trig`` is never entered from it. The exact first step and the statistics columns carry the
third state the same way (``_first_step_three_state``; the statistics march the columns backward on all three states,
the forward adjoint pass transposing two). Without a trigger nothing of this runs.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Optional, Sequence

import numpy as np

from quantark.asset.equity.engine.event_stats import TRIGGER_PROBABILITY_NOT_REPORTED, EventStatistics
from quantark.asset.equity.engine.quad.v1.march import _node_sweep
from quantark.asset.equity.engine.settlement_support import (
    first_schedule_payment_time,
    first_schedule_settlement,
    first_schedule_terminal_timing,
    resolve_terminal_timing,
)
from quantark.asset.equity.engine.quad.v1.adapters import (
    resolve_structured_payment_timings,
)
from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine
from quantark.priceenv.term_sampling import make_df_fn
from quantark.asset.equity.product.base_equity_product import BaseEquityProduct
from quantark.asset.equity.product.option.ko_reset_snowball_option import (
    KnockOutResetSnowballOption,
)
from quantark.asset.equity.product.option.observation_schedule import (
    ResolvedObservationRecord,
    same_instant_ki_groups,
    same_instant_ko_groups,
)
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import CouponPayType, ObservationType, PostKOScheduleMode
from quantark.util.exceptions import PricingError, ValidationError
from quantark.util.numerical import (
    Tolerance,
    is_close,
    safe_log,
    same_instant,
    validate_positive,
)


@dataclass(frozen=True)
class _ResetInstant:
    """An env instant holding two or more effective records of one kind (0.16.0 D14 zero-gap rule).

    The records are consecutive observations with zero elapsed time at one spot, processed as ONE unit (CP2 ruling,
    the desk's "the knock-out beats a same-instant discrete knock-in" over the whole instant): every schedule-1
    knock-out record in contract order (the first breached pays), then the knock-in (a knock-in is idempotent at one
    spot: it fires where the spot breaches any record, the widest level), then every schedule-2 knock-out record in
    contract order (a note knocked in now or before). ``pre`` / ``ki`` / ``post``: each kind's effective records in
    contract order -- a record whose breach region an earlier one's of the instant contains is dropped
    (``same_instant_ko_groups`` / ``same_instant_ki_groups``); the last knock-in is the widest.
    """

    time: float
    pre: tuple
    ki: tuple
    post: tuple

    @property
    def pre_records(self) -> list:
        return list(self.pre)

    @property
    def post_records(self) -> list:
        return list(self.post)

    def levels(self, out_live: bool, disable_ko_after_ki: bool) -> list:
        """The barrier levels the instant observes (the exact first step's quadrature levels)."""
        out = [float(pre.barrier) for pre in self.pre if pre.barrier is not None]
        if not disable_ko_after_ki:
            out += [float(post.barrier) for post in self.post if post.barrier is not None]
        if out_live:
            out += [float(ki.barrier) for ki in self.ki]
        return out


class KOResetSnowballQuadEngine(SnowballQuadEngine):
    """
    Quadrature pricing engine for KO-reset Snowball options.
    """

    # This engine reads its price off its OWN surfaces, so the
    # transition readout is not implemented here yet; refuse it rather
    # than report a legacy-readout price under another name.
    supported_readouts = ("legacy_linear", "cubic")

    def price(
        self, product: BaseEquityProduct, pricing_env: PricingEnvironment
    ) -> float:
        return self._converging(lambda: self._price_once(product, pricing_env), None)

    def _folded_solve(self, product, pricing_env, fold) -> float:
        """``price`` never auto-converges on this engine, so neither does the folded solve."""
        return self._converging(lambda: self._price_once(product, pricing_env, fold=fold), None)

    def _auto_converges(self) -> bool:
        """``price`` never runs the ``auto_converge`` ladder here, whatever the params say."""
        return False

    def _bind_ko_reset_fold(self, fold, product, pricing_env, maturity: float):
        """Both schedules' in-life records bound to the overlay: ``({id: amount}, pre, post)``."""
        pre, post = (
            self._fold_in_life(self._resolve_ko_records(product, pricing_env, config), maturity)
            for config in (product.barrier_config, product.post_barrier_config)
        )
        self._refuse_fold_on_reset_instants(self._reset_instants(product, pre, post, ()))
        amounts = self._bind_fold_ko(
            fold, [("pre", rec) for rec in pre] + [("post", rec) for rec in post]
        )
        return amounts, pre, post

    def _price_once(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        *,
        fold=None,
    ) -> float:
        if not isinstance(product, KnockOutResetSnowballOption):
            raise PricingError(
                "KOResetSnowballQuadEngine only supports KnockOutResetSnowballOption, "
                f"got {type(product).__name__}"
            )
        if pricing_env is None:
            raise PricingError("PricingEnvironment is required for KOResetSnowballQuadEngine.")

        self._validate_product(product)
        has_trigger = product.has_reset_trigger

        # Opt-in backward-grid capture for the CVA exposure layer (see SnowballQuadEngine).
        # Reset BEFORE any early return so a terminated bumped re-price cannot leave a
        # previous trade's surfaces behind for the exposure layer to read as if live.
        record_grids = getattr(self, "record_backward_grids", False)
        if record_grids:
            self._backward_grids = {}
            if has_trigger:
                # TODO(owner): the exposure layer reads two states per node; the triggered third is not recorded.
                raise NotImplementedError(
                    "recorded backward grids of a KnockOutResetSnowballOption with a reset trigger are not implemented "
                    "on QUAD V1 (the triggered state has no exposure slab)"
                )

        # The contract's two rules (see KnockOutResetSnowballOption): a knock-in carried from an earlier
        # day has replaced the first schedule by the second for good, so the price is read off the
        # knocked-in surface; and a contract past its first schedule without one has matured.
        carried_knock_in = bool(getattr(product, "_otc_lifecycle_knocked_in", False))
        product.require_alive(pricing_env, carried_knock_in)

        spot = pricing_env.spot
        maturity = product.get_maturity(pricing_env)
        validate_positive(spot, "spot")
        validate_positive(maturity, "maturity", allow_zero=True)
        if maturity <= 0.0:
            self._refuse_expired_fold(fold)
        # Observations AT the valuation instant are decided on the known spot, on the schedule the
        # knock-in state puts in force and with the knock-out winning a tie; the recursion below
        # starts after them (``_merge_times`` drops time zero). This engine used to skip them, and at
        # zero time to maturity returned the never-knocked-in payoff whatever was pending and
        # whatever knock-in the contract carried.
        decision = product.decide_observations_at_valuation(
            spot,
            pricing_env,
            knocked_in=carried_knock_in,
        )
        if decision.knocked_out:
            record = decision.ko_record
            settlement = record.settlement_time
            if product.accrual_config.coupon_pay_type == CouponPayType.EXPIRY:
                # EXPIRY pay: with the note's end -- schedule 1's maturity for a first-schedule knock-out (spec D30)
                settlement = (
                    first_schedule_payment_time(product, pricing_env)
                    if decision.ko_regime == "pre"
                    else resolve_terminal_timing(product, pricing_env).payment_time
                )
            discount = (
                pricing_env.get_discount_factor(settlement)
                if settlement is not None and settlement > 0.0
                else 1.0
            )
            if fold is not None:
                amounts, pre, post = self._bind_ko_reset_fold(fold, product, pricing_env, maturity)
                decided = self._match_record(
                    record.observation_time, pre if decision.ko_regime == "pre" else post
                )
                return (
                    float(record.payoff) + self._folded_amount(amounts, decided)
                ) * float(discount)
            return float(record.payoff) * float(discount)
        self._require_resolvable_time(maturity)
        if maturity <= 0.0:
            # the redemption is cash at its payment time, which a settlement lag puts after this instant
            if has_trigger and decision.triggered and not decision.knocked_in:
                # triggered, never knocked in: the post-trigger rebate (spec 2026-12-10 D11)
                redemption = product.get_maturity_payoff_v0_triggered(spot, pricing_env)
            else:
                redemption = product.get_payoff(spot, pricing_env, knocked_in=decision.knocked_in)
            return float(redemption) * float(resolve_terminal_timing(product, pricing_env).payment_df)
        discrete_ki = not (
            product.barrier_config.ki_continuous
            or product.barrier_config.ki_observation_type == ObservationType.CONTINUOUS
        )
        if discrete_ki:
            # a knock-in observed now replaces the first schedule from here on; a continuously
            # monitored level below the spot stays with the surfaces, which already carry it
            carried_knock_in = decision.knocked_in
        if has_trigger and not carried_knock_in:
            # the reset trigger's three states (a knocked-in note is the two-state march: the trigger is behind it)
            return self._price_triggered(product, pricing_env, triggered_now=bool(decision.triggered), fold=fold, spot=spot,
                                         maturity=float(maturity))

        rate, div, vol = self._market_inputs(pricing_env, product, maturity, finite_div=False)

        pre_ko_records = self._schedule_records(product, pricing_env, product.barrier_config, maturity)
        if not pre_ko_records and not carried_knock_in:
            raise PricingError("Pre-KO observation schedule is empty for KOResetSnowballQuadEngine.")

        post_ko_records = self._schedule_records(product, pricing_env, product.post_barrier_config, maturity)
        # An empty schedule 2 (aged past its last date, spec 2026-10-07) is legal: a knock-in
        # then leaves no knock-out before maturity. An empty knock-in side folds away too.
        all_ko_records = [*pre_ko_records, *post_ko_records]
        payment_timings = resolve_structured_payment_timings(
            product,
            pricing_env,
            all_ko_records,
        )
        event_delay_by_record = {
            id(record): float(delay_df)
            for record, delay_df in zip(
                all_ko_records,
                payment_timings.event_delay_dfs,
            )
        }
        ki_continuous = self._ki_continuous(product)
        ki_records: Sequence = []
        if product.has_ki_barrier and not ki_continuous and not carried_knock_in:
            ki_records = product.resolve_ki_observations(pricing_env)
        instants = self._reset_instants(product, pre_ko_records, post_ko_records, ki_records)

        fold_ko: Optional[dict] = None
        if fold is not None:
            self._refuse_fold_on_reset_instants(instants)
            fold_ko = self._bind_fold_ko(
                fold,
                [("pre", rec) for rec in self._fold_in_life(pre_ko_records, maturity)]
                + [("post", rec) for rec in self._fold_in_life(post_ko_records, maturity)],
            )

        # When recording for CVA exposure, diffuse through (and record at) delayed KO
        # settlement times from BOTH the pre-KI and post-KI schedules (no-event nodes).
        march = self._reset_march(
            pricing_env, product, pre_ko_records, post_ko_records, ki_records, spot=spot, maturity=maturity,
            rate=rate, div=div, vol=vol, ki_continuous=ki_continuous, carried_knock_in=carried_knock_in,
            settlement_records=list(pre_ko_records) + list(post_ko_records) if record_grids else None,
        )
        times = march.times
        math_utils, grid, spot_grid = march.math_utils, march.grid, march.spot_grid

        terminal = payment_timings.terminal
        pre_maturity = float(product.get_pre_maturity_time(pricing_env))

        def terminal_in(spot_values):
            v_in_cash = self._maturity_payoff_v1_cash(product, pricing_env, spot_values)
            if fold is not None:
                v_in_cash = v_in_cash + fold.bind_terminal(
                    "ki", terminal.determination_time, terminal.payment_time
                )
            return v_in_cash * terminal.delay_df

        v_in = terminal_in(spot_grid)
        # The not-yet-knocked-in contract matures on the PRE-KI schedule; only a
        # knocked-in one runs on to `maturity`. Seeding v_out at the end of the
        # grid would price it through a period it can never reach, so it is
        # seeded when the sweep reaches pre_maturity and is identically zero
        # above -- which is its true value there, the contract having already
        # terminated in that state.
        # The note that ends with schedule 1 is paid on the explicit settlement date when booked (spec D33),
        # else the terminal settlement lag after schedule 1's maturity (``first_schedule_settlement``).
        first_schedule = first_schedule_settlement(product, pricing_env, terminal)

        def terminal_out(spot_values):
            v_out_terminal = self._maturity_payoff_v0_cash(product, pricing_env, spot_values) * (
                first_schedule.delay_df if first_schedule.settlement_date_governs
                else payment_timings.terminal.delay_df)
            if fold is not None:
                # Folded cash of the alive branch is paid with the note (the fold structure's slot),
                # discounted from there to the pre-maturity by its own exact ratio; the product's own
                # redemption keeps its discount.
                no_ki_payment = (first_schedule.payment_time if first_schedule.settlement_date_governs
                                 else pre_maturity + (terminal.payment_time - terminal.determination_time))
                no_ki_cash = fold.bind_terminal("no_ki", pre_maturity, no_ki_payment)
                v_out_terminal = v_out_terminal + no_ki_cash * (
                    pricing_env.get_discount_factor(no_ki_payment)
                    / pricing_env.get_discount_factor(pre_maturity)
                )
            return v_out_terminal

        v_out_terminal = terminal_out(spot_grid)
        v_out = np.zeros_like(v_out_terminal)
        first_exact = self._first_step_exact(float(march.tau[1]), math_utils.h)
        first_event = first_pre = first_levels = first_out_live = None
        v_out_seeded = False

        log_ki_barrier = self._log_continuous_ki_barrier(product, spot) if ki_continuous else None
        bridge = (log_ki_barrier, product.is_reverse) if ki_continuous and log_ki_barrier is not None else None

        smoothing_width = self._resolve_event_smoothing_width(math_utils, product)

        def ko_cash(record):
            if record is None:
                return 0.0
            extra = 0.0 if fold_ko is None else fold_ko[id(record)]
            return (record.payoff + extra) * event_delay_by_record[id(record)]

        def observe(step_index, obs_time, state):
            """The node's events on ``(v_out, v_in)``: v_out seeded on reaching schedule 1's end, the exact first
            step's inputs at step 1, the post-event surfaces recorded for the exposure layer."""
            nonlocal v_out_seeded, first_event, first_pre, first_levels, first_out_live
            v_out, v_in = state
            out_live = self._first_schedule_live(obs_time, pre_maturity)
            seed_now = out_live and not v_out_seeded
            if seed_now:
                v_out = v_out_terminal.copy()
                v_out_seeded = True

            pre_record = self._match_record(obs_time, pre_ko_records)
            post_record = self._match_record(obs_time, post_ko_records)
            instant = self._reset_instant_at(obs_time, instants)

            group_values = None
            if instant is not None:
                # the zero-gap instant (D14): each knock-out record pays its own cash
                group_values = {id(rec): ko_cash(rec) for rec in instant.pre_records + instant.post_records}

            if step_index == 1 and (first_exact or self._spot_curve is not None):
                # the pre-event states at the first event: a state seeded here holds its maturity seed exactly
                first_pre = (
                    None if (seed_now or not out_live) else v_out.copy(),
                    None if len(times) == 1 else v_in.copy(),
                )
                first_out_live = out_live
                first_levels = self._reset_first_levels(
                    product, obs_time, out_live, pre_record, post_record, ki_records, instant,
                    bridged=bool(bridge is not None and out_live),
                )

                def first_event(y, out_y, in_y, _t=obs_time, _live=out_live,
                                _pre=ko_cash(pre_record), _post=ko_cash(post_record),
                                _instant=instant, _values=group_values):
                    return self._apply_reset_observation(
                        product, y, spot * np.exp(y), spot, 0.0, out_y, in_y,
                        _t, _live, pre_ko_records, post_ko_records, ki_records,
                        ki_continuous, log_ki_barrier, _pre, _post,
                        instant=_instant, instant_values=_values,
                    )

            v_out, v_in = self._apply_reset_observation(
                product, grid, spot_grid, spot, smoothing_width, v_out, v_in,
                obs_time, out_live, pre_ko_records, post_ko_records, ki_records,
                ki_continuous, log_ki_barrier, ko_cash(pre_record), ko_cash(post_record),
                instant=instant, instant_values=group_values,
            )

            # Post-event continuation surfaces at obs_time (v_out = pre-KI/not-yet-KI,
            # v_in = post-KI/knocked-in), before diffusing back to the previous step.
            if record_grids:
                self._backward_grids[float(obs_time)] = (
                    spot_grid.copy(), v_in.copy(), v_out.copy())
            return v_out, v_in

        v_out, v_in = self._march_backward(
            march, (v_out, v_in), observe=observe, bridge=bridge,
            diffuse=self._reset_diffuse(math_utils, bridge, pre_maturity),
        )

        first_value = None
        if first_event is not None and (carried_knock_in or first_out_live):
            def read_first_step(centres):
                fs, out_y, in_y = self._first_step_nodes(
                    math_utils, spot, *march.first_coefficients, first_levels, first_pre,
                    lambda values: (terminal_in(values), terminal_out(values)), first_event,
                    touch=bridge if first_out_live else None, terminal_product=product, pricing_env=pricing_env,
                    centres=centres)
                return fs.centre_derivatives(in_y) if carried_knock_in else fs.centre_derivatives(out_y, in_y)

            self._offer_first_step(grid, spot, read_first_step)
        if first_event is not None and first_exact:
            # the exact first step (S3b): F at the spot is the price, F near the first event's barriers the t=0 values
            v_out, v_in, first_out, first_in = self._first_step_two_state(
                math_utils, spot, *march.first_coefficients, first_levels,
                first_pre, lambda values: (terminal_in(values), terminal_out(values)), first_event, v_out, v_in,
                touch=bridge if first_out_live else None,
                terminal_product=product, pricing_env=pricing_env,
            )
            if not first_out_live:
                v_out = np.zeros_like(v_out)             # never seeded: the first schedule had ended
            first_value = first_in if carried_knock_in else first_out

        if record_grids:
            self._backward_grids[0.0] = (spot_grid.copy(), v_in.copy(), v_out.copy())

        if not v_out_seeded and not carried_knock_in:
            # The first schedule ends at the valuation instant, which has no step of its own (``_merge_times``
            # drops time zero), so v_out was never seeded and read 0. Its last observation is decided above; a
            # knock-in now (continuously monitored, the level at the spot) runs on the second schedule, and a
            # contract not knocked in has matured here on the known spot, its redemption determined now and paid
            # as Monte Carlo pays it (review 2026-09-21 R9).
            if decision.knocked_in:
                carried_knock_in = True
            else:
                timing = first_schedule_terminal_timing(product, pricing_env, determination_time=pre_maturity)
                redemption = product.get_maturity_payoff_v0(spot, pricing_env=pricing_env)
                if fold is not None:
                    redemption = float(redemption) + fold.bind_terminal(
                        "no_ki", pre_maturity, timing.payment_time
                    )
                return float(redemption) * float(timing.payment_df)

        # This engine always read the not-knocked-in surface, so a knocked-in contract was priced as if
        # its first schedule were still in force.
        value_surface = v_in if carried_knock_in else v_out
        self._last_spot_greeks_grid = (spot_grid.copy(), value_surface.copy())
        if first_value is not None:
            return float(first_value)
        return math_utils.interpolate(value_surface, x=0.0)

    def _apply_reset_observation(
        self, product, grid, spot_grid, spot, smoothing_width, v_out, v_in,
        obs_time, out_live, pre_ko_records, post_ko_records, ki_records,
        ki_continuous, log_ki_barrier, pre_value, post_value, *, instant=None, instant_values=None, unreachable=None,
    ):
        """Shared price/statistics event ordering, including overlapping barriers.

        ``unreachable``: ids of the solve's knock-out records whose trigger the reachability filter suppressed
        (``None``: the set ``_reset_march`` recorded for the solve in progress). The adjoint pass replays logged event
        closures after the statistics call has run a nested ``price`` solve, so those closures pass their own solve's
        set explicitly (``_reset_statistics_event``).

        ``instant``: the zero-gap instant at ``obs_time`` (``_reset_instants``), applied by ``_apply_reset_instant``
        with ``instant_values`` (``{id(record): knock-out value}``) in place of ``pre_value`` / ``post_value``.

        Knock-outs (0.16.0 D1): on the lattice under ``event_projection=CELL_AVERAGE`` (the default) each record is
        Snowball's dual-cell projection of the complete event (``_project_quad_event``); under NODAL events, and on
        the exact first step's quadrature nodes (pointwise, width 0), the nodal weight (cosine smoothing over
        ``smoothing_width``, a node mask at width 0) as before. The one event map serves price, statistics, the exact
        first step and the adjoint pass (``_reset_statistics_event``)."""
        if unreachable is None:
            unreachable = self._unreachable_ko_ids
        if instant is not None:
            return self._apply_reset_instant(
                product, grid, spot_grid, spot, smoothing_width, v_out, v_in, instant, out_live,
                ki_continuous, log_ki_barrier, instant_values, unreachable=unreachable,
            )
        disable_ko_after_ki = product.barrier_config.disable_ko_after_ki
        projected = self._projected_knock_outs()
        pre_ko_weight = None
        pre_ko_last = False
        pre_ko_record = self._reachable_record(self._match_record(obs_time, pre_ko_records), unreachable)
        if pre_ko_record is not None:
            ko_value = pre_value
            ko_weight = None
            if not projected:
                ko_weight = self._smooth_step_weight(
                    grid,
                    pre_ko_record.barrier,
                    spot,
                    smoothing_width,
                    trigger_is_down=product.is_reverse,
                )
                if ko_weight is None:
                    ko_mask = (
                        spot_grid <= pre_ko_record.barrier
                        if product.is_reverse
                        else spot_grid >= pre_ko_record.barrier
                    )
                    ko_weight = ko_mask.astype(float)

            pre_ko_weight = ko_weight
            pre_ko_value = ko_value
            # The first-schedule knock-out wins a tie with a knock-in OBSERVED at the same
            # instant. The knocked-in surface never carries that knock-out (it carries the second
            # schedule's), so a knock-in copy made after it would overwrite it wherever both
            # levels are breached: next to a discrete knock-in it is applied last, below. (A
            # continuously monitored knock-in breached at a node was touched before the
            # observation. The two events write disjoint nodes unless the first-schedule level
            # is at or below the knock-in level.)
            pre_ko_last = bool(
                out_live
                and not ki_continuous
                and self._match_record(obs_time, ki_records) is not None
            )
            if not pre_ko_last:
                v_out = (
                    self._project_reset_knock_out(grid, spot, v_out, pre_ko_record.barrier, ko_value,
                                                  product.is_reverse)
                    if projected else ko_weight * ko_value + (1.0 - ko_weight) * v_out
                )

        post_ko_record = self._reachable_record(self._match_record(obs_time, post_ko_records), unreachable)
        if post_ko_record is not None and not disable_ko_after_ki:
            ko_value = post_value
            if projected:
                v_in = self._project_reset_knock_out(grid, spot, v_in, post_ko_record.barrier, ko_value,
                                                     product.is_reverse)
            else:
                ko_weight = self._smooth_step_weight(
                    grid,
                    post_ko_record.barrier,
                    spot,
                    smoothing_width,
                    trigger_is_down=product.is_reverse,
                )
                if ko_weight is None:
                    ko_mask = (
                        spot_grid <= post_ko_record.barrier
                        if product.is_reverse
                        else spot_grid >= post_ko_record.barrier
                    )
                    ko_weight = ko_mask.astype(float)

                v_in = ko_weight * ko_value + (1.0 - ko_weight) * v_in

        if out_live and ki_continuous and log_ki_barrier is not None:
            ki_mask = (
                spot_grid >= product.barrier_config.ki_barrier
                if product.is_reverse
                else spot_grid <= product.barrier_config.ki_barrier
            )
            v_out[..., ki_mask] = v_in[..., ki_mask]
        elif out_live and ki_records:
            ki_record = self._match_record(obs_time, ki_records)
            if ki_record is not None:
                # Resolution-aware smoothed KI transition (same O(h)
                # bias fix as SnowballQuadEngine), narrowed by the
                # pre-KO weight on simultaneous observations -- the breach
                # fraction under projected knock-outs (as Snowball's). (A
                # same-date first-schedule knock-out is applied last, so the
                # narrowing is not reached; the cell-average blend projects
                # the whole branches and takes no weight.)
                if not pre_ko_last and pre_ko_record is not None and projected:
                    pre_ko_weight = self._event_weight(
                        grid, pre_ko_record.barrier, spot, smoothing_width, trigger_is_down=product.is_reverse)
                v_out = self._blend_ki_transition(
                    v_out,
                    v_in,
                    grid,
                    spot_grid,
                    ki_record.barrier,
                    spot,
                    smoothing_width,
                    product.is_reverse,
                    ko_weight=None if pre_ko_last else pre_ko_weight,
                )

        if pre_ko_last:
            v_out = (
                self._project_reset_knock_out(grid, spot, v_out, pre_ko_record.barrier, pre_ko_value,
                                              product.is_reverse)
                if projected else pre_ko_weight * pre_ko_value + (1.0 - pre_ko_weight) * v_out
            )

        return v_out, v_in

    def _projected_knock_outs(self) -> bool:
        """Whether this event map applies knock-outs by the cell-average projection (0.16.0 D1): under
        ``event_projection=CELL_AVERAGE`` on the lattice. NODAL events, and the exact first step's quadrature nodes
        (``_pointwise``: each node on its own side of the barrier, width 0), keep the nodal weights."""
        return self._use_cell_average_events() and not self._pointwise_events

    def _project_reset_knock_out(self, grid, spot, surface, barrier, value, is_reverse: bool):
        """One knock-out record on ``surface`` by Snowball's dual-cell projection (``_project_quad_event``): the
        breach branch ``value`` (a scalar, or one value per row and node) above the barrier (below, reverse)."""
        surface = np.asarray(surface, dtype=float)
        value = np.asarray(value, dtype=float)
        if surface.ndim > 1 and value.ndim == 0:
            # stacked columns (the adjoint probes) against one cash value: the projection core moves the spatial
            # axis of both branches
            value = np.full(surface.shape, float(value))
        return self._project_quad_event(grid, barrier, spot, v_survive=surface, v_breach=value,
                                        breach_up=not is_reverse)

    def _apply_reset_instant(self, product, grid, spot_grid, spot, width, v_out, v_in, instant, out_live,
                             ki_continuous, log_ki_barrier, values, *, unreachable=frozenset()):
        """A zero-gap instant (0.16.0 D14, ``_ResetInstant``) as one unit. Backward, the schedule-2 knock-outs on the
        knocked-in surface in reverse contract order, then ONE knock-in at the instant's widest level (blended /
        projected as a single record's), then the schedule-1 knock-outs on the not-knocked-in surface in reverse
        contract order -- so forward the first schedule-1 record breached pays, the knock-out beating the instant's
        knock-in, and a note knocked in at the instant meets its schedule-2 records. Knock-out weights are per node
        (exact on hard masks and pointwise), as ``_apply_reset_observation``'s; ``values``: ``{id(record): knock-out
        value}``.

        Projected knock-outs (0.16.0 D1, ``_projected_knock_outs``): one schedule's records of the instant are one
        pass of Snowball's piecewise group projection (``_knock_out_group``: the first record in contract order whose
        barrier is breached takes the value); a schedule with one record is ``_project_reset_knock_out``."""
        disable = product.barrier_config.disable_ko_after_ki
        reverse = bool(product.is_reverse)

        def knock_out_schedule(surface, records):
            return self._reset_knock_out_schedule(grid, spot_grid, spot, width, surface, records, values, reverse,
                                                  unreachable)

        if not disable:
            v_in = knock_out_schedule(v_in, instant.post)
        if instant.ki and out_live and not ki_continuous:
            v_out = self._blend_ki_transition(
                v_out, v_in, grid, spot_grid, float(instant.ki[-1].barrier), spot, width, reverse,
            )
        v_out = knock_out_schedule(v_out, instant.pre)

        if out_live and ki_continuous and log_ki_barrier is not None:
            ki_mask = (
                spot_grid >= product.barrier_config.ki_barrier
                if reverse
                else spot_grid <= product.barrier_config.ki_barrier
            )
            v_out[..., ki_mask] = v_in[..., ki_mask]
        return v_out, v_in

    def _reset_knock_out_schedule(self, grid, spot_grid, spot, width, surface, records, values, reverse: bool,
                                  unreachable):
        """One schedule's knock-out records of a zero-gap instant on ``surface`` (``_apply_reset_instant``): the
        reachable records, nodal weights in reverse contract order, or (projected knock-outs) one pass of Snowball's
        piecewise group projection; ``values``: ``{id(record): knock-out value}``."""
        records = [record for record in records if self._reachable_record(record, unreachable) is not None]
        if not records:
            return surface
        if not self._projected_knock_outs():
            for record in reversed(records):
                weight = self._smooth_step_weight(grid, record.barrier, spot, width, trigger_is_down=reverse)
                if weight is None:
                    weight = (spot_grid <= record.barrier if reverse else spot_grid >= record.barrier).astype(float)
                surface = weight * values[id(record)] + (1.0 - weight) * surface
            return surface
        if len(records) == 1:
            return self._project_reset_knock_out(grid, spot, surface, records[0].barrier, values[id(records[0])],
                                                 reverse)
        return self._knock_out_group(grid, spot, width, surface,
                                     tuple((None, record, values[id(record)]) for record in records), reverse)

    def _reset_instants(self, product, pre_ko_records, post_ko_records, ki_records) -> list:
        """The env instants holding two or more effective records of one kind (``_ResetInstant``, 0.16.0 D14), in
        time order; empty when none does (the recursion then runs exactly as before).

        Per instant (``same_instant`` to its first record, the helper's grouping rule): a schedule's record whose
        breach region an earlier one's of the instant contains can never trigger first and is dropped
        (``same_instant_ko_groups``); so is a knock-in record whose region an earlier one's contains
        (``same_instant_ki_groups``: the note is knocked in already). An instant left with at most one record of each
        kind keeps the single-date step, whose same-date order (schedule-1 knock-out, the knock-in, schedule-2
        knock-out) is the instant unit's.

        Raises:
            PricingError: two or more effective records of one kind on one instant without observation dates (no
                contract order).
        """
        tagged = ([("pre", r) for r in pre_ko_records] + [("ki", r) for r in ki_records]
                  + [("post", r) for r in post_ko_records])
        tagged = [item for item in tagged if item[1].observation_time is not None]
        if len(tagged) < 2:
            return []
        ordered = sorted(enumerate(tagged), key=lambda pair: (float(pair[1][1].observation_time), pair[0]))
        runs: list = []
        anchor = None
        for _, item in ordered:
            t = float(item[1].observation_time)
            if anchor is None or not same_instant(t, anchor):
                runs.append([])
                anchor = t
            runs[-1].append(item)
        reverse = bool(product.is_reverse)
        instants = []
        for run in runs:
            if len(run) < 2:
                continue
            pre = [r for kind, r in run if kind == "pre"]
            ki = [r for kind, r in run if kind == "ki"]
            post = [r for kind, r in run if kind == "post"]
            pre = same_instant_ko_groups(pre, reverse)[0] if pre else []
            ki = [r for r in same_instant_ki_groups(ki, reverse)[0] if r.barrier is not None] if ki else []
            post = same_instant_ko_groups(post, reverse)[0] if post else []
            if max(len(pre), len(ki), len(post)) < 2:
                continue
            where = f"t={float(run[0][1].observation_time)!r}"
            for group in (pre, ki, post):
                if len(group) >= 2 and any(r.observation_date is None for r in group):
                    raise PricingError(
                        f"KO-reset QUAD V1: the records sharing the env instant {where} cannot be put in contract "
                        "order (a record has no observation date)"
                    )
            instants.append(_ResetInstant(time=float(run[0][1].observation_time), pre=tuple(pre), ki=tuple(ki),
                                          post=tuple(post)))
        return instants

    @staticmethod
    def _narrower_knock_ins(instant, out_live: bool, ki_continuous: bool) -> tuple:
        """The instant at each narrower effective knock-in level (all but the widest, contract order): the event maps
        whose first knock-in masses split the instant's knock-in per record (``adjoint.EventStep.ki_parts``)."""
        if instant is None or len(instant.ki) < 2 or not out_live or ki_continuous:
            return ()
        return tuple(replace(instant, ki=instant.ki[:k + 1]) for k in range(len(instant.ki) - 1))

    @staticmethod
    def _reset_instant_at(obs_time: float, instants: Sequence) -> Optional[_ResetInstant]:
        for instant in instants:
            if same_instant(float(obs_time), instant.time):
                return instant
        return None

    @staticmethod
    def _refuse_fold_on_reset_instants(instants: Sequence) -> None:
        """Cash-leg folding onto an instant holding two or more effective knock-out records of one schedule (0.16.0
        D10): the binder is one to one by (schedule, time); refused, naming the records."""
        for instant in instants:
            for records in (instant.pre_records, instant.post_records):
                if len(records) >= 2:
                    named = ", ".join(r.observation_date.date().isoformat() for r in records)
                    raise ValidationError(
                        f"cash-leg folding cannot bind the knock-out records {named} sharing one env instant: each "
                        "pays its own cash at that instant (an open item); price the legs on the event route"
                    )

    @staticmethod
    def _index_of(record, records: Sequence) -> int:
        """``record``'s position in ``records`` by identity (records of one instant may compare equal by value)."""
        for index, candidate in enumerate(records):
            if candidate is record:
                return index
        raise PricingError("KO-reset QUAD V1: a record of the instant is not on its schedule")

    #: ids of this solve's knock-out records the reachability filter suppressed (set by ``_reset_march``)
    _unreachable_ko_ids: frozenset = frozenset()

    @staticmethod
    def _reachable_record(record, unreachable: frozenset):
        """``record``, or ``None`` when the solve's reachability filter suppressed its trigger (``unreachable``: the
        solve's suppressed record ids; Snowball's semantics: the observation's node stays on the time grid, only the
        knock-out is not applied)."""
        if record is not None and id(record) in unreachable:
            return None
        return record

    def _align_to_the_level_in_force(self, spot, product, carried_knock_in: bool, ko_candidates_override=None):
        """The lattice is pinned to the knock-out level in force: the second schedule's once knocked in.

        Pinned to the first schedule's level, a knocked-in contract converged at first order in the
        spacing (5e-3 at 2001 nodes, against 1e-4 for the same claim written as a knocked-in snowball).
        ``ko_candidates_override``: the reachable record levels of the schedule in force (``_reset_march``, as Snowball
        aligns); ``None``: the schedule's configured ``ko_barrier``.
        """
        if ko_candidates_override is not None:
            return self._select_alignment_log(spot, product, ko_candidates_override=ko_candidates_override)
        if not carried_knock_in:
            return self._select_alignment_log(spot, product)
        levels = product.post_barrier_config.ko_barrier
        return self._select_alignment_log(
            spot,
            product,
            ko_candidates_override=levels if isinstance(levels, list) else [levels],
        )

    def _schedule_records(self, product, pricing_env, config, maturity: float) -> list:
        """One schedule's knock-out records (``config``: the first or the second barrier config) up to ``maturity``."""
        records = self._resolve_ko_records(product, pricing_env, config)
        return [
            rec
            for rec in records
            if rec.observation_time <= maturity
            or same_instant(rec.observation_time, maturity)
        ]

    def _reset_march(self, pricing_env, product, pre_ko_records, post_ko_records, ki_records, *, spot, maturity,
                     rate, div, vol, ki_continuous, carried_knock_in, settlement_records=None, extra_levels=()):
        """The march of both schedules (``_march_times`` + ``_march_setup``): every record's instant, the lattice
        pinned to the knock-out level in force (``_align_to_the_level_in_force``; ``carried_knock_in``: schedule 2 is
        in force). ``settlement_records``: the exposure layer's delayed-settlement nodes (``None``: none).
        ``extra_levels``: further ``(time, level)`` observations for the kernel guard (the reset trigger's levels)."""
        ki_times = [rec.observation_time for rec in ki_records]
        times = self._march_times(
            pricing_env,
            [rec.observation_time for rec in pre_ko_records]
            + [rec.observation_time for rec in post_ko_records],
            ki_times,
            maturity,
            ki_continuous=ki_continuous,
            settlement_records=settlement_records,
        )
        records = [*pre_ko_records, *post_ko_records]
        n_pre = len(pre_ko_records)

        def lattice_targets(reachable):
            # Snowball's reachability semantics (0.18.0, R6 closed): the alignment candidates are the reachable
            # record levels of the schedule in force (a record whose trigger lies beyond the Gaussian reach envelope
            # at its own time leaves them); the barrier logs stay contractual.
            in_force = (zip(post_ko_records, reachable[n_pre:]) if carried_knock_in
                        else zip(pre_ko_records, reachable[:n_pre]))
            override = [float(record.barrier) for record, active in in_force
                        if active and record.barrier is not None]
            return (
                self._align_to_the_level_in_force(spot, product, carried_knock_in, ko_candidates_override=override),
                self._barrier_logs(
                    spot,
                    [record.barrier for record in pre_ko_records],
                    [record.barrier for record in post_ko_records],
                    [record.barrier for record in ki_records],
                    product.barrier_config.ki_barrier,
                ),
            )

        # sized on the term vol (the largest step vol, as Snowball and Phoenix), the reachability filter run over
        # both schedules; ``record_ignored`` indexes ``schedule 1 + schedule 2`` in contract order
        march = self._march_setup(
            pricing_env, product, times, spot=spot, maturity=maturity, rate=rate, div=div, vol=vol,
            ki_times=ki_times, lattice_targets=lattice_targets,
            level_groups=((pre_ko_records, post_ko_records, ki_records)
                          + ((tuple(extra_levels),) if extra_levels else ())),
            reachability_records=records, record_ignored=True,
        )
        self._unreachable_ko_ids = frozenset(
            id(record) for record, active in zip(records, march.reachable_ko) if not active)
        return march

    @staticmethod
    def _first_schedule_live(obs_time: float, pre_maturity: float) -> bool:
        """``out_live``: the not-yet-knocked-in state (the first schedule) still lives at ``obs_time``."""
        return obs_time < pre_maturity or same_instant(obs_time, pre_maturity)

    def _reset_diffuse(self, math_utils, bridge, pre_maturity: float):
        """The marches' ``diffuse`` hook: both states rolled back one step, except that ``v_out`` is held once the
        node is past the first schedule's end (``out_live`` false: in that state the contract has already matured,
        v_out is identically zero there)."""
        def diffuse(step_index, obs_time, step, state):
            v_out, v_in = state
            return self._diffuse_two_state(
                v_out, v_in, step, math_utils, bridge,
                diffuse_out=self._first_schedule_live(obs_time, pre_maturity),
            )
        return diffuse

    def _reset_first_levels(self, product, obs_time, out_live, pre_record, post_record, ki_records, instant, *,
                            bridged: bool) -> list:
        """The barrier levels of the exact first step's quadrature: the node's first-schedule record, its second-
        schedule record (unless ``disable_ko_after_ki``), its knock-in while the first schedule lives, and the
        continuously monitored knock-in level when ``bridged``; at a zero-gap instant (D14) every level it observes."""
        disable_ko_after_ki = product.barrier_config.disable_ko_after_ki
        ki_record = self._match_record(obs_time, ki_records) if ki_records else None
        if instant is not None:
            return instant.levels(out_live, disable_ko_after_ki) + [product.barrier_config.ki_barrier] * bridged
        return [
            level for level in (
                pre_record.barrier if pre_record is not None else None,
                post_record.barrier if post_record is not None and not disable_ko_after_ki else None,
                ki_record.barrier if ki_record is not None and out_live else None,
                product.barrier_config.ki_barrier if bridged else None,
            ) if level is not None
        ]

    # --- the reset trigger's third state (spec 2026-12-10 N4) --------------------------------------------------------

    @staticmethod
    def _trigger_unavailable(product) -> dict:
        """``unavailable`` seeded for a contract with a reset trigger: its probability is not a statistic of the family
        (D13, ``TRIGGER_PROBABILITY_NOT_REPORTED``); empty without one."""
        if getattr(product, "has_reset_trigger", False):
            return {"trigger_probability": TRIGGER_PROBABILITY_NOT_REPORTED}
        return {}

    @staticmethod
    def _reset_trigger_levels(product, pricing_env, ki_records) -> dict:
        """``{id(record): trigger level}`` for every knock-in record (``resolve_reset_trigger_levels``: one level per
        ``resolve_ki_observations`` record, same order; ``ki_records`` is that resolution).

        Raises:
            NotImplementedError: two knock-in records at one env instant (the zero-gap rule) -- not implemented with
                a trigger.
        """
        levels = product.resolve_reset_trigger_levels(pricing_env)
        if len(levels) != len(ki_records):   # pragma: no cover - the product aligns them one to one
            raise PricingError("reset trigger levels do not align with the knock-in records")
        timed = sorted(float(r.observation_time) for r in ki_records
                       if r.observation_time is not None
                       and (float(r.observation_time) > 0.0 or same_instant(float(r.observation_time), 0.0)))
        for earlier, later in zip(timed, timed[1:]):
            if same_instant(earlier, later):
                # TODO(owner): knock-in records sharing an env instant (0.16.0 zero-gap rule) each carry a trigger
                # level: the instant triggers on the widest one and knocks in on the widest knock-in level, with the
                # statistics' per-record split.
                raise NotImplementedError(
                    "knock-in records sharing one instant are not implemented for a KnockOutResetSnowballOption with "
                    "a reset trigger on QUAD V1"
                )
        return {id(record): float(level) for record, level in zip(ki_records, levels)}

    @staticmethod
    def _trigger_observations(ki_records, trigger_of: dict) -> tuple:
        """``(time, level)`` of every trigger observation: the kernel guard's observed levels (``_observed_levels``)."""
        return tuple((record.observation_time, trigger_of[id(record)]) for record in ki_records)

    def _maturity_payoff_v0_triggered_cash(self, product, pricing_env, spot_values) -> np.ndarray:
        """The triggered, never-knocked-in maturity redemption ``product.get_maturity_payoff_v0_triggered`` at each of
        ``spot_values``."""
        return self._terminal_cash("v0_triggered", product, pricing_env, spot_values, {}, lambda: _node_sweep(
            product, spot_values,
            lambda spot_value: product.get_maturity_payoff_v0_triggered(spot_value, pricing_env=pricing_env),
        ))

    def _trigger_transition(self, grid, spot_grid, spot, width, v_out, v_in, v_trig, ki_level: float,
                            trigger_level: float):
        """The not-triggered state at a knock-in record (standard direction: the product refuses a reverse trigger):
        V_in at or below the knock-in level, ``v_trig`` between it and the trigger level, ``v_out`` above -- the
        record's complete event function, one pass of the piecewise cell-average projection on the lattice (the
        same-instant knock-out groups' map); nodal weights (nested: the knock-in region inside the trigger's), or
        pointwise on the exact first step's nodes, otherwise. ``v_trig`` enters BEFORE its own knock-in. A trigger at
        the record's knock-in level is the plain knock-in (``_blend_ki_transition``): ``v_trig`` is never entered."""
        if is_close(trigger_level, ki_level):
            return self._blend_ki_transition(v_out, v_in, grid, spot_grid, ki_level, spot, width, False)
        if self._use_cell_average_events() and not self._pointwise_events:
            breaks = [safe_log(float(ki_level) / float(spot)), safe_log(float(trigger_level) / float(spot))]
            return self._project_quad_piecewise(grid, breaks, [v_in, v_trig, v_out])
        w_trigger = self._event_weight(grid, trigger_level, spot, width, trigger_is_down=True)
        w_ki = self._event_weight(grid, ki_level, spot, width, trigger_is_down=True)
        v_out = w_trigger * v_trig + (1.0 - w_trigger) * v_out
        return w_ki * v_in + (1.0 - w_ki) * v_out

    def _apply_trigger_observation(self, product, grid, spot_grid, spot, width, states, obs_time, out_live,
                                   pre_ko_records, post_ko_records, ki_records, trigger_of, pre_value, post_value, *,
                                   instant=None, instant_values=None, unreachable=None):
        """``_apply_reset_observation`` with the triggered state: ``states`` = ``(v_out, v_in, v_trig)``, returned
        updated. Backward: schedule 2 on V_in and (while the first schedule lives) ``v_trig`` -- in force from the
        trigger observation included (D12b); at a knock-in record the trigger transition on V_out
        (``_trigger_transition``), then ``v_trig`` knocks in (the KI projection); schedule 1 on V_out last -- forward
        its knock-out wins the instant (D12a). A zero-gap instant (``_ResetInstant``; at most one knock-in record with
        a trigger) applies each schedule's records as one unit (``_reset_knock_out_schedule``, ``instant_values``).
        Knock-out values: scalars, or one column per row (the statistics); ``None`` for a record not observed.
        ``unreachable``: as ``_apply_reset_observation``'s."""
        if unreachable is None:
            unreachable = self._unreachable_ko_ids
        v_out, v_in, v_trig = states
        reverse = bool(product.is_reverse)
        projected = self._projected_knock_outs()

        def knock_out(surface, record, value):
            if projected:
                return self._project_reset_knock_out(grid, spot, surface, record.barrier, value, reverse)
            weight = self._smooth_step_weight(grid, record.barrier, spot, width, trigger_is_down=reverse)
            if weight is None:
                weight = (spot_grid <= record.barrier if reverse else spot_grid >= record.barrier).astype(float)
            return weight * value + (1.0 - weight) * surface

        if instant is not None:
            def schedule_2(surface):
                return self._reset_knock_out_schedule(grid, spot_grid, spot, width, surface, instant.post,
                                                      instant_values, reverse, unreachable)

            def schedule_1(surface):
                return self._reset_knock_out_schedule(grid, spot_grid, spot, width, surface, instant.pre,
                                                      instant_values, reverse, unreachable)

            ki_record = instant.ki[-1] if instant.ki else None
        else:
            pre_record = self._reachable_record(self._match_record(obs_time, pre_ko_records), unreachable)
            post_record = self._reachable_record(self._match_record(obs_time, post_ko_records), unreachable)

            def schedule_2(surface):
                return surface if post_record is None else knock_out(surface, post_record, post_value)

            def schedule_1(surface):
                return surface if pre_record is None else knock_out(surface, pre_record, pre_value)

            ki_record = self._match_record(obs_time, ki_records) if ki_records else None

        v_in = schedule_2(v_in)
        if out_live:
            v_trig = schedule_2(v_trig)
            if ki_record is not None:
                ki_level = float(ki_record.barrier)
                v_out = self._trigger_transition(grid, spot_grid, spot, width, v_out, v_in, v_trig, ki_level,
                                                 trigger_of[id(ki_record)])
                v_trig = self._blend_ki_transition(v_trig, v_in, grid, spot_grid, ki_level, spot, width, reverse)
            v_out = schedule_1(v_out)
        return v_out, v_in, v_trig

    def _trigger_first_levels(self, obs_time, out_live, triggered_now, pre_record, post_record, ki_records,
                              trigger_of, instant) -> list:
        """The exact first step's breakpoints with a trigger: schedule 2's levels (V_in, ``v_trig``), the knock-in level
        while the first schedule lives, and -- unless the price reads ``v_trig`` (``triggered_now``) -- the trigger
        level and schedule 1's levels (V_out's alone)."""
        if instant is not None:
            pre_levels = [rec.barrier for rec in instant.pre]
            levels = [rec.barrier for rec in instant.post]
            ki_record = instant.ki[-1] if instant.ki else None
        else:
            pre_levels = [pre_record.barrier] if pre_record is not None else []
            levels = [post_record.barrier] if post_record is not None else []
            ki_record = self._match_record(obs_time, ki_records) if ki_records else None
        if out_live and ki_record is not None:
            levels.append(ki_record.barrier)
            trigger = trigger_of[id(ki_record)]
            if not triggered_now and not is_close(trigger, float(ki_record.barrier)):
                levels.append(trigger)
        if not triggered_now:
            levels += pre_levels
        return [float(level) for level in levels if level is not None]

    def _trigger_event_at(self, product, spot, obs_time, out_live, pre_ko_records, post_ko_records, ki_records,
                          trigger_of, pre_value, post_value, instant, instant_values):
        """The node's event map on any points (the exact first step's quadrature nodes): ``event(y, spots_y, out_y,
        in_y, trig_y)``, the lattice knock-out values (constant along the lattice) moved onto the points."""
        def event(y, spots_y, out_y, in_y, trig_y):
            n = int(np.size(y))

            def on_nodes(value):
                return None if value is None else self._node_constant_on(value, n)

            values = None if instant_values is None else {key: on_nodes(v) for key, v in instant_values.items()}
            return self._apply_trigger_observation(
                product, y, spots_y, spot, 0.0, (out_y, in_y, trig_y), obs_time, out_live, pre_ko_records,
                post_ko_records, ki_records, trigger_of, on_nodes(pre_value), on_nodes(post_value),
                instant=instant, instant_values=values,
            )
        return event

    def _first_step_three_state(self, math_utils, spot, coefficients, levels, pre, terminal_fn, first_event, *,
                                product, pricing_env, band: bool):
        """The exact first step (S3b) on the three states: ``(quadrature, (E out, E in, E trig))``, each state's
        expectation at the spot (index 0) and, with ``band``, at the band nodes (:meth:`_first_step_three_nodes`)."""
        fs, states_y = self._first_step_three_nodes(
            math_utils, spot, coefficients, levels, pre, terminal_fn, first_event, product=product,
            pricing_env=pricing_env, band=band)
        return fs, tuple(fs.expect(state) for state in states_y)

    def _first_step_three_nodes(self, math_utils, spot, coefficients, levels, pre, terminal_fn, first_event, *,
                                product, pricing_env, band: bool = False, centres=None):
        """The three states at the exact first step's nodes: ``pre`` = the pre-event ``(out, in, trig)`` lattice states
        at the first event, ``None`` for a state holding its maturity seed there (``terminal_fn(spot values) -> (out,
        in, trig)`` evaluates it exactly at the nodes); ``first_event`` the node's event map
        (``_trigger_event_at``), evaluated pointwise. Returns ``(quadrature, (out, in, trig))``."""
        tau1, alpha1, beta1 = coefficients
        seeded = any(state is None for state in pre)
        fs = self._first_step_quadrature(math_utils, spot, tau1, alpha1, beta1, levels, band=band,
                                         terminal=product if seeded else None, pricing_env=pricing_env,
                                         centres=centres)
        spots_y = spot * np.exp(fs.y)
        terminal = terminal_fn(spots_y) if seeded else (None, None, None)
        states_y = tuple(terminal[k] if pre[k] is None else fs.lift(pre[k]) for k in range(3))
        with self._pointwise():
            states_y = first_event(fs.y, spots_y, *states_y)
        return fs, states_y

    def _trigger_march(self, product, pricing_env, pre_ko_records, post_ko_records, *, spot, maturity, rate, div, vol,
                       triggered_now: bool):
        """``(ki_records, trigger_of, instants, march)`` of a contract with a trigger: the knock-in records with their
        trigger levels, the zero-gap instants and the march, its lattice pinned to the schedule in force (schedule 2
        once triggered)."""
        ki_records = product.resolve_ki_observations(pricing_env)
        trigger_of = self._reset_trigger_levels(product, pricing_env, ki_records)
        instants = self._reset_instants(product, pre_ko_records, post_ko_records, ki_records)
        march = self._reset_march(
            pricing_env, product, pre_ko_records, post_ko_records, ki_records, spot=spot, maturity=maturity,
            rate=rate, div=div, vol=vol, ki_continuous=False, carried_knock_in=triggered_now,
            extra_levels=self._trigger_observations(ki_records, trigger_of),
        )
        return ki_records, trigger_of, instants, march

    def _trigger_diffuse(self, math_utils, pre_maturity: float):
        """The three-state march's ``diffuse`` hook: ``(v_out, v_in)`` as ``_reset_diffuse`` rolls them (no bridge:
        a trigger's knock-in is discrete), ``v_trig`` with V_out (held once the first schedule has ended)."""
        def diffuse(step_index, obs_time, step, state):
            v_out, v_in, v_trig = state
            live = self._first_schedule_live(obs_time, pre_maturity)
            v_out, v_in = self._diffuse_two_state(v_out, v_in, step, math_utils, None, diffuse_out=live)
            if live:
                v_trig = self._diffuse_fft(v_trig, math_utils, step.omega, step.prefactor, step.alpha, step.beta,
                                           step.tau)
            return v_out, v_in, v_trig
        return diffuse

    def _price_triggered(self, product, pricing_env, *, triggered_now: bool, spot: float, maturity: float,
                         fold=None) -> float:
        """``price`` of a contract with a reset trigger not knocked in at valuation: the three-state march (``v_out``,
        ``v_in``, ``v_trig``). ``triggered_now``: triggered at the valuation instant (carried, or decided on the known
        spot), so the price is read off ``v_trig``."""
        rate, div, vol = self._market_inputs(pricing_env, product, maturity, finite_div=False)
        pre_ko_records = self._schedule_records(product, pricing_env, product.barrier_config, maturity)
        if not pre_ko_records:
            raise PricingError("Pre-KO observation schedule is empty for KOResetSnowballQuadEngine.")
        post_ko_records = self._schedule_records(product, pricing_env, product.post_barrier_config, maturity)
        all_ko_records = [*pre_ko_records, *post_ko_records]
        payment_timings = resolve_structured_payment_timings(product, pricing_env, all_ko_records)
        event_delay_by_record = {
            id(record): float(delay_df) for record, delay_df in zip(all_ko_records, payment_timings.event_delay_dfs)
        }
        ki_records, trigger_of, instants, march = self._trigger_march(
            product, pricing_env, pre_ko_records, post_ko_records, spot=spot, maturity=maturity, rate=rate, div=div,
            vol=vol, triggered_now=triggered_now,
        )
        times = march.times
        math_utils, grid, spot_grid = march.math_utils, march.grid, march.spot_grid
        terminal = payment_timings.terminal
        pre_maturity = float(product.get_pre_maturity_time(pricing_env))
        # the note ending with schedule 1 (never knocked in, triggered or not) is paid as V_out is (spec D33)
        first_schedule = first_schedule_settlement(product, pricing_env, terminal)
        out_delay = first_schedule.delay_df if first_schedule.settlement_date_governs else terminal.delay_df

        # folded cash: both schedules' records, the knocked-in maturity, and the end with schedule 1, triggered or not
        fold_ko, fold_ki, fold_out, no_ki_payment = {}, 0.0, 0.0, None
        if fold is not None:
            self._refuse_fold_on_reset_instants(instants)
            fold_ko = self._bind_fold_ko(
                fold, [("pre", rec) for rec in self._fold_in_life(pre_ko_records, maturity)]
                + [("post", rec) for rec in self._fold_in_life(post_ko_records, maturity)])
            fold_ki = fold.bind_terminal("ki", terminal.determination_time, terminal.payment_time) * terminal.delay_df
            no_ki_payment = (first_schedule.payment_time if first_schedule.settlement_date_governs
                             else pre_maturity + (terminal.payment_time - terminal.determination_time))
            fold_out = fold.bind_terminal("no_ki", pre_maturity, no_ki_payment) * (
                pricing_env.get_discount_factor(no_ki_payment) / pricing_env.get_discount_factor(pre_maturity))

        def terminal_states(spot_values):
            out = self._maturity_payoff_v0_cash(product, pricing_env, spot_values) * out_delay
            knocked_in = self._maturity_payoff_v1_cash(product, pricing_env, spot_values) * terminal.delay_df
            trig = self._maturity_payoff_v0_triggered_cash(product, pricing_env, spot_values) * out_delay
            return (out, knocked_in, trig) if fold is None else (out + fold_out, knocked_in + fold_ki, trig + fold_out)

        seed_out, v_in, seed_trig = terminal_states(spot_grid)
        v_out, v_trig = np.zeros_like(seed_out), np.zeros_like(seed_trig)
        seeded = False
        first_exact = self._first_step_exact(float(march.tau[1]), math_utils.h)
        first = None
        width = self._resolve_event_smoothing_width(math_utils, product)

        def ko_cash(record):
            if record is None:
                return None
            payoff = record.payoff if fold is None else record.payoff + fold_ko[id(record)]
            return payoff * event_delay_by_record[id(record)]

        def observe(step_index, obs_time, state):
            nonlocal seeded, first
            v_out, v_in, v_trig = state
            out_live = self._first_schedule_live(obs_time, pre_maturity)
            seed_now = out_live and not seeded
            if seed_now:
                v_out, v_trig = seed_out.copy(), seed_trig.copy()
                seeded = True
            pre_record = self._match_record(obs_time, pre_ko_records)
            post_record = self._match_record(obs_time, post_ko_records)
            instant = self._reset_instant_at(obs_time, instants)
            group_values = (None if instant is None else
                            {id(rec): ko_cash(rec) for rec in instant.pre_records + instant.post_records})
            if step_index == 1 and (first_exact or self._spot_curve is not None):
                held = seed_now or not out_live         # a state seeded here holds its maturity seed exactly
                pre = (None if held else v_out.copy(), None if len(times) == 1 else v_in.copy(),
                       None if held else v_trig.copy())
                levels = self._trigger_first_levels(obs_time, out_live, triggered_now, pre_record, post_record,
                                                    ki_records, trigger_of, instant)
                event = self._trigger_event_at(product, spot, obs_time, out_live, pre_ko_records, post_ko_records,
                                               ki_records, trigger_of, ko_cash(pre_record), ko_cash(post_record),
                                               instant, group_values)
                first = (levels, pre, event, out_live)
            return self._apply_trigger_observation(
                product, grid, spot_grid, spot, width, (v_out, v_in, v_trig), obs_time, out_live, pre_ko_records,
                post_ko_records, ki_records, trigger_of, ko_cash(pre_record), ko_cash(post_record),
                instant=instant, instant_values=group_values,
            )

        v_out, v_in, v_trig = self._march_backward(
            march, (v_out, v_in, v_trig), observe=observe, diffuse=self._trigger_diffuse(math_utils, pre_maturity),
        )

        first_value = None
        if first is not None and first[3]:
            def read_first_step(centres):
                levels, pre, event, _ = first
                fs, states_y = self._first_step_three_nodes(
                    math_utils, spot, march.first_coefficients, levels, pre, terminal_states, event, product=product,
                    pricing_env=pricing_env, centres=centres)
                return fs.centre_derivatives(states_y[2 if triggered_now else 0])

            self._offer_first_step(grid, spot, read_first_step)
        if first is not None and first_exact:
            levels, pre, event, live = first
            fs, (e_out, e_in, e_trig) = self._first_step_three_state(
                math_utils, spot, march.first_coefficients, levels, pre, terminal_states, event, product=product,
                pricing_env=pricing_env, band=True,
            )
            self._last_first_step = fs
            v_in = np.array(v_in, dtype=float, copy=True)
            v_in[fs.band] = e_in[1:]
            if live:
                v_out = np.array(v_out, dtype=float, copy=True)
                v_trig = np.array(v_trig, dtype=float, copy=True)
                v_out[fs.band] = e_out[1:]
                v_trig[fs.band] = e_trig[1:]
                first_value = float((e_trig if triggered_now else e_out)[0])
            else:
                v_out, v_trig = np.zeros_like(v_out), np.zeros_like(v_trig)   # never seeded: schedule 1 had ended

        if not seeded:
            # schedule 1 ends at the valuation instant (no step of its own): the note not knocked in has matured on
            # the known spot, triggered or not, paid as Monte Carlo pays it
            timing = first_schedule_terminal_timing(product, pricing_env, determination_time=pre_maturity)
            redemption = (product.get_maturity_payoff_v0_triggered(spot, pricing_env) if triggered_now
                          else product.get_maturity_payoff_v0(spot, pricing_env=pricing_env))
            if fold is not None:
                redemption = float(redemption) + fold.bind_terminal("no_ki", pre_maturity, timing.payment_time)
            return float(redemption) * float(timing.payment_df)

        value_surface = v_trig if triggered_now else v_out
        self._last_spot_greeks_grid = (spot_grid.copy(), value_surface.copy())
        if first_value is not None:
            return first_value
        return math_utils.interpolate(value_surface, x=0.0)

    def _triggered_event_stats(self, product, pricing_env, pre_ko_records, post_ko_records, *, triggered_now: bool,
                               spot: float, maturity: float, rate, div, vol, streams, pv) -> EventStatistics:
        """``EventStatistics`` of a contract with a reset trigger not knocked in at valuation: one backward column per
        outcome (each knock-out record's discounted unit, the maturity unit and cash -- never knocked out, never
        knocked in, triggered (post-trigger rebate) or not -- the knocked-in settlement unit and cash) marched on the
        three states with the price's own event map (``_apply_trigger_observation``) and exact first step. The forward
        adjoint pass transposes two states: the knock-in path statistics are reported unavailable
        (``TRIGGER_KNOCK_IN_PATH_UNAVAILABLE``), the trigger probability is not a statistic of the family (D13)."""
        from quantark.asset.equity.engine.pde.core.statistics import event_statistics as es
        from quantark.asset.equity.engine.pde.core.statistics.ko_reset import TRIGGER_KNOCK_IN_PATH_UNAVAILABLE
        from quantark.asset.equity.engine.quad.v1 import statistics as v1_statistics

        ki_records, trigger_of, instants, march = self._trigger_march(
            product, pricing_env, pre_ko_records, post_ko_records, spot=spot, maturity=maturity, rate=rate, div=div,
            vol=vol, triggered_now=triggered_now,
        )
        times = march.times
        math_utils, grid, spot_grid = march.math_utils, march.grid, march.spot_grid
        df_local = make_df_fn(pricing_env)
        n_pre, n_post = len(pre_ko_records), len(post_ko_records)
        n_ko = n_pre + n_post
        m_unit, m_cash, kis_unit, kis_cash = n_ko, n_ko + 1, n_ko + 2, n_ko + 3
        n_rows = n_ko + 4

        timings = resolve_structured_payment_timings(product, pricing_env, [*pre_ko_records, *post_ko_records])
        terminal = timings.terminal
        first_schedule = first_schedule_settlement(product, pricing_env, terminal)
        out_delay = first_schedule.delay_df if first_schedule.settlement_date_governs else terminal.delay_df
        pre_maturity = float(product.get_pre_maturity_time(pricing_env))

        def terminal_columns(spot_values):
            n = int(np.size(spot_values))
            out, inn, trig = (np.zeros((n_rows, n), dtype=float) for _ in range(3))
            out[m_unit] = 1.0
            out[m_cash] = self._maturity_payoff_v0_cash(product, pricing_env, spot_values) * out_delay
            inn[kis_unit] = 1.0
            inn[kis_cash] = self._maturity_payoff_v1_cash(product, pricing_env, spot_values) * terminal.delay_df
            trig[m_unit] = 1.0
            trig[m_cash] = self._maturity_payoff_v0_triggered_cash(product, pricing_env, spot_values) * out_delay
            return out, inn, trig

        seed_out, v_in, seed_trig = terminal_columns(spot_grid)
        v_out, v_trig = np.zeros_like(seed_out), np.zeros_like(seed_trig)
        seeded = False
        first_exact = self._first_step_exact(float(march.tau[1]), math_utils.h)
        first = None
        width = self._resolve_event_smoothing_width(math_utils, product)

        def unit_column(obs_time, record, row):
            value = np.zeros((n_rows, grid.size), dtype=float)
            value[row] = float(self._ko_discount(obs_time, record.settlement_time, df_local))
            return value

        def observe(step_index, obs_time, state):
            nonlocal seeded, first
            v_out, v_in, v_trig = state
            out_live = self._first_schedule_live(obs_time, pre_maturity)
            seed_now = out_live and not seeded
            if seed_now:
                v_out, v_trig = seed_out.copy(), seed_trig.copy()
                seeded = True
            pre_record = self._match_record(obs_time, pre_ko_records)
            post_record = self._match_record(obs_time, post_ko_records)
            pre_value = (None if pre_record is None
                         else unit_column(obs_time, pre_record, self._index_of(pre_record, pre_ko_records)))
            post_value = (None if post_record is None
                          else unit_column(obs_time, post_record, n_pre + self._index_of(post_record, post_ko_records)))
            instant = self._reset_instant_at(obs_time, instants)
            group_values = None
            if instant is not None:
                group_values = {id(rec): unit_column(obs_time, rec, self._index_of(rec, pre_ko_records))
                                for rec in instant.pre_records}
                group_values.update({id(rec): unit_column(obs_time, rec, n_pre + self._index_of(rec, post_ko_records))
                                     for rec in instant.post_records})
            if step_index == 1 and first_exact:
                held = seed_now or not out_live
                pre = (None if held else v_out.copy(), None if len(times) == 1 else v_in.copy(),
                       None if held else v_trig.copy())
                levels = self._trigger_first_levels(obs_time, out_live, triggered_now, pre_record, post_record,
                                                    ki_records, trigger_of, instant)
                event = self._trigger_event_at(product, spot, obs_time, out_live, pre_ko_records, post_ko_records,
                                               ki_records, trigger_of, pre_value, post_value, instant, group_values)
                first = (levels, pre, event)
            return self._apply_trigger_observation(
                product, grid, spot_grid, spot, width, (v_out, v_in, v_trig), obs_time, out_live, pre_ko_records,
                post_ko_records, ki_records, trigger_of, pre_value, post_value,
                instant=instant, instant_values=group_values,
            )

        v_out, v_in, v_trig = self._march_backward(
            march, (v_out, v_in, v_trig), observe=observe, diffuse=self._trigger_diffuse(math_utils, pre_maturity),
        )
        if first is not None:
            levels, pre, event = first
            _, expectations = self._first_step_three_state(
                math_utils, spot, march.first_coefficients, levels, pre, terminal_columns, event, product=product,
                pricing_env=pricing_env, band=False,
            )
            values_at_spot = np.array(expectations[2 if triggered_now else 0][..., 0], dtype=float)
        else:
            surface = v_trig if triggered_now else v_out
            values_at_spot = np.array([math_utils.interpolate(surface[i], x=0.0) for i in range(n_rows)], dtype=float)
        self._last_v1_march = None              # no adjoint log: the columns were marched backward

        if pv is None:
            pv = float(self.price(product, pricing_env))
        if not seeded:
            # schedule 1 ended at the valuation instant: ``price`` decides the maturity on the known spot
            return self._matured_at_valuation_statistics(
                product, pricing_env, pre_ko_records, post_ko_records, pv=pv, pre_maturity=pre_maturity,
                streams=streams,
            )
        observations, maturity_row, ki_settlement = self._reset_rows(
            product, pricing_env, pre_ko_records, post_ko_records, values_at_spot[:n_ko], terminal,
            maturity_unit=float(values_at_spot[m_unit]), maturity_cash=float(values_at_spot[m_cash]),
            ki_unit=float(values_at_spot[kis_unit]), ki_cash=float(values_at_spot[kis_cash]),
            pre_maturity=pre_maturity, maturity=float(maturity),
        )
        rule = es.knock_in_rule(product, knocked_out_now=False, knocked_in_now=False)
        return v1_statistics.statistics(
            product, pricing_env, family=self._statistics_family, pv=pv, observations=observations, coupons=None,
            maturity=maturity_row, ki_settlement=ki_settlement, rule=rule, want_knock_in=es.want_knock_in_path(streams),
            forward=None, unavailable=self._trigger_unavailable(product),
            # TODO(owner): a three-state forward pass (alive -> triggered -> knocked in, the transition's piecewise
            # projection transposed) gives the knock-in path statistics.
            knock_in_refusal=TRIGGER_KNOCK_IN_PATH_UNAVAILABLE,
        )

    def calculate_event_stats(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        *,
        streams: Optional[frozenset] = None,
    ) -> Optional[EventStatistics]:
        """``EventStatistics`` of the price's own KO-reset recursion (unified event statistics spec T17).

        Outcomes: per knock-out record of both schedules its discounted unit, the maturity unit and cash (the first
        schedule's end, never knocked in), the knocked-in settlement unit and cash -- read off one forward adjoint
        pass of the march (0.16.0; the stacked columns only when the march has no exact transpose). The knock-in path
        statistics come from the same pass, reported only when ``streams`` asks for the knock-in stream (spec D17).
        """
        if not isinstance(product, KnockOutResetSnowballOption):
            return None
        if pricing_env is None:
            raise PricingError("PricingEnvironment is required for KOResetSnowballQuadEngine.")
        with self._statistics_call():
            return self._converging(lambda: self._compute_event_stats(product, pricing_env, streams=streams), None)

    _statistics_family = "ko_reset"

    def _compute_event_stats(
        self,
        product: KnockOutResetSnowballOption,
        pricing_env: PricingEnvironment,
        *,
        streams: Optional[frozenset] = None,
        pv: Optional[float] = None,
        _route: Optional[str] = None,
    ) -> Optional[EventStatistics]:
        from quantark.asset.equity.engine.pde.core.statistics import event_statistics as es
        from quantark.asset.equity.engine.pde.core.statistics.adjoint import AdjointUnavailable
        from quantark.asset.equity.engine.quad.v1 import statistics as v1_statistics
        from quantark.asset.equity.engine.quad.v1.adjoint import EventStep, FirstStepLog, MarchLog

        route = self._resolve_v1_route(_route)
        self._validate_product(product)
        want_ki = es.want_knock_in_path(streams)
        carried_knock_in = bool(getattr(product, "_otc_lifecycle_knocked_in", False))
        product.require_alive(pricing_env, carried_knock_in)

        spot = pricing_env.spot
        maturity = product.get_maturity(pricing_env)
        validate_positive(spot, "spot")
        validate_positive(maturity, "maturity", allow_zero=True)
        self._require_resolvable_time(maturity)
        if maturity <= 0.0:
            return None

        rate, div, vol = self._market_inputs(pricing_env, product, maturity, finite_div=False)

        pre_ko_records = self._schedule_records(product, pricing_env, product.barrier_config, maturity)
        post_ko_records = self._schedule_records(product, pricing_env, product.post_barrier_config, maturity)
        # A knock-out at the valuation instant is decided on the known spot, as in ``price``.
        decision = product.decide_observations_at_valuation(
            spot, pricing_env, knocked_in=carried_knock_in
        )
        if decision.knocked_out:
            return self._decided_ko_event_stats(
                product, pricing_env, pre_ko_records, post_ko_records, decision, streams=streams
            )
        if not (
            product.barrier_config.ki_continuous
            or product.barrier_config.ki_observation_type == ObservationType.CONTINUOUS
        ):
            carried_knock_in = decision.knocked_in
        # An ended schedule is legal: past the first, only a carried knock-in is alive (``require_alive``);
        # an aged-out second leaves a knock-in no knock-out before maturity. The recursion reads either
        # as no records on that side.
        if not pre_ko_records and not carried_knock_in:
            return None
        if product.has_reset_trigger and not carried_knock_in:
            return self._triggered_event_stats(
                product, pricing_env, pre_ko_records, post_ko_records, triggered_now=bool(decision.triggered),
                spot=spot, maturity=float(maturity), rate=rate, div=div, vol=vol, streams=streams, pv=pv,
            )

        ki_continuous = self._ki_continuous(product)
        ki_records: Sequence = []
        if product.has_ki_barrier and not ki_continuous and not carried_knock_in:
            ki_records = product.resolve_ki_observations(pricing_env)
        instants = self._reset_instants(product, pre_ko_records, post_ko_records, ki_records)

        march = self._reset_march(
            pricing_env, product, pre_ko_records, post_ko_records, ki_records, spot=spot, maturity=maturity,
            rate=rate, div=div, vol=vol, ki_continuous=ki_continuous, carried_knock_in=carried_knock_in,
        )
        times = march.times
        math_utils, grid, spot_grid = march.math_utils, march.grid, march.spot_grid
        df_local = make_df_fn(pricing_env)

        # Columns (stacked route): knock-out units of both schedules, then the maturity unit and cash (the first
        # schedule's end: v_out is seeded there, as ``price`` seeds it) and the knocked-in settlement unit and cash.
        # Forward route: no knock-out rows -- every outcome is read off the adjoint forward pass of this march.
        n_pre = len(pre_ko_records)
        n_post = len(post_ko_records)
        post_offset = n_pre
        n_ko = n_pre + n_post
        m_unit = 0 if route == "forward" else n_ko
        m_cash, kis_unit, kis_cash = m_unit + 1, m_unit + 2, m_unit + 3
        n_rows = m_unit + 4

        all_ko_records = [*pre_ko_records, *post_ko_records]
        timings = resolve_structured_payment_timings(product, pricing_env, all_ko_records)
        terminal = timings.terminal
        v_in_cash, v_out_cash = self._maturity_payoff_arrays(product, pricing_env, spot_grid)
        terminal_in_cash = v_in_cash * terminal.delay_df
        # the maturity at schedule 1's end, as ``price`` seeds it (spec D33: an explicit settlement date governs)
        first_schedule = first_schedule_settlement(product, pricing_env, terminal)
        terminal_out_cash = v_out_cash * (
            first_schedule.delay_df if first_schedule.settlement_date_governs else terminal.delay_df
        )

        v_in = np.zeros((n_rows, grid.size), dtype=float)
        v_out = np.zeros((n_rows, grid.size), dtype=float)
        v_in[kis_unit] = 1.0
        v_in[kis_cash] = terminal_in_cash
        v_out_seeded = False
        first_exact = self._first_step_exact(float(march.tau[1]), math_utils.h)
        first = None

        log_ki_barrier = self._log_continuous_ki_barrier(product, spot) if ki_continuous else None
        bridge = (log_ki_barrier, product.is_reverse) if ki_continuous and log_ki_barrier is not None else None

        knocked_in_at_valuation = self._is_knocked_in_at_valuation(
            product,
            spot,
            pricing_env,
            ki_continuous=ki_continuous,
            ki_records=ki_records,
        )
        smoothing_width = self._resolve_event_smoothing_width(math_utils, product)
        pre_maturity = float(product.get_pre_maturity_time(pricing_env))
        log = MarchLog(engine=self, math_utils=math_utils, readout_in=bool(knocked_in_at_valuation),
                       terminal_out={"maturity_unit": np.ones(grid.size), "maturity_cash": terminal_out_cash},
                       terminal_in={"ki_settlement_unit": np.ones(grid.size), "ki_settlement_cash": terminal_in_cash})
        node = None     # the event ``observe`` resolved at the current node, which ``log_step`` logs

        def observe(step_index, obs_time, state):
            """The node's events on the stacked ``(v_out, v_in)``: the maturity columns seeded on reaching schedule
            1's end, each knock-out record's row / adjoint source, the exact first step's log at step 1."""
            nonlocal v_out_seeded, first, node
            v_out, v_in = state
            out_live = self._first_schedule_live(obs_time, pre_maturity)
            seed = out_live and not v_out_seeded
            if seed:
                v_out[m_unit] = 1.0
                v_out[m_cash] = terminal_out_cash
                v_out_seeded = True

            pre_record = self._match_record(obs_time, pre_ko_records)
            post_record = self._match_record(obs_time, post_ko_records)
            pre_value = np.zeros_like(v_out)
            post_value = np.zeros_like(v_in)
            sources = []
            units = {}
            pre_unit = post_unit = 0.0
            if pre_record is not None:
                pre_unit = self._ko_discount(obs_time, pre_record.settlement_time, df_local)
                if m_unit:
                    pre_value[pre_ko_records.index(pre_record)] = pre_unit
                sources.append(("ko", pre_ko_records.index(pre_record)))
                units[sources[-1]] = float(pre_unit)
            if post_record is not None:
                post_unit = self._ko_discount(obs_time, post_record.settlement_time, df_local)
                if m_unit:
                    post_value[post_offset + post_ko_records.index(post_record)] = post_unit
                if not product.barrier_config.disable_ko_after_ki:
                    sources.append(("ko", post_offset + post_ko_records.index(post_record)))
                    units[sources[-1]] = float(post_unit)
            instant = self._reset_instant_at(obs_time, instants)
            group_values = group_units = None
            if instant is not None:
                # the zero-gap instant (D14): every knock-out record is its own row / adjoint source
                sources, units, group_values, group_units = [], {}, {}, []
                for is_post, schedule, records in ((False, instant.pre_records, pre_ko_records),
                                                   (True, instant.post_records, post_ko_records)):
                    for rec in schedule:
                        key = ("ko", (post_offset if is_post else 0) + self._index_of(rec, records))
                        unit = float(self._ko_discount(obs_time, rec.settlement_time, df_local))
                        value = np.zeros_like(v_out)
                        if m_unit:
                            value[key[1]] = unit
                        group_values[id(rec)] = value
                        group_units.append((key, rec, unit))
                        # a schedule-2 knock-out under disable_ko_after_ki is never applied: no source
                        if not is_post or not product.barrier_config.disable_ko_after_ki:
                            sources.append(key)
                            units[key] = unit
            pre_key = sources[0] if pre_record is not None and instant is None else None
            if step_index == 1 and first_exact:
                first = self._reset_first_step_statistics(
                    product, pricing_env, math_utils, spot, *march.first_coefficients,
                    obs_time, out_live, seed, len(times) == 1, v_out, v_in, pre_value, post_value,
                    pre_record, post_record, pre_ko_records, post_ko_records, ki_records, ki_continuous,
                    log_ki_barrier, rows=(n_rows, m_unit, m_cash, kis_unit, kis_cash),
                    cash=(terminal.delay_df, first_schedule), pre_unit=float(pre_unit), post_unit=float(post_unit),
                    pre_key=pre_key, log_type=FirstStepLog, instant=instant, group_values=group_values,
                    group_units=group_units,
                )
            v_out, v_in = self._apply_reset_observation(
                product, grid, spot_grid, spot, smoothing_width, v_out, v_in,
                obs_time, out_live, pre_ko_records, post_ko_records, ki_records,
                ki_continuous, log_ki_barrier, pre_value, post_value,
                instant=instant, instant_values=group_values,
            )
            node = (out_live, seed, pre_unit, post_unit, pre_key, instant, group_units, sources, units)
            return v_out, v_in

        def log_step(step_index, obs_time, step, state):
            """The adjoint log: this step's event map (``_reset_statistics_event``, with each narrower knock-in of a
            zero-gap instant as a ``ki_parts`` map) and its diffusion back to the previous step."""
            out_live, seed, pre_unit, post_unit, pre_key, instant, group_units, sources, units = node
            log.steps.append(EventStep(
                time=float(obs_time),
                event=self._reset_statistics_event(
                    product, grid, spot_grid, spot, smoothing_width, obs_time, out_live, pre_ko_records,
                    post_ko_records, ki_records, ki_continuous, log_ki_barrier,
                    pre_unit=float(pre_unit), post_unit=float(post_unit),
                    pre_key=pre_key,
                    instant=instant, group_units=group_units,
                ),
                ki_parts=tuple(
                    self._reset_statistics_event(
                        product, grid, spot_grid, spot, smoothing_width, obs_time, out_live, pre_ko_records,
                        post_ko_records, ki_records, ki_continuous, log_ki_barrier,
                        pre_unit=float(pre_unit), post_unit=float(post_unit), pre_key=None,
                        instant=narrower, group_units=group_units)
                    for narrower in self._narrower_knock_ins(instant, out_live, ki_continuous)),
                sources=tuple(sources),
                source_units=units,
                diffusion=(step.tau, step.alpha, step.beta, step.prefactor, step.omega),
                bridge=None if bridge is None else (log_ki_barrier, step.vol, step.dt, bool(product.is_reverse)),
                out_diffused=bool(out_live),
                seed_out=bool(seed),
            ))

        v_out, v_in = self._march_backward(
            march, (v_out, v_in), observe=observe, after_event=log_step, bridge=bridge,
            diffuse=self._reset_diffuse(math_utils, bridge, pre_maturity),
        )

        if pv is None:
            pv = float(self.price(product, pricing_env))
        if not v_out_seeded and not knocked_in_at_valuation:
            # the first schedule ended at the valuation instant (no step of its own): ``price`` decides the
            # maturity on the known spot, so the whole price is the maturity row, certain
            return self._matured_at_valuation_statistics(
                product, pricing_env, pre_ko_records, post_ko_records, pv=pv, pre_maturity=pre_maturity,
                streams=streams,
            )

        initial_surface = v_in if knocked_in_at_valuation else v_out
        if first is not None:
            log.first_step = first
            values_at_spot = np.array(first.values_in if knocked_in_at_valuation else first.values_out, dtype=float)
        else:
            values_at_spot = np.array(
                [math_utils.interpolate(initial_surface[i], x=0.0) for i in range(n_rows)], dtype=float
            )
        self._last_v1_march = log
        forward = None
        if route == "forward":
            try:
                forward = v1_statistics.forward_pass(log)
            except AdjointUnavailable:
                # no exact transpose of this march: the stacked columns, today's numbers (spec D2)
                return self._compute_event_stats(product, pricing_env, streams=streams, pv=pv, _route="stacked")
            # a post-schedule record under disable_ko_after_ki has no source (its KO is never applied): unit 0
            unit = np.array([forward.sources.get(("ko", i), 0.0) for i in range(n_ko)], dtype=float)
            terminal_columns = {name: float(forward.terminal[name]) for name in
                                ("maturity_unit", "maturity_cash", "ki_settlement_unit", "ki_settlement_cash")}
        else:
            unit = np.asarray(values_at_spot[:m_unit], dtype=float)
            terminal_columns = {"maturity_unit": float(values_at_spot[m_unit]),
                                "maturity_cash": float(values_at_spot[m_cash]),
                                "ki_settlement_unit": float(values_at_spot[kis_unit]),
                                "ki_settlement_cash": float(values_at_spot[kis_cash])}
        log.columns = {("ko", i): float(unit[i]) for i in range(n_ko)
                       if not (i >= post_offset and product.barrier_config.disable_ko_after_ki)}
        log.columns.update({("terminal", name): value for name, value in terminal_columns.items()})

        observations, maturity_row, ki_settlement = self._reset_rows(
            product, pricing_env, pre_ko_records, post_ko_records, unit, terminal,
            maturity_unit=terminal_columns["maturity_unit"], maturity_cash=terminal_columns["maturity_cash"],
            ki_unit=terminal_columns["ki_settlement_unit"], ki_cash=terminal_columns["ki_settlement_cash"],
            pre_maturity=pre_maturity, maturity=float(maturity),
        )
        rule = es.knock_in_rule(product, knocked_out_now=False, knocked_in_now=bool(knocked_in_at_valuation))
        product_ki_records = (product.resolve_ki_observations(pricing_env)
                              if product.has_ki_barrier and not ki_continuous else [])
        return v1_statistics.statistics(
            product, pricing_env, family=self._statistics_family, pv=pv, observations=observations, coupons=None,
            maturity=maturity_row, ki_settlement=ki_settlement, rule=rule, want_knock_in=want_ki,
            forward=lambda: v1_statistics.knock_in_table(
                product, pricing_env, log, horizon=pre_maturity, continuous=bool(ki_continuous),
                ki_records=product_ki_records, result=forward,
            ),
            unavailable=self._trigger_unavailable(product),
        )

    def _reset_first_step_statistics(self, product, pricing_env, math_utils, spot, tau1, alpha1, beta1, obs_time,
                                     out_live, seeded, maturity_first, v_out, v_in, pre_value, post_value,
                                     pre_record, post_record, pre_ko_records, post_ko_records, ki_records,
                                     ki_continuous, log_ki_barrier, *, rows, cash, pre_unit, post_unit, pre_key,
                                     log_type, instant=None, group_values=None, group_units=None):
        """The exact first step of the statistics columns (S3b): the first observation on the quadrature nodes,
        pointwise, on the pre-event columns (a state seeded at the first event holds its maturity columns there,
        evaluated on the nodes), read at the spot; and its log for the adjoint pass."""
        n_rows, m_unit, m_cash, kis_unit, kis_cash = rows
        delay_df, first_schedule = cash
        bridged = bool(ki_continuous and log_ki_barrier is not None and out_live)
        levels = self._reset_first_levels(product, obs_time, out_live, pre_record, post_record, ki_records, instant,
                                          bridged=bridged)
        fs = self._first_step_quadrature(
            math_utils, spot, tau1, alpha1, beta1, levels,
            touch=(log_ki_barrier, product.is_reverse) if bridged else None, band=False,
            terminal=product if (seeded or maturity_first) else None, pricing_env=pricing_env,
        )
        y = fs.y
        spots_y = spot * np.exp(y)
        terminal_out = terminal_in = None
        if seeded:
            out_delay = first_schedule.delay_df if first_schedule.settlement_date_governs else delay_df
            out_cash = self._maturity_payoff_v0_cash(product, pricing_env, spots_y) * out_delay
            out_y = np.zeros((n_rows, y.size), dtype=float)
            out_y[m_unit] = 1.0
            out_y[m_cash] = out_cash
            terminal_out = {"maturity_unit": np.ones(y.size), "maturity_cash": out_cash}
        else:
            out_y = fs.lift(v_out)
        if maturity_first:
            in_cash = self._maturity_payoff_v1_cash(product, pricing_env, spots_y) * delay_df
            in_y = np.zeros((n_rows, y.size), dtype=float)
            in_y[kis_unit] = 1.0
            in_y[kis_cash] = in_cash
            terminal_in = {"ki_settlement_unit": np.ones(y.size), "ki_settlement_cash": in_cash}
        else:
            in_y = fs.lift(v_in)
        y_values = (None if group_values is None else
                    {key: self._node_constant_on(value, y.size) for key, value in group_values.items()})
        with self._pointwise():
            out_y, in_y = self._apply_reset_observation(
                product, y, spots_y, spot, 0.0, out_y, in_y, obs_time, out_live, pre_ko_records,
                post_ko_records, ki_records, ki_continuous, log_ki_barrier,
                self._node_constant_on(pre_value, y.size), self._node_constant_on(post_value, y.size),
                instant=instant, instant_values=y_values,
            )
        return log_type(
            quadrature=fs,
            event=self._pointwise_event(self._reset_statistics_event(
                product, y, spots_y, spot, 0.0, obs_time, out_live, pre_ko_records, post_ko_records, ki_records,
                ki_continuous, log_ki_barrier, pre_unit=pre_unit, post_unit=post_unit, pre_key=pre_key,
                instant=instant, group_units=group_units,
            )),
            ki_parts=tuple(
                self._pointwise_event(self._reset_statistics_event(
                    product, y, spots_y, spot, 0.0, obs_time, out_live, pre_ko_records, post_ko_records, ki_records,
                    ki_continuous, log_ki_barrier, pre_unit=pre_unit, post_unit=post_unit, pre_key=None,
                    instant=narrower, group_units=group_units))
                for narrower in self._narrower_knock_ins(instant, out_live, ki_continuous)),
            terminal_out=terminal_out,
            terminal_in=terminal_in,
            values_out=(fs.expect_bridged(out_y, in_y) if out_live else fs.expect(out_y))[..., 0],
            values_in=fs.expect(in_y)[..., 0],
        )

    def _reset_statistics_event(self, product, grid, spot_grid, spot, width, obs_time, out_live, pre_ko_records,
                                post_ko_records, ki_records, ki_continuous, log_ki_barrier, *, pre_unit, post_unit,
                                pre_key, instant=None, group_units=None):
        """The observation's event map on the two note states, for the adjoint pass: ``_apply_reset_observation``
        with every knock-out source zero (``source=None``) or one schedule's source alone (a zero-gap instant: one
        record's source alone, ``group_units`` ``(key, record, unit)``). The solve's suppressed knock-out records are
        captured here, inside the statistics march: the closure is replayed by the adjoint pass after a nested
        ``price`` solve has recorded its own set."""
        unreachable = self._unreachable_ko_ids

        def event(v_out, v_in, source):
            v_out = np.array(v_out, dtype=float)
            v_in = np.array(v_in, dtype=float)
            if instant is not None:
                values = {id(rec): (unit if key == source else 0.0) for key, rec, unit in group_units}
                return self._apply_reset_observation(
                    product, grid, spot_grid, spot, width, v_out, v_in, obs_time, out_live, pre_ko_records,
                    post_ko_records, ki_records, ki_continuous, log_ki_barrier, 0.0, 0.0,
                    instant=instant, instant_values=values, unreachable=unreachable,
                )
            pre_value = np.zeros_like(v_out)
            post_value = np.zeros_like(v_in)
            if source is not None:
                if source == pre_key:
                    pre_value[...] = pre_unit
                else:
                    post_value[...] = post_unit
            return self._apply_reset_observation(
                product, grid, spot_grid, spot, width, v_out, v_in, obs_time, out_live, pre_ko_records,
                post_ko_records, ki_records, ki_continuous, log_ki_barrier, pre_value, post_value,
                unreachable=unreachable,
            )

        return event

    def _reset_rows(self, product, pricing_env, pre_ko_records, post_ko_records, unit, terminal, *, maturity_unit,
                    maturity_cash, ki_unit, ki_cash, pre_maturity, maturity):
        """``(observations, maturity, ki_settlement)``: both schedules' knock-out rows in time order (the first
        schedule's record first at a tie), the maturity row at the first schedule's end (its mass leaves the survival
        there, F5) and the knocked-in settlement at maturity."""
        from quantark.asset.equity.engine.pde.core.statistics import event_statistics as es

        records = [*pre_ko_records, *post_ko_records]
        tags = ["pre"] * len(pre_ko_records) + ["post"] * len(post_ko_records)
        times = np.array([float(r.observation_time) for r in records], dtype=float)
        order = (np.lexsort((np.array([0 if t == "pre" else 1 for t in tags]), times)) if records
                 else np.zeros(0, dtype=int))
        observations = es.observation_table(pricing_env, records, unit, schedule=tags, order=order)
        delay = float(terminal.payment_time) - float(terminal.determination_time)
        last_pre = pre_ko_records[-1] if pre_ko_records else None
        pre_date = (last_pre.observation_date if last_pre is not None
                    and same_instant(float(last_pre.observation_time), pre_maturity) else None)
        df_pre = float(pricing_env.get_discount_factor(pre_maturity)) if pre_maturity > 0.0 else 1.0
        # paid on the explicit settlement date when booked (spec D33), else the terminal delay after its maturity
        settlement = first_schedule_settlement(product, pricing_env, terminal)
        governs = settlement.settlement_date_governs
        maturity_row = es.outcome_row(
            pricing_env, time=pre_maturity, payment_time=settlement.payment_time if governs else pre_maturity + delay,
            date=pre_date,
            payment_date=settlement.payment_date if governs else pre_date if is_close(delay, 0.0) else None,
            probability=maturity_unit / df_pre, discounted=maturity_cash,
        )
        ki_settlement = es.outcome_row(
            pricing_env, time=maturity, payment_time=float(terminal.payment_time), date=terminal.determination_date,
            payment_date=terminal.payment_date,
            probability=ki_unit / float(pricing_env.get_discount_factor(maturity)), discounted=ki_cash,
        )
        if observations.size and maturity_row.time < float(observations.times[-1]) - Tolerance.ZERO:
            from dataclasses import replace

            # F5: the first schedule's maturity mass leaves the survival at its own determination
            observations = replace(observations, survival=observations.survival - np.where(
                observations.times >= maturity_row.time, maturity_row.probability, 0.0))
        return observations, maturity_row, ki_settlement

    def _decided_ko_event_stats(
        self,
        product: KnockOutResetSnowballOption,
        pricing_env: PricingEnvironment,
        pre_ko_records: Sequence,
        post_ko_records: Sequence,
        decision,
        *,
        streams=None,
    ) -> EventStatistics:
        """A knock-out decided at valuation: certain, on its record of the schedule in force (DESIGN §4.5).

        ``price`` decides an observation at the valuation instant on the known spot: the decided record carries the
        whole price, nothing is left to mature. No knock-in path statistics but a carried knock-in (the knock-out
        wins a tie with a knock-in observed now)."""
        from quantark.asset.equity.engine.pde.core.statistics import event_statistics as es
        from quantark.asset.equity.engine.quad.v1 import statistics as v1_statistics

        records = pre_ko_records if decision.ko_regime == "pre" else post_ko_records
        decided = self._match_record(decision.ko_record.observation_time, records)
        at_instant = [r for r in records if same_instant(float(r.observation_time),
                                                          float(decision.ko_record.observation_time))]
        if len(at_instant) >= 2 and decision.ko_index is not None and decision.ko_index < len(records):
            # several records of the schedule at the valuation instant: the decision's own record, by index (D4)
            decided = records[decision.ko_index]
        if decided is None:
            raise PricingError("The knock-out decided at valuation has no record on the engine's schedule.")
        pv = float(self.price(product, pricing_env))
        all_records = [*pre_ko_records, *post_ko_records]
        unit = self._decided_ko_unit(pricing_env, all_records, decided)
        terminal = resolve_terminal_timing(product, pricing_env)
        pre_maturity = float(product.get_pre_maturity_time(pricing_env))
        observations, maturity_row, ki_settlement = self._reset_rows(
            product, pricing_env, pre_ko_records, post_ko_records, unit, terminal, maturity_unit=0.0,
            maturity_cash=0.0, ki_unit=0.0, ki_cash=0.0, pre_maturity=max(pre_maturity, 0.0),
            maturity=float(product.get_maturity(pricing_env)),
        )
        carried = bool(getattr(product, "_otc_lifecycle_knocked_in", False))
        rule = es.knock_in_rule(product, knocked_out_now=True, knocked_in_now=carried)
        return v1_statistics.statistics(
            product, pricing_env, family=self._statistics_family, pv=pv, observations=observations, coupons=None,
            maturity=maturity_row, ki_settlement=ki_settlement, rule=rule,
            want_knock_in=es.want_knock_in_path(streams), forward=None,
            unavailable=self._trigger_unavailable(product),
        )

    def _matured_at_valuation_statistics(self, product, pricing_env, pre_ko_records, post_ko_records, *, pv,
                                         pre_maturity, streams):
        """The first schedule ended at the valuation instant without a knock-in: the maturity is decided on the
        known spot (``price``'s rule), certain; the whole price is its cash."""
        from quantark.asset.equity.engine.pde.core.statistics import event_statistics as es
        from quantark.asset.equity.engine.quad.v1 import statistics as v1_statistics
        timing = first_schedule_terminal_timing(product, pricing_env, determination_time=pre_maturity)
        all_records = [*pre_ko_records, *post_ko_records]
        terminal = resolve_terminal_timing(product, pricing_env)
        observations, _, ki_settlement = self._reset_rows(
            product, pricing_env, pre_ko_records, post_ko_records, np.zeros(len(all_records)), terminal,
            maturity_unit=0.0, maturity_cash=0.0, ki_unit=0.0, ki_cash=0.0, pre_maturity=max(pre_maturity, 0.0),
            maturity=float(product.get_maturity(pricing_env)),
        )
        maturity_row = es.outcome_row(
            pricing_env, time=max(pre_maturity, 0.0), payment_time=float(timing.payment_time),
            date=None, payment_date=timing.payment_date, probability=1.0, discounted=pv,
        )
        rule = es.knock_in_rule(product, knocked_out_now=True, knocked_in_now=False)
        return v1_statistics.statistics(
            product, pricing_env, family=self._statistics_family, pv=pv, observations=observations, coupons=None,
            maturity=maturity_row, ki_settlement=ki_settlement, rule=rule,
            want_knock_in=es.want_knock_in_path(streams), forward=None,
            unavailable=self._trigger_unavailable(product),
        )

    def _validate_product(self, product: KnockOutResetSnowballOption) -> None:
        if product.barrier_config.ko_observation_type != ObservationType.DISCRETE:
            raise PricingError("KOResetSnowballQuadEngine requires discrete KO monitoring.")
        if product.post_barrier_config.ko_observation_type != ObservationType.DISCRETE:
            raise PricingError("Post-KO monitoring must be discrete for quadrature engine.")
        if product.post_ko_mode != PostKOScheduleMode.ABSOLUTE:
            raise ValidationError(
                "KOResetSnowballQuadEngine only supports PostKOScheduleMode.ABSOLUTE"
            )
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
        principal_component = (
            product.initial_price * product.contract_multiplier
            if product.payoff_config.include_principal
            else 0.0
        )
        terminal_payment_time: Optional[float] = None
        first_schedule = config is product.barrier_config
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
                terminal_payment_time = (
                    terminal_payment_time
                    if terminal_payment_time is not None
                    else first_schedule_payment_time(product, pricing_env)
                    if first_schedule
                    else resolve_terminal_timing(
                        product, pricing_env
                    ).payment_time
                )
                settlement_time = terminal_payment_time

            ko_records.append(
                ResolvedObservationRecord(
                    observation_time=rec.observation_time,
                    barrier=rec.barrier,
                    payoff=payoff,
                    settlement_time=settlement_time,
                    # the contract order of records sharing an env instant (D14) and their table rows' dates
                    observation_date=rec.observation_date,
                )
            )
        return ko_records

    def __repr__(self) -> str:
        return "KOResetSnowballQuadEngine()"
