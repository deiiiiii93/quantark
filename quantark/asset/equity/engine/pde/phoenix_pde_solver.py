"""
PDE solver for Phoenix options using the Two-Surface method.

Adds coupon jumps at observation times on top of the Snowball PDE framework.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from quantark.asset.equity.engine.pde.grid.events import (
    project_piecewise_event,
)
from quantark.asset.equity.engine.pde.core.adapters.phoenix import PhoenixAdapter
from quantark.asset.equity.engine.pde.core.statistics.rows import EdgeRow, RowTerm
from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
from quantark.asset.equity.product.base_equity_product import BaseEquityProduct
from quantark.asset.equity.product.option.phoenix_option import PhoenixOption
from quantark.asset.equity.product.option.observation_schedule import ResolvedObservationRecord, at_valuation_instant
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import CouponPayType, ObservationType
from quantark.util.exceptions import PricingError, ValidationError
from quantark.util.numerical import is_close, is_zero, same_instant


class PhoenixPDESolver(SnowballPDESolver):
    """
    Two-Surface PDE solver for Phoenix options with coupon jumps.

    KO and KI behavior follows SnowballPDESolver. Coupon payoffs are added at
    observation times based on the coupon barrier. Memory coupons march two
    states per regime whatever the observation count -- state 0 and state 0
    plus one unit of arrears (``_state_arrears``) -- since every stage is
    linear in the arrears owed.
    """

    _adapter_class = PhoenixAdapter

    # Override class attributes for product type checking
    _supported_product_type: type = PhoenixOption
    _solver_name: str = "PhoenixPDESolver"

    def __init__(self, params=None):
        super().__init__(params=params)
        self._coupon_observation_indices: Dict[int, int] = {}
        self._coupon_barriers: np.ndarray = np.array([])
        self._coupon_amounts: np.ndarray = np.array([])
        self._initial_coupon_arrears: float = 0.0
        # Termination-value surfaces; None whenever coupons pay INSTANT, and on
        # any solve path that never prepared them.
        self._term_w0: Optional[np.ndarray] = None
        self._term_w1: Optional[np.ndarray] = None
        self._term_df_maturity: Optional[np.ndarray] = None
        self._term_df_next_ko: Optional[np.ndarray] = None
        self._term_next_ko_time: Optional[np.ndarray] = None
        self._term_next_ko_obs: Optional[np.ndarray] = None
        self._term_is_reverse: bool = False
        # same-instant records (0.16.0 D14 zero-gap rule): step -> the instant's records in contract order, each
        # ``(coupon observation index, record, knock-out test live)``; empty when every instant holds one record
        self._phx_groups: Dict[int, tuple] = {}

    def _constructor_kwargs(self) -> dict:
        return {"params": self.params}   # no enable_profiling argument

    # --- Native event stats (no MC): reuse the Snowball KO/KI machinery ---

    def _event_stats_product_type(self) -> type:
        return PhoenixOption

    # price() and calculate_greeks() are inherited from SnowballPDESolver
    # The _check_product_type() method uses _supported_product_type to validate

    # _validate_product is identical to parent, so we inherit it

    def get_critical_points(
        self, product: PhoenixOption, pricing_env: PricingEnvironment
    ) -> List[float]:
        points = super().get_critical_points(product, pricing_env)

        coupon_barrier = product.coupon_config.coupon_barrier
        if isinstance(coupon_barrier, list):
            points.extend([b for b in coupon_barrier if b > 0])
        elif coupon_barrier > 0:
            points.append(coupon_barrier)

        return sorted(set([p for p in points if p > 0]))

    def _get_barriers(self, product: BaseEquityProduct) -> List[float]:
        barriers = super()._get_barriers(product)
        if not isinstance(product, PhoenixOption):
            return barriers

        coupon_barrier = product.coupon_config.coupon_barrier
        if isinstance(coupon_barrier, list):
            barriers.extend([b for b in coupon_barrier if b > 0])
        elif coupon_barrier is not None and coupon_barrier > 0:
            barriers.append(coupon_barrier)

        return barriers

    def _get_immediate_ko_payoff(
        self, product: PhoenixOption, pricing_env: PricingEnvironment
    ) -> float:
        ko_records = product.resolve_ko_observations(pricing_env)
        ko_record_0 = self._find_record_at_time(ko_records, 0.0)
        if ko_record_0 is None:
            raise ValidationError(
                "Immediate KO payoff requested but no KO observation exists at valuation date."
            )
        decision = self._valuation_decision(product, pricing_env)
        legs = self._decided_coupon_legs(product, pricing_env, decision)
        if legs is not None and decision.knocked_out:
            # several records at the valuation instant (0.16.0 D14): the deciding record's redemption at its
            # settlement, each decided coupon at its own payment time
            return self._decided_legs_value(pricing_env, decision.ko_record, legs)

        payoff = float(ko_record_0.payoff or 0.0) + float(self._immediate_ko_coupon(product, pricing_env))
        settlement_time = ko_record_0.settlement_time
        if settlement_time is not None and settlement_time > 0.0:
            df = pricing_env.get_discount_factor(settlement_time)
            return float(payoff) * float(df)
        return float(payoff)

    def _immediate_ko_coupon(self, product: PhoenixOption, pricing_env: PricingEnvironment) -> float:
        """The undiscounted coupon a knock-out at the valuation instant pays with its redemption: the period's
        coupon where its barrier is met, plus the memory arrears whatever the spot (the release rule, spec 3B
        decision 4 -- a knock-out is the arrears' last chance, on every carrier). The product's own decision
        pays it: the knocked-out period's contractual amount and its own coupon barrier (decision 13, F10),
        whichever observation of the schedule the valuation date is."""
        return float(self._valuation_decision(product, pricing_env).coupon)

    def _calculate_terminal_delta(
        self, product: PhoenixOption, spot: float, pricing_env: PricingEnvironment
    ) -> float:
        """Spot delta of ``_calculate_terminal_value`` (the same decision on the same spot): 0 for a knock-out decided
        now; else the redemption's slope ``get_maturity_payoff_delta`` discounted to its payment time. The coupon legs
        are cash fixed by the decision (a step in the spot, flat on either side), so they add 0; the flat side's 0 on a
        kink; gamma is 0."""
        carried = bool(getattr(product, "_otc_lifecycle_knocked_in", False))
        decision = product.decide_observations_at_valuation(spot, pricing_env, knocked_in=carried)
        if decision.knocked_out:
            return 0.0
        slope = float(product.get_maturity_payoff_delta(spot, pricing_env, knocked_in=decision.knocked_in))
        payment_time = self._terminal_payment_time(product, pricing_env)
        if payment_time is not None and payment_time > 0.0:
            return slope * float(pricing_env.get_discount_factor(payment_time))
        return slope

    def _calculate_terminal_value(
        self, product: PhoenixOption, spot: float, pricing_env: PricingEnvironment
    ) -> float:
        """Value at zero time to maturity: the observations still pending at this instant are decided on the spot.

        The shortcut used to return the redemption alone, from a spot-only knock-in proxy: the last period's
        coupon, the memory arrears it releases, a knock-out at the last observation and a knock-in carried
        from an earlier day were all dropped. Everywhere else the solver decides an observation at the
        valuation instant on the known spot; this is the same decision.

        The knock-in state is the decision's (a spot-only level test knocked in a claim whose discrete knock-in
        schedule had already ended), and the redemption is cash at its payment time, as the coupon is.
        """
        carried = bool(getattr(product, "_otc_lifecycle_knocked_in", False))
        decision = product.decide_observations_at_valuation(spot, pricing_env, knocked_in=carried)

        def discounted(cash: float, payment_time) -> float:
            if payment_time is not None and payment_time > 0.0:
                return float(cash) * float(pricing_env.get_discount_factor(payment_time))
            return float(cash)

        legs = self._decided_coupon_legs(product, pricing_env, decision)
        if decision.knocked_out:
            record = decision.ko_record
            if legs is not None:
                return self._decided_legs_value(pricing_env, record, legs)
            return discounted(float(record.payoff or 0.0) + decision.coupon, record.settlement_time)
        redemption = product.get_payoff(
            spot,
            knocked_in=decision.knocked_in,
            accumulated_coupons=0.0,
            pricing_env=pricing_env,
        )
        value = discounted(redemption, self._terminal_payment_time(product, pricing_env))
        if legs is not None:
            return value + self._decided_legs_value(pricing_env, None, legs)
        if decision.coupon:
            value += discounted(
                decision.coupon,
                self._coupon_payment_time(product, pricing_env, decision.coupon_index),
            )
        return value

    def _decided_coupon_legs(self, product: PhoenixOption, pricing_env: PricingEnvironment, decision):
        """The coupons decided at the valuation instant when several records sit on it (0.16.0 D14), per paying
        record ``(index, cash, triggered, payment time)`` (QUAD V1's ``_decided_coupon_legs``): INSTANT pays each at
        its own record's settlement, EXPIRY with the note's end (the knock-out decided now, else the terminal
        payment). ``None`` when at most one record sits on the instant (the decision's single coupon, as before)."""
        records = product.resolve_ko_observations(pricing_env)
        if sum(1 for record in records if at_valuation_instant(record.observation_time)) < 2:
            return None
        if product.coupon_config.coupon_pay_type == CouponPayType.INSTANT:
            def when(index):
                return records[index].settlement_time
        else:
            end = (decision.ko_record.settlement_time if decision.knocked_out
                   else self._terminal_payment_time(product, pricing_env))

            def when(index):
                return end
        return [(int(index), float(amount), bool(triggered), when(index))
                for index, amount, triggered in decision.paid]

    @staticmethod
    def _decided_legs_value(pricing_env: PricingEnvironment, ko_record, legs) -> float:
        """The decided legs' value from the valuation instant: the knock-out redemption (``ko_record``, ``None``
        when none) at its settlement plus each coupon leg at its payment time."""
        def discounted(cash: float, payment_time) -> float:
            if payment_time is not None and payment_time > 0.0:
                return float(cash) * float(pricing_env.get_discount_factor(payment_time))
            return float(cash)

        value = 0.0 if ko_record is None else discounted(float(ko_record.payoff or 0.0), ko_record.settlement_time)
        for _, amount, _, payment_time in legs:
            value += discounted(amount, payment_time)
        return value

    def _set_terminal_condition_vector(
        self,
        grid_v0_list: List[np.ndarray],
        grid_v1_list: List[np.ndarray],
        x_vec: np.ndarray,
        s_vec: np.ndarray,
        product: PhoenixOption,
        pricing_env: PricingEnvironment,
    ) -> None:
        """Set terminal conditions for all memory states."""
        # V1 (Knocked-In): Payoff usually doesn't depend on memory (coupon lost?)
        payoff_v1 = np.array(
            [product.get_maturity_payoff_v1(s, pricing_env) for s in s_vec]
        ) * self._structured_terminal_delay_df
        if self._fold is not None:
            payoff_v1 = payoff_v1 + self._fold.ki * self._fold.ki_df
        for grid in grid_v1_list:
            grid[:, -1] = payoff_v1

        # V0 (Not Knocked-In): Base payoff (coupons added via jumps)
        for k, grid in enumerate(grid_v0_list):
            payoff_v0 = np.array(
                [
                    product.get_maturity_payoff_v0(
                        s, accumulated_coupons=0.0, pricing_env=pricing_env
                    )
                    for s in s_vec
                ]
            ) * self._structured_terminal_delay_df
            if self._fold is not None:
                # the same cash on every memory state: a unit of arrears is worth what it was
                payoff_v0 = payoff_v0 + self._fold.no_ki * self._fold.no_ki_df
            grid[:, -1] = payoff_v0

    def _coupon_payment_time(
        self,
        product: PhoenixOption,
        pricing_env: PricingEnvironment,
        obs_idx: int,
    ) -> float:
        """Return the contractual payment time for one coupon observation."""
        if product.coupon_config.coupon_pay_type == CouponPayType.EXPIRY:
            return self._terminal_payment_time(product, pricing_env)
        records = self._get_cached_ko_records(pricing_env, product)
        if obs_idx < 0 or obs_idx >= len(records):
            raise ValidationError("coupon observation index is out of range")
        return float(records[obs_idx].settlement_time)

    def _register_coupon_observations(
        self,
        product: PhoenixOption,
        pricing_env: PricingEnvironment,
        t_vec: np.ndarray,
        tau: float,
        step_of=None,
    ) -> None:
        """Coupon barrier/amount arrays + observation-index map.

        ``step_of`` (the layout's exact-float map) resolves indices on the
        migrated path; the legacy path keeps ``_aligned_time_index``.
        """
        self._coupon_observation_indices.clear()
        ko_records = self._get_cached_ko_records(pricing_env, product)
        # Per-observation coupon settlement, cached from the records the solve
        # already resolved (NaN when a record pays at its own observation, so
        # the coupon discount stays exactly 1.0 on the default path). Keyed by
        # obs_idx — NOT the KO node map, which prunes unreachable knock-outs
        # while their coupons still fire.
        self._coupon_settlement_times = np.array(
            [
                float(rec.settlement_time)
                if (
                    rec.settlement_time is not None
                    and rec.settlement_time != rec.observation_time
                )
                else np.nan
                for rec in ko_records
            ],
            dtype=float,
        )
        if not ko_records:
            return

        ko_times = [rec.observation_time for rec in ko_records]
        (self._coupon_barriers, self._coupon_amounts,
         self._initial_coupon_arrears) = self._coupon_schedule(product, pricing_env)
        for obs_idx, obs_time in enumerate(ko_times):
            if is_close(obs_time, 0.0):
                self._coupon_observation_indices[0] = obs_idx
            elif same_instant(obs_time, tau):
                self._coupon_observation_indices[len(t_vec) - 1] = obs_idx
            elif 0.0 < obs_time < tau:
                if step_of is not None:
                    idx = step_of(obs_time)
                else:
                    idx = self._aligned_time_index(
                        t_vec, obs_time, "Coupon observation"
                    )
                self._coupon_observation_indices[idx] = obs_idx

    def _coupon_schedule(self, product: PhoenixOption, pricing_env: PricingEnvironment):
        """The coupon barriers and amounts, one per resolved knock-out record, and the carried arrears (the
        arrays ``_register_coupon_observations`` installs; spec 3B §10 step 3)."""
        ko_records = self._get_cached_ko_records(pricing_env, product)
        ko_times = [rec.observation_time for rec in ko_records]
        num_obs = len(ko_times)

        coupon_barrier = product.coupon_config.coupon_barrier
        if isinstance(coupon_barrier, list):
            if len(coupon_barrier) != num_obs:
                raise ValidationError(
                    "Coupon barrier schedule length does not match KO observations."
                )
            coupon_barriers = np.array(coupon_barrier, dtype=float)
        else:
            coupon_barriers = np.full(num_obs, float(coupon_barrier))

        period_year_fractions = np.array(
            product.get_coupon_period_year_fractions(pricing_env)[:num_obs],
            dtype=float,
        )
        coupon_amounts = np.array(
            [
                product.get_coupon_payoff(i, year_fraction=period_year_fractions[i])
                for i in range(num_obs)
            ],
            dtype=float,
        )
        initial_coupon_arrears = (
            float(product.coupon_config.initial_coupon_arrears)
            if product.has_memory_coupon
            else 0.0
        )
        return coupon_barriers, coupon_amounts, initial_coupon_arrears

    def _uses_grid_layer(self) -> bool:
        return True

    def _populate_observation_maps(self, product, pricing_env, layout, tau):
        # Coupon registration rides along wherever the layer populates the
        # KO/KI maps (_solve AND the event-stats sweep) — single site.
        super()._populate_observation_maps(product, pricing_env, layout, tau)
        self._register_coupon_observations(
            product, pricing_env, layout.time.t, tau, step_of=layout.time.step_at
        )
        self._register_phoenix_groups(product, pricing_env, layout, tau)

    def _state_arrears(self, obs_idx: int, state: int) -> float:
        """Arrears a memory state carries into the coupon observation ``obs_idx``: ``A0(m) + state``.

        The memory fan keeps two states (spec 2026-10-15 D3). State 0 carries ``A0(m)``: the arrears
        owed at the pricing date (``initial_coupon_arrears``) at the first observation, nothing at a
        later one. State 1 is state 0 plus exactly one unit of arrears, so ``u = v[1] - v[0]`` is the
        value of one unit owed. Every stage is linear in the arrears, so a path owing ``A`` more than
        state 0 is worth ``v[0] + A·u``: a coupon missed at ``m`` reads ``v[0] + earned·u`` from the
        states diffused back from ``m + 1``, which is how arrears carried from the pricing date reach a
        later observation.
        """
        carried = self._initial_coupon_arrears if obs_idx == 0 else 0.0
        return float(carried) + float(state)

    def _apply_step_modifications_vector_surface(
        self,
        grid_v0_list: List[np.ndarray],
        grid_v1_list: List[np.ndarray],
        x_vec: np.ndarray,
        s_vec: np.ndarray,
        t_idx: int,
        tau: float,
        product: PhoenixOption,
        pricing_env: PricingEnvironment,
    ) -> None:
        current_time = self._total_tau - tau
        group = self._phx_groups.get(t_idx) if self._phx_groups else None
        if group is not None:
            # several records on this env instant: one zero-gap stage (0.16.0 D14)
            self._apply_phoenix_group_step(grid_v0_list, grid_v1_list, s_vec, t_idx, current_time, product,
                                           pricing_env, group)
            return

        # 1. Coupon Jump (Fan-In). When a KO observation shares the date and
        # events project, the KO site applies the coupon fan-in and the KO
        # transition as ONE piecewise cell average — sequential projection
        # double-averages a shared dual cell [2026-07-24 review, finding 3].
        coupon_obs_idx = self._coupon_observation_indices.get(t_idx)
        if coupon_obs_idx is not None and not self._joint_coupon_ko_projection_active(
            t_idx
        ):
            self._apply_coupon_jump_vector(
                grid_v0_list,
                grid_v1_list,
                s_vec,
                t_idx,
                current_time,
                product,
                pricing_env,
                coupon_obs_idx,
            )

        # 2. KI Jump
        if product.has_ki_barrier:
            should_apply_ki = (
                self._ki_continuous
                or t_idx in self._ki_observation_indices
            )
            if should_apply_ki:
                # Apply to all states
                for k in range(len(grid_v0_list)):
                    self._apply_ki_jump(grid_v0_list[k], grid_v1_list[k], s_vec, t_idx, product)
                # A knock-in switches regime for the termination law too.
                if self._term_w0 is not None:
                    self._apply_ki_jump(
                        self._term_w0, self._term_w1, s_vec, t_idx, product
                    )

        # 3. KO Jump
        ko_record = self._ko_observation_indices.get(t_idx)
        if ko_record is not None:
            self._apply_ko_jump_vector(
                grid_v0_list,
                grid_v1_list,
                s_vec,
                t_idx,
                current_time,
                product,
                pricing_env,
                ko_record,
            )
            self._apply_termination_ko(
                s_vec, t_idx, current_time, product, pricing_env, ko_record
            )

    # ------------------------------------------------------------------
    # Termination-value surface (coupon_pay_type=EXPIRY)
    # ------------------------------------------------------------------
    #
    # EXPIRY rolls coupons up and pays them when the note ENDS -- at the
    # knock-out settlement if it knocks out, at maturity otherwise. A fixed
    # discount to maturity is therefore wrong whenever a knock-out is possible.
    #
    # W(S,t) is the value of one unit paid at that termination, so a coupon of
    # c earned at (S,t) is worth c*W(S,t). Linearity is what makes this cheap:
    # every rolled-up coupon shares one termination date, so W does not depend
    # on how many coupons have been earned and no accrual state is needed --
    # two surfaces rather than one per possible earned-count.

    def _termination_surface_active(self, product: PhoenixOption) -> bool:
        """EXPIRY coupons need the surface; INSTANT ones are paid on the spot."""
        return (
            product.coupon_config.coupon_pay_type == CouponPayType.EXPIRY
            and self._coupon_amounts is not None
            and len(self._coupon_amounts) > 0
        )

    def _prepare_termination_surfaces(
        self, product, pricing_env, t_vec: np.ndarray, num_x: int
    ):
        """Allocate W for both regimes and tabulate its boundary limits."""
        self._term_w0 = None
        self._term_w1 = None
        self._term_df_maturity = None
        self._term_df_next_ko = None
        self._term_next_ko_time = None
        self._term_next_ko_obs = None
        # the tables are rebuilt for this solve (a bumped market on the same layout must not
        # read another solve's discounts); they are a pure function of product, market and t
        self._termination_tables(product, pricing_env, t_vec)
        if self._term_df_maturity is None:
            return None
        num_t = len(t_vec)
        df_maturity = self._term_df_maturity

        w0 = np.zeros((num_x, num_t), dtype=float)
        w1 = np.zeros((num_x, num_t), dtype=float)
        # At maturity the note ends however it got there; one unit paid at
        # termination is worth the discount from maturity to the RESOLVED
        # terminal payment (exactly 1.0 when no settlement terms exist).
        w0[:, -1] = df_maturity[-1]
        w1[:, -1] = df_maturity[-1]

        self._term_w0 = w0
        self._term_w1 = w1
        return w0, w1

    def _termination_tables(self, product, pricing_env, t_vec: np.ndarray) -> None:
        """W's boundary tables on ``t_vec`` (spec 3B decision 14: the statistics-only path builds them
        too): the discount to maturity, to the next knock-out's settlement, that record's settlement
        and observation times (NaN where no knock-out lies ahead), the reverse flag; all ``None``
        when the termination surface is inactive."""
        self._term_df_maturity = None
        self._term_df_next_ko = None
        self._term_next_ko_time = None
        self._term_next_ko_obs = None
        if not self._termination_surface_active(product):
            return None

        num_t = len(t_vec)
        df_maturity = np.empty(num_t, dtype=float)
        df_next_ko = np.empty(num_t, dtype=float)
        # the settlement (and observation) time of the record df_next_ko discounts to; NaN where
        # no knock-out lies ahead and it is the maturity (spec 3B §5.3, the rows' allocation)
        next_ko_time = np.full(num_t, np.nan)
        next_ko_obs = np.full(num_t, np.nan)
        next_settlement = None
        next_obs = None
        # The no-KO leg of W pays when the note survives to maturity, which is
        # the terminal determination — so it discounts to the RESOLVED terminal
        # payment (identical to _total_tau when no settlement terms exist).
        terminal_payment = self._terminal_payment_time(product, pricing_env)
        for j in range(num_t - 1, -1, -1):
            now = float(t_vec[j])
            df_maturity[j] = self._df_between_times(pricing_env, now, terminal_payment)
            rec = self._ko_observation_indices.get(j)
            if rec is not None:
                next_settlement = (
                    float(rec.settlement_time)
                    if rec.settlement_time is not None
                    else now
                )
                next_obs = float(rec.observation_time)
            df_next_ko[j] = (
                self._df_between_times(pricing_env, now, next_settlement)
                if next_settlement is not None
                else df_maturity[j]
            )
            if next_settlement is not None:
                next_ko_time[j] = next_settlement
                next_ko_obs[j] = next_obs

        self._term_df_maturity = df_maturity
        self._term_df_next_ko = df_next_ko
        self._term_next_ko_time = next_ko_time
        self._term_next_ko_obs = next_ko_obs
        self._term_is_reverse = bool(product.is_reverse)
        return None

    def _set_termination_boundary(self, grid: np.ndarray, t_idx: int) -> None:
        """Exact Dirichlet limits: the boundaries sit outside every barrier.

        Beyond the knock-out barrier the note ends at the next observation, so
        W is the discount to that settlement. On the far side it can never knock
        out, so W is the discount to maturity. Which end is which flips for a
        reverse structure, whose knock-out is a down barrier.
        """
        lower, upper = self._termination_rows(t_idx)
        grid[0, t_idx] = lower.value
        grid[-1, t_idx] = upper.value

    def _termination_rows(self, t_idx: int):
        """W's rows at ``t_idx`` with their allocation (spec 3B §5.1, §5.3): the never-knock-out edge is
        a unit paid at maturity (``U``), the always-knock-out edge a unit paid at the next record's
        settlement (``T`` of that record; ``U`` where no knock-out lies ahead)."""
        never_ko = float(self._term_df_maturity[t_idx])
        always_ko = float(self._term_df_next_ko[t_idx])
        next_obs = float(self._term_next_ko_obs[t_idx])
        never = (RowTerm("U", never_ko),)
        always = (RowTerm("U", always_ko),) if np.isnan(next_obs) else (RowTerm("T", always_ko, next_obs),)
        if self._term_is_reverse:
            return EdgeRow(always_ko, "w_lower", always), EdgeRow(never_ko, "w_upper", never)
        return EdgeRow(never_ko, "w_lower", never), EdgeRow(always_ko, "w_upper", always)

    def _apply_termination_ko(
        self, s_vec, t_idx, current_time, product, pricing_env, ko_record
    ) -> None:
        """A knock-out ends the note, so W becomes the discount to its settlement."""
        w0, w1 = self._term_w0, self._term_w1
        if w0 is None:
            return
        grids = (w0, w1) if self._ko_survives_ki(product) else (w0,)
        self._termination_ko_columns([g[:, t_idx] for g in grids], s_vec, t_idx, current_time, product,
                                     pricing_env, ko_record)

    def _termination_ko_columns(self, cols, s_vec, t_idx, current_time, product, pricing_env, ko_record,
                                breach=None) -> None:
        """The termination knock-out on columns (spec 3B §5.3, plan F4): ``W`` (the value) or the
        statistics' ``T_j``/``U`` columns take the settlement unit where the barrier is breached, in place.
        ``cols`` is ``[alive]`` or ``[alive, ki]``; ``breach`` as ``_ko_columns``."""
        barrier = ko_record.barrier
        if breach is None:
            settled = self._cashflow_value_at_time(
                pricing_env=pricing_env,
                cashflow=1.0,
                current_time=current_time,
                settlement_time=ko_record.settlement_time,
            )
            targets = [settled] * len(cols)
        else:
            targets = [breach.ko(ko_record, col, name) for col, name in zip(cols, ("alive", "ki"))]
        if self._event_uses_projection(t_idx):
            for col, target in zip(cols, targets):
                col[...] = self._project_event_values(
                    s_vec, barrier, product.is_reverse, True,
                    col, target,
                )
            return
        mask = self._event_nodal_mask(
            s_vec, barrier, product.is_reverse, True, at_valuation=(t_idx == 0)
        )
        for col, target in zip(cols, targets):
            col[mask] = target if np.ndim(target) == 0 else target[mask]

    # --- the shared event updates (spec 3B §5.1, §5.3): the value and the statistics call the same ones

    def _coupon_update(self, s_vec, barrier, is_reverse, t_idx, miss, pay, pay_mask=None) -> np.ndarray:
        """The coupon fan-in at one memory state: ``pay`` where the coupon barrier is breached, ``miss``
        elsewhere -- the cell-average projection, or the nodal ``pay_mask`` (broadcast over a block's
        columns)."""
        if pay_mask is None:
            if self._event_uses_projection(t_idx):
                return self._project_event_values(s_vec, barrier, is_reverse, True, miss, pay)
            pay_mask = self._event_nodal_mask(s_vec, barrier, is_reverse, True, at_valuation=(t_idx == 0))
        mask = pay_mask if np.ndim(miss) == 1 else pay_mask[:, None]
        return np.where(mask, pay, miss)

    def _ko_update(self, s_vec, barrier, is_reverse, t_idx, survive, breach_values, ko_mask=None) -> np.ndarray:
        """The knock-out at one memory state: ``breach_values`` where the barrier is breached, ``survive``
        elsewhere -- the projection, or ``survive`` with ``breach_values`` written on the nodal mask."""
        if ko_mask is None:
            if self._event_uses_projection(t_idx):
                return self._project_event_values(s_vec, barrier, is_reverse, True, survive, breach_values)
            ko_mask = self._event_nodal_mask(s_vec, barrier, is_reverse, True, at_valuation=(t_idx == 0))
        out = np.array(survive, dtype=float, copy=True)
        out[ko_mask] = breach_values if np.ndim(breach_values) == 0 else breach_values[ko_mask]
        return out

    def _ko_coupon_breach(self, s_vec, coupon_barrier, is_reverse, without, with_):
        """The coupon paid with a non-joint knock-out: ``with_`` above the coupon barrier, ``without``
        below, by the inner coupon projection."""
        return self._project_event_values(s_vec, coupon_barrier, is_reverse, True, without, with_)

    def _coupon_masks(self, s_vec, t_idx, obs_idx, record, product):
        """The nodal ``(pay_mask, ko_mask)`` the knock-out stage uses at ``t_idx``."""
        at_val = t_idx == 0
        ko_mask = self._event_nodal_mask(
            s_vec, record.barrier, product.is_reverse, True, at_valuation=at_val
        )
        if obs_idx is not None:
            coupon_barrier = float(self._coupon_barriers[obs_idx])
            pay_mask = self._event_nodal_mask(
                s_vec, coupon_barrier, product.is_reverse, True,
                at_valuation=at_val,
            )
        else:
            pay_mask = np.zeros_like(s_vec, dtype=bool)
        return pay_mask, ko_mask

    @staticmethod
    def _joint_branches(lows, his, b_c_x, b_ko_x, trig_up, ko_here, ko_value, pay_value, miss_value):
        """The joint coupon + knock-out partition's per-region arrays (``_apply_joint_coupon_ko_projection``):
        ``ko_value(m_pay)`` in the knock-out region, then survive-and-pay and survive-and-miss. Arrays are
        columns (the value) or blocks (the statistics)."""
        branches = []
        for j in range(len(lows)):
            if trig_up:
                m_ko = b_ko_x <= lows[j]
                m_pay = b_c_x <= lows[j]
            else:
                m_ko = his[j] <= b_ko_x
                m_pay = his[j] <= b_c_x
            m_ko = m_ko and ko_here
            if m_ko:
                branches.append(ko_value(m_pay))
            elif m_pay:
                branches.append(pay_value)
            else:
                branches.append(miss_value)
        return branches

    def _coupon_record_settlement_time(
        self, obs_idx: int, current_time: float
    ) -> float:
        """The cached record settlement for one coupon, or the node's own time.

        NaN (or an unset cache, for direct unit-level calls on solver
        internals) means the record pays at its observation — the grid node
        and the record's observation time can differ by an ULP, so the
        caller keeps its own time and the discount stays exactly 1.0.
        """
        times = getattr(self, "_coupon_settlement_times", None)
        if (
            times is not None
            and 0 <= obs_idx < times.shape[0]
            and np.isfinite(times[obs_idx])
        ):
            return float(times[obs_idx])
        return current_time

    def _coupon_discounts(
        self,
        t_idx: int,
        current_time: float,
        product,
        pricing_env,
        obs_idx: Optional[int] = None,
    ):
        """Per-regime discount applied to a coupon earned now.

        INSTANT pays at its record's settlement time (the observation itself
        when no settlement terms exist) and EXPIRY without a reachable
        knock-out is a plain discount to the terminal payment; otherwise each
        regime carries its own termination law, so V0 and V1 discount the
        same coupon differently.
        """
        if self._term_w0 is not None:
            return self._term_w0[:, t_idx], self._term_w1[:, t_idx]
        scalar = self._coupon_discount_scalar(t_idx, current_time, product, pricing_env, obs_idx)
        return scalar, scalar

    def _coupon_discount_scalar(self, t_idx, current_time, product, pricing_env, obs_idx=None) -> float:
        """The coupon discount without a termination surface (``_coupon_discounts``' scalar branch): to
        the record's settlement under INSTANT, to the terminal payment under EXPIRY."""
        if product.coupon_config.coupon_pay_type == CouponPayType.EXPIRY:
            settlement_time = self._terminal_payment_time(product, pricing_env)
        elif obs_idx is not None:
            settlement_time = self._coupon_record_settlement_time(
                obs_idx, current_time
            )
        else:
            settlement_time = current_time
        return self._df_between_times(pricing_env, current_time, settlement_time)

    def _apply_coupon_jump_vector(
        self,
        grid_v0_list: List[np.ndarray],
        grid_v1_list: List[np.ndarray],
        s_vec: np.ndarray,
        t_idx: int,
        current_time: float,
        product: PhoenixOption,
        pricing_env: PricingEnvironment,
        obs_idx: int,
    ) -> None:
        """The coupon fan-in at observation ``obs_idx`` on every memory state, in place (spec 2026-10-15 C2).

        State ``s`` earns ``c_m + A0(m) + s`` (``_state_arrears``): paid, it is state 0's diffused value
        plus that cash (discounted, or times the termination value ``W`` under EXPIRY); missed, it is
        owed, worth ``v[0] + earned·u`` with ``u = v[1] - v[0]`` the diffused value of one unit of arrears
        in the same regime. Without memory a miss keeps the diffused value.
        """
        if obs_idx < 0 or obs_idx >= self._coupon_barriers.shape[0]:
            return

        barrier = float(self._coupon_barriers[obs_idx])
        coupon_amt = float(self._coupon_amounts[obs_idx])
        use_memory = product.has_memory_coupon

        disc_v0, disc_v1 = self._coupon_discounts(
            t_idx, current_time, product, pricing_env, obs_idx=obs_idx
        )

        diffused_v0_0 = grid_v0_list[0][:, t_idx].copy()
        diffused_v1_0 = grid_v1_list[0][:, t_idx].copy()
        if use_memory:
            # one unit of arrears per regime, read after the diffusion and before the event
            unit_v0 = grid_v0_list[1][:, t_idx] - diffused_v0_0
            unit_v1 = grid_v1_list[1][:, t_idx] - diffused_v1_0
        states = range(len(grid_v0_list)) if use_memory else range(1)

        def earned_in(k):
            return coupon_amt + (self._state_arrears(obs_idx, k) if use_memory else 0.0)

        def missed(earned):
            if use_memory:
                return diffused_v0_0 + earned * unit_v0, diffused_v1_0 + earned * unit_v1
            return diffused_v0_0, diffused_v1_0

        if self._event_uses_projection(t_idx):
            for k in states:
                earned = earned_in(k)
                val_miss_0, val_miss_1 = missed(earned)
                grid_v0_list[k][:, t_idx] = self._coupon_update(
                    s_vec, barrier, product.is_reverse, t_idx,
                    val_miss_0, diffused_v0_0 + earned * disc_v0,
                )
                grid_v1_list[k][:, t_idx] = self._coupon_update(
                    s_vec, barrier, product.is_reverse, t_idx,
                    val_miss_1, diffused_v1_0 + earned * disc_v1,
                )
            return

        # Coupon barrier behaves like KO (UP barrier) - pay when above
        pay_mask = self._event_nodal_mask(
            s_vec, barrier, product.is_reverse, True, at_valuation=(t_idx == 0)
        )

        if t_idx == 0 and self._use_cell_average_events():
            earned_0 = earned_in(0)
            self._capture_t0_coupon_readout(
                s_vec,
                barrier,
                product,
                pricing_env,
                diffused_v0_0,
                diffused_v1_0,
                missed(earned_0),
                earned_0,
                (disc_v0, disc_v1),
            )

        for k in states:
            earned = earned_in(k)
            val_miss_0, val_miss_1 = missed(earned)

            # V0
            val_pay_0 = diffused_v0_0 + earned * disc_v0
            grid_v0_list[k][:, t_idx] = self._coupon_update(
                s_vec, barrier, product.is_reverse, t_idx, val_miss_0, val_pay_0, pay_mask=pay_mask,
            )

            # V1
            val_pay_1 = diffused_v1_0 + earned * disc_v1
            grid_v1_list[k][:, t_idx] = self._coupon_update(
                s_vec, barrier, product.is_reverse, t_idx, val_miss_1, val_pay_1, pay_mask=pay_mask,
            )

    def _t0_has_events(self, product) -> bool:
        if super()._t0_has_events(product):
            return True
        return (
            self._use_cell_average_events()
            and 0 in self._coupon_observation_indices
        )

    def _joint_coupon_ko_projection_active(self, t_idx: int) -> bool:
        """Coincident coupon + KO date whose projection runs as ONE pass.

        _apply_step_modifications_vector_surface skips the standalone coupon
        exactly when this holds, and _apply_ko_jump_vector performs the joint
        piecewise projection instead [2026-07-24 review, finding 3]."""
        if not self._event_uses_projection(t_idx):
            return False
        obs_idx = self._coupon_observation_indices.get(t_idx)
        rec = self._ko_observation_indices.get(t_idx)
        if obs_idx is None or rec is None:
            return False
        if obs_idx < 0 or obs_idx >= self._coupon_barriers.shape[0]:
            return False
        b_ko = float(rec.barrier) if rec.barrier is not None else 0.0
        return b_ko > 0.0 and float(self._coupon_barriers[obs_idx]) > 0.0

    def _apply_joint_coupon_ko_projection(
        self,
        grid_v0_list: List[np.ndarray],
        grid_v1_list: List[np.ndarray],
        s_vec: np.ndarray,
        t_idx: int,
        current_time: float,
        product: PhoenixOption,
        pricing_env: PricingEnvironment,
        obs_idx: int,
        ko_barrier: float,
        base_payoff: float,
        df: float,
        coupon_amt: float,
        use_memory: bool,
    ) -> None:
        """One-pass cell average of the coincident coupon + KO event.

        The contractual post-event value is piecewise in spot with thresholds
        at the coupon and KO barriers; for memory state ``s`` earning
        ``earned_s = c_m + A0(m) + s`` (spec 2026-10-15 C2):

            KO region:      (base + earned_s * 1_pay + (A0(m) + s) * (1 - 1_pay)) * df  (the release rule)
            survive & pay:  state 0's diffused value + earned_s (discounted, or times W)
            survive & miss: state 0's diffused value + earned_s * u, u the diffused unit of arrears

        Sequential projection double-averages any dual cell the two
        thresholds share (equal/nearby barriers); for well-separated barriers
        this one-pass average coincides with the sequential result
        [2026-07-24 review, finding 3].
        """
        n = len(s_vec)
        x_vec = np.log(np.asarray(s_vec, dtype=float))
        coupon_barrier = float(self._coupon_barriers[obs_idx])
        disc_v0, disc_v1 = self._coupon_discounts(
            t_idx, current_time, product, pricing_env, obs_idx=obs_idx
        )
        trig_up = not bool(product.is_reverse)
        breaks = sorted((np.log(coupon_barrier), np.log(float(ko_barrier))))
        lows = [-np.inf] + breaks
        his = breaks + [np.inf]
        b_c_x, b_ko_x = np.log(coupon_barrier), np.log(float(ko_barrier))

        diffused_cols = (
            grid_v0_list[0][:, t_idx].copy(),
            grid_v1_list[0][:, t_idx].copy(),
        )
        # one unit of arrears per regime, read after the diffusion and before the event
        units = (
            (grid_v0_list[1][:, t_idx] - diffused_cols[0], grid_v1_list[1][:, t_idx] - diffused_cols[1])
            if use_memory else (None, None)
        )
        for k in range(len(grid_v0_list)):
            arrears = self._state_arrears(obs_idx, k) if use_memory else 0.0
            earned_k = coupon_amt + arrears
            # On the knocked-in surface a disabled KO simply never triggers, so
            # its branch collapses into the coupon treatment. The KO break stays
            # in the partition and is then redundant -- projecting a function
            # across a break it does not jump at is exact, so this costs
            # nothing but keeps one partition for both surfaces.
            for grids, diffused0, unit, ko_here, disc in (
                (grid_v0_list, diffused_cols[0], units[0], True, disc_v0),
                (grid_v1_list, diffused_cols[1], units[1], self._ko_survives_ki(product), disc_v1),
            ):
                branches = self._joint_branches(
                    lows, his, b_c_x, b_ko_x, trig_up, ko_here,
                    ko_value=lambda m_pay, _c=earned_k, _a=arrears: np.full(
                        n, (base_payoff + (_c if m_pay else _a)) * df    # the release rule (decision 4)
                    ),
                    # `disc` is this regime's termination value under
                    # EXPIRY, a plain discount factor otherwise.
                    pay_value=diffused0 + earned_k * disc,
                    miss_value=diffused0 + earned_k * unit if use_memory else diffused0,
                )
                grids[k][:, t_idx] = project_piecewise_event(
                    x_vec, breaks, branches
                )

    def _capture_t0_coupon_readout(
        self,
        s_vec: np.ndarray,
        barrier: float,
        product: PhoenixOption,
        pricing_env: PricingEnvironment,
        diffused_v0_0: np.ndarray,
        diffused_v1_0: np.ndarray,
        miss_cols,
        earned: float,
        coupon_discounts,
    ) -> None:
        """Pointwise-exact valuation-date coupon readout at the actual spot.

        The nodal t=0 application leaves a value jump at the coupon barrier;
        interpolating the post-event column across it blends the pay/miss
        branches (a grid-dependent fraction of the coupon). Instead resolve
        today's trigger at the known spot with the same inclusive ownership
        the nodal mask uses, interpolate the smooth branch the spot actually
        follows, and add the coupon cash [2026-07-24 review, finding 1].

        ``earned`` is state 0's coupon cash (``c_0 + A0(0)``) and ``miss_cols`` the (V0, V1) columns
        of state 0 missing it: ``v[0] + earned·u`` with memory (spec 2026-10-15 C3), the diffused
        columns without.
        """
        spot = float(pricing_env.spot)
        pay = bool(
            self._event_nodal_mask(
                np.asarray([spot], dtype=float),
                barrier,
                product.is_reverse,
                True,
                at_valuation=True,
            )[0]
        )
        x_vec = np.log(np.asarray(s_vec, dtype=float))
        spot_log = float(np.log(spot))
        if pay:
            # The readout is pointwise at the spot, so a termination-value
            # discount is interpolated there like any other surface.
            discounts = tuple(
                float(np.interp(spot_log, x_vec, d))
                if isinstance(d, np.ndarray)
                else float(d)
                for d in coupon_discounts
            )
            cols = (diffused_v0_0.copy(), diffused_v1_0.copy())
            values = tuple(
                float(np.interp(spot_log, x_vec, col)) + earned * disc
                for col, disc in zip(cols, discounts)
            )
        else:
            cols = tuple(np.array(col, dtype=float, copy=True) for col in miss_cols)
            values = tuple(float(np.interp(spot_log, x_vec, col)) for col in cols)
        self._t0_readout_cols = cols
        self._t0_readout_values = values

    def _apply_ko_jump_vector(
        self,
        grid_v0_list: List[np.ndarray],
        grid_v1_list: List[np.ndarray],
        s_vec: np.ndarray,
        t_idx: int,
        current_time: float,
        product: PhoenixOption,
        pricing_env: PricingEnvironment,
        ko_record: ResolvedObservationRecord,
    ) -> None:
        barrier = ko_record.barrier
        base_payoff = float(ko_record.payoff or 0.0)
        if self._fold is not None:
            # folded knock-out cash rides with the redemption on every branch (joint, sequential, nodal)
            base_payoff = base_payoff + self._fold_ko_cash(ko_record, ("alive", "ki"))

        coupon_amt = 0.0
        obs_idx = self._coupon_observation_indices.get(t_idx)
        if obs_idx is not None:
            coupon_amt = float(self._coupon_amounts[obs_idx])

        use_memory = product.has_memory_coupon

        def state_arrears(k):
            # the arrears memory state k releases with a knock-out at this record (spec 2026-10-15 C2)
            return self._state_arrears(obs_idx, k) if (use_memory and obs_idx is not None) else 0.0

        if not self._event_uses_projection(t_idx):
            pay_mask, ko_mask = self._coupon_masks(s_vec, t_idx, obs_idx, ko_record, product)

        df = 1.0
        if ko_record.settlement_time is not None and ko_record.settlement_time > current_time:
            df = self._df_between_times(pricing_env, current_time, ko_record.settlement_time)

        if self._event_uses_projection(t_idx):
            if self._joint_coupon_ko_projection_active(t_idx):
                # Coincident coupon + KO: fan-in and KO transition are ONE
                # piecewise contractual function of spot — project its exact
                # cell average in a single pass (the standalone coupon
                # application was skipped) [2026-07-24 review, finding 3].
                self._apply_joint_coupon_ko_projection(
                    grid_v0_list,
                    grid_v1_list,
                    s_vec,
                    t_idx,
                    current_time,
                    product,
                    pricing_env,
                    obs_idx,
                    float(barrier),
                    base_payoff,
                    df,
                    coupon_amt,
                    use_memory,
                )
                return
            for k in range(len(grid_v0_list)):
                accumulated_pay = state_arrears(k)
                # Degenerate fallback (no coupon obs, or non-positive
                # barriers where the log-space breaks are undefined):
                # sequential inner projection as before.
                coupon_at_ko = coupon_amt + accumulated_pay
                if coupon_at_ko > 0.0 and obs_idx is not None:
                    coupon_barrier = float(self._coupon_barriers[obs_idx])
                    # the release rule (spec 3B decision 4): a knock-out below the coupon barrier
                    # still pays the arrears; the period's coupon needs its barrier
                    miss = base_payoff * df + accumulated_pay * df if accumulated_pay > 0.0 else base_payoff * df
                    total_payoff = self._ko_coupon_breach(
                        s_vec, coupon_barrier, product.is_reverse,
                        miss, (base_payoff + coupon_at_ko) * df,
                    )
                else:
                    total_payoff = np.full(len(s_vec), base_payoff * df)
                grid_v0_list[k][:, t_idx] = self._ko_update(
                    s_vec, barrier, product.is_reverse, t_idx,
                    grid_v0_list[k][:, t_idx], total_payoff,
                )
                # V1 is the knocked-in surface; disable_ko_after_ki removes the
                # knock-out from it and leaves it running on unbarriered.
                if self._ko_survives_ki(product):
                    grid_v1_list[k][:, t_idx] = self._ko_update(
                        s_vec, barrier, product.is_reverse, t_idx,
                        grid_v1_list[k][:, t_idx], total_payoff,
                    )
            return

        for k in range(len(grid_v0_list)):
            accumulated_pay = state_arrears(k)

            # The release rule (spec 3B decision 4; QUAD V2, Monte Carlo and the lifecycle tracker
            # alike): a knock-out pays the accrued arrears whatever the spot, and the current coupon
            # where its barrier is met. The pay nodes keep their expression (and their bits).
            arrears = accumulated_pay
            if arrears > 0.0:
                total_payoff = np.full_like(s_vec, base_payoff * df + arrears * df, dtype=float)
            else:
                total_payoff = np.full_like(s_vec, base_payoff * df, dtype=float)
            coupon_at_ko = coupon_amt + accumulated_pay
            if coupon_at_ko > 0.0:
                total_payoff = np.where(
                    pay_mask, base_payoff * df + coupon_at_ko * df, total_payoff
                )

            if ko_mask.any():
                grid_v0_list[k][:, t_idx] = self._ko_update(
                    s_vec, barrier, product.is_reverse, t_idx,
                    grid_v0_list[k][:, t_idx], total_payoff, ko_mask=ko_mask,
                )
                if self._ko_survives_ki(product):
                    grid_v1_list[k][:, t_idx] = self._ko_update(
                        s_vec, barrier, product.is_reverse, t_idx,
                        grid_v1_list[k][:, t_idx], total_payoff, ko_mask=ko_mask,
                    )

    # ------------------------------------------------------------------
    # Same-instant records (0.16.0 DCN/dated D14, zero-gap rule)
    # ------------------------------------------------------------------
    #
    # Records on one env instant are consecutive observations with zero elapsed time: at one spot, in contract
    # order, record k (alive after records 1..k-1) pays its coupon (memory: plus the arrears since the last paid
    # coupon) and then tests its knock-out (the release rule: a knock-out pays the arrears carried into it, and its
    # coupon where its barrier is met); a knock-out ends the note. No record is dropped: a knock-out region inside an
    # earlier record's is inert (``same_instant_ko_groups``), its coupon still counts. The instant is ONE stage on
    # every memory state and regime -- the knock-in first (the knock-out wins a same-instant tie), then the chain:
    # one piecewise cell average whose region branches are the chain on each region's indicators, or the chain on
    # each node's own indicators (nodal). Every stage stays linear in the arrears, so the two-state fan carries it.

    @staticmethod
    def _shared_ko_instants(product, records):
        """``SnowballPDESolver._shared_ko_instants`` extended to the Phoenix (D14): the records of every env instant
        holding two or more, and the ones whose knock-out test is live."""
        if type(product) is PhoenixOption and len(records) >= 2:
            return SnowballPDESolver._instant_groups(product, records)
        return SnowballPDESolver._shared_ko_instants(product, records)

    def _register_phoenix_groups(self, product, pricing_env, layout, tau) -> None:
        """``_phx_groups``: per step, the records of an env instant holding two or more, in contract order. The
        step's coupon slot names the instant's first record (the knock-out slot its first live record, set by
        ``SnowballPDESolver._populate_observation_maps``)."""
        self._phx_groups = {}
        records = self._get_cached_ko_records(pricing_env, product)
        shared = self._shared_ko_instants(product, records)
        if not shared:
            return
        index = {id(rec): i for i, rec in enumerate(records)}
        last = len(layout.time.t) - 1
        for members, effective in shared:
            live = {id(rec) for rec in effective}
            group = tuple(sorted(((index[id(rec)], rec, id(rec) in live) for rec in members), key=lambda g: g[0]))
            t = float(group[0][1].observation_time)
            if is_close(t, 0.0):
                step = 0
            elif same_instant(t, tau):
                step = last
            elif 0.0 < t < tau:
                step = layout.time.step_at(t)
            else:
                continue
            self._phx_groups[step] = group
            self._coupon_observation_indices[step] = group[0][0]

    def _zero_gap_outcome(self, group, pays, kos, ko_here: bool, arrears: float, memory: bool):
        """The chain on one set of indicators: ``(coupons, knock_out, arrears_after)``. ``coupons``: the records that
        pay a coupon and go on, ``(position, earned)``; ``knock_out``: ``(position, coupon cash paid with it)`` (the
        release rule) or ``None``; ``arrears_after``: the arrears a survivor carries out of the instant. ``arrears``
        is the arrears carried into the instant's first record."""
        coupons = []
        for pos, (obs_idx, _rec, live) in enumerate(group):
            amount = float(self._coupon_amounts[obs_idx])
            if ko_here and live and kos[pos]:
                return coupons, (pos, amount + arrears if pays[pos] else arrears), 0.0
            if pays[pos]:
                coupons.append((pos, amount + arrears))
                arrears = 0.0
            elif memory:
                arrears = arrears + amount
        return coupons, None, arrears

    def _group_patterns(self, s_vec, t_idx, group, product, projection: bool):
        """``(combine, patterns)`` of the instant at ``t_idx``: ``patterns`` the distinct ``(pays, kos)`` indicator
        tuples (per region between the sorted log levels when ``projection``, else per distinct node pattern of the
        nodal masks) and ``combine(branches)`` the post-event column from one branch array per pattern (one pass of
        ``project_piecewise_event``, or each node's own pattern's branch)."""
        reverse = bool(product.is_reverse)
        coupon_levels = [float(self._coupon_barriers[obs_idx]) for obs_idx, _, _ in group]
        ko_levels = [float(rec.barrier) if (live and rec.barrier is not None) else None for _, rec, live in group]
        s_arr = np.asarray(s_vec, dtype=float)
        if projection:
            def log_of(level):
                return float(np.log(level)) if level > 0.0 else -np.inf

            breaks = sorted({log_of(b) for b in coupon_levels + [b for b in ko_levels if b is not None] if b > 0.0})
            lows, his = [-np.inf] + breaks, breaks + [np.inf]

            def hit(level, j):
                bx = log_of(level)
                return bool(his[j] <= bx) if reverse else bool(bx <= lows[j])

            patterns = [(tuple(hit(b, j) for b in coupon_levels),
                         tuple(b is not None and hit(b, j) for b in ko_levels)) for j in range(len(lows))]
            x_vec = np.log(s_arr)

            def combine(branches):
                if not breaks:
                    return np.array(branches[0], dtype=float, copy=True)
                return project_piecewise_event(x_vec, breaks, branches)

            return combine, patterns
        at_val = t_idx == 0
        masks = [self._event_nodal_mask(s_arr, b, reverse, True, at_valuation=at_val) for b in coupon_levels]
        masks += [self._event_nodal_mask(s_arr, b, reverse, True, at_valuation=at_val) if b is not None
                  else np.zeros(s_arr.shape, dtype=bool) for b in ko_levels]
        bits = np.stack([np.asarray(m, dtype=bool) for m in masks], axis=1)
        unique, inverse = np.unique(bits, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        m = len(group)
        patterns = [(tuple(bool(v) for v in row[:m]), tuple(bool(v) for v in row[m:])) for row in unique]
        n = s_arr.shape[0]

        def combine(branches):
            arrs = np.stack([np.array(a, dtype=float) for a in np.broadcast_arrays(*branches)])
            return np.array(arrs[inverse, np.arange(n)], dtype=float)

        return combine, patterns

    def _group_cash(self, group, pricing_env, t_idx, current_time, product):
        """Per record of the instant ``(redemption with its folded cash, knock-out discount, INSTANT coupon
        discount)``: ``_apply_ko_jump_vector``'s ``base_payoff`` and ``df``, ``_coupon_discount_scalar``."""
        out = []
        for obs_idx, rec, _ in group:
            base = float(rec.payoff or 0.0)
            if self._fold is not None:
                base = base + self._fold_ko_cash(rec, ("alive", "ki"))
            df = 1.0
            if rec.settlement_time is not None and rec.settlement_time > current_time:
                df = self._df_between_times(pricing_env, current_time, rec.settlement_time)
            out.append((base, df, self._coupon_discount_scalar(t_idx, current_time, product, pricing_env, obs_idx)))
        return out

    @staticmethod
    def _group_value(outcome, cash, d, u, w, expiry: bool, memory: bool, n: int):
        """The chain's value on one pattern: a knock-out's cash, else the continuation with the arrears carried out
        of the instant; the coupons paid before at their discount (EXPIRY: the termination value ``w``, or the
        knock-out's settlement when a later record of the instant knocks out)."""
        coupons, knock_out, after = outcome
        if knock_out is None:
            value = d + after * u if memory else np.array(d, dtype=float, copy=True)
            if expiry:
                earned = sum(e for _, e in coupons)
                if coupons:
                    value = value + earned * w
            else:
                for pos, earned in coupons:
                    value = value + earned * cash[pos][2]
            return value
        pos, paid = knock_out
        base, df, _ = cash[pos]
        total = (base + paid) * df
        for cpos, earned in coupons:
            total += earned * (df if expiry else cash[cpos][2])
        return np.full(n, total)

    def _group_termination(self, t_idx, current_time, product, pricing_env, first):
        """The termination values the chain's EXPIRY coupons take per regime: W's columns, or (at maturity, before W
        exists) the discount to the terminal payment."""
        if product.coupon_config.coupon_pay_type != CouponPayType.EXPIRY:
            return None, None
        if self._term_w0 is not None:
            return self._term_w0[:, t_idx].copy(), self._term_w1[:, t_idx].copy()
        scalar = self._coupon_discount_scalar(t_idx, current_time, product, pricing_env, first)
        return scalar, scalar

    def _apply_phoenix_group_step(self, grid_v0_list, grid_v1_list, s_vec, t_idx, current_time, product,
                                  pricing_env, group) -> None:
        """The instant's stage at ``t_idx``: the valuation-date readout (decided at the spot), the knock-in on every
        state and on W, then the zero-gap chain on the value and on W."""
        if t_idx == 0 and self._use_cell_average_events():
            self._capture_t0_group_readout(grid_v0_list, grid_v1_list, s_vec, product, pricing_env, group)
        if product.has_ki_barrier and (self._ki_continuous or t_idx in self._ki_observation_indices):
            for k in range(len(grid_v0_list)):
                self._apply_ki_jump(grid_v0_list[k], grid_v1_list[k], s_vec, t_idx, product)
            if self._term_w0 is not None:
                self._apply_ki_jump(self._term_w0, self._term_w1, s_vec, t_idx, product)
        self._apply_phoenix_group(grid_v0_list, grid_v1_list, s_vec, t_idx, current_time, product, pricing_env,
                                  group)

    def _apply_phoenix_group(self, grid_v0_list, grid_v1_list, s_vec, t_idx, current_time, product, pricing_env,
                             group) -> None:
        """The zero-gap chain on every memory state of both regimes, then the termination surfaces W, in place."""
        combine, patterns = self._group_patterns(s_vec, t_idx, group, product, self._event_uses_projection(t_idx))
        memory = bool(product.has_memory_coupon)
        expiry = product.coupon_config.coupon_pay_type == CouponPayType.EXPIRY
        cash = self._group_cash(group, pricing_env, t_idx, current_time, product)
        first = group[0][0]
        n = len(s_vec)
        survives = self._ko_survives_ki(product)
        w_cols = self._group_termination(t_idx, current_time, product, pricing_env, first)
        states = range(len(grid_v0_list)) if memory else range(1)
        for grids, ko_here, w in ((grid_v0_list, True, w_cols[0]), (grid_v1_list, survives, w_cols[1])):
            d = grids[0][:, t_idx].copy()
            u = grids[1][:, t_idx] - d if memory else None
            for k in states:
                arrears = self._state_arrears(first, k) if memory else 0.0
                branches = [self._group_value(self._zero_gap_outcome(group, pays, kos, ko_here, arrears, memory),
                                              cash, d, u, w, expiry, memory, n) for pays, kos in patterns]
                grids[k][:, t_idx] = combine(branches)
        if self._term_w0 is not None:
            # a knock-out ends the note: W takes the unit at the settlement of the record that fires
            for grid, ko_here in ((self._term_w0, True), (self._term_w1, survives)):
                if not ko_here:
                    continue
                cont = grid[:, t_idx].copy()
                branches = []
                for pays, kos in patterns:
                    knock_out = self._zero_gap_outcome(group, pays, kos, True, 0.0, False)[1]
                    branches.append(cont if knock_out is None else np.full(n, self._cashflow_value_at_time(
                        pricing_env=pricing_env, cashflow=1.0, current_time=current_time,
                        settlement_time=group[knock_out[0]][1].settlement_time)))
                grid[:, t_idx] = combine(branches)

    def _spot_indicators(self, group, product, spot: float):
        """``(pays, kos)`` of the instant's records at the valuation spot (the inclusive valuation-date masks)."""
        reverse = bool(product.is_reverse)
        sv = np.asarray([float(spot)], dtype=float)
        pays = tuple(bool(self._event_nodal_mask(sv, float(self._coupon_barriers[obs_idx]), reverse, True,
                                                 at_valuation=True)[0]) for obs_idx, _, _ in group)
        kos = tuple(bool(live and rec.barrier is not None
                         and self._event_nodal_mask(sv, float(rec.barrier), reverse, True, at_valuation=True)[0])
                    for _, rec, live in group)
        return pays, kos

    def _capture_t0_group_readout(self, grid_v0_list, grid_v1_list, s_vec, product, pricing_env, group) -> None:
        """``_capture_t0_coupon_readout`` for an instant of several records at valuation: the chain decided at the
        spot (a knock-out the valuation selects is decided before the march), the survivors' continuation columns
        ``v[0] + A·u`` (``A`` the arrears the instant leaves) and the decided coupons at their discounts."""
        pays, kos = self._spot_indicators(group, product, pricing_env.spot)
        memory = bool(product.has_memory_coupon)
        expiry = product.coupon_config.coupon_pay_type == CouponPayType.EXPIRY
        cash = self._group_cash(group, pricing_env, 0, 0.0, product)
        first = group[0][0]
        arrears = self._state_arrears(first, 0) if memory else 0.0
        x_vec = np.log(np.asarray(s_vec, dtype=float))
        spot_log = float(np.log(float(pricing_env.spot)))
        survives = self._ko_survives_ki(product)
        w_cols = self._group_termination(0, 0.0, product, pricing_env, first)
        cols, values = [], []
        for grids, ko_here, w in ((grid_v0_list, True, w_cols[0]), (grid_v1_list, survives, w_cols[1])):
            outcome = self._zero_gap_outcome(group, pays, kos, ko_here, arrears, memory)
            coupons, knock_out, after = outcome
            d = grids[0][:, 0].copy()
            col = d + after * (grids[1][:, 0] - d) if memory else d
            if knock_out is not None:
                # the regime the valuation does not select (a carried knock-in under disable_ko_after_ki): its value
                # at the spot is the knock-out's cash
                cols.append(col)
                values.append(float(self._group_value(outcome, cash, d, None, None, expiry, memory, 1)[0]))
                continue
            value = float(np.interp(spot_log, x_vec, col))
            if expiry:
                w_spot = float(np.interp(spot_log, x_vec, w)) if isinstance(w, np.ndarray) else float(w)
                value += sum(e for _, e in coupons) * w_spot
            else:
                value += sum(e * cash[pos][2] for pos, e in coupons)
            cols.append(col)
            values.append(value)
        self._t0_readout_cols = tuple(cols)
        self._t0_readout_values = tuple(values)
