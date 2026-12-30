"""
PDE solver for the knock-in-termination snowball (spec 2026-12-10 N1): a discrete knock-in ENDS the note.

The snowball's two-surface march, with the second surface read differently. The note has no knocked-in state: a
knock-in observed on a record strictly before any knock-out terminates it and pays
``get_knock_in_settlement(S)`` on that record's close, at the record's settlement. So the second surface ("ki") is
the TERMINATION TARGET:

* at each discrete knock-in record t_i it is SEEDED with the record's termination cash
  ``g(S) DF(t_i -> settlement_i)`` (``g = get_knock_in_settlement``), before every other stage of that instant;
* the snowball's own stages then run unchanged in their certified order: the knock-out on both surfaces (so a
  knock-out observed at the same instant wins the tie on the target too, D12(c)), then the knock-in stage, which
  writes the target into the live surface below the barrier with the same cell-average projection (or nodal mask)
  the snowball's knock-in copy uses;
* between records the target surface is scratch: it is overwritten at the next record before it is read, and
  nothing else reads it -- the live surface's knock-in-side Dirichlet row is the termination's own row
  (``_knock_in_side_row``), and the note is never knocked in at valuation (a knock-in now is a termination the
  adapter decides at the known spot, ``KITerminationSnowballAdapter.terminal_outcome``).

Without knock-in records nothing is seeded and every array is the plain snowball's. Discrete knock-in monitoring
only (the product refuses continuous monitoring); knock-in records sharing an env instant are not implemented.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np

from quantark.asset.equity.engine.pde.core.adapters.ki_termination import KITerminationSnowballAdapter
from quantark.asset.equity.engine.pde.core.statistics.rows import CERTAIN_KI_LOWER, EdgeRow, RowTerm
from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
from quantark.asset.equity.product.option.ki_termination_snowball_option import KnockInTerminationSnowballOption
from quantark.asset.equity.product.option.observation_schedule import ResolvedObservationRecord
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import ObservationType
from quantark.util.exceptions import PricingError, ValidationError
from quantark.util.numerical import is_close, same_instant

__all__ = ["KITerminationSnowballPDESolver"]


class KITerminationSnowballPDESolver(SnowballPDESolver):
    """Two-surface PDE for ``KnockInTerminationSnowballOption``: alive surface + termination target (module doc)."""

    _supported_product_type: type = KnockInTerminationSnowballOption
    _solver_name: str = "KITerminationSnowballPDESolver"
    _adapter_class = KITerminationSnowballAdapter
    _prices_ki_termination = True

    def __init__(self, params=None, enable_profiling: bool = False):
        super().__init__(params=params, enable_profiling=enable_profiling)
        #: step -> the knock-in record observed there (its settlement resolved), per solve
        self._ki_record_by_step: Dict[int, ResolvedObservationRecord] = {}
        self._terminal_ki_record: Optional[ResolvedObservationRecord] = None
        self._ki_settlement_cache: "OrderedDict[Tuple, List[ResolvedObservationRecord]]" = OrderedDict()
        # per solve: (product, env, s_vec, g on the nodes); (records, times) of the knock-in records ahead
        self._settlement_memo = None
        self._ki_ahead_memo = None

    def _event_stats_product_type(self) -> type:
        return KnockInTerminationSnowballOption

    # --- cash-leg folding ------------------------------------------------------------------------------------------

    def _bind_fold_ki(self, product, pricing_env, fold):
        """The folded cash of each knock-in record, by its observation time; no knocked-in maturity."""
        records = [] if not product.has_ki_barrier else self._filter_observations_by_tau(
            self._get_cached_ki_settlements(pricing_env, product), float(product.get_maturity(pricing_env)))
        amounts = fold.bind_ki_terminations(
            [(float(rec.observation_time), float(rec.settlement_time)) for rec in records])
        return 0.0, {float(rec.observation_time): float(amount) for rec, amount in zip(records, amounts)}

    def _folded_termination_cash(self, product, pricing_env, decision, fold) -> float:
        """The folded cash of a termination decided at valuation, discounted from the record's settlement."""
        _, amounts = self._bind_fold_ki(product, pricing_env, fold)
        record = decision.ki_record
        amount = next(v for t, v in amounts.items() if same_instant(t, float(record.observation_time)))
        settlement_time = record.settlement_time
        if settlement_time is not None and settlement_time > 0.0:
            return amount * float(pricing_env.get_discount_factor(settlement_time))
        return amount

    def _folded_ki_amount(self, record) -> float:
        return 0.0 if self._fold is None else self._fold.ki_records[float(record.observation_time)]

    def _validate_product(self, product) -> None:
        super()._validate_product(product)
        config = product.barrier_config
        if product.has_ki_barrier and (config.ki_continuous or config.ki_observation_type != ObservationType.DISCRETE):
            # a config changed since construction (the product refuses continuous monitoring there)
            raise ValidationError("KnockInTerminationSnowballOption supports DISCRETE knock-in monitoring only")

    # --- the valuation instant ------------------------------------------------------------------------------------

    def _prepare_solve_state(self, product, pricing_env) -> bool:
        self._settlement_memo = None
        self._ki_ahead_memo = None
        return super()._prepare_solve_state(product, pricing_env)

    def _is_knocked_in_at_valuation(self, product, spot, pricing_env, ki_continuous) -> bool:
        """Never: a knock-in at the valuation instant terminates the note (a terminal outcome of the adapter)."""
        return False

    @staticmethod
    def _shared_ko_instants(product, records) -> Tuple[Tuple[list, list], ...]:
        """The plain Snowball's same-instant knock-out groups (0.16.0 D3/D4): the knock-out leg is the snowball's."""
        if len(records) < 2:
            return ()
        return SnowballPDESolver._instant_groups(product, records)

    def _deciding_record_at_valuation(self, product, pricing_env, ko_records, first):
        """The plain Snowball's rule (0.16.0 D4): several records at the valuation instant pay the decision's."""
        if sum(1 for rec in ko_records if same_instant(rec.observation_time, 0.0)) < 2:
            return first
        decision = self._valuation_decision(product, pricing_env)
        return decision.ko_record if decision.knocked_out and decision.ko_record is not None else first

    def _termination_value_now(self, decision, pricing_env) -> float:
        """The value of a termination the valuation-date decision fired: its settlement amount, discounted from the
        knock-in record's settlement."""
        settlement_time = decision.ki_record.settlement_time
        amount = float(decision.settlement_amount)
        if settlement_time is not None and settlement_time > 0.0:
            return amount * float(pricing_env.get_discount_factor(settlement_time))
        return amount

    def _termination_delta_now(self, product, decision, pricing_env) -> float:
        """Spot delta of ``_termination_value_now``: the spot IS the knock-in close, so the value is
        ``g(S) DF(settlement)`` and its delta ``g'(S) DF(settlement)`` (``get_knock_in_settlement_delta``, the flat
        side on a kink); gamma is 0 (``g`` is piecewise affine). No grid is solved: the readout is exact."""
        settlement_time = decision.ki_record.settlement_time
        slope = float(product.get_knock_in_settlement_delta(float(pricing_env.spot), pricing_env))
        if settlement_time is not None and settlement_time > 0.0:
            return slope * float(pricing_env.get_discount_factor(settlement_time))
        return slope

    def _calculate_terminal_delta(self, product, spot: float, pricing_env: PricingEnvironment) -> float:
        """Spot delta of ``_calculate_terminal_value`` (the same decision): 0 for a knock-out, the termination's
        ``_termination_delta_now``, else the never-knocked-in payoff's slope discounted as the value is."""
        decision = product.decide_observations_at_valuation(spot, pricing_env)
        if decision.knocked_out:
            return 0.0
        if decision.terminated_at_knock_in:
            return self._termination_delta_now(product, decision, pricing_env)
        slope = product.get_maturity_payoff_delta(spot, pricing_env, knocked_in=False)
        return float(slope) * self._terminal_delay_df(product, pricing_env)

    def _calculate_terminal_value(self, product, spot: float, pricing_env: PricingEnvironment) -> float:
        """Zero time to maturity: the pending observations decided on the spot (``decide_observations_at_valuation``):
        a knock-out (it wins a tie), else a knock-in that terminates the note, else the never-knocked-in payoff."""
        decision = product.decide_observations_at_valuation(spot, pricing_env)
        if decision.knocked_out:
            return self._get_immediate_ko_payoff(product, pricing_env)
        if decision.terminated_at_knock_in:
            return self._termination_value_now(decision, pricing_env)
        redemption = product.get_payoff(spot, pricing_env, knocked_in=False)
        return float(redemption) * self._terminal_delay_df(product, pricing_env)

    # --- the knock-in records -------------------------------------------------------------------------------------

    def _get_cached_ki_settlements(self, pricing_env, product) -> List[ResolvedObservationRecord]:
        return self._cached_observation_value(self._ki_settlement_cache, "ki_settlement", pricing_env, product,
                                              lambda: product.resolve_ki_settlements(pricing_env))

    def _populate_observation_maps(self, product, pricing_env, layout, tau) -> None:
        super()._populate_observation_maps(product, pricing_env, layout, tau)
        self._ki_record_by_step = {}
        self._terminal_ki_record = None
        if not product.has_ki_barrier:
            return
        if self._ki_shared_steps:
            # TODO(owner): knock-in records sharing an env instant terminate on the first breached record in
            # contract order, each with its own settlement: a piecewise seed per instant and the statistics' split.
            raise NotImplementedError(
                "knock-in records sharing one instant are not implemented for a KnockInTerminationSnowballOption "
                "on the PDE engine"
            )
        step_of = layout.time.step_at
        for rec in self._get_cached_ki_settlements(pricing_env, product):
            t = rec.observation_time
            if t is None:
                continue
            if is_close(t, 0.0):
                self._ki_record_by_step[0] = rec
            elif same_instant(t, tau):
                self._ki_record_by_step[layout.time.actual_steps] = rec
                self._terminal_ki_record = rec
            elif 0.0 < t < tau:
                self._ki_record_by_step[step_of(t)] = rec
        unseeded = sorted(set(self._ki_observation_indices) - set(self._ki_record_by_step))
        if unseeded:
            # the knock-in stage there would copy a stale target: an invariant of the two resolutions
            raise PricingError(f"knock-in observation steps {unseeded} have no knock-in settlement record")

    def _ki_records_ahead(self, pricing_env, product):
        """``(records, observation times)`` of the knock-in records, ascending in time."""
        records = self._get_cached_ki_settlements(pricing_env, product)
        memo = self._ki_ahead_memo
        if memo is None or memo[0] is not records:
            ordered = sorted((r for r in records if r.observation_time is not None),
                             key=lambda r: float(r.observation_time))
            memo = self._ki_ahead_memo = (records, ordered,
                                          np.array([float(r.observation_time) for r in ordered], dtype=float))
        return memo[1], memo[2]

    def _next_ki_record(self, pricing_env, product, now: float) -> Optional[ResolvedObservationRecord]:
        """The first knock-in record observed at or after ``now`` (``same_instant`` inclusive), else ``None``."""
        records, times = self._ki_records_ahead(pricing_env, product)
        idx = int(np.searchsorted(times, now, side="left"))
        if idx > 0 and same_instant(times[idx - 1], now):
            idx -= 1
        return records[idx] if idx < len(records) else None

    # --- the termination cash --------------------------------------------------------------------------------------

    def _settlement_on_grid(self, product, pricing_env, s_vec) -> np.ndarray:
        """``get_knock_in_settlement`` on the nodes (once per solve and spatial grid)."""
        memo = self._settlement_memo
        if memo is not None and memo[0] is product and memo[1] is pricing_env and (
                memo[2] is s_vec or np.array_equal(memo[2], s_vec)):
            return memo[3]
        values = np.array([float(product.get_knock_in_settlement(float(s), pricing_env)) for s in s_vec], dtype=float)
        values.setflags(write=False)
        self._settlement_memo = (product, pricing_env, s_vec, values)
        return values

    def _termination_unit(self, pricing_env, record) -> float:
        """One paid at the record's settlement, valued at its observation: ``DF(t_i -> settlement_i)``."""
        return self._cashflow_value_at_time(pricing_env=pricing_env, cashflow=1.0,
                                            current_time=float(record.observation_time),
                                            settlement_time=record.settlement_time)

    def _termination_cash(self, product, pricing_env, s_vec, record) -> np.ndarray:
        """The seed of ``record``: ``g(S) DF(t_i -> settlement_i)`` on the nodes (a new array)."""
        cash = self._settlement_on_grid(product, pricing_env, s_vec)
        if self._fold is not None:
            cash = cash + self._folded_ki_amount(record)
        return cash * self._termination_unit(pricing_env, record)

    def _seed_termination(self, v1, record, s_vec, product, pricing_env, breach=None) -> None:
        """Overwrite the target ``v1`` (a value column, or a statistics block through ``breach``) with ``record``'s
        termination, in place."""
        cash = self._termination_cash(product, pricing_env, s_vec, record)
        if breach is None:
            v1[...] = cash[:, None] if v1.ndim == 2 else cash
        else:
            breach.seed_termination(v1, cash, record)

    def _set_terminal_condition_v1(self, grid, x_vec, s_vec, product, pricing_env) -> None:
        """The target at maturity: the maturity record's termination when a knock-in is observed there (seeded
        before the terminal knock-out, which then wins its tie), else nothing (no termination at maturity)."""
        record = self._terminal_ki_record if product.has_ki_barrier else None
        if record is None:
            grid[:, -1] = 0.0
            return
        grid[:, -1] = self._termination_cash(product, pricing_env, s_vec, record)

    def _two_surface_events(self, v0, v1, s_vec, t_idx, num_t, current_time, product, pricing_env,
                            breach=None) -> None:
        """The inline events (the valuation column): the target seeded first at a knock-in record, then the
        snowball's knock-out and knock-in stages in their order."""
        record = self._ki_record_by_step.get(t_idx) if product.has_ki_barrier else None
        if record is not None and t_idx in self._ki_observation_indices:
            self._seed_termination(v1, record, s_vec, product, pricing_env, breach)
        super()._two_surface_events(v0, v1, s_vec, t_idx, num_t, current_time, product, pricing_env, breach=breach)

    # --- the live surface's knock-in-side row ----------------------------------------------------------------------

    def _termination_row_value(self, product, pricing_env, s_vec, now: float, record) -> float:
        """The live surface at the lower edge while a knock-in record remains: the edge lies below every knock-in
        level, so the next record terminates the note -- ``E_now[g(S_{t_n})] DF(t_n -> settlement_n)`` discounted to
        ``now``, with ``g`` affine on the edge cell (its chord through the edge node and its neighbour, read off
        ``get_knock_in_settlement``): ``a DF(now -> settlement) + b S_edge DF_q(now -> t_n) DF(t_n -> settlement)``.
        At a record's own instant it is the seed at the edge node."""
        g = self._settlement_on_grid(product, pricing_env, s_vec)
        s0, s1 = float(s_vec[0]), float(s_vec[1])
        slope = (float(g[1]) - float(g[0])) / (s1 - s0)
        intercept = float(g[0]) - slope * s0 + self._folded_ki_amount(record)
        t_n, settlement = float(record.observation_time), float(record.settlement_time)
        df_settle = self._df_between_times(pricing_env, now, settlement)
        forward = self._carry_df_between_times(pricing_env, now, t_n) * self._df_between_times(pricing_env, t_n,
                                                                                               settlement)
        return intercept * df_settle + slope * s0 * forward

    def _knock_in_side_row(self, t_idx, tau, product, pricing_env, s_vec, lower, upper):
        """The live surface's lower row below every knock-in level while a knock-in record remains at or after the
        row's time: the termination at the next record (``_termination_row_value``), labelled as the certain
        knock-in it is (the statistics settle it on the termination column, the forward pass bins it to that
        record). Elsewhere the snowball's no-event rows."""
        if not product.has_ki_barrier:
            return lower, upper
        now = self._total_tau - tau
        record = self._next_ki_record(pricing_env, product, now)
        if record is None:
            return lower, upper
        barrier = product.barrier_config.ki_barrier
        levels = [float(b) for b in barrier] if isinstance(barrier, (list, tuple)) else [float(barrier)]
        if float(s_vec[0]) < min(levels):
            value = self._termination_row_value(product, pricing_env, s_vec, now, record)
            lower = EdgeRow(value, CERTAIN_KI_LOWER, (RowTerm("M", value),))
        return lower, upper

    def __repr__(self) -> str:
        return "KITerminationSnowballPDESolver()"
