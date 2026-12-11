"""American (``american_pde_solver.py``): exercise dates, payment timing and the valuation obstacle."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

import numpy as np

from quantark.util.exceptions import PricingError

from ..prepare import Operation, TerminalOutcome
from .base import FamilyAdapter

__all__ = ["AmericanAdapter"]


class AmericanAdapter(FamilyAdapter):
    """``price`` moved verbatim; ``_prepare_solve_state`` runs on every operation (the
    base ``solve_state``), so Greeks on a fresh solver resolve the exercise dates too."""

    #: The exercise obstacle ``after_solve`` applies is not an event (scenario-grid spec A10): every
    #: value-surface column is max(continuation, obstacle), ``pre`` is ``post``.
    after_solve_is_event = False

    def validate(self, product, env, request, lifecycle_state) -> None:
        from quantark.asset.equity.product.option.american_option import AmericanOption

        if (request.operation in (Operation.PRICE, Operation.VALUE_SURFACE)
                and not isinstance(product, AmericanOption)):
            raise PricingError(
                f"AmericanPDESolver only supports AmericanOption, "
                f"got {type(product).__name__}"
            )

    def terminal_outcome(self, product, env, request, lifecycle_state):
        # price() resolved the exercise dates before reading maturity; every
        # operation does now (Review Focus 2), so solve_state does not repeat it
        self.solver._prepare_solve_state(product, env)
        if request.operation in (Operation.GREEKS, Operation.SESSION_OUTPUTS):
            # the expired value carries the price's payment discount (spec 3C decision 30, P10: kept by the user)
            if product.get_maturity(env) > 0.0:
                return None
            from quantark.asset.equity.engine.settlement_support import resolve_american_exercise_timings
            timings = resolve_american_exercise_timings(product, env, np.array([0.0]),
                                                        exercise_dates=self.solver._exercise_dates)
            delay = timings.delay_dfs[0]
            price = product.get_payoff(env.spot) * delay
            if request.operation is Operation.GREEKS:
                return TerminalOutcome("expired", {"price": price,
                                                   "delta": self.solver._intrinsic_delta(product, env.spot) * delay,
                                                   "gamma": 0.0})
            return TerminalOutcome("expired", self._session_outputs(price, None))
        if request.operation is not Operation.PRICE:
            return super().terminal_outcome(product, env, request, lifecycle_state)
        from quantark.asset.equity.engine.settlement_support import resolve_american_exercise_timings

        solver = self.solver
        tau = product.get_maturity(env)
        if tau > 0.0:
            return None
        timings = resolve_american_exercise_timings(
            product,
            env,
            np.array([0.0]),
            exercise_dates=solver._exercise_dates,
        )
        solver._exercise_timings = timings
        return TerminalOutcome("expired", product.get_payoff(env.spot) * timings.delay_dfs[0])

    def solve_state(self, product, env, request):
        return {}   # resolved in terminal_outcome, before maturity was read

    def prepare_events(self, product, env, layout, tau, request) -> tuple:
        # The deleted _time_stepping override: resolve exercise payment timing once
        from quantark.asset.equity.engine.settlement_support import (american_exercise_requires_dates,
                                                                     resolve_american_exercise_timings)
        solver = self.solver
        t_vec = layout.time.t
        node_dates = None
        if american_exercise_requires_dates(product):
            dates = solver._exercise_dates
            date_times = solver._exercise_date_times
            if dates is None or date_times is None:
                raise PricingError(
                    "American exercise dates must be resolved before "
                    "building the PDE grid"
                )
            mapped: list[Optional[datetime]] = [None] * len(t_vec)
            for date, date_time in zip(dates, date_times):
                index = int(np.searchsorted(t_vec, date_time))
                if (
                    index >= len(t_vec)
                    or float(t_vec[index]) != float(date_time)
                ):
                    raise PricingError(
                        "American exercise date is not an exact PDE time node"
                    )
                mapped[index] = date
            node_dates = tuple(mapped)

        timings = resolve_american_exercise_timings(
            product,
            env,
            t_vec,
            exercise_dates=node_dates,
        )
        solver._exercise_timings = timings

        eligible_indices = np.flatnonzero(timings.eligible)
        boundary_delay_dfs = np.empty(len(t_vec), dtype=float)
        for index, node_time in enumerate(t_vec):
            positions = eligible_indices[eligible_indices >= index]
            next_index = int(
                positions[0] if positions.size else eligible_indices[-1]
            )
            boundary_delay_dfs[index] = (
                timings.payment_dfs[next_index]
                / env.get_discount_factor(float(node_time))
            )
        solver._exercise_boundary_delay_dfs = boundary_delay_dfs
        solver._exercise_boundary_put_rows = (
            None if product.is_call()
            else self._put_lower_rows(product, env, t_vec, timings, eligible_indices, float(layout.spatial.s[0]))
        )
        return ()

    @staticmethod
    def _put_lower_rows(product, env, t_vec, timings, eligible_indices, s_min: float) -> np.ndarray:
        """The put's lower far-field row at every time node: the best deterministic exercise from the eligible nodes
        still ahead (spec 2026-10-01 pde-1d numerical policy, section 5.10).

        Row_j = m * max(0, max over eligible i >= j of [K * P(t_j, pay_i) - S_min * CF(t_j, t_i) * P(t_i, pay_i)]),
        P(t_j, pay_i) = payment_dfs[i] / DF(0, t_j), CF(t_j, t_i) = exp(W(t_j) - W(t_i)) with W(t) = q(t) t (the
        solver's ``_carry_df_between_times``), P(t_i, pay_i) = delay_dfs[i]. The mesh edge sits far above S = 0, so
        the S -> 0 limit K is ~S_min too high there. Exercising at one fixed node is a lower bound of the American
        value; deep in the money at the edge it is the exercise value itself on a positive curve, and it stays a
        bound (never the old overshoot) on a negative-rate curve where waiting is worth something.
        """
        strike, multiplier = float(product.strike), float(product.contract_multiplier)
        times = np.asarray(t_vec, dtype=float)
        carry_w = np.array([float(env.get_div_yield(t)) * t if t > 0.0 else 0.0 for t in times])
        df0 = np.array([float(env.get_discount_factor(t)) for t in times])
        cash = strike * timings.payment_dfs[eligible_indices]                 # K * DF(0, pay_i)
        stock = np.exp(-carry_w[eligible_indices]) * timings.delay_dfs[eligible_indices]
        rows = np.empty(times.size, dtype=float)
        start = 0
        for j in range(times.size):
            while start < eligible_indices.size and eligible_indices[start] < j:
                start += 1
            ahead = slice(start, None) if start < eligible_indices.size else slice(-1, None)
            best = np.max(cash[ahead] / df0[j] - s_min * np.exp(carry_w[j]) * stock[ahead])
            rows[j] = multiplier * max(0.0, float(best))
        return rows

    def read(self, prepared, result):
        value = super().read(prepared, result)
        if prepared.request.operation is not Operation.PRICE:
            return value            # calculate_greeks: the base read, no obstacle max
        timings = self.solver._exercise_timings
        if timings is None:
            raise PricingError(
                "American exercise timings were not retained by the PDE solve"
            )
        valuation_obstacle = (
            prepared.product.intrinsic_value(prepared.env.spot)
            * timings.delay_dfs[0]
        )
        return max(value, valuation_obstacle)

    # --- segment march (adopt-numba spec D5, D6, A2) ------------------------------------------
    #
    # After each solve ``after_solve`` runs the solver's ``_apply_step_modifications``: on an eligible step
    # (``timings.eligible[j]``) ``grid[:, j] = np.maximum(grid[:, j], exercise_value)`` over every node, the
    # exercise value a function of the node and the step's ``delay_dfs[j]`` alone. A plain step (every j > 0) is the
    # solve, then that obstacle as one MAX_COLUMN whose row is the stage's own ``exercise_value`` (same operands, same
    # order). The rows (``set_boundary_conditions``, ``_exercise_boundary_delay_dfs[j]``) are time-only.

    #: The solver methods the plan stands in for (the rows written ahead, the exercise stage)
    _SEGMENT_STAGES = ("set_boundary_conditions", "_apply_step_modifications")

    def segment_plan(self, prepared):
        from quantark.asset.equity.engine.pde.american_pde_solver import AmericanPDESolver
        from ..segment.plan import SegmentPlan, exact_plan

        refused = exact_plan(self, AmericanAdapter, AmericanPDESolver, self._SEGMENT_STAGES)
        if refused is not None:
            return refused
        # the obstacle is not an event (after_solve_is_event = False): no value-surface capture runs around it
        return SegmentPlan(name=type(self).__name__, bind=self._bind_american_segments, value_surface=True)

    def _bind_american_segments(self, prepared, states):
        from ..segment.plan import MAX_COLUMN, BoundPlan, plain_steps

        plain, ops, reasons = plain_steps(prepared, lambda j: False)
        timings = self.solver._exercise_timings
        if timings is None:
            # the Python stage raises its own PricingError at the first step
            for j in np.flatnonzero(plain):
                reasons[int(j)] = "American exercise timings unresolved: the Python stage raises"
            plain[:] = False
            return BoundPlan(plain=plain, ops=ops, reasons=reasons)
        product, s_vec = prepared.product, prepared.layout.spatial.s
        # _apply_step_modifications' operands, verbatim
        K = product.strike
        multiplier = product.contract_multiplier
        if product.is_call():
            intrinsic = np.maximum(s_vec - K, 0.0)
        else:  # put
            intrinsic = np.maximum(K - s_vec, 0.0)
        dst = tuple(states).index("value")
        for j in np.flatnonzero(plain):
            j = int(j)
            if not bool(timings.eligible[j]):
                continue
            delay = timings.delay_dfs[j]
            exercise_value = (
                intrinsic * multiplier * delay
            )
            ops.add(j, MAX_COLUMN, dst, row=ops.row(exercise_value, key=("obstacle", np.float64(delay).tobytes())))
        return BoundPlan(plain=plain, ops=ops, reasons=reasons)
