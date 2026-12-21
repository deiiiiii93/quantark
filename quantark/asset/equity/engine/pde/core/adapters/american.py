"""American (``american_pde_solver.py``): exercise dates, payment timing, the per-step exercise LCP and the
valuation obstacle."""
from __future__ import annotations

import weakref
from datetime import datetime
from typing import Optional

import numpy as np
from scipy.linalg import get_lapack_funcs

from quantark.util.exceptions import NumericalError, PricingError

from ..backends import _tridiagonal_solve, banded_factor
from ..components import CrankNicolson
from ..prepare import Operation, TerminalOutcome
from .base import FamilyAdapter

__all__ = ["AmericanAdapter"]

#: The built-in step, captured at import as the march captures it (``core.march._BUILTIN_STEP``): the exercise LCP is
#: built from that step's own implicit matrix, so a custom (or patched) step keeps the projection stage alone.
_BUILTIN_CN_STEP = CrankNicolson.step

#: Round-off ties, as a fraction of the largest exercise value on the mesh: a column no more than this below the
#: exercise value is the LCP solution to round-off (the projection stage clips it, as it always did), and policy
#: iteration holds a node's side while |(M2 x - b) - (x - g)| is within it, so a free-boundary tie cannot cycle.
_LCP_TIE_REL = 1e-12

_GTTRF, _TBTRS = get_lapack_funcs(("gttrf", "tbtrs"), (np.empty(1),))

#: Per coefficients-in-force object (one per prepared problem): (set, dt, theta, reversed) -> ``_StepMatrix``, for
#: the sets more than one step uses (a flat stencil, a piecewise-flat term structure). A set one step uses alone (a
#: local vol's, new every step) is built for that step and dropped: kept, its matrices would add up to ~80 kB a step
#: (800 nodes), ~0.1 GB a 1-year solve at 4 steps a day, for no reuse. Weak: it goes with the prepared problem.
_STEP_MATRICES: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


class _StepMatrix:
    """A step's implicit matrix M2 = I - theta dt A (the matrix its own solve inverts: ``core.backends.banded_factor``
    / ``sparse_lu_factor``), and its LU in the orientation whose exercise region is the top rows (a call as is, a put
    reversed), for the Brennan-Schwartz start; ``lu`` is None when that LU would interchange rows."""

    __slots__ = ("sub", "dia", "sup", "banded", "lu")

    def __init__(self, l, c, u, dt, theta, reverse, *, brennan_start=True):
        banded = banded_factor(l, c, u, dt, theta)[0]
        self.banded = banded
        self.sub, self.dia, self.sup = banded[2, :-1].copy(), banded[1].copy(), banded[0, 1:].copy()
        self.lu = None
        if not brennan_start:
            return
        if reverse:
            o_sub, o_dia, o_sup = self.sup[::-1].copy(), self.dia[::-1].copy(), self.sub[::-1].copy()
        else:
            o_sub, o_dia, o_sup = self.sub, self.dia, self.sup
        n = o_dia.size
        if n > 1:
            mult, piv, sup_u, _, ipiv, info = _GTTRF(o_sub, o_dia, o_sup)
            if info == 0 and np.array_equal(ipiv, np.arange(1, n + 1)):
                lower = np.zeros((2, n))
                lower[0], lower[1, :-1] = 1.0, mult
                upper = np.zeros((2, n))
                upper[0, 1:], upper[1] = sup_u, piv
                self.lu = (piv, sup_u, lower, upper)


def _step_matrix(coeffs, k: int, dt, theta: float, reverse: bool) -> _StepMatrix:
    """Step set ``k``'s ``_StepMatrix``: kept on ``coeffs`` when other steps use the set too, else built alone."""
    store = _STEP_MATRICES.get(coeffs)
    if store is None:
        sets = getattr(coeffs, "sets", None)  # coefficients that say nothing of their sets are kept, as before
        uses = None if sets is None else np.bincount(np.asarray(sets.set_index, dtype=np.intp))
        store = _STEP_MATRICES[coeffs] = {"uses": uses}
    uses = store["uses"]
    if uses is not None and (k >= uses.size or uses[k] < 2):
        return _StepMatrix(*coeffs.lcu(k), dt, theta, reverse)
    key = (k, float(dt), theta, reverse)
    hit = store.get(key)
    if hit is None:
        hit = store[key] = _StepMatrix(*coeffs.lcu(k), dt, theta, reverse)
    return hit


def _apply_m2(sub, dia, sup, v):
    out = dia * v
    out[1:] += sub * v[:-1]
    out[:-1] += sup * v[1:]
    return out


def _solve_on_policy(mat, active, g, b):
    """x = g on the active rows, M2 x = b on the others."""
    system = mat.banded.copy()
    system[1, active] = 1.0
    system[0, 1:][active[:-1]] = 0.0
    system[2, :-1][active[1:]] = 0.0
    x = _tridiagonal_solve(system, np.where(active, g, b))
    x[active] = g[active]
    return x


def _brennan_schwartz(lu, b, g):
    """The Brennan-Schwartz candidate in the orientation whose exercise region is the top rows: eliminate from the
    bottom (M2 = L U), then substitute downward from the top row taking max(continuation, g) while the continuation
    from the exercise value above is at or below g. Returns (x, top) with rows >= top on the obstacle. Exact when
    the exercise region is one block at the top; the caller checks complementarity either way."""
    piv, sup_u, lower, upper = lu
    r, _ = _TBTRS(lower, b, uplo="L", diag="U")
    cand = r.copy()
    cand[:-1] -= sup_u * g[1:]
    cand /= piv
    above = cand > g
    n = g.size
    x = g.copy()
    if not above.any():
        return x, 0
    m = n - 1 - int(np.argmax(above[::-1]))       # the highest row whose continuation beats exercising
    rhs = r[:m + 1].copy()
    if m < n - 1:
        rhs[m] -= sup_u[m] * g[m + 1]
    x[:m + 1], _ = _TBTRS(upper[:, :m + 1], rhs, uplo="U")
    return x, m + 1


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
        # Continuous exercise (every node eligible: no date-based settlement) is solved as the step's LCP
        # (after_solve). Date-based exercise is a right at its date nodes only: the projection there is exact.
        if american_exercise_requires_dates(product):
            solver._exercise_lcp_payoff = None
        else:
            s_vec = layout.spatial.s
            strike, multiplier = product.strike, product.contract_multiplier
            # _apply_step_modifications' operands, verbatim: (intrinsic * multiplier) * delay_dfs[j] is its column
            intrinsic = np.maximum(s_vec - strike, 0.0) if product.is_call() else np.maximum(strike - s_vec, 0.0)
            solver._exercise_lcp_payoff = (intrinsic * multiplier)[1:-1]
            solver._exercise_lcp_tie = _LCP_TIE_REL * float(np.max(intrinsic * multiplier))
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

    # --- the exercise LCP ----------------------------------------------------------------------------------------
    #
    # Projecting the unconstrained Crank-Nicolson solve, V = max(V_cn, g), is operator splitting: exercise only at the
    # step's end, an O(dt) gap to continuous exercise that refining the mesh alone does not close (-3.3e-4 on a 1y
    # ATM put at 4 steps a day, unchanged from 400 to 3200 points). On a step where continuous exercise is eligible
    # the column is the exact solution of the step's linear complementarity problem
    #
    #     min(M2 x - b, x - g) = 0,    M2 = I - theta dt A (the step's implicit matrix), b = M2 x_u its right-hand side,
    #
    # exactly (``_solve_exercise_lcp``: a Brennan-Schwartz start, confirmed or finished by policy iteration). A step
    # whose unconstrained solve x_u is nowhere below g by more than a round-off tie is the LCP solution itself and is
    # left untouched, so a contract never exercised early (a q = 0 call on a positive curve) is bitwise the plain
    # solve. The stage (``_apply_step_modifications``) then runs as before: on the interior it only clips round-off
    # ties; it sets the obstacle on the edge rows.

    def after_solve(self, prepared, group, states, j) -> None:
        solver = self.solver
        payoff, timings = solver._exercise_lcp_payoff, solver._exercise_timings
        if payoff is not None and timings is not None and bool(timings.eligible[j]):
            grid = states["value"]
            obstacle = payoff * timings.delay_dfs[j]
            tie = solver._exercise_lcp_tie
            if (grid[1:-1, j] < obstacle - tie).any() and self._steps_by_crank_nicolson(prepared):
                self._solve_exercise_lcp(prepared, group, grid, j, obstacle, tie)
        super().after_solve(prepared, group, states, j)

    @staticmethod
    def _steps_by_crank_nicolson(prepared) -> bool:
        """The march advanced with the built-in step (``core.march``'s own test): its matrix is the LCP's M2. A custom
        stepper's operator is not known here, so its exercise stays the projection stage (operator splitting)."""
        return type(prepared.stepper) is CrankNicolson and CrankNicolson.step is _BUILTIN_CN_STEP

    def _solve_exercise_lcp(self, prepared, group, grid, j, obstacle, tie) -> None:
        """Column j := the solution of min(M2 x - b, x - g) = 0, b = M2 x_u (x_u the unconstrained solve in place).

        Start: Brennan-Schwartz in the orientation whose exercise region is the top rows (a call as is, a put
        reversed), the exact solution when that region is one block at that end, as it is for a vanilla. Then policy
        iteration (Howard) until no node changes side: it only confirms the start in the usual case and finishes
        exactly from it otherwise (any exercise region; at most n + 1 solves on the M-matrix M2)."""
        coeffs = prepared.coefficients
        k = coeffs.set_at(j)
        theta = float(prepared.theta_schedule[j])
        if group.policy.zero_diffusion_theta_one and coeffs.is_zero_diffusion(k):
            theta = 1.0      # the march's own override (core.march)
        reverse = not prepared.product.is_call()
        mat = _step_matrix(coeffs, k, prepared.layout.time.dt[j], theta, reverse)
        self.solve_obstacle(mat, grid[1:-1, j], obstacle, tie, reverse, j)

    @staticmethod
    def solve_obstacle(mat, unconstrained, obstacle, tie, reverse, step):
        """Overwrite the unconstrained interior with the policy solution for this implicit matrix."""
        sub, dia, sup = mat.sub, mat.dia, mat.sup
        rhs = _apply_m2(sub, dia, sup, unconstrained)
        if mat.lu is not None:
            if reverse:
                x, top = _brennan_schwartz(mat.lu, rhs[::-1], obstacle[::-1])
                x = x[::-1]
                active = np.arange(x.size) < x.size - top
            else:
                x, top = _brennan_schwartz(mat.lu, rhs, obstacle)
                active = np.arange(x.size) >= top
        else:
            active = unconstrained < obstacle
            x = _solve_on_policy(mat, active, obstacle, rhs)
        for _ in range(x.size + 2):
            # (M2 x - b) - (x - g): positive where the exercise side binds
            gap = _apply_m2(sub, dia, sup, x)
            gap -= rhs
            gap -= x - obstacle
            switch = (gap > 0.0) != active
            if switch.any():
                switch &= np.abs(gap) > tie
            if not switch.any():
                unconstrained[:] = x
                return
            active ^= switch
            x = _solve_on_policy(mat, active, obstacle, rhs)
        raise NumericalError(
            f"American exercise LCP: policy iteration did not settle in {x.size + 1} solves at step {step} "
            f"(it is finite on an M-matrix; this step's implicit matrix is not one: refine the grid)")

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
        """Bind the obstacle as an LCP for continuous exercise or a projection on eligible dates."""
        from ..segment.plan import EXERCISE_LCP, MAX_COLUMN, BoundPlan, plain_steps

        plain, ops, reasons = plain_steps(prepared, lambda j: False)
        timings = self.solver._exercise_timings
        if timings is None:
            # the Python stage raises its own PricingError at the first step
            for j in np.flatnonzero(plain):
                reasons[int(j)] = "American exercise timings unresolved: the Python stage raises"
            plain[:] = False
            return BoundPlan(plain=plain, ops=ops, reasons=reasons)
        continuous = self.solver._exercise_lcp_payoff is not None and self._steps_by_crank_nicolson(prepared)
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
            row = ops.row(exercise_value, key=("obstacle", np.float64(delay).tobytes()))
            if continuous:
                ops.add(j, EXERCISE_LCP, dst, row=row, val=self.solver._exercise_lcp_tie)
            else:
                ops.add(j, MAX_COLUMN, dst, row=row)
        return BoundPlan(plain=plain, ops=ops, reasons=reasons)
