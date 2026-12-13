"""
PDE solver for American options.

Implements the finite difference method with early exercise constraint
for pricing American calls and puts.
"""

from dataclasses import replace
from datetime import datetime
from typing import Optional, List
import numpy as np

from quantark.asset.equity.engine.capabilities import SettlementSupport
from quantark.asset.equity.engine.settlement_support import (
    AmericanExerciseTimings,
    american_exercise_requires_dates,
    build_american_exercise_date_grid,
)
from quantark.asset.equity.product.base_equity_product import BaseEquityProduct
from quantark.asset.equity.param import PDEParams
from quantark.priceenv import PricingEnvironment
from quantark.util.exceptions import PricingError
from quantark.util.numerical import same_instant

from .base_pde_solver import BasePDESolver
from .core.adapters.american import AmericanAdapter
from .grid.time import time_fill


class AmericanPDESolver(BasePDESolver):
    """
    PDE solver for American options with early exercise.
    
    Uses finite difference method to solve the Black-Scholes PDE,
    with the early exercise constraint V(S, t) >= exercise value.

    Continuous exercise (no date-based settlement: every time node is
    eligible) solves each Crank-Nicolson step as its linear complementarity
    problem min(M2 V - b, V - g) = 0 (``AmericanAdapter.after_solve``), so the
    constraint holds over the step. Projecting the unconstrained step,
    max(V, g), exercised only at the step's end: an O(dt) gap (-3.3e-4 on a
    1y ATM put at the default grid) that refining the mesh did not close.
    Date-based exercise (a business- or calendar-day settlement lag) is a
    right at its date nodes only, where the projection below is exact. A
    custom stepper's matrix is unknown: it keeps the projection.
    
    Terminal condition:
        Call: max(S - K, 0)
        Put:  max(K - S, 0)
    
    Boundary conditions (same as European):
        Call: V(0) = 0, V(Smax) ≈ Smax - K*exp(-r*tau)
        Put:  V(0) ≈ K, V(Smax) = 0
    
    Early exercise constraint:
        After each eligible step the column is at least the exercise value
        (the LCP solution already is; the projection stage also sets the
        edge rows).
    """

    settlement_support = SettlementSupport.AMERICAN_EXERCISE
    _adapter_class = AmericanAdapter

    def _uses_grid_layer(self) -> bool:
        return True

    def grid_request(self, product, market, tau):
        """Resolve short puts' moving exercise boundary where it is steepest.

        Split the last business day into quarters and halve its final
        quarter twice. Each extra interval receives the preset day density
        without adding exercise dates or triggering event damping.
        """
        request = self._generic_grid_request(product, market, tau)
        date_times = self._exercise_date_times
        if date_times is None:
            if product.is_call() or tau > 0.25:
                return request
            override = self.params.grid
            if override is None or override.points is None:
                request = replace(request, min_points=1600 if self.params.accuracy == "high" else 800)
            if override is not None and (override.steps_per_day is not None or override.time_steps is not None):
                return request
            window = min(tau, 1.0 / request.day_count)
            extra = tuple(tau - window * fraction for fraction in (0.75, 0.5, 0.25, 0.125, 0.0625))
            if same_instant(extra[-1], tau):
                return request
            refined = replace(request, extra_times=(*request.extra_times, *extra))
            config = self.params.resolved_grid()
            return refined if time_fill(refined, config) <= config.max_steps else request
        interior = tuple(
            float(time) for time in date_times if 0.0 < time < tau
        )
        return replace(
            request,
            event_times=(*request.event_times, *interior),
        )
    
    def __init__(self, params: Optional[PDEParams] = None):
        """
        Initialize American option PDE solver.
        
        Args:
            params: PDE engine configuration parameters
        """
        super().__init__(params)
        self._exercise_timings: Optional[AmericanExerciseTimings] = None
        self._exercise_boundary_delay_dfs: Optional[np.ndarray] = None
        self._exercise_boundary_put_rows: Optional[np.ndarray] = None
        # interior (intrinsic * multiplier) of a continuously exercisable contract: the march solves each eligible
        # step's exercise LCP (AmericanAdapter.after_solve); None = date-based exercise, the projection stage alone
        self._exercise_lcp_payoff: Optional[np.ndarray] = None
        self._exercise_lcp_tie: float = 0.0
        self._exercise_dates: Optional[tuple[datetime, ...]] = None
        self._exercise_date_times: Optional[np.ndarray] = None

    def _prepare_solve_state(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
    ) -> None:
        """Resolve authoritative exercise dates before binding the PDE grid."""
        self._exercise_timings = None
        self._exercise_boundary_delay_dfs = None
        self._exercise_boundary_put_rows = None
        self._exercise_lcp_payoff = None
        self._exercise_lcp_tie = 0.0
        self._exercise_dates = None
        self._exercise_date_times = None
        if american_exercise_requires_dates(product):
            dates, times = build_american_exercise_date_grid(
                product, pricing_env
            )
            self._exercise_dates = dates
            self._exercise_date_times = times
    
    def set_terminal_condition(
        self,
        grid: np.ndarray,
        x_vec: np.ndarray,
        s_vec: np.ndarray,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment
    ) -> None:
        """
        Set the terminal condition (payoff at maturity).
        
        For American options (same as European):
            Call: max(S - K, 0)
            Put:  max(K - S, 0)
        
        Args:
            grid: Solution grid [num_x, num_t]
            x_vec: Log-price grid points
            s_vec: Price grid points
            product: American option
            pricing_env: Pricing environment
        """
        K = product.strike
        multiplier = product.contract_multiplier
        delay_df = self._terminal_timing(product, pricing_env).delay_df
        
        if product.is_call():
            grid[:, -1] = (
                np.maximum(s_vec - K, 0.0) * multiplier * delay_df
            )
        else:  # put
            grid[:, -1] = (
                np.maximum(K - s_vec, 0.0) * multiplier * delay_df
            )
    
    def set_boundary_conditions(
        self,
        grid: np.ndarray,
        x_vec: np.ndarray,
        s_vec: np.ndarray,
        t_idx: int,
        tau: float,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment
    ) -> None:
        """
        Set boundary conditions at spatial edges.
        
        For American options:
            Lower boundary (the mesh edge S_min, far above 0):
                Call: V → 0
                Put:  the best deterministic exercise from the eligible
                      nodes ahead, evaluated at S_min (K - S_min when
                      exercising now is optimal), not the S → 0 limit K
            
            Upper boundary (S → ∞):
                Call: V → S - K (immediate exercise value)
                Put:  V → 0
        
        Note: American boundary conditions use intrinsic value
        rather than discounted value since immediate exercise is possible.
        
        Args:
            grid: Solution grid [num_x, num_t]
            x_vec: Log-price grid points
            s_vec: Price grid points
            t_idx: Current time index
            tau: Time remaining to maturity
            product: American option
            pricing_env: Pricing environment
        """
        K = product.strike
        multiplier = product.contract_multiplier
        delay_df = 1.0
        if self._exercise_boundary_delay_dfs is not None:
            delay_df = float(self._exercise_boundary_delay_dfs[t_idx])
        
        if product.is_call():
            # Lower boundary: call worth 0 when S = 0
            grid[0, t_idx] = 0.0
            # Upper boundary: call worth at least intrinsic value
            grid[-1, t_idx] = (
                max(s_vec[-1] - K, 0.0) * multiplier * delay_df
            )
        else:  # put
            # Lower boundary: the best deterministic exercise at the mesh edge S_min (AmericanAdapter
            # ._put_lower_rows). The S -> 0 limit K sat ~S_min above the exercise value there.
            if self._exercise_boundary_put_rows is None:
                raise PricingError("American put boundary rows must be resolved before stepping")
            grid[0, t_idx] = float(self._exercise_boundary_put_rows[t_idx])
            # Upper boundary: put worth 0 when S is very large
            grid[-1, t_idx] = 0.0
    
    def _apply_step_modifications(
        self,
        grid: np.ndarray,
        x_vec: np.ndarray,
        s_vec: np.ndarray,
        t_idx: int,
        tau: float,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment
    ) -> None:
        """
        Apply early exercise constraint after each time step.
        
        At each grid point, the option value must be at least
        the intrinsic value (what you get by exercising now).
        
        V(S, t) = max(continuation_value, intrinsic_value)

        Under continuous exercise the adapter has already replaced the
        interior with the step's LCP solution (>= the exercise value, equal
        to it on the exercise region), so this only clips round-off ties there; it sets the
        edge rows and is the whole exercise treatment at date-based nodes.
        
        Args:
            grid: Solution grid
            x_vec: Log-price grid points
            s_vec: Price grid points
            t_idx: Current time index
            tau: Time remaining to maturity
            product: American option
            pricing_env: Pricing environment
        """
        timings = self._exercise_timings
        if timings is None:
            raise PricingError(
                "American exercise timings must be resolved before stepping"
            )
        if not bool(timings.eligible[t_idx]):
            return

        K = product.strike
        multiplier = product.contract_multiplier
        
        # Calculate intrinsic value at all grid points
        if product.is_call():
            intrinsic = np.maximum(s_vec - K, 0.0)
        else:  # put
            intrinsic = np.maximum(K - s_vec, 0.0)
        
        # Apply early exercise constraint
        exercise_value = (
            intrinsic * multiplier * timings.delay_dfs[t_idx]
        )
        grid[:, t_idx] = np.maximum(grid[:, t_idx], exercise_value)

    def get_critical_points(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment
    ) -> List[float]:
        """
        Get critical prices for grid concentration.
        
        For American options, the strike is the critical point.
        The early exercise boundary is also important but varies with time.
        
        Args:
            product: American option
            pricing_env: Pricing environment
            
        Returns:
            List containing the strike price
        """
        return [product.strike]
    
    def __repr__(self):
        return "AmericanPDESolver()"
