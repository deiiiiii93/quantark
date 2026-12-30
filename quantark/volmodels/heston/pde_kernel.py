"""Heston ADI PDE pricer for European vanillas (Douglas / Craig-Sneyd).

2D finite-difference solver in (x=ln S, v) with implicit treatment in each direction
and an explicit cross-derivative term, ported from the SLV reference HestonPDE. Dense
Thomas solves by default; optional sparse SuperLU. Rannacher start-up (two backward-Euler
half-steps) damps the payoff kink. Asset-neutral: carry = dividend yield (equity) or
foreign rate (FX).

For a European option the Heston price depends only on the terminal forward and discount
factor, so constant curve-consistent (r, carry) is curve-exact (unlike state-dependent
local vol); the engine supplies the zero rate / yield to maturity.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from quantark.util.enum.engine_enums import ADIScheme
from quantark.util.exceptions import NumericalError, ValidationError
from quantark.volmodels.adi_core import ACCURATE_GRID, HestonSLVADICore
from quantark.volmodels.heston.params import HestonParams

# Below this vol-of-vol the variance is effectively deterministic and the ADI grid is
# ill-conditioned; the exact deterministic-variance (BS) limit is used instead.
_SIGMA_MIN = 1e-4


def price_european_heston_pde(
    s0: float,
    strike: float,
    is_call: bool,
    T: float,
    params: HestonParams,
    r: float,
    carry: float,
    n_x: int = 200,
    n_v: int = 100,
    n_t: int = 100,
    scheme: ADIScheme = ADIScheme.CRAIG_SNEYD,
    theta: float = 0.5,
    rannacher: bool = True,
    use_sparse: bool = False,
    grid_spot: float = 0.0,
    v0_boundary: str = "degenerate_pde",
    grid_style: str = "concentrated",
    variance_grid_mode: str = "auto",
    grid_maturity: Optional[float] = None,
) -> float:
    """Price a European vanilla under Heston via ADI finite differences.

    grid_spot (> 0) pins the spatial grid centering for clean Greeks across spot bumps;
    when 0 the grid centers on s0; grid_maturity (default T) likewise pins its width for theta.
    The defaults solve the degenerate convection PDE at v=0 on a variance grid dense near zero;
    v0_boundary="neumann" with grid_style="uniform" is the coarse historical grid, kept for
    comparison (and the only one ``use_sparse`` applies to).
    """
    if s0 <= 0 or strike <= 0 or T <= 0:
        raise ValidationError("s0, strike, T must be positive")
    if n_x < 3 or n_v < 3 or n_t < 1:
        raise ValidationError("require n_x>=3, n_v>=3, n_t>=1")
    if not 0.0 <= theta <= 1.0:
        raise ValidationError("theta must be in [0, 1]")
    if not isinstance(scheme, ADIScheme):
        raise ValidationError("scheme must be an ADIScheme")
    if scheme == ADIScheme.MCS:
        raise ValidationError("MCS is not implemented for the Heston PDE; use CRAIG_SNEYD or DOUGLAS")
    if params.sigma < _SIGMA_MIN:
        return _deterministic_pde_price(s0, strike, is_call, T, params, r, carry)
    solver = HestonSLVADICore(s0, strike, T, r, carry, params, n_x, n_v, n_t,
                              leverage=None, eta=1.0, use_sparse=use_sparse,
                              grid_spot=(grid_spot if grid_spot > 0 else None),
                              v0_boundary=v0_boundary, grid_style=grid_style,
                              variance_grid_mode=variance_grid_mode, grid_maturity=grid_maturity)
    if not (solver.S_grid[0] <= s0 <= solver.S_grid[-1]):
        raise ValidationError("s0 falls outside the PDE grid (grid_spot too far from s0)")
    U = solver.solve(is_call, scheme, theta, rannacher)
    price = solver.price_delta_gamma(U, s0)[0]
    if not np.isfinite(price):
        raise NumericalError("Heston PDE produced a non-finite price")
    return price


def price_delta_gamma_heston_pde(
    s0: float, strike: float, is_call: bool, T: float, params: HestonParams,
    r: float, carry: float, n_x: int = 200, n_v: int = 100, n_t: int = 100,
    scheme: ADIScheme = ADIScheme.CRAIG_SNEYD, theta: float = 0.5, rannacher: bool = True,
    use_sparse: bool = False, grid_spot: float = 0.0, v0_boundary: str = "degenerate_pde",
    grid_style: str = "concentrated", variance_grid_mode: str = "auto",
    grid_maturity: Optional[float] = None,
) -> Tuple[float, float, float]:
    """Return (price, spot-delta, spot-gamma) from a single PDE solve.

    Delta/gamma are spatial derivatives of the solved surface (per unit of underlying);
    callers scale by notional/contract size.
    """
    if scheme == ADIScheme.MCS:
        raise ValidationError("MCS is not implemented for the Heston PDE; use CRAIG_SNEYD or DOUGLAS")
    if params.sigma < _SIGMA_MIN:
        from quantark.volmodels.black_scholes import bs_call_price, bs_put_price
        eps = 1e-4 * s0
        f = bs_call_price if is_call else bs_put_price
        v_eff = _deterministic_vol(T, params)
        p = f(s0, strike, T, v_eff, r, carry)
        pu = f(s0 + eps, strike, T, v_eff, r, carry)
        pd = f(s0 - eps, strike, T, v_eff, r, carry)
        return p, (pu - pd) / (2 * eps), (pu - 2 * p + pd) / (eps * eps)
    solver = HestonSLVADICore(s0, strike, T, r, carry, params, n_x, n_v, n_t,
                              leverage=None, eta=1.0, use_sparse=use_sparse,
                              grid_spot=(grid_spot if grid_spot > 0 else None),
                              v0_boundary=v0_boundary, grid_style=grid_style,
                              variance_grid_mode=variance_grid_mode, grid_maturity=grid_maturity)
    if not (solver.S_grid[0] <= s0 <= solver.S_grid[-1]):
        raise ValidationError("s0 falls outside the PDE grid (grid_spot too far from s0)")
    U = solver.solve(is_call, scheme, theta, rannacher)
    price, delta, gamma = solver.price_delta_gamma(U, s0)
    if not (np.isfinite(price) and np.isfinite(delta) and np.isfinite(gamma)):
        raise NumericalError("Heston PDE produced non-finite price/greeks")
    return price, delta, gamma


def _deterministic_vol(T, params: HestonParams) -> float:
    if params.kappa > 1e-12:
        integrated = params.theta * T + (params.v0 - params.theta) * (
            -np.expm1(-params.kappa * T) / params.kappa
        )
    else:
        integrated = params.v0 * T
    return float(np.sqrt(max(integrated, 0.0) / T))


def _deterministic_pde_price(s0, strike, is_call, T, params, r, carry) -> float:
    from quantark.volmodels.black_scholes import bs_call_price, bs_put_price
    v_eff = _deterministic_vol(T, params)
    return (bs_call_price if is_call else bs_put_price)(s0, strike, T, v_eff, r, carry)


def _observation_step_set(observe_taus, dt_grid, n_t):
    return {
        min(max(int(round(float(tau) / dt_grid)), 0), int(n_t))
        for tau in (observe_taus or [])
    }


def _is_observation_tau(tau, dt_grid, obs_ks):
    if obs_ks is None:
        return True
    k_float = float(tau) / dt_grid
    k = int(round(k_float))
    # Rannacher startup evaluates the hook at half steps. Do not let e.g.
    # tau=0.5*dt round into the terminal observation bucket.
    if abs(k_float - k) > 1e-8:
        return False
    return k in obs_ks


def price_barrier_heston_pde(
    s0, strike, is_call, T, params, r, carry, barrier, is_up, is_out,
    rebate=0.0, pay_at_hit=False, continuous=True, observe_taus=None,
    n_x=200, n_v=100, n_t=100, scheme=ADIScheme.CRAIG_SNEYD, theta=0.5, rannacher=True,
    market_context=None, knocked_in=False,
):
    """Single-barrier option under Heston via 2D ADI.

    Continuous monitoring truncates the log-spot domain AT the barrier and imposes a Dirichlet
    knock-out value on that boundary (exact continuous monitoring).
    Discrete monitoring keeps the full domain and injects the KO condition at the observation
    steps via a step_hook. Knock-in = Vanilla - KO(rebate=0) + rebate * NoTouch.
    """
    from quantark.volmodels.barrier import BarrierSpec, validate_barrier
    spec = BarrierSpec(bool(is_up), bool(is_out), bool(is_call), float(barrier), float(strike),
                       float(rebate), bool(pay_at_hit))
    validate_barrier(spec, s0)

    if params.sigma < _SIGMA_MIN:
        # Deterministic-variance limit: the ADI grid is ill-conditioned there, and the problem is a 1-D local-vol
        # barrier, which HestonBarrierPDESolver marches on the shared PDE core.
        raise ValidationError(
            f"sigma={params.sigma!r} is below {_SIGMA_MIN}: the deterministic-variance limit is a 1-D local-vol "
            "barrier; price it with HestonBarrierPDESolver, which marches it on the PDE core")

    x0, v0 = float(np.log(s0)), params.v0
    dt_grid = float(T) / float(n_t)
    obs_ks = None if continuous else _observation_step_set(observe_taus, dt_grid, n_t)

    def _ko_leg(reb):
        """Knock-OUT leg with rebate ``reb``. Continuous -> domain truncation + Dirichlet KO
        boundary (exact); discrete -> full domain with KO injected at the observation steps."""
        if continuous:
            core = HestonSLVADICore(s0, strike, T, r, carry, params, n_x, n_v, n_t, leverage=None,
                                    eta=1.0, barrier=float(barrier), barrier_is_up=bool(is_up),
                                    rebate=float(reb), pay_at_hit=bool(pay_at_hit),
                                    market_context=market_context, **ACCURATE_GRID)
            U = core.solve(is_call, scheme, theta, rannacher)
            return core.interpolate(U, x0, v0)
        # Discrete: full domain (the value lives above the barrier between fixings) with the grid
        # CONCENTRATED on the barrier and a node pinned there, so the KO injection is well-resolved.
        core = HestonSLVADICore(s0, strike, T, r, carry, params, n_x, n_v, n_t, leverage=None, eta=1.0,
                                barrier_concentrate=float(barrier),
                                market_context=market_context, **ACCURATE_GRID)
        knocked = core.share_beyond(float(barrier), bool(is_up))

        def hook(U, tau):
            # Inject KO only at observation steps; the terminal step (tau=0) is an observation
            # ONLY if maturity is in the schedule (0 in obs_ks), else an unmonitored tail must pay.
            if not _is_observation_tau(tau, dt_grid, obs_ks):
                return U
            paid = float(reb) if pay_at_hit else float(reb) * core.df_to_maturity(tau)
            return (1.0 - knocked) * U + knocked * paid

        U = core.solve(is_call, scheme, theta, rannacher, step_hook=hook)
        return core.interpolate(U, x0, v0)

    if is_out:
        if knocked_in:
            raise ValidationError("knocked_in applies to a knock-in barrier")
        return _ko_leg(rebate)

    van = price_european_heston_pde(s0, strike, is_call, T, params, r, carry, n_x, n_v, n_t,
                                    scheme=scheme, theta=theta, rannacher=rannacher)
    if knocked_in:
        # a knock-in that has already happened: the vanilla leg (the knock-out leg is spent), as from a spot
        # beyond the barrier; the rebate is never paid
        return van
    ki = van - _ko_leg(0.0)
    if rebate > 0.0:
        # NoTouch (survival) leg: full-domain KO injection with terminal payoff 1. (Continuous
        # truncation of the survival leg is a distinct boundary problem; kept on the injection path.)
        core3 = HestonSLVADICore(s0, strike, T, r, carry, params, n_x, n_v, n_t, leverage=None, eta=1.0,
                                 barrier_concentrate=float(barrier),
                                 market_context=market_context, **ACCURATE_GRID)
        knocked3 = core3.share_beyond(float(barrier), bool(is_up))
        obs3 = None if continuous else obs_ks

        def hook_nt(U, tau):
            if not _is_observation_tau(tau, dt_grid, obs3):
                return U
            return (1.0 - knocked3) * U

        ones = np.ones((core3.X_grid.size, core3.V_grid.size))
        Un = core3.solve(is_call, scheme, theta, rannacher, step_hook=hook_nt, terminal_override=ones)
        ki += float(rebate) * core3.interpolate(Un, x0, v0)
    return ki
