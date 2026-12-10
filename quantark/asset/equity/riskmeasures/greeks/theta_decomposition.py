"""Two views of theta.

Zeroed-carry view (``convexity_theta + r_theta + q_theta == theta``): the r/q split by
zeroing the rate and the dividend, estimated from rho / dividend rho (default) or
repriced exactly with a Shapley allocation of the interaction. Bodies moved verbatim
from GreeksCalculator (R1c pure code motion).

Equation view (``diffusion_theta + funding_theta + dividend_theta + event_theta +
theta_residual == theta``): the terms of the pricing equation at today's state,

    diffusion_theta = -1/2 W S^2 Gamma     funding_theta  = R (V - S Delta)
    dividend_theta  = Q S Delta            carry_theta    = -(R - Q) S Delta
    discount_theta  = R V                  (carry + discount == funding + dividend)

with R, Q, W the rate, dividend and variance the theta step consumes
(:func:`theta_step_coefficients`). What the equation leaves is ``event_theta`` on a
step that carries a contract event and ``theta_residual`` otherwise.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, Optional

from quantark.asset.equity.engine.base_engine import BaseEngine
from quantark.asset.equity.product.base_equity_product import BaseEquityProduct
from quantark.priceenv import PricingEnvironment
from quantark.util.numerical import is_zero, safe_log

#: The equation view's terms, in their output order: the summing set first
#: (diffusion + funding + dividend + event + residual == theta), then the
#: alternative grouping of the carry (carry + discount == funding + dividend).
EQUATION_THETA_NAMES = (
    "diffusion_theta",
    "funding_theta",
    "dividend_theta",
    "event_theta",
    "theta_residual",
    "carry_theta",
    "discount_theta",
)


@dataclass(frozen=True)
class ThetaStepCoefficients:
    """Rate, dividend, carry and variance consumed by one theta step (not annualized).

    ``rstep`` is the log-discount, ``bstep`` the log-forward carry and ``wstep`` the
    total variance the step removes; ``qstep = rstep - bstep``. ``source`` is
    ``"implied"`` (read from the environments) or ``"local_vol"`` (the engine's
    local vol at the spot, today).
    """

    rstep: float
    qstep: float
    bstep: float
    wstep: float
    source: str


def local_vol_surface_for(engine: BaseEngine, pricing_env: PricingEnvironment):
    """The ``LocalVolSurface`` a Local Vol engine prices ``pricing_env`` on, else ``None``.

    An explicit class list (Heston-SLV engines also build Dupire surfaces, as their
    leverage input, and must not be read as Local Vol). Building a surface from the
    environment's grid is a calibration, never a pricing.
    """
    from quantark.asset.equity.engine.mc.barrier_vol_mc_engines import LocalVolBarrierMCEngine
    from quantark.asset.equity.engine.mc.dcn_vol_mc_engines import LocalVolDCNMCEngine
    from quantark.asset.equity.engine.mc.local_vol_mc_engine import LocalVolMCEngine
    from quantark.asset.equity.engine.mc.phoenix_vol_mc_engines import LocalVolPhoenixMCEngine
    from quantark.asset.equity.engine.mc.snowball_vol_mc_engines import LocalVolSnowballMCEngine
    from quantark.asset.equity.engine.pde.local_vol_surface import LocalVolSurfaceMixin

    local_vol_engines = (
        LocalVolSurfaceMixin,
        LocalVolMCEngine,
        LocalVolBarrierMCEngine,
        LocalVolSnowballMCEngine,
        LocalVolPhoenixMCEngine,
        LocalVolDCNMCEngine,
    )
    if not isinstance(engine, local_vol_engines):
        return None
    return engine._build_surface(pricing_env)


def _reference_strike(product: BaseEquityProduct, pricing_env: PricingEnvironment) -> float:
    """gamma_theta's reference strike: the product's strike, else the spot."""
    return float(getattr(product, "strike", pricing_env.spot))


def theta_step_coefficients(
    product: BaseEquityProduct,
    pricing_env: PricingEnvironment,
    scenario: Dict[str, Any],
    engine: BaseEngine,
) -> ThetaStepCoefficients:
    """What one theta step consumes, read from the two environments it prices on.

    ``scenario`` is the calculator's advanced-date time scenario (not ``zero``). With
    ``T`` the maturity today and ``T1`` the advanced product's maturity on the advanced
    environment (``T - tau`` when the contract ended at t0)::

        rstep = ln DF0(T) slice:  -ln DF0(T) + ln DF1(T1)
        bstep = b0(T) T - b1(T1) T1
        wstep = sigma0(K, T)^2 T - sigma1(K, T1)^2 T1

    A theta step moves only the valuation date, and curves and surfaces are read by
    tenor, so this is the slice at maturity -- exact for a European, the single-tenor
    approximation for a path-dependent product on term curves. Under a Local Vol
    engine ``wstep = sigma_loc(S0, 0)^2 tau`` instead (exact for a surface flat in time).
    """
    env1 = scenario["env"]
    tau = float(scenario["time_bump"])
    T = float(product.get_maturity(pricing_env))
    if scenario.get("frozen") or scenario.get("product") is None:
        T1 = T - tau
    else:
        T1 = float(scenario["product"].get_maturity(env1))

    rstep = -safe_log(pricing_env.get_discount_factor(T)) + safe_log(env1.get_discount_factor(T1))
    bstep = float(pricing_env.get_basis_yield(T)) * T - float(env1.get_basis_yield(T1)) * T1

    surface = local_vol_surface_for(engine, pricing_env)
    if surface is not None:
        sigma = float(surface.local_vol(float(pricing_env.spot), 0.0))
        wstep, source = sigma * sigma * tau, "local_vol"
    else:
        strike = _reference_strike(product, pricing_env)
        w0 = float(pricing_env.get_vol(strike, T)) ** 2 * T
        w1 = float(env1.get_vol(strike, T1)) ** 2 * T1
        wstep, source = w0 - w1, "implied"
    return ThetaStepCoefficients(
        rstep=float(rstep), qstep=float(rstep - bstep), bstep=float(bstep), wstep=float(wstep), source=source,
    )


def equation_theta_components(
    theta: float,
    price: float,
    delta: float,
    gamma: float,
    spot: float,
    coeffs: ThetaStepCoefficients,
    has_events: bool,
) -> Dict[str, float]:
    """The equation view of ``theta`` from the same step's V, Delta, Gamma.

    The remainder ``theta - diffusion - funding - dividend`` is ``event_theta`` when
    the step carries a contract event (``has_events``) and ``theta_residual``
    otherwise, so the five summing terms reconcile to ``theta`` exactly.
    """
    s_delta = spot * delta
    diffusion = -0.5 * coeffs.wstep * spot * spot * gamma
    funding = coeffs.rstep * (price - s_delta)
    dividend = coeffs.qstep * s_delta
    remainder = theta - diffusion - funding - dividend
    event = remainder if has_events else 0.0
    return {
        "diffusion_theta": diffusion,
        "funding_theta": funding,
        "dividend_theta": dividend,
        "event_theta": event,
        "theta_residual": remainder - event,
        "carry_theta": -(coeffs.rstep - coeffs.qstep) * s_delta,
        "discount_theta": coeffs.rstep * price,
    }


def estimate_theta_components(
    theta: float,
    rho: float,
    dividend_rho: float,
    r: float,
    q: float,
    T: float,
    rate_bump: float = 0.01,
    dividend_bump: float = 0.01,
) -> Dict[str, float]:
    """
    Fast estimation of theta components from existing Greeks.

    Uses the relationships between theta components and other Greeks:
        r_theta ≈ -r/T * rho / rate_bump (corrected for scale and daily conversion)
        q_theta ≈ -q/T * dividend_rho / dividend_bump (corrected for scale and daily conversion)
        convexity_theta ≈ theta - r_theta - q_theta

    This is an approximation that avoids repricing. For exact decomposition,
    use exact_theta_components() instead.

    Args:
        theta: Total theta (per day)
        rho: Rho (sensitivity to rate, per 1% change)
        dividend_rho: Dividend rho (sensitivity to dividend yield, per 1% change)
        r: Interest rate (annual)
        q: Dividend yield (annual)
        T: Time to maturity in years
        rate_bump: Rate scale of the rho input (default: 1% = 0.01)
        dividend_bump: Dividend scale of the dividend_rho input (default: 1% = 0.01)

    Returns:
        Dictionary with convexity_theta, r_theta, q_theta (all per day)
    """
    if is_zero(T):
        return {
            "convexity_theta": 0.0,
            "r_theta": 0.0,
            "q_theta": 0.0,
        }

    # Rho/Dividend Rho are per rate_bump/dividend_bump size, so divide by scale.
    # Divide by 365 to convert annual rate decay to daily theta equivalent.
    # Divide by T to cancel out the T term in Rho (Rho = dV/dr = T * dV/d(rT) approx).
    r_theta = -r / T * (rho / rate_bump) / 365
    q_theta = -q / T * (dividend_rho / dividend_bump) / 365
    convexity_theta = theta - r_theta - q_theta

    return {
        "convexity_theta": convexity_theta,
        "r_theta": r_theta,
        "q_theta": q_theta,
    }


def exact_theta_components(
    calc,
    product: BaseEquityProduct,
    pricing_env: PricingEnvironment,
    engine: BaseEngine,
    base_price: Optional[float] = None,
    time_bump_days: Optional[int] = None,
    time_bump_mode: Optional[str] = None,
    theta: Optional[float] = None,
) -> Dict[str, float]:
    """
    Exact numerical theta decomposition via repricing with zeroed r/q.

    Reprices theta under (r=0,q=0), (q=0), (r=0) and allocates the r/q
    interaction term symmetrically (Shapley attribution), so the three
    components sum to the total theta exactly:
        convexity_theta = theta(0,0)
        r_theta = 1/2 [ (theta(r,0)-theta(0,0)) + (theta(r,q)-theta(0,q)) ]
        q_theta = 1/2 [ (theta(0,q)-theta(0,0)) + (theta(r,q)-theta(r,0)) ]

    Note: This is computationally expensive (3 extra theta evaluations,
    plus the total theta when not supplied) and should be treated as a
    slow path. For fast estimation, use estimate_theta_components().

    Args:
        calc: GreeksCalculator facade instance
        product: The derivative product
        pricing_env: Pricing environment
        engine: Pricing engine
        base_price: Pre-calculated base price
        time_bump_days: Time bump in days
        time_bump_mode: Date-advance mode for the theta step
        theta: Total theta under the same step, if already computed

    Returns:
        Dictionary with convexity_theta, r_theta, q_theta (all per day)
    """
    from quantark.param.carry import FlatDividendYield
    from quantark.param.rrf import FlatRateCurve

    time_bump_days = (
        time_bump_days
        if time_bump_days is not None
        else calc._bump_config.time_bump_days
    )

    T = product.get_maturity(pricing_env)
    if is_zero(T):
        return {
            "convexity_theta": 0.0,
            "r_theta": 0.0,
            "q_theta": 0.0,
        }

    # Create environments with zeroed r and/or q
    env_no_r = deepcopy(pricing_env)
    env_no_r.rate_curve = FlatRateCurve(0.0)

    env_no_q = deepcopy(pricing_env)
    env_no_q.div_yield = FlatDividendYield(0.0)

    env_no_rq = deepcopy(pricing_env)
    env_no_rq.rate_curve = FlatRateCurve(0.0)
    env_no_rq.div_yield = FlatDividendYield(0.0)

    # Calculate theta in each environment
    theta_no_rq = calc.calculate_numerical_theta(
        product, env_no_rq, engine,
        time_bump_days=time_bump_days, time_bump_mode=time_bump_mode,
    )
    theta_no_q = calc.calculate_numerical_theta(
        product, env_no_q, engine,
        time_bump_days=time_bump_days, time_bump_mode=time_bump_mode,
    )
    theta_no_r = calc.calculate_numerical_theta(
        product, env_no_r, engine,
        time_bump_days=time_bump_days, time_bump_mode=time_bump_mode,
    )
    if theta is None:
        theta = calc.calculate_numerical_theta(
            product, pricing_env, engine,
            base_price=base_price,
            time_bump_days=time_bump_days, time_bump_mode=time_bump_mode,
        )

    # Symmetric (Shapley) allocation of the r/q interaction: the three
    # components reconcile to the total theta exactly.
    convexity_theta = theta_no_rq
    r_theta = 0.5 * ((theta_no_q - theta_no_rq) + (theta - theta_no_r))
    q_theta = 0.5 * ((theta_no_r - theta_no_rq) + (theta - theta_no_q))

    return {
        "convexity_theta": convexity_theta,
        "r_theta": r_theta,
        "q_theta": q_theta,
    }
