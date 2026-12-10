"""
Greeks calculation for equity derivatives.
"""

import functools
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

from quantark.asset.equity.engine.base_engine import BaseEngine
from quantark.asset.equity.param import EngineParams
from quantark.asset.equity.product.base_equity_product import BaseEquityProduct
from quantark.asset.equity.product.option import EuropeanVanillaOption
from quantark.asset.equity.riskmeasures.bucketed_coordinates import (
    carry_rhoq,
    futures_delta,
    rate_keyrate,
    vol_model,
    vol_tenor_vega,
)
from quantark.asset.equity.riskmeasures.greeks import (
    analytical,
    bump_envs,
    numerical,
    registry,
    theta_decomposition,
)
from quantark.asset.equity.riskmeasures.bucketed_greeks import (
    BucketedBumpShape,
    BucketedGreekCoordinate,
    BucketedGreekDifferenceMode,
    BucketedGreekPoint,
    BucketedGreeksRequest,
    BucketedGreeksResult,
)
from quantark.priceenv import PricingEnvironment
from quantark.util.enum.engine_enums import EngineType, GreeksCalculationMode
from quantark.util.exceptions import ValidationError
from quantark.util.fixings import freeze_missing_fixings
from quantark.util.numerical import is_zero


def _past_fixings_unbumped(method):
    """Run ``method`` on the product with its missing past fixings recorded at the BASE env's spot.

    User decision 2026-10-09: a filled past fixing is history, so every bump this calculator makes reprices the
    same frozen fill (and the warning fires once, here). Idempotent: nested public calls find nothing left to fill.
    """

    @functools.wraps(method)
    def wrapper(self, product, pricing_env, *args, **kwargs):
        return method(self, freeze_missing_fixings(product, pricing_env), pricing_env, *args, **kwargs)

    return wrapper


class GreeksCalculator:
    """
    Calculator for option Greeks using both analytical and numerical methods.

    Supports:
    - Analytical Greeks: Using closed-form Black-Scholes formulas
    - Numerical Greeks: Using finite difference method (FDM)

    The greeks_mode parameter controls delta/gamma calculation for engines that
    implement their own calculate_greeks() method (e.g., PDE engines):
    - GreeksCalculationMode.BUMP: Always use finite difference bump method
    - GreeksCalculationMode.ENGINE: Use engine.calculate_greeks() when overridden
    - GreeksCalculationMode.AUTO: Use engine method for PDE engines, bump otherwise

    Requestable greeks (``calculate(..., greeks=[...])``; names, ``EquityGreek``
    members or aliases; ``None`` = the default set marked *):

    ==================  =====================  =========================
    name                definition             notes
    ==================  =====================  =========================
    price*, delta*,     value and first order  analytical for vanillas
    gamma*, vega*,                             under method="auto"
    theta*, rho*
    dividend_rho*       dV/dq                  aliases rhoq, div_rho
    convexity_theta*,   theta split: residual  estimate from rho/dividend_rho
    r_theta*, q_theta*  / funding / carry      (default) or exact zeroed-r/q
                                               repricing with a symmetric
                                               Shapley split of the r-q
                                               interaction, so the three sum
                                               to theta exactly
                                               (theta_decomposition_mode)
    vanna, volga,       dDelta/dVol, d2V/dVol2 numerical even for vanillas
    delta_q             dDelta/dq              (incumbent routing)
    charm, color        dDelta/dt, dGamma/dt   time family
    speed, zomma        d3V/dS3, dGamma/dVol
    dividend_volga      d2V/dq2
    vega_theta (veta)   dVega/dt               time family
    gamma_theta         -1/2 sigma^2 S^2 Gamma time family; the hedgeable
                        per step               gamma bleed, distinct from
                                               convexity_theta on exotics
    diffusion_theta     -1/2 Wstep S^2 Gamma   equation view (opt-in,
    funding_theta       Rstep (V - S Delta)    numerical, clock suffixes);
    dividend_theta      Qstep S Delta          see "Two views of theta"
    event_theta,        theta - the three      remainder: event_theta on a
    theta_residual      above                  step with contract events,
                                               theta_residual otherwise
    carry_theta,        -(Rstep-Qstep) S Delta regrouping: carry + discount
    discount_theta      Rstep V                == funding + dividend
    ==================  =====================  =========================

    Two views of theta. The zeroed-carry view (convexity_theta, r_theta,
    q_theta) answers "what would theta be with r or q switched off": it
    reprices (exact) or estimates from rho (estimate), and the three sum to
    theta. The equation view reads the pricing equation
    theta = -1/2 sigma^2 S^2 Gamma + r (V - S Delta) + q S Delta + events with
    the step's own coefficients and the base delta/gamma, at no pricings
    beyond theta, delta and gamma:

        Rstep = -ln DF0(T) + ln DF1(T1)        (rates consumed by the step)
        Bstep = b0(T) T - b1(T1) T1,  Qstep = Rstep - Bstep
        Wstep = sigma0(K,T)^2 T - sigma1(K,T1)^2 T1   (implied, K = strike)
              = sigma_loc(S0, 0)^2 tau                (Local Vol engines)

    diffusion + funding + dividend + (event_theta or theta_residual) == theta
    exactly. theta_residual measures the model's distance from that equation:
    step error on Black-Scholes, time-varying local vol, Heston/SLV variance
    dynamics. event_theta is the remainder of a step that holds a contract
    event (``product.theta_step_events``: KO, coupon, fixing, payment in
    (t0, t1]; knock-in observations excluded). Delta-one products report
    0.0 here; ``DeltaOneEngine.equation_theta_components`` gives futures'
    margined split.

    Time family and clocks: every time greek is the change over one step as
    the valuation date advances. A bare name follows
    ``BumpConfig.time_bump_mode`` resolved against the environment (one
    trading day on a BUSINESS_DAYS env with a calendar, one calendar day
    otherwise); ``<name>_1d`` pins one calendar day and ``<name>_1td`` one
    trading day, e.g. ``greeks=["theta_1d", "theta_1td", "charm_1td"]``. On
    the analytical route the new time greeks divide the annual rate by 365
    or ``bus_days_in_year`` accordingly, while the incumbent theta family
    stays per calendar day (compatibility contract).

    Cross greeks requested together share engine pricings within one call
    (spot legs, the advanced-date scenario per clock); requesting
    ``["delta", "gamma", "theta", "charm", "color"]`` costs six pricings.
    """

    def __init__(
        self,
        params: Optional[EngineParams] = None,
        greeks_mode: GreeksCalculationMode = GreeksCalculationMode.BUMP,
    ):
        """
        Initialize Greeks calculator.

        Args:
            params: Engine parameters (for bump sizes in FDM)
            greeks_mode: Mode for delta/gamma calculation when engine has
                        its own calculate_greeks() method (e.g., PDE engines)
        """
        self.params = params if params is not None else EngineParams()
        self._bump_config = self.params.get_effective_bump_config()
        self.greeks_mode = greeks_mode

    @_past_fixings_unbumped
    def calculate(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        method: str = "auto",
        greeks: Optional[Sequence[object]] = None,
        theta_decomposition_mode: str = "estimate",
    ) -> Dict[str, float]:
        """Unified entry point for Greeks calculation.

        method: "auto" uses the Black-Scholes closed forms for a European
        vanilla when every requested name has one (clock-qualified names
        only for charm/color/vega_theta/gamma_theta) and bumps the engine
        otherwise; "analytical" insists on closed forms (ValidationError
        if unsupported); "numerical" always bumps.

        greeks: names / EquityGreek members / aliases, optionally with a
        ``_1d`` or ``_1td`` clock suffix on the time family (see the class
        docstring); None requests the default set. Result keys echo the
        requested spellings (aliases canonicalised) in a fixed order.

        theta_decomposition_mode applies to the numerical path; the
        analytical route's theta components are the closed-form
        decomposition, which is already exact.
        """
        method = method.lower()
        if method not in ("auto", "analytical", "numerical"):
            raise ValidationError(f"Unknown greeks method: {method}")
        if theta_decomposition_mode not in ("estimate", "exact"):
            raise ValidationError(
                "theta_decomposition_mode must be 'estimate' or 'exact', "
                f"got {theta_decomposition_mode!r}"
            )

        replication = getattr(engine, "static_replication", None)
        replication = replication(product, pricing_env) if replication is not None else None
        if replication is not None:
            # the engine prices the product as a static combination: every greek is the weighted sum of this
            # calculator's own greeks of the legs, under the same method, request and bump configuration
            out: Dict[str, float] = {}
            for weight, leg_engine, leg in replication.parts:
                leg_greeks = self.calculate(leg, pricing_env, leg_engine, method=method, greeks=greeks,
                                            theta_decomposition_mode=theta_decomposition_mode)
                for key, value in leg_greeks.items():
                    out[key] = out.get(key, 0.0) + weight * value
            return out

        requests = registry.normalize_greeks(greeks)

        if method in ("auto", "analytical") and isinstance(
            product, EuropeanVanillaOption
        ):
            if requests is None:
                return self.calculate_analytical_greeks(product, pricing_env)
            unsupported = sorted(
                req.key for req in requests if not analytical.supports_request(req)
            )
            if not unsupported:
                return self.calculate_analytical_greeks(
                    product,
                    pricing_env,
                    greeks=sorted(req.key for req in requests),
                )
            if method == "analytical":
                raise ValidationError(
                    "Analytical greeks do not support requested greeks: "
                    f"{unsupported}"
                )

        return self.calculate_numerical_greeks(
            product,
            pricing_env,
            engine,
            greeks=greeks,
            theta_decomposition_mode=theta_decomposition_mode,
        )

    def resolve_route(
        self,
        product: BaseEquityProduct,
        greeks: Optional[Sequence[object]] = None,
    ) -> str:
        """The route ``calculate(method="auto")`` takes for this request.

        Pure (no pricing): "analytical" for a European vanilla when every
        requested name (default set when None) has a closed form under the
        auto-routing rule, "numerical" otherwise. Lets callers that must know
        the unit convention of the returned greeks (PnL explain) ask instead
        of re-deriving the rule.
        """
        requests = registry.normalize_greeks(greeks)
        if isinstance(product, EuropeanVanillaOption):
            if requests is None or all(analytical.supports_request(r) for r in requests):
                return "analytical"
        return "numerical"

    def _normalize_greeks(
        self, greeks: Optional[Sequence[object]]
    ) -> Optional[set[str]]:
        requests = registry.normalize_greeks(greeks)
        if requests is None:
            return None
        return {req.key for req in requests}

    def _has_custom_greeks(self, engine: BaseEngine) -> bool:
        """Return True if engine overrides calculate_greeks()."""
        engine_calculate_greeks = getattr(engine.__class__, "calculate_greeks", None)
        return (
            engine_calculate_greeks is not None
            and engine_calculate_greeks is not BaseEngine.calculate_greeks
        )

    def _should_use_engine_greeks(self, engine: BaseEngine) -> bool:
        """
        Check if engine's calculate_greeks() should be used for delta/gamma.

        Args:
            engine: The pricing engine

        Returns:
            True if engine.calculate_greeks() should be used
        """
        if not self._has_custom_greeks(engine):
            return False

        if self.greeks_mode == GreeksCalculationMode.BUMP:
            return False
        if self.greeks_mode == GreeksCalculationMode.ENGINE:
            return True
        # AUTO mode: use for PDE engines
        return getattr(engine, "engine_type", None) == EngineType.PDE

    @staticmethod
    def _bump_term_vol_node(surface, node_index: int, bump: float):
        """Copy of a term ATM vol curve with one node's vol bumped: the params pillar bump at that node."""
        return surface.pillar_bumped(surface.times[node_index], bump)

    def _resolve_bucketed_coordinates(
        self, request: BucketedGreeksRequest
    ) -> Tuple[BucketedGreekCoordinate, ...]:
        if request.coordinates is not None:
            coordinates = tuple(request.coordinates)
        elif request.futures_curve is not None:
            coordinates = (
                BucketedGreekCoordinate.FUTURES_DELTA,
                BucketedGreekCoordinate.CARRY_RHOQ,
            )
        else:
            coordinates = (
                BucketedGreekCoordinate.VOL_TENOR_VEGA,
                BucketedGreekCoordinate.CARRY_RHOQ,
            )

        for coordinate in request.difference_mode_overrides:
            if coordinate not in coordinates:
                raise ValidationError(
                    f"difference_mode override coordinate {coordinate.value} "
                    "is not in the requested coordinate set"
                )
        return coordinates

    @staticmethod
    def _coordinate_default_difference_mode(
        coordinate: BucketedGreekCoordinate,
    ) -> BucketedGreekDifferenceMode:
        if coordinate in (
            BucketedGreekCoordinate.FUTURES_DELTA,
            BucketedGreekCoordinate.CARRY_RHOQ,
        ):
            return BucketedGreekDifferenceMode.ONE_SIDED_UP
        return BucketedGreekDifferenceMode.CENTRAL

    def _resolve_bucketed_difference_mode(
        self,
        coordinate: BucketedGreekCoordinate,
        request: BucketedGreeksRequest,
    ) -> BucketedGreekDifferenceMode:
        mode = request.difference_mode_overrides.get(
            coordinate, request.difference_mode
        )
        if mode == BucketedGreekDifferenceMode.COORDINATE_DEFAULT:
            mode = self._coordinate_default_difference_mode(coordinate)
        if (
            coordinate
            in (
                BucketedGreekCoordinate.MARKET_IV_VEGA,
                BucketedGreekCoordinate.MODEL_ARTIFACT,
            )
            and mode == BucketedGreekDifferenceMode.ONE_SIDED_UP
        ):
            raise ValidationError(
                f"{coordinate.value} does not support one_sided_up in v1; "
                "request central mode or extend VolModelRiskCalculator"
            )
        return mode

    @_past_fixings_unbumped
    def calculate_bucketed_greeks(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        request: Optional[BucketedGreeksRequest] = None,
    ) -> BucketedGreeksResult:
        request = request or BucketedGreeksRequest()
        coordinates = self._resolve_bucketed_coordinates(request)
        if (
            BucketedGreekCoordinate.FUTURES_DELTA in coordinates
            and request.futures_curve is None
        ):
            raise ValidationError("FUTURES_DELTA requires request.futures_curve")

        points: List[BucketedGreekPoint] = []
        result_metadata: dict = {}
        for coordinate in coordinates:
            mode = self._resolve_bucketed_difference_mode(coordinate, request)
            if coordinate == BucketedGreekCoordinate.RATE_KEYRATE:
                keyrate_points = rate_keyrate.calculate_points(
                    self, product, pricing_env, engine, request, mode
                )
                points.extend(keyrate_points)
                result_metadata["rate_keyrate_convention"] = (
                    request.rate_keyrate_convention.value
                )
                for pt in keyrate_points:
                    if pt.name == "rate_keyrate.parallel":
                        result_metadata.update(
                            {
                                "sum_of_buckets": pt.metadata["sum_of_buckets"],
                                "parallel": pt.reported,
                                "reconciles": pt.metadata["reconciles"],
                                "roles_inferred": pt.metadata.get(
                                    "roles_inferred"
                                ),
                            }
                        )
            elif coordinate == BucketedGreekCoordinate.FUTURES_DELTA:
                points.extend(
                    futures_delta.calculate_points(
                        self, product, pricing_env, engine, request, mode
                    )
                )
            elif coordinate == BucketedGreekCoordinate.CARRY_RHOQ:
                points.extend(
                    carry_rhoq.calculate_points(
                        self, product, pricing_env, engine, request, mode
                    )
                )
            elif coordinate == BucketedGreekCoordinate.VOL_TENOR_VEGA:
                points.extend(
                    vol_tenor_vega.calculate_points(
                        self, product, pricing_env, engine, request, mode
                    )
                )
            elif coordinate in (
                BucketedGreekCoordinate.MARKET_IV_VEGA,
                BucketedGreekCoordinate.MODEL_ARTIFACT,
            ):
                points.extend(
                    vol_model.calculate_points(
                        self, product, pricing_env, engine, request, coordinate, mode
                    )
                )
            else:
                raise ValidationError(
                    f"unsupported bucketed Greek coordinate: {coordinate}"
                )

        result_metadata["coordinates"] = tuple(
            coordinate.value for coordinate in coordinates
        )
        return BucketedGreeksResult(
            points=tuple(points),
            metadata=result_metadata,
        )

    def _ensure_base_price(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float],
    ) -> float:
        """Return base price, computing it if needed."""
        return bump_envs.ensure_base_price(product, pricing_env, engine, base_price)

    def _resolve_bump_engine(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
    ) -> BaseEngine:
        """Return the engine context used for numerical bump repricing."""
        return bump_envs.resolve_bump_engine(product, pricing_env, engine)

    def _calculate_sensitivity(
        self,
        base_price: float,
        price_up: float,
        price_down: Optional[float] = None,
        bump: float = 1.0,
        scale: float = 1.0,
        mode: str = "central",
    ) -> float:
        """Generic finite-difference sensitivity helper."""
        return bump_envs.calculate_sensitivity(
            base_price, price_up, price_down, bump=bump, scale=scale, mode=mode
        )

    def _get_delta_gamma(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float],
        memo: Optional[Dict[str, object]] = None,
    ) -> Tuple[float, float, float]:
        """Get base price, delta, and gamma via engine or bump method."""
        return numerical.get_delta_gamma(
            self, product, pricing_env, engine, base_price, memo=memo
        )

    def calculate_analytical_greeks(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        price: Optional[float] = None,
        greeks: Optional[Sequence[object]] = None,
    ) -> Dict[str, float]:
        """Closed-form BS greeks for European vanillas; see greeks.analytical.

        greeks=None returns the incumbent key set; an explicit list may add
        the higher-order closed forms and returns only the requested keys.
        The new time greeks (charm, color, vega_theta, gamma_theta) follow
        this calculator's BumpConfig.time_bump_mode resolved against the
        env (per trading day on a BUSINESS_DAYS env with a calendar) and
        accept ``_1d`` / ``_1td`` qualifiers; the base theta family stays
        per calendar day.
        """
        return analytical.calculate_analytical_greeks(
            product,
            pricing_env,
            price,
            greeks=greeks,
            time_bump_mode=getattr(self._bump_config, "time_bump_mode", "auto"),
        )

    @_past_fixings_unbumped
    def calculate_numerical_greeks(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        greeks: Optional[Sequence[object]] = None,
        theta_decomposition_mode: str = "estimate",
    ) -> Dict[str, float]:
        """
        Calculate Greeks using finite difference method (FDM).

        Uses central differences for better accuracy.
        Works for any product and engine combination.

        Bump sizes are configured via BumpConfig in EngineParams:
            - Delta/Gamma: Relative spot bump (default: 1%)
            - Vega: Absolute vol bump (default: 1 vol point)
            - Theta: Time bump in days (default: 1 day)
            - Rho: Absolute rate bump (default: 1bp), scaled to per 1% change
            - Dividend Rho: Absolute div yield bump (default: 1bp), scaled to per 1% change

        For delta and gamma, if greeks_mode is ENGINE or AUTO (with PDE engine),
        the engine's own calculate_greeks() method is used instead of bumping.

        Theta-family greeks (theta, r/q/convexity/gamma_theta, charm, color,
        vega_theta) accept clock qualifiers in the request: ``<name>_1d``
        advances one calendar day, ``<name>_1td`` one trading day on the
        pricing calendar; bare names keep the BumpConfig.time_bump_mode
        resolution.

        Args:
            product: The derivative product
            pricing_env: Pricing environment
            engine: Pricing engine to use
            base_price: Pre-calculated base price (optional)
            greeks: Requested greek names/enums (None = default set)
            theta_decomposition_mode: "estimate" (default; fast, from
                rho/dividend_rho, the incumbent behavior) or "exact"
                (zeroed-r/q repricing, 3 extra theta evaluations).

        Returns:
            Dictionary of Greeks for the requested set (or defaults if None).
        """
        if theta_decomposition_mode not in ("estimate", "exact"):
            raise ValidationError(
                "theta_decomposition_mode must be 'estimate' or 'exact', "
                f"got {theta_decomposition_mode!r}"
            )
        requests = registry.normalize_greeks(greeks)
        if requests is None:
            requests = {
                registry.GreekRequest(key=name, canonical=name)
                for name in registry.DEFAULT_SET
            }
        requested = {req.key for req in requests}

        if product.is_linear:
            base_price = self._ensure_base_price(product, pricing_env, engine, base_price)
            greeks_out = self._greeks_for_linear(product, base_price)
            for extra in sorted(requested):
                greeks_out.setdefault(extra, 0.0)
            return {key: greeks_out[key] for key in greeks_out if key in requested}

        is_mtm_fn = getattr(engine, "is_mtm_futures", None)
        if callable(is_mtm_fn) and is_mtm_fn(product):
            greeks_out = engine.mtm_futures_greeks(product, pricing_env)
            if base_price is not None:
                greeks_out["price"] = base_price
            for extra in sorted(requested):
                greeks_out.setdefault(extra, 0.0)
            return {key: greeks_out[key] for key in greeks_out if key in requested}

        bump_engine = self._resolve_bump_engine(product, pricing_env, engine)
        greeks_out: Dict[str, float] = {}
        if "price" in requested and base_price is not None:
            greeks_out["price"] = base_price

        # Per-request scenario memo (structural string keys, never floats):
        # the base delta/gamma and spot legs, the advanced-date price and
        # delta/gamma/vega per clock. Cross greeks share pricings through it.
        memo: Dict[str, object] = {}
        delta = None
        gamma = None
        if {"delta", "gamma", "delta_q", "vanna"} & requested:
            base_price, delta, gamma = self._get_delta_gamma(
                product, pricing_env, bump_engine, base_price, memo=memo
            )
            memo["delta_gamma:base"] = (base_price, delta, gamma)
        if delta is not None and "delta" in requested:
            greeks_out["delta"] = delta
        if gamma is not None and "gamma" in requested:
            greeks_out["gamma"] = gamma

        if base_price is None:
            base_price = self._ensure_base_price(
                product, pricing_env, bump_engine, base_price
            )
        if "price" in requested and "price" not in greeks_out:
            greeks_out["price"] = base_price

        # Other Greeks always use bump method
        if "vega" in requested:
            greeks_out["vega"] = self.calculate_numerical_vega(
                product,
                pricing_env,
                bump_engine,
                base_price=base_price,
                vol_bump=self._bump_config.vol_bump,
            )
        if "volga" in requested:
            greeks_out["volga"] = self.calculate_numerical_volga(
                product,
                pricing_env,
                bump_engine,
                base_price=base_price,
                vol_bump=self._bump_config.vol_bump,
            )
        if "vanna" in requested:
            greeks_out["vanna"] = self.calculate_numerical_vanna(
                product,
                pricing_env,
                bump_engine,
                base_price=base_price,
                vol_bump=self._bump_config.vol_bump,
            )
        if "delta_q" in requested:
            greeks_out["delta_q"] = self.calculate_numerical_delta_q(
                product,
                pricing_env,
                bump_engine,
                base_price=base_price,
                div_bump=self._bump_config.div_bump,
                base_delta=delta,
            )
        if "theta" in requested:
            greeks_out["theta"] = self._clock_theta(
                product, pricing_env, bump_engine, base_price, None, memo
            )
        if "rho" in requested:
            greeks_out["rho"] = self.calculate_numerical_rho(
                product,
                pricing_env,
                bump_engine,
                base_price=base_price,
                rate_bump=self._bump_config.rate_bump,
            )
        if "dividend_rho" in requested:
            greeks_out["dividend_rho"] = self.calculate_numerical_dividend_rho(
                product,
                pricing_env,
                bump_engine,
                base_price=base_price,
                div_bump=self._bump_config.div_bump,
            )
        if "speed" in requested:
            greeks_out["speed"] = self.calculate_numerical_speed(
                product,
                pricing_env,
                bump_engine,
                base_price=base_price,
                bump=self._bump_config.spot_bump,
                spot_prices=memo.get("spot_prices:base"),
            )
        if "zomma" in requested:
            greeks_out["zomma"] = self.calculate_numerical_zomma(
                product,
                pricing_env,
                bump_engine,
                base_price=base_price,
                vol_bump=self._bump_config.vol_bump,
            )
        if "dividend_volga" in requested:
            greeks_out["dividend_volga"] = self.calculate_numerical_dividend_volga(
                product,
                pricing_env,
                bump_engine,
                base_price=base_price,
                div_bump=self._bump_config.div_bump,
            )

        # Theta components for BARE names: estimate (incumbent default) from
        # existing Greeks, or exact zeroed-r/q repricing when opted in.
        if {"convexity_theta", "r_theta", "q_theta"} & requested:
            if theta_decomposition_mode == "exact":
                theta_components = self._calculate_numerical_theta_components(
                    product,
                    pricing_env,
                    bump_engine,
                    base_price=base_price,
                    theta=greeks_out.get("theta"),
                )
                for key, value in theta_components.items():
                    if key in requested:
                        greeks_out[key] = value
            else:
                if "theta" not in greeks_out:
                    greeks_out["theta"] = self._clock_theta(
                        product, pricing_env, bump_engine, base_price, None, memo
                    )
                if "rho" not in greeks_out:
                    greeks_out["rho"] = self.calculate_numerical_rho(
                        product,
                        pricing_env,
                        bump_engine,
                        base_price=base_price,
                        rate_bump=self._bump_config.rate_bump,
                    )
                if "dividend_rho" not in greeks_out:
                    greeks_out["dividend_rho"] = self.calculate_numerical_dividend_rho(
                        product,
                        pricing_env,
                        bump_engine,
                        base_price=base_price,
                        div_bump=self._bump_config.div_bump,
                    )
                T = product.get_maturity(pricing_env)
                if is_zero(T):
                    theta_components = {
                        "convexity_theta": 0.0,
                        "r_theta": 0.0,
                        "q_theta": 0.0,
                    }
                else:
                    r = pricing_env.get_rate(T)
                    q = pricing_env.get_div_yield(T)
                    theta_components = self.estimate_theta_components(
                        theta=greeks_out["theta"],
                        rho=greeks_out["rho"],
                        dividend_rho=greeks_out["dividend_rho"],
                        r=r,
                        q=q,
                        T=T,
                    )
                for key, value in theta_components.items():
                    if key in requested:
                        greeks_out[key] = value

        # Time-family block: bare charm/color/vega_theta/gamma_theta plus
        # every clock-qualified (_1d/_1td) request. Scenarios and inner
        # delta/gamma/vega evaluations are shared through a per-call memo.
        time_requests = sorted(
            (
                req
                for req in requests
                if req.clock is not None
                or req.canonical
                in ("charm", "color", "vega_theta", "gamma_theta")
                or req.canonical in theta_decomposition.EQUATION_THETA_NAMES
            ),
            key=lambda req: req.key,
        )
        if time_requests:
            for req in time_requests:
                greeks_out[req.key] = self._time_family_value(
                    product,
                    pricing_env,
                    bump_engine,
                    base_price,
                    req,
                    greeks_out,
                    memo,
                    theta_decomposition_mode,
                )

        return {key: greeks_out[key] for key in greeks_out if key in requested}

    def _time_family_value(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float],
        req: "registry.GreekRequest",
        greeks_out: Dict[str, float],
        memo: Dict[str, object],
        theta_decomposition_mode: str,
    ) -> float:
        """One time-family greek under one clock (bare, _1d, or _1td)."""
        canonical, clock = req.canonical, req.clock
        if canonical == "theta":
            return self._clock_theta(
                product, pricing_env, engine, base_price, clock, memo
            )
        if canonical in ("convexity_theta", "r_theta", "q_theta"):
            components = self._clock_theta_components(
                product,
                pricing_env,
                engine,
                base_price,
                clock,
                memo,
                greeks_out,
                theta_decomposition_mode,
            )
            return components[canonical]
        if canonical in theta_decomposition.EQUATION_THETA_NAMES:
            return self._clock_equation_theta(
                product, pricing_env, engine, base_price, clock, memo
            )[canonical]
        if canonical == "charm":
            return numerical.numerical_charm(
                self, product, pricing_env, engine,
                base_price=base_price, clock=clock, memo=memo,
            )
        if canonical == "color":
            return numerical.numerical_color(
                self, product, pricing_env, engine,
                base_price=base_price, clock=clock, memo=memo,
            )
        if canonical == "vega_theta":
            return numerical.numerical_vega_theta(
                self, product, pricing_env, engine,
                base_price=base_price, clock=clock, memo=memo,
                base_vega=greeks_out.get("vega"),
            )
        if canonical == "gamma_theta":
            return numerical.numerical_gamma_theta(
                self, product, pricing_env, engine,
                base_price=base_price, gamma=greeks_out.get("gamma"),
                clock=clock, memo=memo,
            )
        raise ValidationError(
            f"Greek {canonical!r} does not belong to the time family"
        )

    def _clock_theta(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float],
        clock: Optional[str],
        memo: Dict[str, object],
    ) -> float:
        key = f"theta:{clock or 'bare'}"
        if key not in memo:
            scenario = numerical.time_scenario(
                self, product, pricing_env, clock, memo
            )
            memo[key] = numerical.numerical_theta_from_scenario(
                self, product, pricing_env, engine, base_price,
                scenario, clock, memo,
            )
        return memo[key]

    def _clock_equation_theta(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float],
        clock: Optional[str],
        memo: Dict[str, object],
    ) -> Dict[str, float]:
        """The equation view of theta under one clock (bare, _1d or _1td).

        Uses only what the request already measures -- the base price, delta and
        gamma, and this clock's theta, all shared through ``memo`` -- plus curve
        reads on the two environments of the theta step, so it adds no pricing.
        A zero scenario (non-advancing or maturity-crossing step) zeroes the view.
        """
        key = f"equation_theta:{clock or 'bare'}"
        if key in memo:
            return memo[key]
        scenario = numerical.time_scenario(self, product, pricing_env, clock, memo)
        if scenario["zero"]:
            memo[key] = {name: 0.0 for name in theta_decomposition.EQUATION_THETA_NAMES}
            return memo[key]
        theta = self._clock_theta(product, pricing_env, engine, base_price, clock, memo)
        if "delta_gamma:base" not in memo:
            memo["delta_gamma:base"] = self._get_delta_gamma(
                product, pricing_env, engine, base_price, memo=memo
            )
        price, delta, gamma = memo["delta_gamma:base"]
        has_events = bool(product.theta_step_events(
            pricing_env, scenario["time_bump"], scenario["bumped_date"]
        ))
        memo[key] = theta_decomposition.equation_theta_components(
            theta=theta,
            price=price,
            delta=delta,
            gamma=gamma,
            spot=pricing_env.spot,
            coeffs=theta_decomposition.theta_step_coefficients(
                product, pricing_env, scenario, engine
            ),
            has_events=has_events,
        )
        return memo[key]

    def _clock_theta_components(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float],
        clock: Optional[str],
        memo: Dict[str, object],
        greeks_out: Dict[str, float],
        theta_decomposition_mode: str,
    ) -> Dict[str, float]:
        """Clock-qualified theta components.

        Estimate mode scales the annualized carry decay by the step's year
        fraction under the environment's own day count (1 calendar day on an
        ACT/365-style env is 1/365 — the incumbent per-day scaling; a
        Fri->Mon 1TD step is 3/365 there, but 1/244 on a BUSINESS_DAYS env,
        where a Fri->Sat 1D step correctly carries zero). Exact mode
        reprices with zeroed r/q through the same clock advance.
        """
        key = f"components:{clock or 'bare'}:{theta_decomposition_mode}"
        if key in memo:
            return memo[key]
        if theta_decomposition_mode == "exact":
            time_bump_days, time_bump_mode = numerical.clock_advance_args(
                self, clock
            )
            components = theta_decomposition.exact_theta_components(
                self,
                product,
                pricing_env,
                engine,
                base_price=base_price,
                time_bump_days=time_bump_days,
                time_bump_mode=time_bump_mode,
                theta=self._clock_theta(
                    product, pricing_env, engine, base_price, clock, memo
                ),
            )
            memo[key] = {
                f"{name}": components[name]
                for name in ("convexity_theta", "r_theta", "q_theta")
            }
            return memo[key]

        theta_value = self._clock_theta(
            product, pricing_env, engine, base_price, clock, memo
        )
        T = product.get_maturity(pricing_env)
        scenario = numerical.time_scenario(
            self, product, pricing_env, clock, memo
        )
        if T <= 0.0 or scenario["zero"]:
            # A zero scenario (non-advancing step or maturity-crossing step)
            # zeroes theta, so its carry components must be zero too —
            # otherwise r/q_theta would report carry the repriced theta does
            # not contain. (An emptied schedule is no longer zero: it is
            # monitoring_ended and priced, spec 2026-10-07 R3.)
            memo[key] = {
                "convexity_theta": 0.0,
                "r_theta": 0.0,
                "q_theta": 0.0,
            }
            return memo[key]
        if "rho:base" not in memo:
            memo["rho:base"] = greeks_out.get(
                "rho"
            ) if "rho" in greeks_out else self.calculate_numerical_rho(
                product,
                pricing_env,
                engine,
                base_price=base_price,
                rate_bump=self._bump_config.rate_bump,
            )
        if "dividend_rho:base" not in memo:
            memo["dividend_rho:base"] = greeks_out.get(
                "dividend_rho"
            ) if "dividend_rho" in greeks_out else self.calculate_numerical_dividend_rho(
                product,
                pricing_env,
                engine,
                base_price=base_price,
                div_bump=self._bump_config.div_bump,
            )
        scenario = numerical.time_scenario(
            self, product, pricing_env, clock, memo
        )
        step_year_fraction = scenario["time_bump"]
        r = pricing_env.get_rate(T)
        q = pricing_env.get_div_yield(T)
        annual_r_theta = -r / T * (memo["rho:base"] / 0.01)
        annual_q_theta = -q / T * (memo["dividend_rho:base"] / 0.01)
        r_theta = annual_r_theta * step_year_fraction
        q_theta = annual_q_theta * step_year_fraction
        memo[key] = {
            "convexity_theta": theta_value - r_theta - q_theta,
            "r_theta": r_theta,
            "q_theta": q_theta,
        }
        return memo[key]

    @_past_fixings_unbumped
    def calculate_numerical_delta(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        spot_prices: Optional[Tuple[float, float]] = None,
        bump: Optional[float] = None,
    ) -> float:
        """Numerical delta using central spot bump."""
        return numerical.numerical_delta(
            self,
            product,
            pricing_env,
            engine,
            base_price=base_price,
            spot_prices=spot_prices,
            bump=bump,
        )

    @_past_fixings_unbumped
    def calculate_numerical_gamma(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        spot_prices: Optional[Tuple[float, float]] = None,
        bump: Optional[float] = None,
    ) -> float:
        """Numerical gamma using central spot bump."""
        return numerical.numerical_gamma(
            self,
            product,
            pricing_env,
            engine,
            base_price=base_price,
            spot_prices=spot_prices,
            bump=bump,
        )

    @_past_fixings_unbumped
    def calculate_numerical_vega(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        vol_bump: Optional[float] = None,
    ) -> float:
        """Numerical vega from a vol bump."""
        return numerical.numerical_vega(
            self, product, pricing_env, engine,
            base_price=base_price, vol_bump=vol_bump,
        )

    @_past_fixings_unbumped
    def calculate_numerical_volga(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        vol_bump: Optional[float] = None,
    ) -> float:
        """Numerical volga (second derivative wrt vol) using vol bumps."""
        return numerical.numerical_volga(
            self, product, pricing_env, engine,
            base_price=base_price, vol_bump=vol_bump,
        )

    @_past_fixings_unbumped
    def calculate_numerical_vanna(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        vol_bump: Optional[float] = None,
    ) -> float:
        """Numerical vanna (cross derivative wrt spot and vol)."""
        return numerical.numerical_vanna(
            self, product, pricing_env, engine,
            base_price=base_price, vol_bump=vol_bump,
        )

    @_past_fixings_unbumped
    def calculate_numerical_theta(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        time_bump_days: Optional[int] = None,
        time_bump_mode: Optional[str] = None,
    ) -> float:
        """
        Numerical theta via time bump with observation schedule handling.

        Theta date advancement is controlled by BumpConfig.time_bump_mode:
        "calendar_days" preserves legacy calendar-date bumps, "business_days"
        advances by valid pricing-calendar business days, and "auto" uses
        business days for BUSINESS_DAYS pricing environments with a calendar.
        """
        return numerical.numerical_theta(
            self,
            product,
            pricing_env,
            engine,
            base_price=base_price,
            time_bump_days=time_bump_days,
            time_bump_mode=time_bump_mode,
        )

    def _advance_theta_bump(
        self,
        pricing_env: PricingEnvironment,
        time_bump_days: int,
        time_bump_mode: str,
    ) -> Tuple[datetime, float, str]:
        """Advance the theta valuation date and return date, year fraction, mode."""
        return bump_envs.advance_theta_bump(
            pricing_env, time_bump_days, time_bump_mode
        )

    @staticmethod
    def _resolve_theta_bump_mode(
        pricing_env: PricingEnvironment, time_bump_mode: str
    ) -> str:
        """Resolve auto theta mode against the pricing environment."""
        return bump_envs.resolve_theta_bump_mode(pricing_env, time_bump_mode)

    @_past_fixings_unbumped
    def calculate_numerical_rho(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        rate_bump: Optional[float] = None,
    ) -> float:
        """Numerical rho from a rate bump (per 1% rate change)."""
        return numerical.numerical_rho(
            self, product, pricing_env, engine,
            base_price=base_price, rate_bump=rate_bump,
        )

    @_past_fixings_unbumped
    def calculate_numerical_dividend_rho(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        div_bump: Optional[float] = None,
    ) -> float:
        """Numerical dividend_rho (dV/dq, per 1% div_yield change)."""
        return numerical.numerical_dividend_rho(
            self, product, pricing_env, engine,
            base_price=base_price, div_bump=div_bump,
        )

    @_past_fixings_unbumped
    def calculate_numerical_delta_q(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        div_bump: Optional[float] = None,
        base_delta: Optional[float] = None,
    ) -> float:
        """Numerical dDelta/dq via dividend yield bumps."""
        return numerical.numerical_delta_q(
            self, product, pricing_env, engine,
            base_price=base_price, div_bump=div_bump, base_delta=base_delta,
        )

    @_past_fixings_unbumped
    def calculate_numerical_charm(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        clock: Optional[str] = None,
    ) -> float:
        """Numerical charm (dDelta/dt) per clock step (None/'1d'/'1td')."""
        return numerical.numerical_charm(
            self, product, pricing_env, engine,
            base_price=base_price, clock=clock,
        )

    @_past_fixings_unbumped
    def calculate_numerical_color(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        clock: Optional[str] = None,
    ) -> float:
        """Numerical color (dGamma/dt) per clock step (None/'1d'/'1td')."""
        return numerical.numerical_color(
            self, product, pricing_env, engine,
            base_price=base_price, clock=clock,
        )

    @_past_fixings_unbumped
    def calculate_numerical_vega_theta(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        clock: Optional[str] = None,
    ) -> float:
        """Numerical vega decay (dVega/dt, veta) per clock step."""
        return numerical.numerical_vega_theta(
            self, product, pricing_env, engine,
            base_price=base_price, clock=clock,
        )

    @_past_fixings_unbumped
    def calculate_gamma_theta(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        gamma: Optional[float] = None,
        clock: Optional[str] = None,
    ) -> float:
        """Gamma bleed -1/2 sigma^2 S^2 Gamma per day via the PDE identity."""
        return numerical.numerical_gamma_theta(
            self, product, pricing_env, engine,
            base_price=base_price, gamma=gamma, clock=clock,
        )

    @_past_fixings_unbumped
    def calculate_numerical_speed(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        bump: Optional[float] = None,
        spot_prices: Optional[Tuple[float, float]] = None,
    ) -> float:
        """Numerical speed (d3V/dS3) via a 4-point spot stencil.

        ``spot_prices`` are the V(S(1±bump)) legs if already priced (the
        same legs delta/gamma use); the stencil then adds only V(S(1±2bump)).
        """
        return numerical.numerical_speed(
            self, product, pricing_env, engine,
            base_price=base_price, bump=bump, spot_prices=spot_prices,
        )

    @_past_fixings_unbumped
    def calculate_numerical_zomma(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        vol_bump: Optional[float] = None,
    ) -> float:
        """Numerical zomma (dGamma/dsigma) via gamma at vol-bumped envs."""
        return numerical.numerical_zomma(
            self, product, pricing_env, engine,
            base_price=base_price, vol_bump=vol_bump,
        )

    @_past_fixings_unbumped
    def calculate_numerical_dividend_volga(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        div_bump: Optional[float] = None,
    ) -> float:
        """Numerical dividend volga (d2V/dq2) via central div-yield bumps."""
        return numerical.numerical_dividend_volga(
            self, product, pricing_env, engine,
            base_price=base_price, div_bump=div_bump,
        )

    @_past_fixings_unbumped
    def calculate_futures_delta_buckets(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        futures_curve,
        *,
        mode=None,
        price_bump: float = 1.0,
    ) -> List[Dict[str, object]]:
        """Futures-tenor bucket deltas; see bucketed_coordinates.futures_delta."""
        return futures_delta.calculate_futures_delta_buckets(
            self,
            product,
            pricing_env,
            engine,
            futures_curve,
            mode=mode,
            price_bump=price_bump,
        )

    @_past_fixings_unbumped
    def calculate_futures_rhoq_buckets(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        futures_curve,
        *,
        mode=None,
        div_bump: Optional[float] = None,
        bump_shape: BucketedBumpShape = BucketedBumpShape.PILLAR,
    ) -> List[Dict[str, object]]:
        """Bucketed rhoq per futures tenor; see bucketed_coordinates.carry_rhoq."""
        return carry_rhoq.calculate_futures_rhoq_buckets(
            self,
            product,
            pricing_env,
            engine,
            futures_curve,
            mode=mode,
            div_bump=div_bump,
            bump_shape=bump_shape,
        )

    def estimate_theta_components(
        self,
        theta: float,
        rho: float,
        dividend_rho: float,
        r: float,
        q: float,
        T: float,
        rate_bump: float = 0.01,
        dividend_bump: float = 0.01,
    ) -> Dict[str, float]:
        """Fast theta component estimate; see greeks.theta_decomposition."""
        return theta_decomposition.estimate_theta_components(
            theta,
            rho,
            dividend_rho,
            r,
            q,
            T,
            rate_bump=rate_bump,
            dividend_bump=dividend_bump,
        )

    def _calculate_numerical_theta_components(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        base_price: Optional[float] = None,
        time_bump_days: Optional[int] = None,
        time_bump_mode: Optional[str] = None,
        theta: Optional[float] = None,
    ) -> Dict[str, float]:
        """Exact zeroed-r/q theta decomposition; see greeks.theta_decomposition."""
        return theta_decomposition.exact_theta_components(
            self,
            product,
            pricing_env,
            engine,
            base_price=base_price,
            time_bump_days=time_bump_days,
            time_bump_mode=time_bump_mode,
            theta=theta,
        )

    def _spot_bumped_prices(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        engine: BaseEngine,
        bump: float,
        base_price: Optional[float] = None,
        reuse: Optional[Tuple[float, float]] = None,
    ) -> Tuple[float, float, float]:
        """
        Compute base, up, and down spot bump prices, optionally reusing bumps.
        """
        return bump_envs.spot_bumped_prices(
            product,
            pricing_env,
            engine,
            bump,
            base_price=base_price,
            reuse=reuse,
        )

    def _bump_unit_vol(
        self,
        pricing_env: PricingEnvironment,
        strike: float,
        time_to_maturity: float,
    ) -> float:
        return bump_envs.bump_unit_vol(pricing_env, strike, time_to_maturity)

    def _build_vol_bumped_env(
        self,
        pricing_env: PricingEnvironment,
        product: BaseEquityProduct,
        current_vol: float,
        vol_bump: float,
        *,
        direction: float,
    ) -> PricingEnvironment:
        return bump_envs.build_vol_bumped_env(
            pricing_env, product, current_vol, vol_bump, direction=direction
        )

    def _build_div_bumped_env(
        self,
        pricing_env: PricingEnvironment,
        product: BaseEquityProduct,
        current_div: float,
        div_bump: float,
        *,
        direction: float,
    ) -> PricingEnvironment:
        return bump_envs.build_div_bumped_env(
            pricing_env, product, current_div, div_bump, direction=direction
        )

    def _build_rate_bumped_env(
        self,
        pricing_env: PricingEnvironment,
        rate_bump: float,
        *,
        direction: float,
    ) -> PricingEnvironment:
        return bump_envs.build_rate_bumped_env(
            pricing_env, rate_bump, direction=direction
        )

    def _greeks_for_linear(
        self, product: BaseEquityProduct, price: float
    ) -> Dict[str, float]:
        """Greeks for linear (delta-one) products; see greeks.numerical."""
        return numerical.linear_greeks(product, price)

    def _greeks_at_expiry(
        self, product: EuropeanVanillaOption, spot: float
    ) -> Dict[str, float]:
        """Greeks at expiry; see greeks.analytical.greeks_at_expiry."""
        return analytical.greeks_at_expiry(product, spot)

    def compare_greeks(
        self, analytical: Dict[str, float], numerical: Dict[str, float]
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare analytical and numerical Greeks.

        Args:
            analytical: Analytical Greeks
            numerical: Numerical Greeks

        Returns:
            Dictionary with 'analytical', 'numerical', and 'difference' sub-dictionaries
        """
        difference = {}
        for key in analytical:
            if key in numerical:
                diff = analytical[key] - numerical[key]
                rel_diff = diff / analytical[key] if abs(analytical[key]) > 1e-10 else 0
                difference[key] = {"absolute": diff, "relative": rel_diff}

        return {
            "analytical": analytical,
            "numerical": numerical,
            "difference": difference,
        }
