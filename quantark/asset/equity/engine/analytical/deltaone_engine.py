"""
Analytical pricing engine for delta one products.
"""

import math
from typing import Dict, Optional
from quantark.asset.equity.engine.base_engine import BaseEngine
from quantark.asset.equity.product.base_equity_product import BaseEquityProduct
from quantark.asset.equity.product.deltaone import BaseDeltaOneProduct, SpotInstrument, Futures
from quantark.asset.equity.param import EngineParams
from quantark.param import CarryInput
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import FuturesCarryRiskMode
from quantark.util.enum.deltaone_enums import DeltaOneType
from quantark.util.enum.engine_enums import EngineType
from quantark.util.exceptions import ValidationError, PricingError
from quantark.util.numerical import is_zero


class DeltaOneEngine(BaseEngine):
    """
    Analytical pricing engine for delta one products.
    
    This engine prices stocks, indices, ETFs, and futures contracts using
    forward pricing formulas with cost-of-carry. For futures, it supports
    both theoretical pricing (with basis) and mark-to-market pricing based
    on observed market prices.
    
    Pricing Methods:
        - SpotInstrument: Current spot value S(t)
        - Futures: Per-contract theoretical forward with basis (M * [S*exp((r-q)*T) + basis*exp(-lam*T)])
          or mark-to-market (M * market_price) when ``use_market_price=True``

    Greeks (per-contract, standard EquityGreek units):
        - Futures (THEORETICAL_CARRY): delta = M*exp((r-q)*T), gamma = 0, vega = 0,
          rho = +0.01*M*S*T*exp((r-q)*T), dividend_rho = -0.01*M*S*T*exp((r-q)*T),
          daily theta = convexity_theta + r_theta + q_theta (dividend-input market; on a
          carry-input market a rate bump holds the forward: rho = 0, r_theta = 0,
          convexity_theta = theta - q_theta, the other Greeks unchanged)
        - Futures (MTM IMPLIED_FUTURES_CARRY): delta = M, dividend_rho = -0.01*M*T*F_mkt, rest 0
        - Futures (MTM MARKET_PRICE): delta = M, rest 0

    Attributes:
        engine_type: EngineType.ANALYTICAL
        use_market_price: If True, use mark-to-market for futures when available
        carry_risk_mode: FuturesCarryRiskMode governing carry Greeks
    """
    
    engine_type = EngineType.ANALYTICAL
    # params-only engine: instance state == construction arguments (patch spec 2026-09-03 §7)
    MODEL_FINGERPRINT_ATTRS = ('params', 'use_market_price', 'carry_risk_mode')

    def __init__(
        self,
        params: Optional[EngineParams] = None,
        use_market_price: bool = False,
        carry_risk_mode: Optional[FuturesCarryRiskMode] = None,
    ):
        """
        Initialize delta one engine.

        Args:
            params: Engine configuration parameters
            use_market_price: If True, use mark-to-market prices for futures when available
            carry_risk_mode: Carry-risk convention for futures Greeks. Defaults to
                ``IMPLIED_FUTURES_CARRY`` when ``use_market_price=True`` and
                ``THEORETICAL_CARRY`` when ``use_market_price=False``.
        """
        super().__init__(params)
        if carry_risk_mode is not None and not isinstance(
            carry_risk_mode, FuturesCarryRiskMode
        ):
            raise ValidationError(
                "carry_risk_mode must be a FuturesCarryRiskMode or None, "
                f"got {type(carry_risk_mode).__name__}"
            )
        if carry_risk_mode is None:
            resolved_mode = (
                FuturesCarryRiskMode.IMPLIED_FUTURES_CARRY
                if use_market_price
                else FuturesCarryRiskMode.THEORETICAL_CARRY
            )
        else:
            if (
                use_market_price
                and carry_risk_mode is FuturesCarryRiskMode.THEORETICAL_CARRY
            ):
                raise ValidationError(
                    "carry_risk_mode=THEORETICAL_CARRY conflicts with use_market_price=True"
                )
            if not use_market_price and carry_risk_mode in (
                FuturesCarryRiskMode.MARKET_PRICE,
                FuturesCarryRiskMode.IMPLIED_FUTURES_CARRY,
            ):
                raise ValidationError(
                    f"carry_risk_mode={carry_risk_mode.value} requires use_market_price=True"
                )
            resolved_mode = carry_risk_mode

        self.use_market_price = use_market_price
        self.carry_risk_mode = resolved_mode

    def is_mtm_futures(self, product: BaseEquityProduct) -> bool:
        """True when ``product`` is a Futures contract priced at its exogenous market_price."""
        return (
            isinstance(product, Futures)
            and self.use_market_price
            and product.market_price is not None
        )
    
    def price(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment
    ) -> float:
        """
        Calculate the price of a delta one product.
        
        For spot instruments, returns current spot value.
        For futures, returns either theoretical price or mark-to-market based on settings.
        
        Args:
            product: Delta one product to price
            pricing_env: Pricing environment with market data
        
        Returns:
            Product price
        
        Raises:
            PricingError: If product is not a delta one product
        """
        if not isinstance(product, BaseDeltaOneProduct):
            raise PricingError(
                f"DeltaOneEngine only supports BaseDeltaOneProduct, "
                f"got {type(product).__name__}"
            )
        
        # Handle SpotInstrument
        if isinstance(product, SpotInstrument):
            return self._price_spot_instrument(product, pricing_env)
        
        # Handle Futures
        elif isinstance(product, Futures):
            return self._price_futures(product, pricing_env)
        
        else:
            raise PricingError(f"Unknown delta one product type: {type(product).__name__}")
    
    def _price_spot_instrument(
        self,
        product: SpotInstrument,
        pricing_env: PricingEnvironment
    ) -> float:
        """
        Price a spot instrument (stock, index, ETF).
        
        For immediate valuation, returns current spot price.
        For forward valuation, uses cost-of-carry model.
        
        Args:
            product: Spot instrument
            pricing_env: Pricing environment
        
        Returns:
            Spot instrument price
        """
        # For spot instruments, price equals current spot
        return pricing_env.spot
    
    def _price_futures(
        self,
        product: Futures,
        pricing_env: PricingEnvironment
    ) -> float:
        """
        Calculate the per-contract value of a futures contract.

        If ``use_market_price`` is True and ``product.market_price`` is set,
        returns ``market_price * multiplier``; otherwise returns the theoretical
        cost-of-carry forward price (with basis) times ``multiplier``.

        Args:
            product: Futures contract
            pricing_env: Pricing environment

        Returns:
            Per-contract futures value (including ``product.multiplier``)
        """
        if self.is_mtm_futures(product):
            return product.get_mark_to_market_price()

        T = product.get_maturity(pricing_env)
        S = pricing_env.spot
        if is_zero(T):
            return product.get_theoretical_price(S, 0.0, 0.0, 0.0)
        r = pricing_env.get_rate(T)
        q = pricing_env.get_div_yield(T)

        return product.get_theoretical_price(S, r, q, T)

    def mtm_futures_greeks(
        self,
        product: Futures,
        pricing_env: PricingEnvironment,
    ) -> Dict[str, float]:
        """Per-contract Greeks for an active mark-to-market Futures contract.

        Shared by ``DeltaOneEngine.calculate_greeks``, ``GreeksCalculator``,
        ``EquityPosition.get_trade_risk``, and ``quantark.execution.greeks`` so
        MTM futures never return zero delta from bumping an exogenous
        ``market_price``.
        """
        if not self.is_mtm_futures(product):
            raise ValidationError(
                "mtm_futures_greeks requires an active mark-to-market Futures "
                "(use_market_price=True and product.market_price is not None)"
            )
        T = product.get_maturity(pricing_env)
        M = product.multiplier
        F_mkt = product.market_price
        if (
            self.carry_risk_mode is FuturesCarryRiskMode.IMPLIED_FUTURES_CARRY
            and not is_zero(T)
        ):
            div_rho = -0.01 * M * T * F_mkt
        else:
            div_rho = 0.0
        return {
            "price": M * F_mkt,
            "delta": M,
            "gamma": 0.0,
            "vega": 0.0,
            "theta": 0.0,
            "convexity_theta": 0.0,
            "r_theta": 0.0,
            "q_theta": 0.0,
            "rho": 0.0,
            "dividend_rho": div_rho,
        }

    def calculate_greeks(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment
    ) -> Dict[str, float]:
        """
        Calculate per-contract analytical Greeks for delta one products.

        For Futures, returns the 10-key BASE_ORDER dictionary in standard
        EquityGreek units scaled by ``product.multiplier`` (cost-of-carry
        derivatives under ``THEORETICAL_CARRY``, or ``carry_risk_mode`` MTM
        Greeks when ``use_market_price=True`` and ``market_price`` is set).

        Args:
            product: Delta one product
            pricing_env: Pricing environment

        Returns:
            Dictionary of Greeks
        """
        if not isinstance(product, BaseDeltaOneProduct):
            raise PricingError(
                f"DeltaOneEngine only supports BaseDeltaOneProduct, "
                f"got {type(product).__name__}"
            )

        if self.is_mtm_futures(product):
            return self.mtm_futures_greeks(product, pricing_env)

        base_price = self.price(product, pricing_env)
        greeks = {"price": base_price}

        S = pricing_env.spot
        T = product.get_maturity(pricing_env)
        if is_zero(T):
            r, q = 0.0, 0.0
        else:
            r = pricing_env.get_rate(T)
            q = pricing_env.get_div_yield(T)

        if isinstance(product, SpotInstrument):
            greeks.update(self._calculate_spot_greeks(product, pricing_env, S, T, r, q))
        elif isinstance(product, Futures):
            greeks.update(self._calculate_futures_greeks(product, pricing_env, S, T, r, q))

        return greeks
    
    def _calculate_spot_greeks(
        self,
        product: SpotInstrument,
        pricing_env: PricingEnvironment,
        S: float,
        T: float,
        r: float,
        q: float
    ) -> Dict[str, float]:
        """
        Calculate analytical Greeks for spot instruments.
        
        Args:
            product: Spot instrument
            pricing_env: Pricing environment
            S: Spot price
            T: Time to maturity (very large for perpetual)
            r: Risk-free rate
            q: Dividend yield
        
        Returns:
            Dictionary of Greeks
        """
        greeks = {}
        
        # Delta: 1.0 for spot holdings
        greeks["delta"] = 1.0
        
        # Gamma: 0 for linear payoff
        greeks["gamma"] = 0.0
        
        # Vega: 0 (no volatility exposure)
        greeks["vega"] = 0.0
        
        # Theta: carry costs (r - q) * S
        # For spot holdings, theta represents the drift from carry
        greeks["theta"] = (r - q) * S
        
        # Rho: S (value increases linearly with rate for forward positions)
        # For spot, rho is approximately S * T, but T is very large
        # Use a normalized value
        greeks["rho"] = S * min(T, 1.0)
        
        return greeks
    
    def _calculate_futures_greeks(
        self,
        product: Futures,
        pricing_env: PricingEnvironment,
        S: float,
        T: float,
        r: float,
        q: float
    ) -> Dict[str, float]:
        """
        Calculate per-contract analytical Greeks for futures contracts in
        standard EquityGreek units (BASE_ORDER keys minus ``price``).

        Args:
            product: Futures contract
            pricing_env: Pricing environment
            S: Spot price
            T: Time to maturity
            r: Risk-free rate
            q: Dividend yield

        Returns:
            Dictionary of Greeks scaled by ``product.multiplier``
        """
        if self.is_mtm_futures(product):
            mtm = self.mtm_futures_greeks(product, pricing_env)
            return {k: v for k, v in mtm.items() if k != "price"}

        M = product.multiplier
        if is_zero(T):
            return {
                "delta": M,
                "gamma": 0.0,
                "vega": 0.0,
                "theta": 0.0,
                "convexity_theta": 0.0,
                "r_theta": 0.0,
                "q_theta": 0.0,
                "rho": 0.0,
                "dividend_rho": 0.0,
            }

        E = math.exp((r - q) * T)
        b = product.basis
        lam = product.basis_decay_rate
        r_theta = -M * r * S * E / 365.0
        q_theta = M * q * S * E / 365.0
        convexity_theta = M * b * lam * math.exp(-lam * T) / 365.0
        theta = convexity_theta + r_theta + q_theta
        rho = 0.01 * M * S * T * E

        if self._rate_bump_holds_forward(pricing_env):
            # Carry-input market (0.19.0 move 2 / owner ruling 10): a rate bump
            # holds the stored carry B(T) = (r - q) T, so neither S*exp(B(T))
            # nor the basis term moves with r -> rho = 0. Theta keeps its total;
            # its split follows GreeksCalculator.estimate_theta_components with
            # that rho (r_theta = 0, convexity_theta = theta - r_theta - q_theta).
            rho = 0.0
            r_theta = 0.0
            convexity_theta = theta - r_theta - q_theta

        return {
            "delta": M * E,
            "gamma": 0.0,
            "vega": 0.0,
            "theta": theta,
            "convexity_theta": convexity_theta,
            "r_theta": r_theta,
            "q_theta": q_theta,
            "rho": rho,
            "dividend_rho": -0.01 * M * S * T * E,
        }

    def equation_theta_components(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
    ) -> Dict[str, float]:
        """The equation view of a delta-one product's daily theta (per contract, /365).

        A theoretical futures position is margined and carries no premium to fund, so
        its pricing equation has no discounting term::

            funding_theta  = -r S Delta / 365      dividend_theta = q S Delta / 365
            carry_theta    = -(r - q) S Delta / 365  (== funding + dividend)
            diffusion_theta = discount_theta = event_theta = 0
            theta_residual = theta - funding - dividend   (the basis decay)

        The terms do not depend on how a rate bump treats the forward, so a carry-input
        market reports the same values. Mark-to-market futures, spot instruments (whose
        engine theta is an annual forward-drift figure, not a claim's decay) and expired
        contracts report 0.0 for every term; a product that is not delta-one raises
        ``PricingError`` as ``calculate_greeks`` does. ``calculate_greeks`` is unchanged.
        """
        from quantark.asset.equity.riskmeasures.greeks.theta_decomposition import EQUATION_THETA_NAMES

        if not isinstance(product, BaseDeltaOneProduct):
            raise PricingError(
                f"DeltaOneEngine only supports BaseDeltaOneProduct, "
                f"got {type(product).__name__}"
            )
        out = {name: 0.0 for name in EQUATION_THETA_NAMES}
        if not isinstance(product, Futures) or self.is_mtm_futures(product):
            return out
        T = product.get_maturity(pricing_env)
        if is_zero(T):
            return out
        greeks = self.calculate_greeks(product, pricing_env)
        r = float(pricing_env.get_rate(T))
        q = float(pricing_env.get_div_yield(T))
        s_delta = pricing_env.spot * greeks["delta"]
        funding = -r * s_delta / 365.0
        dividend = q * s_delta / 365.0
        out["funding_theta"] = funding
        out["dividend_theta"] = dividend
        out["carry_theta"] = -(r - q) * s_delta / 365.0
        out["theta_residual"] = greeks["theta"] - funding - dividend
        return out

    @staticmethod
    def _rate_bump_holds_forward(pricing_env: PricingEnvironment) -> bool:
        """True when the environment's carry object stores the carry (input kind
        ``CARRY``): the environment derives ``q = r - b`` from its own rate, so a
        rate bump holds the forward. ``div_yield=None`` is a zero dividend (held)."""
        div = pricing_env.div_yield
        return div is not None and div.input_kind is CarryInput.CARRY
    
    def get_forward_price(
        self,
        product: BaseDeltaOneProduct,
        pricing_env: PricingEnvironment,
        forward_time: float
    ) -> float:
        """
        Calculate forward price at a specific forward time.
        
        This is useful for pricing at different forward dates or
        for term structure analysis.
        
        Args:
            product: Delta one product
            pricing_env: Pricing environment
            forward_time: Time to forward date in years
        
        Returns:
            Forward price
        
        Raises:
            ValidationError: If forward_time is negative
        """
        if forward_time < 0:
            raise ValidationError(f"Forward time must be non-negative, got {forward_time}")
        
        S = pricing_env.spot
        r = pricing_env.get_rate(forward_time)
        q = pricing_env.get_div_yield(forward_time)
        
        return product.get_forward_price(S, r, q, forward_time)
    
    def __repr__(self):
        mtm_str = ", MTM" if self.use_market_price else ""
        return f"DeltaOneEngine({mtm_str})"

