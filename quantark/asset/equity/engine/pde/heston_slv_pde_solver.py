"""Equity backward Heston-SLV ADI PDE solver (consumes a calibrated LeverageSurface)."""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, Optional, Union

from quantark.asset.equity.engine.base_engine import BaseEngine
from quantark.asset.equity.engine.capabilities import SettlementSupport
from quantark.asset.equity.engine.pde.european_pde_solver import european_expiry_outcome
from quantark.asset.equity.engine.settlement_support import (
    at_exercise_instant,
    pending_receivable_pv,
    resolve_terminal_timing,
    terminal_lifecycle_pv,
    validate_settlement_capability,
)
from quantark.asset.equity.param import EngineParams
from quantark.asset.equity.product.base_equity_product import BaseEquityProduct
from quantark.priceenv.clock_validation import clock_parallel_shift_rate
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import OptionType
from quantark.util.enum.engine_enums import ADIScheme, EngineType
from quantark.util.exceptions import PricingError, ValidationError
from quantark.volmodels.adi_core import HeldGridMixin
from quantark.volmodels.heston import HestonParams
from quantark.volmodels.slv import LeverageSurface
from quantark.volmodels.slv.slv_pde_kernel import (
    price_european_slv_pde, price_delta_gamma_slv_pde,
)


class HestonSLVPDESolver(HeldGridMixin, BaseEngine):
    """Deterministic backward SLV ADI pricing for European vanillas.

    Consumes a precomputed LeverageSurface (e.g. from the MC-binning calibrator); never
    invokes Monte Carlo. Greeks delta/gamma (single solve) + bumped rho/theta, no vega.
    """

    engine_type = EngineType.PDE
    settlement_support = SettlementSupport.TERMINAL_ONLY
    supports_lifecycle_state = True

    def __init__(self, model_params: HestonParams, leverage_surface: LeverageSurface,
                 eta: float = 1.0, scheme: Union[ADIScheme, str] = ADIScheme.CRAIG_SNEYD,
                 n_x: int = 200, n_v: int = 100, n_t: int = 100,
                 engine_params: Optional[EngineParams] = None):
        if not isinstance(model_params, HestonParams):
            raise ValidationError("model_params must be a HestonParams instance")
        if not isinstance(leverage_surface, LeverageSurface):
            raise ValidationError("leverage_surface must be a LeverageSurface (calibrate it first)")
        if eta < 0:
            raise ValidationError("eta must be non-negative")
        super().__init__(engine_params if engine_params is not None else EngineParams())
        self.model_params, self.leverage_surface, self.eta = model_params, leverage_surface, eta
        try:
            self.scheme = (ADIScheme[scheme.upper()] if isinstance(scheme, str) else scheme)
        except KeyError:
            raise ValidationError(f"unknown ADI scheme: {scheme}")
        self.n_x, self.n_v, self.n_t = n_x, n_v, n_t

    def _check(self, product):
        from quantark.asset.equity.product.option import EuropeanVanillaOption
        if not isinstance(product, EuropeanVanillaOption):
            raise PricingError("HestonSLVPDESolver supports EuropeanVanillaOption only")

    def _price(self, product, env):
        self._check(product)
        T = float(product.get_maturity(env))
        if T <= 0:
            raise ValidationError("maturity must be positive")
        unit = price_european_slv_pde(
            s0=float(env.spot), strike=float(product.strike),
            is_call=product.option_type == OptionType.CALL, T=T, params=self.model_params,
            lev_surface=self.leverage_surface, r=float(env.get_rate(T)),
            carry=float(env.get_div_yield(T)), eta=self.eta, n_x=self.n_x, n_v=self.n_v,
            n_t=self.n_t, scheme=self.scheme, grid_maturity=self._grid_maturity,
        )
        return unit * float(getattr(product, "contract_multiplier", 1.0))

    def price(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        *,
        lifecycle_state=None,
    ) -> float:
        validate_settlement_capability(self, product, lifecycle_state)
        fixed_pv = terminal_lifecycle_pv(lifecycle_state, pricing_env)
        if fixed_pv is not None:
            return fixed_pv
        timing = resolve_terminal_timing(product, pricing_env)
        from quantark.asset.equity.product.option import EuropeanVanillaOption
        if (isinstance(product, EuropeanVanillaOption)
                and at_exercise_instant(float(product.get_maturity(pricing_env)))):
            return european_expiry_outcome(product, pricing_env, lifecycle_state)    # settled before the model runs
        return (
            self._price(product, pricing_env) * timing.delay_df
            + pending_receivable_pv(lifecycle_state, pricing_env)
        )

    def calculate_greeks(
        self,
        product: BaseEquityProduct,
        pricing_env: PricingEnvironment,
        *,
        lifecycle_state=None,
    ) -> Dict[str, float]:
        self._check(product)
        validate_settlement_capability(self, product, lifecycle_state)
        fixed_pv = terminal_lifecycle_pv(lifecycle_state, pricing_env)
        if fixed_pv is not None:
            return {"price": fixed_pv, "delta": 0.0, "gamma": 0.0}
        timing = resolve_terminal_timing(product, pricing_env)
        T = float(product.get_maturity(pricing_env))
        if at_exercise_instant(T):
            return european_expiry_outcome(product, pricing_env, lifecycle_state, greeks=True)
        if T <= 0:
            raise ValidationError("maturity must be positive")
        bump = self.params.get_effective_bump_config()
        mult = float(getattr(product, "contract_multiplier", 1.0))
        price, delta, gamma = price_delta_gamma_slv_pde(
            s0=float(pricing_env.spot), strike=float(product.strike),
            is_call=product.option_type == OptionType.CALL, T=T, params=self.model_params,
            lev_surface=self.leverage_surface, r=float(pricing_env.get_rate(T)),
            carry=float(pricing_env.get_div_yield(T)), eta=self.eta,
            n_x=self.n_x, n_v=self.n_v, n_t=self.n_t, scheme=self.scheme,
        )
        g: Dict[str, float] = {
            "price": (
                price * mult * timing.delay_df
                + pending_receivable_pv(lifecycle_state, pricing_env)
            ),
            "delta": delta * mult * timing.delay_df,
            "gamma": gamma * mult * timing.delay_df,
        }
        base = g["price"]
        env_ru = deepcopy(pricing_env)
        env_ru.rate_curve = clock_parallel_shift_rate(pricing_env.rate_curve, bump.rate_bump)
        env_rd = deepcopy(pricing_env)
        env_rd.rate_curve = clock_parallel_shift_rate(pricing_env.rate_curve, -bump.rate_bump)
        g["rho"] = (
            self.price(product, env_ru, lifecycle_state=lifecycle_state)
            - self.price(product, env_rd, lifecycle_state=lifecycle_state)
        ) / (2.0 * bump.rate_bump) / 100.0
        with self._hold_grid(T):
            maturity_attr = getattr(product, "maturity", None)
            if maturity_attr is not None and maturity_attr > 0:
                eff = min(bump.time_bump_days / 365.0, 0.5 * float(maturity_attr))
                shifted = deepcopy(product)
                shifted.maturity = float(maturity_attr) - eff
                g["theta"] = (
                    self.price(
                        shifted,
                        pricing_env,
                        lifecycle_state=lifecycle_state,
                    )
                    - base
                ) / (eff * 365.0)
            else:
                from datetime import timedelta
                env_fut = deepcopy(pricing_env)
                env_fut.valuation_date = pricing_env.valuation_date + timedelta(days=bump.time_bump_days)
                g["theta"] = (
                    self.price(
                        product,
                        env_fut,
                        lifecycle_state=lifecycle_state,
                    )
                    - base
                ) / bump.time_bump_days
        return g
