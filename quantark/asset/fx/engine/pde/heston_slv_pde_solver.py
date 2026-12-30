"""FX backward Heston-SLV ADI PDE solver (consumes a calibrated LeverageSurface)."""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, Optional, Union

from quantark.asset.fx.engine.base_fx_engine import BaseFxEngine, FxEngineParams
from quantark.asset.fx.engine.localvol_common import check_fx_v1_restrictions, fx_contract_value
from quantark.asset.fx.engine.localvol_greeks import fx_numeric_theta
from quantark.asset.fx.product.base_fx_product import BaseFxProduct
from quantark.priceenv import FxPricingEnvironment
from quantark.util.enum.engine_enums import ADIScheme, EngineType
from quantark.util.exceptions import PricingError, ValidationError
from quantark.volmodels.adi_core import HeldGridMixin
from quantark.volmodels.heston import HestonParams
from quantark.volmodels.slv import LeverageSurface
from quantark.volmodels.slv.slv_pde_kernel import (
    price_european_slv_pde, price_delta_gamma_slv_pde,
)


class FxHestonSLVPDESolver(HeldGridMixin, BaseFxEngine):
    """Deterministic backward SLV ADI FX pricing (carry = foreign rate). Consumes a
    precomputed LeverageSurface; GK sizing; v1 restrictions; greeks delta/gamma/theta/
    rho_dom/rho_for (no vega)."""

    engine_type = EngineType.PDE

    def __init__(self, model_params: HestonParams, leverage_surface: LeverageSurface,
                 eta: float = 1.0, scheme: Union[ADIScheme, str] = ADIScheme.CRAIG_SNEYD,
                 n_x: int = 200, n_v: int = 100, n_t: int = 100,
                 params: Optional[FxEngineParams] = None):
        if not isinstance(model_params, HestonParams):
            raise ValidationError("model_params must be a HestonParams instance")
        if not isinstance(leverage_surface, LeverageSurface):
            raise ValidationError("leverage_surface must be a LeverageSurface (calibrate it first)")
        if eta < 0:
            raise ValidationError("eta must be non-negative")
        super().__init__(params)
        self.model_params, self.leverage_surface, self.eta = model_params, leverage_surface, eta
        try:
            self.scheme = (ADIScheme[scheme.upper()] if isinstance(scheme, str) else scheme)
        except KeyError:
            raise ValidationError(f"unknown ADI scheme: {scheme}")
        self.n_x, self.n_v, self.n_t = n_x, n_v, n_t

    def _check(self, product, fx_env):
        from quantark.asset.fx.product.option.fx_vanilla_option import FxVanillaOption
        if not isinstance(product, FxVanillaOption):
            raise PricingError("FxHestonSLVPDESolver supports FxVanillaOption only")
        check_fx_v1_restrictions(product, fx_env)

    def _unit(self, product, fx_env, T):
        return price_european_slv_pde(
            s0=float(fx_env.effective_spot()), strike=float(product.strike),
            is_call=product.is_call(), T=T, params=self.model_params,
            lev_surface=self.leverage_surface, r=float(fx_env.get_domestic_rate(T)),
            carry=float(fx_env.get_foreign_rate(T)), eta=self.eta,
            n_x=self.n_x, n_v=self.n_v, n_t=self.n_t, scheme=self.scheme, grid_maturity=self._grid_maturity,
        )

    def _price(self, product, fx_env):
        self._check(product, fx_env)
        T = float(product.get_maturity(fx_env))
        if T <= 0:
            raise ValidationError("maturity must be positive")
        return fx_contract_value(product, fx_env, self._unit(product, fx_env, T))

    def price(self, product: BaseFxProduct, fx_env: FxPricingEnvironment) -> float:
        return self._price(product, fx_env)

    def calculate_greeks(self, product: BaseFxProduct,
                         fx_env: FxPricingEnvironment) -> Dict[str, float]:
        self._check(product, fx_env)
        T = float(product.get_maturity(fx_env))
        if T <= 0:
            raise ValidationError("maturity must be positive")
        size = (float(product.notional) * float(product.participation_rate)
                * float(product.annualization_factor(fx_env)))
        pu, du, gu = price_delta_gamma_slv_pde(
            s0=float(fx_env.effective_spot()), strike=float(product.strike),
            is_call=product.is_call(), T=T, params=self.model_params,
            lev_surface=self.leverage_surface, r=float(fx_env.get_domestic_rate(T)),
            carry=float(fx_env.get_foreign_rate(T)), eta=self.eta,
            n_x=self.n_x, n_v=self.n_v, n_t=self.n_t, scheme=self.scheme,
        )
        g: Dict[str, float] = {"price": pu * size, "delta": du * size, "gamma": gu * size}
        base = pu * size
        rb = self.params.rate_bump
        env_du = deepcopy(fx_env); env_du.domestic_curve = fx_env.domestic_curve.adjusted(rb)
        env_dd = deepcopy(fx_env); env_dd.domestic_curve = fx_env.domestic_curve.adjusted(-rb)
        g["rho_dom"] = (self._price(product, env_du) - self._price(product, env_dd)) / (2.0 * rb) / 100.0
        env_fu = deepcopy(fx_env); env_fu.foreign_curve = fx_env.foreign_curve.adjusted(rb)
        env_fd = deepcopy(fx_env); env_fd.foreign_curve = fx_env.foreign_curve.adjusted(-rb)
        g["rho_for"] = (self._price(product, env_fu) - self._price(product, env_fd)) / (2.0 * rb) / 100.0
        with self._hold_grid(T):
            maturity_attr = getattr(product, "maturity", None)
            if maturity_attr is not None and maturity_attr > 0:
                g["theta"] = fx_numeric_theta(
                    self._price, product, fx_env, base, self.params.theta_days)
            else:
                from datetime import timedelta
                env_fut = deepcopy(fx_env)
                env_fut.valuation_date = fx_env.valuation_date + timedelta(days=self.params.theta_days)
                g["theta"] = (self._price(product, env_fut) - base) / self.params.theta_days
        return g
