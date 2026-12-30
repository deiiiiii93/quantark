"""FX Local-Volatility Crank-Nicolson PDE solver (European vanillas)."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from quantark.asset.fx.engine.base_fx_engine import BaseFxEngine, FxEngineParams
from quantark.asset.fx.engine.localvol_common import (
    build_fx_local_vol,
    check_fx_v1_restrictions,
    fx_contract_value,
)
from quantark.asset.fx.engine.localvol_greeks import fx_local_vol_model_greeks
from quantark.asset.fx.product.base_fx_product import BaseFxProduct
from quantark.priceenv import FxPricingEnvironment
from quantark.util.enum.engine_enums import EngineType
from quantark.util.exceptions import PricingError, ValidationError
from quantark.volmodels.curves import forward_rates_on_grid
from quantark.volmodels.localvol import LocalVolSurface
from quantark.volmodels.localvol.pde_kernel import (
    european_lv_range, price_delta_gamma_european_lv_pde, price_european_lv_pde,
)


class FxLocalVolPDESolver(BaseFxEngine):
    """Deterministic Crank-Nicolson FX PDE under a Dupire local-volatility surface.

    ``grid_size`` nodes evenly spaced in log spot, reaching six local-vol standard deviations from the spot. Delta and
    gamma are read from the grid of one solve (``params.spot_bump`` does not apply); rho and theta re-solve on it.
    """

    engine_type = EngineType.PDE

    def __init__(self, params: Optional[FxEngineParams] = None, grid_size: int = 400,
                 time_steps: int = 200, theta: float = 0.5,
                 local_vol_surface: Optional[LocalVolSurface] = None):
        super().__init__(params)
        self.grid_size, self.time_steps, self.theta = grid_size, time_steps, theta
        self._prebuilt = local_vol_surface
        self._greeks_range = None  # (low, high): holds the price grid fixed across the Greeks' re-solves

    def _price_with_surface(self, product: BaseFxProduct, fx_env: FxPricingEnvironment,
                            lv: LocalVolSurface) -> float:
        return self._solve(product, fx_env, lv, price_european_lv_pde)

    def _solve(self, product: BaseFxProduct, fx_env: FxPricingEnvironment, lv: LocalVolSurface, kernel):
        """``kernel``'s output for the contract, sized (price, or price / delta / gamma)."""
        if not isinstance(product, _supported_products()):
            raise PricingError("FxLocalVolPDESolver supports FxVanillaOption only")
        check_fx_v1_restrictions(product, fx_env)
        T = float(product.get_maturity(fx_env))
        if T <= 0:
            raise ValidationError("maturity must be positive")
        n = int(self.time_steps)
        t_grid = np.linspace(0.0, T, n + 1)
        r_fwd = forward_rates_on_grid(fx_env.domestic_curve, t_grid)
        carry_fwd = forward_rates_on_grid(fx_env.foreign_curve, t_grid)
        unit = kernel(
            s0=float(fx_env.effective_spot()), strike=float(product.strike),
            is_call=product.is_call(), T=T, lv_surface=lv, step_dt=np.diff(t_grid),
            r_fwd=r_fwd, carry_fwd=carry_fwd, n_s=int(self.grid_size),
            s_range=self._greeks_range, theta=float(self.theta),
        )
        if isinstance(unit, tuple):
            return tuple(fx_contract_value(product, fx_env, value) for value in unit)
        return fx_contract_value(product, fx_env, unit)

    def price(self, product: BaseFxProduct, fx_env: FxPricingEnvironment) -> float:
        return self._price_with_surface(product, fx_env, build_fx_local_vol(fx_env, self._prebuilt))

    def calculate_greeks(self, product: BaseFxProduct,
                         fx_env: FxPricingEnvironment) -> Dict[str, float]:
        lv = build_fx_local_vol(fx_env, self._prebuilt)
        # Delta and gamma come from the grid of one solve; rho and theta re-solve on that same grid.
        T = float(product.get_maturity(fx_env))
        if T <= 0:
            raise ValidationError("maturity must be positive")
        self._greeks_range = european_lv_range(
            lv, float(fx_env.effective_spot()), float(product.strike), T,
            float(fx_env.domestic_curve.get_rate(T)) - float(fx_env.foreign_curve.get_rate(T)))
        try:
            return fx_local_vol_model_greeks(
                self._price_with_surface, product, fx_env, lv,
                spot_bump=self.params.spot_bump, rate_bump=self.params.rate_bump,
                theta_days=int(self.params.theta_days),
                spot_greeks=lambda p, e, s: self._solve(p, e, s, price_delta_gamma_european_lv_pde),
            )
        finally:
            self._greeks_range = None


def _supported_products():
    from quantark.asset.fx.product.option.fx_vanilla_option import FxVanillaOption
    return (FxVanillaOption,)
