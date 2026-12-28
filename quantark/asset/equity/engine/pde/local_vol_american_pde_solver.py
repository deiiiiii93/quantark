"""Equity local-volatility PDE solver for American vanillas, on the shared core."""
from __future__ import annotations

from typing import Any, Dict, Optional

from quantark.asset.equity.engine.localvol_greeks import local_vol_rho_theta
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.param.pde_removed_names import reject_removed_kwargs
from quantark.volmodels.localvol import LocalVolSurface

from .american_pde_solver import AmericanPDESolver
from .core.adapters.local_vol import LocalVolAmericanAdapter
from .core.prepare import Operation, OutputRequest, bind_layout
from .local_vol_surface import LocalVolSurfaceMixin


class LocalVolAmericanPDESolver(LocalVolSurfaceMixin, AmericanPDESolver):
    """American calls and puts under a Dupire local-volatility surface, marched on the core.

    ``AmericanPDESolver``'s exercise dates, payment timing, put far-field rows and per-step exercise LCP, with one
    local-vol row per step at the interval midpoint on the solve's S grid (``LocalVolSurfaceMixin``). The surface is
    ``local_vol_surface`` when given, else Dupire built from the environment's ``GridVolSurface`` once per call.
    The step matrix changes every step, so each exercise step solves its LCP on that step's own implicit matrix.

    Greeks: price, delta and gamma from the grid; rho and theta re-solved on a frozen layout with the surface held
    fixed (as ``LocalVolPDESolver``). No vega: the local vol is the model. On a flat local vol the solver agrees
    with ``AmericanPDESolver``. Deterministic: never invokes MC.
    """

    _adapter_class = LocalVolAmericanAdapter

    def __init__(self, params: Optional[PDEParams] = None, local_vol_surface: Optional[LocalVolSurface] = None,
                 **removed):
        reject_removed_kwargs(type(self).__name__, removed)
        super().__init__(params)
        self._init_local_vol(local_vol_surface)

    def _constructor_kwargs(self) -> Dict[str, Any]:
        kwargs = super()._constructor_kwargs()
        del kwargs["split_last_day"]                # not offered here: explicit steps are the caller's
        return kwargs

    def price(self, product, pricing_env) -> float:
        return self._with_surface(pricing_env, lambda: AmericanPDESolver.price(self, product, pricing_env))

    def calculate_greeks(self, product, pricing_env) -> Dict[str, float]:
        def run():
            grid = AmericanPDESolver.calculate_greeks(self, product, pricing_env)
            if product.get_maturity(pricing_env) <= 0.0:
                return grid                     # at maturity: the three keys, as LocalVolPDESolver
            ctx = self._fixed_surface_context(product, pricing_env)
            bump = self.params.get_effective_bump_config()
            grid.update(local_vol_rho_theta(
                lambda p, e, surface: ctx.price(p, e), product, pricing_env, self._active_lv_surface,
                rate_bump=bump.rate_bump, theta_days=bump.time_bump_days, base=grid["price"]))
            return grid
        return self._with_surface(pricing_env, run)

    def _price_with_surface(self, product, pricing_env, lv_surface) -> float:
        """The price with ``lv_surface`` held fixed: the structured vol-model risk contract
        (``quantark.asset.vol_model_risk``) recognises a local-vol engine by this method."""
        return type(self)(params=self.params, local_vol_surface=lv_surface).price(product, pricing_env)

    def _fixed_surface_context(self, product, pricing_env):
        """A bump context holding this solve's surface and layout: rate shifts re-solve on the same grid, a theta
        roll rebinds time only."""
        clone = type(self)(params=self.params, local_vol_surface=self._active_lv_surface)
        clone._frozen_base_layout = bind_layout(clone, product, pricing_env, OutputRequest(Operation.PRICE))
        return clone

    def _session_outputs(self, product, pricing_env, **kwargs):
        return self._with_surface(pricing_env, lambda: AmericanPDESolver._session_outputs(
            self, product, pricing_env, **kwargs))

    def calculate_spot_greeks_curve(self, product, pricing_env, spot_levels):
        return self._with_surface(pricing_env, lambda: AmericanPDESolver.calculate_spot_greeks_curve(
            self, product, pricing_env, spot_levels))

    def create_bump_context(self, product, pricing_env):
        # the layout is bound with this solve's surface in scope
        return self._with_surface(pricing_env, lambda: AmericanPDESolver.create_bump_context(
            self, product, pricing_env))

    def __repr__(self):
        return "LocalVolAmericanPDESolver()"
