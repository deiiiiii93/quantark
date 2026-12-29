"""The surface members of the local-vol PDE solvers on the core (spec 3C §5.1)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from typing import Optional, Tuple

import numpy as np

from quantark.asset.equity.engine.pde.base_pde_solver import StepCoefficients
from quantark.asset.equity.engine.pde.core.components import CentralDifference, nodal_stencil
from quantark.asset.equity.engine.pde.core.samples import _validated_local_vol_row, sample_local_vol
from quantark.param import GridVolSurface
from quantark.priceenv import PricingEnvironment
from quantark.util.exceptions import PricingError
from quantark.volmodels.localvol import LocalVolSurface, build_dupire_local_vol
from quantark.param.vol.vol_surface import require_unadjusted_model_surface


#: Local-vol standard deviations the auto grid must reach from the spot on each side. Measured on loss-capped
#: Snowballs (the payoff kink far from the spot): the truncation error is below 5e-4 per 100 from 3.5 on, up to 0.01
#: at 3 and up to 0.17 at 2.
LOCAL_VOL_REACH_STD = 3.5
#: nodes of the distance integral on each side
_REACH_NODES = 201


def local_vol_reach(surface: LocalVolSurface, spot: float, tau: float, drift: float,
                    num_std: float = LOCAL_VOL_REACH_STD) -> Tuple[float, float]:
    """The prices ``num_std`` local-vol standard deviations below and above ``spot`` over ``tau`` years.

    The distance from ln S to x is |integral of dx / sigma(x)| / sqrt(tau), sigma^2 the time average of the local
    variance over [0, tau]. ``drift`` (r - q) moves the edge it points at further out. Beyond the strike grid the
    surface is flat, so the last vol carries on.
    """
    x0, k = np.log(spot), np.log(surface.strike_grid)
    target = num_std * np.sqrt(tau)

    def edge(sign: int, x_end: float) -> float:
        span = max(sign * (x_end - x0), 0.0)                     # 0: the spot is already past the surface's last strike
        y = np.linspace(0.0, span, _REACH_NODES) if span > 0.0 else np.zeros(1)
        slowness = 1.0 / np.sqrt(np.asarray(surface.time_avg_var(np.exp(x0 + sign * y), 0.0, tau), dtype=float))
        run = np.concatenate(([0.0], np.cumsum(0.5 * np.diff(y) * (slowness[1:] + slowness[:-1]))))
        if target <= run[-1]:
            far = float(np.interp(target, run, y))
        else:
            far = float(y[-1] + (target - run[-1]) / slowness[-1])
        return x0 + sign * (far + max(sign * drift * tau, 0.0))

    return float(np.exp(edge(-1, float(k[0])))), float(np.exp(edge(1, float(k[-1]))))


class LocalVolSurfaceMixin:
    """The surface members of the local-vol solvers on the core (spec 3C §5.1): the Dupire surface built once
    around a whole call (``_with_surface``), sampled one local-vol row per step on the solve's S grid."""

    def _init_local_vol(self, local_vol_surface: Optional[LocalVolSurface]) -> None:
        self._prebuilt = local_vol_surface
        self._active_lv_surface: Optional[LocalVolSurface] = None
        # the environment the active surface was built for (a direct prepare builds its own when it differs)
        self._active_lv_env: Optional[PricingEnvironment] = None
        self._active_s_vec: Optional[np.ndarray] = None

    def _build_surface(self, env: PricingEnvironment) -> LocalVolSurface:
        if self._prebuilt is not None:
            return self._prebuilt
        require_unadjusted_model_surface(env.vol_surface, 'local_vol_surface')
        if not isinstance(env.vol_surface, GridVolSurface):
            raise PricingError(
                f"{type(self).__name__} needs a GridVolSurface or a prebuilt LocalVolSurface"
            )
        return build_dupire_local_vol(
            env.vol_surface,
            spot=env.spot,
            rate_curve=env.rate_curve,
            div_yield=env.get_div_yield,
        )

    @contextmanager
    def _surface_scope(self, env: PricingEnvironment):
        previous = (self._active_lv_surface, self._active_lv_env)
        self._active_lv_surface = self._build_surface(env)
        self._active_lv_env = env
        try:
            yield
        finally:
            self._active_lv_surface, self._active_lv_env = previous

    def _with_surface(self, env: PricingEnvironment, fn):
        with self._surface_scope(env):
            return fn()

    def representative_vol(self, product, pricing_env) -> float:
        # A surface that is not the environment's own (the Heston/SLV deterministic limit) states the vol its grid
        # must span; a Dupire surface states none and the domain stays the environment's strike vol.
        vol = super().representative_vol(product, pricing_env)
        surface = self._active_lv_surface if self._active_lv_surface is not None else self._prebuilt
        domain_vol = getattr(surface, "domain_vol", None)
        if domain_vol is None:
            return vol
        return max(vol, domain_vol(float(product.get_maturity(pricing_env))))

    def grid_request(self, product, market, tau, *args, **kwargs):
        """The product's geometry, reaching ``LOCAL_VOL_REACH_STD`` local-vol standard deviations from the spot: the
        vol quote alone sizes the envelope, and it can be far below the local vol away from the strike."""
        request = super().grid_request(product, market, tau, *args, **kwargs)
        surface = self._active_lv_surface if self._active_lv_surface is not None else self._prebuilt
        if surface is None:
            raise PricingError(f"{type(self).__name__}: a grid request needs the local-vol surface; build it around "
                               "the call (_with_surface)")
        if not isinstance(surface, LocalVolSurface):
            return request                      # no Dupire surface: ``domain_vol`` sizes the grid (representative_vol)
        return replace(request, reach_prices=local_vol_reach(
            surface, market.spot, request.tau, market.r_ref - market.q_ref))

    def _constructor_kwargs(self) -> dict:
        return {**super()._constructor_kwargs(), "local_vol_surface": self._prebuilt}

    def _build_step_coefficients(
        self,
        pricing_env: PricingEnvironment,
        ref_strike: float,
        t_vec: np.ndarray,
        dx_vec: np.ndarray,
        num_x: int,
    ) -> StepCoefficients:
        # The route's model samples (a local-vol row per step at the interval
        # midpoint); the built-in operator builds the stencil (spec 2 §5.2 step 8).
        samples = sample_local_vol(
            pricing_env, t_vec, self._active_s_vec, self._active_lv_surface,
            ref_strike=ref_strike,
        )
        return CentralDifference().assemble_sets(samples, dx_vec, num_x)

    def _flat_exact_step_coefficients(self, sc, r, q, sigma, dx_vec, num_x):
        return sc

    @staticmethod
    def _local_vol_coefficients(r, q, sigma_vec, dx_vec, num_x):
        return nodal_stencil(r, q, _validated_local_vol_row(sigma_vec, num_x), dx_vec, num_x)
