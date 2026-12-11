"""Local-volatility route of the knock-in-termination snowball (N1): the N1 two-surface march on a Dupire row.

``KITerminationSnowballPDESolver``'s termination seed and its adapter, composed with the local-vol surface members
(``LocalVolSurfaceMixin``) and the local-vol adapter rows (``LocalVolAdapterMixin``), the way the local-vol KO-reset
route composes its 1D family. At a flat local-vol surface it is the BSM N1 PDE (to rounding).

The Heston / SLV 2D ADI routes have no termination seed: they refuse N1 (``_Heston2DSnowballPDEBase``).
"""
from .core.adapters.ki_termination import KITerminationSnowballAdapter
from .core.adapters.snowball import LocalVolAdapterMixin
from .ki_termination_snowball_pde_solver import KITerminationSnowballPDESolver
from .local_vol_surface import LocalVolSurfaceMixin

__all__ = ["LocalVolKITerminationSnowballPDESolver"]


class _LocalVolKITerminationAdapter(LocalVolAdapterMixin, KITerminationSnowballAdapter):
    """The N1 adapter on local-vol rows; its segment plan stays the N1 adapter's (Unsupported: the termination seed
    stage has no segment op)."""


class LocalVolKITerminationSnowballPDESolver(LocalVolSurfaceMixin, KITerminationSnowballPDESolver):
    """Two-surface N1 PDE (alive surface + termination target) with Dupire local volatility on the S grid."""

    _solver_name = "LocalVolKITerminationSnowballPDESolver"
    _adapter_class = _LocalVolKITerminationAdapter

    def __init__(self, params=None, local_vol_surface=None, enable_profiling: bool = False):
        super().__init__(params=params, enable_profiling=enable_profiling)
        self._init_local_vol(local_vol_surface)

    def price(self, product, pricing_env):
        return self._with_surface(
            pricing_env, lambda: KITerminationSnowballPDESolver.price(self, product, pricing_env))

    def price_folded(self, product, pricing_env, overlay, *, lifecycle_state=None):
        return self._with_surface(
            pricing_env, lambda: KITerminationSnowballPDESolver.price_folded(
                self, product, pricing_env, overlay, lifecycle_state=lifecycle_state))

    def calculate_greeks(self, product, pricing_env):
        return self._with_surface(
            pricing_env, lambda: KITerminationSnowballPDESolver.calculate_greeks(self, product, pricing_env))

    def calculate_event_stats(self, product, pricing_env, **kwargs):
        return self._with_surface(
            pricing_env, lambda: KITerminationSnowballPDESolver.calculate_event_stats(
                self, product, pricing_env, **kwargs))

    def _session_outputs(self, product, pricing_env, **kwargs):
        return self._with_surface(
            pricing_env, lambda: KITerminationSnowballPDESolver._session_outputs(self, product, pricing_env, **kwargs))

    def _constructor_kwargs(self):
        return dict(params=self.params, local_vol_surface=self._prebuilt)

    def __repr__(self) -> str:
        return "LocalVolKITerminationSnowballPDESolver()"
