"""The local-vol vanilla, barrier and DCN families on the core (spec 3C §5.1, §5.3): the parent family's events,
rows and readout; one local-vol row per step (LocalVolAdapterMixin); the banded backend (decision 12)."""
from __future__ import annotations

from ..groups import VALUE, Backend, ColumnGroup
from .barrier import BarrierAdapter
from .dcn import DCNAdapter
from .european import EuropeanAdapter
from .snowball import LocalVolAdapterMixin

__all__ = ["LocalVolEuropeanAdapter", "LocalVolBarrierAdapter", "LocalVolDCNAdapter"]


class _LocalVolCoreAdapter(LocalVolAdapterMixin):
    def market_checks(self, product, env, tau) -> None:
        """The local vol is the model: there is no constant-vol collapse to guard (spec 3C §5.3)."""

    def groups(self, product, layout, request) -> tuple:
        # one coefficient set per step defeats the factorization cache: banded (decision 12)
        return (ColumnGroup("value", ("value",), Backend.BANDED, VALUE),)


class LocalVolEuropeanAdapter(_LocalVolCoreAdapter, EuropeanAdapter):
    """``LocalVolPDESolver``."""

    def segment_plan(self, prepared):
        # the European's plan, opted into explicitly (inherited plans never apply, adopt-numba spec A2)
        return self._european_segment_plan(prepared, LocalVolEuropeanAdapter)


class LocalVolBarrierAdapter(_LocalVolCoreAdapter, BarrierAdapter):
    """``LocalVolBarrierPDESolver``."""

    def segment_plan(self, prepared):
        # the barrier's plan, opted into explicitly (inherited plans never apply, adopt-numba spec A2); its stage
        # methods must be BarrierPDESolver's own, the stage the plan mirrors
        from quantark.asset.equity.engine.pde.barrier_pde_solver import BarrierPDESolver
        return self._barrier_segment_plan(prepared, LocalVolBarrierAdapter, BarrierPDESolver)


class LocalVolDCNAdapter(LocalVolAdapterMixin, DCNAdapter):
    """``LocalVolDCNPDEEngine``: two surfaces, banded (``DCNAdapter.groups``)."""

    def segment_plan(self, prepared):
        # the DCN's plan, opted into explicitly (inherited plans never apply, adopt-numba spec A2)
        from quantark.asset.equity.engine.pde.dcn_vol_pde_solvers import LocalVolDCNPDEEngine
        return self._dcn_segment_plan(prepared, LocalVolDCNAdapter, LocalVolDCNPDEEngine)
