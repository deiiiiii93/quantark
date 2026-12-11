"""QUAD V1: the FFT-lattice quadrature engines.

Autocallables (Snowball, Phoenix, KO-reset, knock-in termination) march a uniform log-spot lattice backward with FFT convolutions; the
European and discrete barrier / one-touch engines share the product-agnostic ``QuadratureCore``. QUAD V2 (the opt-in
Gaussian autocallable engines) lives in the sibling ``v2`` package.
"""
from .european import EuropeanQuadEngine
from .discrete import BarrierQuadEngine, DiscreteQuadEngine, OneTouchQuadEngine
from .snowball import SnowballQuadEngine, UnderResolvedStepError
from .ko_reset import KOResetSnowballQuadEngine
from .ki_termination import KITerminationSnowballQuadEngine
from .phoenix import PhoenixQuadEngine
from .adapters import QuadInputAdapter, register_quad_adapter, resolve_quad_adapter

__all__ = [
    "UnderResolvedStepError",
    "EuropeanQuadEngine",
    "DiscreteQuadEngine",
    "BarrierQuadEngine",
    "OneTouchQuadEngine",
    "SnowballQuadEngine",
    "KOResetSnowballQuadEngine",
    "KITerminationSnowballQuadEngine",
    "PhoenixQuadEngine",
    "QuadInputAdapter",
    "register_quad_adapter",
    "resolve_quad_adapter",
]
