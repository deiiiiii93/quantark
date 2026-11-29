"""
Quadrature-based pricing engines for equity derivatives.

``v1``: the FFT-lattice engines (European, discrete barrier / one-touch, Snowball, Phoenix, KO-reset).
``v2``: the opt-in Gaussian autocallable engines. The 0.16 module paths (``snowball_quad_engine`` and the like) are
deprecated aliases of their ``v1`` modules until 0.18.0 (``_moved``).
"""

from .v1 import (
    BarrierQuadEngine,
    DiscreteQuadEngine,
    EuropeanQuadEngine,
    KOResetSnowballQuadEngine,
    OneTouchQuadEngine,
    PhoenixQuadEngine,
    QuadInputAdapter,
    SnowballQuadEngine,
    UnderResolvedStepError,
    register_quad_adapter,
    resolve_quad_adapter,
)
from .v2 import SnowballQuadEngineV2, PhoenixQuadEngineV2, KOResetSnowballQuadEngineV2
from .v2.basis import ResourceLimitError

__all__ = [
    'UnderResolvedStepError',
    'ResourceLimitError',
    "EuropeanQuadEngine",
    "DiscreteQuadEngine",
    "BarrierQuadEngine",
    "OneTouchQuadEngine",
    "SnowballQuadEngine",
    "KOResetSnowballQuadEngine",
    "PhoenixQuadEngine",
    "SnowballQuadEngineV2",
    "PhoenixQuadEngineV2",
    "KOResetSnowballQuadEngineV2",
    "QuadInputAdapter",
    "register_quad_adapter",
    "resolve_quad_adapter",
]
