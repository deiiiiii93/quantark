"""
Quadrature-based pricing engines for equity derivatives.

``v1``: the FFT-lattice engines (European, discrete barrier / one-touch, Snowball, Phoenix, KO-reset,
knock-in termination).
``v2``: the opt-in Gaussian autocallable engines (Snowball, Phoenix, KO-reset, knock-in termination, DCN). The 0.16 module paths (``snowball_quad_engine`` and the like),
deprecated aliases since 0.17.0, were removed in 0.18.0: import from ``quad.v1`` (or this package).
"""

from .v1 import (
    BarrierQuadEngine,
    DiscreteQuadEngine,
    EuropeanQuadEngine,
    KITerminationSnowballQuadEngine,
    KOResetSnowballQuadEngine,
    OneTouchQuadEngine,
    PhoenixQuadEngine,
    QuadInputAdapter,
    SnowballQuadEngine,
    UnderResolvedStepError,
    register_quad_adapter,
    resolve_quad_adapter,
)
from .v2 import (
    DCNQuadEngineV2,
    KITerminationSnowballQuadEngineV2,
    KOResetSnowballQuadEngineV2,
    PhoenixQuadEngineV2,
    SnowballQuadEngineV2,
)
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
    "KITerminationSnowballQuadEngine",
    "PhoenixQuadEngine",
    "SnowballQuadEngineV2",
    "PhoenixQuadEngineV2",
    "KOResetSnowballQuadEngineV2",
    "KITerminationSnowballQuadEngineV2",
    "DCNQuadEngineV2",
    "QuadInputAdapter",
    "register_quad_adapter",
    "resolve_quad_adapter",
]
