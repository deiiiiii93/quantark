"""The QUAD V2 / V1 switch of the replay and the autocallable risk reports (0.19.1, follow-up #4 option B).

Consumers that build an autocallable QUAD engine for the caller (the backtest replay factory, the autocallable risk
report and the snowball risk comparison report) build QUAD V2 by default and QUAD V1 only under an explicit
``quad_engine="v1"``. Each engine family has its own controls: ``quad_v2_params`` (``QuadV2Params``) configures V2,
``quad_params`` (``QuadParams``) configures V1. A control of the family the switch does not build is refused where
the engine is built (``check_quad_engine_params``), never silently ignored.

A ``ValidationError`` or ``NotImplementedError`` (a V2 coverage limit, D4a) raised from INSIDE a QUAD V2 engine call
is re-raised as a ``ValidationError`` with a hint naming the V1 switch (``quad_v2_refusal_hint``); the consumer never
retries on V1 and never swaps the engine. Errors raised by the caller's own checks are outside the hint's scope, as is
every other exception type.
"""
from contextlib import contextmanager
from typing import Any, Iterator, Literal, Optional

from quantark.asset.equity.param import QuadParams
from quantark.asset.equity.param.quad_v2_params import QuadV2Params
from quantark.asset.equity.product.option.dcn_option import DCNOption
from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption
from quantark.asset.equity.product.option.phoenix_option import PhoenixOption
from quantark.asset.equity.product.option.snowball_option import SnowballOption
from quantark.util.exceptions import ValidationError

from quantark.asset.equity.product.option.ki_termination_snowball_option import KnockInTerminationSnowballOption

from .v2 import (
    AutocallableQuadEngineV2,
    DCNQuadEngineV2,
    KITerminationSnowballQuadEngineV2,
    KOResetSnowballQuadEngineV2,
    PhoenixQuadEngineV2,
    SnowballQuadEngineV2,
)

QuadEngineChoice = Literal["v2", "v1"]
QUAD_ENGINE_CHOICES = ("v2", "v1")

#: appended (in brackets) to the message of a ValidationError raised inside a QUAD V2 engine call
QUAD_V1_SWITCH_HINT = (
    "QUAD V2 raised this; if the contract is outside V2's coverage, set quad_engine='v1' to price it with QUAD V1"
)

#: the same for a DCN, which QUAD V1 has no engine for
NO_V1_DCN_HINT = "QUAD V2 raised this; QUAD V1 has no DCN engine, price the contract with the DCN PDE or MC engine"

#: QUAD V2 engine per autocallable product type (exact type: the V2 engines refuse a subclass)
_V2_ENGINES = {
    SnowballOption: SnowballQuadEngineV2,
    PhoenixOption: PhoenixQuadEngineV2,
    KnockOutResetSnowballOption: KOResetSnowballQuadEngineV2,
    KnockInTerminationSnowballOption: KITerminationSnowballQuadEngineV2,
    DCNOption: DCNQuadEngineV2,
}


def validate_quad_engine_fields(
    quad_engine: Any, quad_params: Any, quad_v2_params: Any, *, owner: str
) -> None:
    """Type checks of the three switch fields (construction time; the family mismatch is checked at build time)."""
    if quad_engine not in QUAD_ENGINE_CHOICES:
        raise ValidationError(f"{owner}.quad_engine must be 'v2' or 'v1', got {quad_engine!r}")
    if quad_params is not None and not isinstance(quad_params, QuadParams):
        raise ValidationError(
            f"{owner}.quad_params configures QUAD V1 and must be a QuadParams or None, got {type(quad_params).__name__}"
        )
    if quad_v2_params is not None and not isinstance(quad_v2_params, QuadV2Params):
        raise ValidationError(
            f"{owner}.quad_v2_params configures QUAD V2 and must be a QuadV2Params or None, "
            f"got {type(quad_v2_params).__name__}"
        )


def check_quad_engine_params(
    quad_engine: Any, quad_params: Optional[QuadParams], quad_v2_params: Optional[QuadV2Params], *, owner: str
) -> None:
    """Refuse building an autocallable QUAD engine whose controls belong to the other family.

    Called where the engine is built (so a config mutated after construction is checked too), before any
    preference loop or ``try``: ``quad_engine="v2"`` with ``quad_params`` set, or ``quad_engine="v1"`` with
    ``quad_v2_params`` set, raises ``ValidationError`` naming the switch.
    """
    validate_quad_engine_fields(quad_engine, quad_params, quad_v2_params, owner=owner)
    if quad_engine == "v2" and quad_params is not None:
        raise ValidationError(
            f"{owner}: quad_params (QUAD V1 QuadParams) is set but quad_engine='v2' builds QUAD V2, which it does "
            "not configure; set quad_engine='v1' to price on QUAD V1 with these quad_params, or drop them (QUAD V2 "
            "controls are quad_v2_params)"
        )
    if quad_engine == "v1" and quad_v2_params is not None:
        raise ValidationError(
            f"{owner}: quad_v2_params (QUAD V2 QuadV2Params) is set but quad_engine='v1' builds QUAD V1, which it "
            "does not configure; set quad_engine='v2' to price on QUAD V2 with these quad_v2_params, or drop them "
            "(QUAD V1 controls are quad_params)"
        )


def create_quad_v2_engine(product: Any, quad_v2_params: Optional[QuadV2Params]) -> AutocallableQuadEngineV2:
    """The QUAD V2 engine of ``product``'s exact type (Snowball, Phoenix, KO-reset, knock-in termination, DCN), default
    ``QuadV2Params()``."""
    return create_quad_v2_engine_for_type(type(product), quad_v2_params)


def create_quad_v2_engine_for_type(product_type: type, quad_v2_params: Optional[QuadV2Params]) -> AutocallableQuadEngineV2:
    """The QUAD V2 engine of ``product_type`` (exact type), default ``QuadV2Params()``."""
    cls = _V2_ENGINES.get(product_type)
    if cls is None:
        raise ValidationError(
            f"QUAD V2 has no engine for {product_type.__name__} (it covers SnowballOption, PhoenixOption, "
            "KnockOutResetSnowballOption, KnockInTerminationSnowballOption and DCNOption by exact type); set quad_engine='v1' "
            "to price it with QUAD V1"
        )
    return cls(params=quad_v2_params if quad_v2_params is not None else QuadV2Params())


def is_quad_v2_refusal(exc: BaseException) -> bool:
    """True for the ``ValidationError`` that ``quad_v2_refusal_hint`` raised (a QUAD V2 engine call refused)."""
    return isinstance(exc, ValidationError) and getattr(exc, "quad_v2_refusal", False) is True


@contextmanager
def quad_v2_refusal_hint(engine: Any) -> Iterator[None]:
    """Re-raise a ``ValidationError`` or ``NotImplementedError`` from the enclosed QUAD V2 engine call as a
    ``ValidationError`` carrying the V1-switch hint (spec D4 / D4a).

    Enclose only the call to the V2 engine (or to the Greeks facade / position handed that engine), never the
    caller's own checks. A no-op for any other engine and for every other exception type; an error already
    carrying the hint (nested scopes) passes unchanged.
    """
    if not isinstance(engine, AutocallableQuadEngineV2):
        yield
        return
    try:
        yield
    except (ValidationError, NotImplementedError) as exc:
        if is_quad_v2_refusal(exc):
            raise
        hint = NO_V1_DCN_HINT if isinstance(engine, DCNQuadEngineV2) else QUAD_V1_SWITCH_HINT
        hinted = ValidationError(f"{exc} [{hint}]")
        hinted.quad_v2_refusal = True
        raise hinted from exc
