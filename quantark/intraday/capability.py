"""Explicit intraday capability matrix (design section Engine integration and limits).

A row is published only for a (product, engine, monitoring) combination whose semantics are
implemented; ``status`` is ``supported`` or ``unsupported``. Explicit requests outside the
matrix raise ``CapabilityError`` naming alternatives. Engine classes match exactly: a
subclass does not inherit a row. Numerical accuracy is measured offline by the
modelvalidation studies and never consulted here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

from quantark.execution.errors import CapabilityError

_QUAD_V2 = "quantark.asset.equity.engine.quad.v2.engine."
_ANALYTICAL = "quantark.asset.equity.engine.analytical."

#: Every intraday request prices on a ``TradingClockVolSurface``. QUAD V2's exact
#: continuous-barrier classifier recognizes only its flat/term curve families, so the
#: clock wrapper falls through to a time-refinement approximation whose accuracy is not
#: measured, and its grid builder does not split at the intraday map's session knots.
_CONTINUOUS_QUAD_NOTE = (
    "continuous monitoring on the intraday clock needs an interval survival/crossing operator split at every "
    "session and coefficient knot, with its own time-refinement and first-passage treatment (design "
    "\u00a7Engine integration). QUAD V2's exact continuous classifier does not recognize TradingClockVolSurface "
    "and its continuous grid builder does not carry the intraday map's knots")


@dataclass(frozen=True)
class IntradayCapability:
    product_type: type
    engine_class_path: str                 # f"{module}.{qualname}" of the engine class
    monitoring: str                        # "discrete" | "continuous" | "terminal"
    profiles: frozenset                    # {"any"} or the profile names the route supports
    outputs: frozenset                     # {"price", "delta", ...} the route can deliver
    status: str                            # "supported" | "unsupported"
    note: str = ""
    alternatives: Tuple[str, ...] = ()


def engine_class_path(engine) -> str:
    cls = engine if isinstance(engine, type) else type(engine)
    return f"{cls.__module__}.{cls.__qualname__}"


def _rows() -> Tuple[IntradayCapability, ...]:
    from quantark.asset.equity.product.option.american_option import AmericanOption
    from quantark.asset.equity.product.option.barrier_option import BarrierOption
    from quantark.asset.equity.product.option.dcn_option import DCNOption
    from quantark.asset.equity.product.option.digital_option import CashOrNothingDigitalOption
    from quantark.asset.equity.product.option.european_vanilla_option import EuropeanVanillaOption
    from quantark.asset.equity.product.option.ki_termination_snowball_option import KnockInTerminationSnowballOption
    from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption
    from quantark.asset.equity.product.option.one_touch_option import OneTouchOption
    from quantark.asset.equity.product.option.phoenix_option import PhoenixOption
    from quantark.asset.equity.product.option.snowball_option import SnowballOption
    # Every priced route delivers desk-bump greeks: re-evaluations of the same route on bumped environments.
    price_only = frozenset({"price", "delta", "gamma", "vega", "rho", "dividend_rho", "theta"})
    # autocallables also return the engine's EventStatistics of the twin (next-KO probability)
    autocallables = (SnowballOption, PhoenixOption, KnockOutResetSnowballOption, KnockInTerminationSnowballOption)
    with_stats = price_only | {"event_statistics"}
    anywhere = frozenset({"any"})
    barrier_rows = []
    for product, engine in ((BarrierOption, "barrier_analytical_engine.BarrierAnalyticalEngine"),
                            (OneTouchOption, "one_touch_analytical_engine.OneTouchAnalyticalEngine")):
        barrier_rows += [
            IntradayCapability(product, _ANALYTICAL + engine, "continuous", anywhere, price_only, "supported",
                               "exact only under a uniform calendar variance rate with flat carry, or zero carry "
                               "(variance-time change); otherwise CapabilityError"),
            IntradayCapability(product, _ANALYTICAL + engine, "terminal", anywhere, price_only, "supported",
                               "expiry-only monitoring: terminal distribution, exact"),
            IntradayCapability(product, _ANALYTICAL + engine, "discrete", anywhere, price_only, "unsupported",
                               "BGK is an approximation; discrete barriers route to PDE/QUAD/MC"),
        ]
    pde = "quantark.asset.equity.engine.pde."
    pde_note = ("resolution reported per price (resolved / under_resolved / deterministic): cells and time steps across the "
                "diffusion layer, grid-mode damping, barrier placement; refinement bounded by a grid-cell memory budget")
    pde_rows = []
    for product, path, modes in (
            (SnowballOption, "snowball_pde_solver.SnowballPDESolver", ("discrete", "continuous")),
            (PhoenixOption, "phoenix_pde_solver.PhoenixPDESolver", ("discrete", "continuous")),
            (KnockOutResetSnowballOption, "ko_reset_snowball_pde_solver.KOResetSnowballPDESolver", ("discrete", "continuous")),
            # a knock-in-termination snowball monitors its knock-in discretely only (the product refuses continuous)
            (KnockInTerminationSnowballOption, "ki_termination_snowball_pde_solver.KITerminationSnowballPDESolver",
             ("discrete",)),
            (BarrierOption, "barrier_pde_solver.BarrierPDESolver", ("discrete", "continuous", "terminal")),
            (OneTouchOption, "one_touch_pde_solver.OneTouchPDESolver", ("discrete", "continuous", "terminal")),
            (EuropeanVanillaOption, "european_pde_solver.EuropeanPDESolver", ("terminal",)),
            (AmericanOption, "american_pde_solver.AmericanPDESolver", ("terminal",))):
        outputs = with_stats if product in autocallables else price_only
        pde_rows += [IntradayCapability(product, pde + path, mode, anywhere, outputs, "supported", pde_note) for mode in modes]
    pde_rows.append(IntradayCapability(
        DCNOption, pde + "dcn_pde_solver.DCNPDEEngine", "discrete", anywhere, with_stats, "supported",
        pde_note + "; every schedule date fixes at its session close (or the contract's fixing time), placed on the "
        "intraday clock by explicit event times; a schedule date without a session on the session calendar is refused"))
    mc = "quantark.asset.equity.engine.mc."
    mc_note = "paths, seed, standard error and estimator reported per price"
    mc_rows = []
    for product, path, modes in (
            (SnowballOption, "snowball_mc_engine.SnowballMCEngine", ("discrete", "continuous")),
            (KnockInTerminationSnowballOption, "snowball_mc_engine.SnowballMCEngine", ("discrete",)),
            (PhoenixOption, "phoenix_mc_engine.PhoenixMCEngine", ("discrete", "continuous")),
            (BarrierOption, "barrier_option_mc_engine.BarrierOptionMCEngine", ("discrete", "continuous", "terminal")),
            (CashOrNothingDigitalOption, "digital_option_mc_engine.DigitalOptionMCEngine", ("terminal",))):
        outputs = with_stats if product in autocallables else price_only
        mc_rows += [IntradayCapability(product, mc + path, mode, anywhere, outputs, "supported", mc_note) for mode in modes]
    return tuple(barrier_rows) + tuple(pde_rows) + tuple(mc_rows) + (
        IntradayCapability(CashOrNothingDigitalOption, _ANALYTICAL + "digital_option_engine.DigitalOptionAnalyticalEngine",
                           "terminal", anywhere, price_only, "supported",
                           "integrated carry/variance via TradingClockVolSurface; zero variance priced as the exact forward limit"),
        IntradayCapability(SnowballOption, _QUAD_V2 + "SnowballQuadEngineV2", "discrete", anywhere, with_stats, "supported",
                           "exact Gaussian interval moments; a t=0 event under 'before' is decided at spot"),
        IntradayCapability(SnowballOption, _QUAD_V2 + "SnowballQuadEngineV2", "continuous", anywhere, price_only,
                           "unsupported", _CONTINUOUS_QUAD_NOTE),
        IntradayCapability(KnockInTerminationSnowballOption, _QUAD_V2 + "KITerminationSnowballQuadEngineV2", "discrete",
                           anywhere, with_stats, "supported",
                           "a knock-in ends the note and pays its settlement at the record's own settlement; several "
                           "knock-in records at one instant are refused by the engine"),
        IntradayCapability(PhoenixOption, _QUAD_V2 + "PhoenixQuadEngineV2", "discrete", anywhere, with_stats, "supported",
                           "realized coupons replay at their contractual amount; memory outstanding at the instant "
                           "needs equal periods (it reaches the twin as a count)"),
        IntradayCapability(PhoenixOption, _QUAD_V2 + "PhoenixQuadEngineV2", "continuous", anywhere, price_only,
                           "unsupported", _CONTINUOUS_QUAD_NOTE),
        IntradayCapability(KnockOutResetSnowballOption, _QUAD_V2 + "KOResetSnowballQuadEngineV2", "discrete", anywhere,
                           with_stats, "supported",
                           "absolute post-KI schedules; due fixings must be covered by the checkpoint (no tracker replay); "
                           "a separate reset trigger is carried as the checkpoint's trigger state"),
        IntradayCapability(KnockOutResetSnowballOption, _QUAD_V2 + "KOResetSnowballQuadEngineV2", "continuous", anywhere,
                           price_only, "unsupported", _CONTINUOUS_QUAD_NOTE),
    )


INTRADAY_CAPABILITIES: Tuple[IntradayCapability, ...] = _rows()


def find_capability(product, engine, *, monitoring: str) -> Optional[IntradayCapability]:
    path = engine_class_path(engine)
    for row in INTRADAY_CAPABILITIES:
        if type(product) is row.product_type and row.engine_class_path == path and row.monitoring == monitoring:
            return row
    return None


def _alternatives(product, monitoring):
    return sorted({r.engine_class_path.rsplit(".", 1)[-1] for r in INTRADAY_CAPABILITIES
                   if type(product) is r.product_type and r.monitoring == monitoring and r.status != "unsupported"})


def require_capability(product, engine, *, monitoring: str, outputs: Iterable[str] = ("price",)) -> IntradayCapability:
    """The matrix row for this combination, or ``CapabilityError`` naming the limitation and alternatives."""
    row = find_capability(product, engine, monitoring=monitoring)
    name = engine_class_path(engine).rsplit(".", 1)[-1]
    if row is None or row.status == "unsupported":
        alts = _alternatives(product, monitoring)
        why = f" ({row.note})" if row is not None and row.note else " (not in the intraday inventory)"
        raise CapabilityError(
            f"{name} has no intraday route for {type(product).__name__} with {monitoring} monitoring{why}. "
            f"Intraday alternatives: {alts or 'none'}.")
    missing = sorted(set(outputs) - set(row.outputs))
    if missing:
        raise CapabilityError(f"{name} intraday route for {type(product).__name__} does not deliver {missing}; "
                              f"available outputs: {sorted(row.outputs)}")
    return row


def render_capability_matrix() -> str:
    lines = ["| Product | Engine | Monitoring | Profiles | Outputs | Status | Note |",
             "|---|---|---|---|---|---|---|"]
    for r in INTRADAY_CAPABILITIES:
        lines.append(f"| {r.product_type.__name__} | {r.engine_class_path.rsplit('.', 1)[-1]} | {r.monitoring} | "
                     f"{', '.join(sorted(r.profiles))} | {', '.join(sorted(r.outputs))} | {r.status} | {r.note} |")
    return "\n".join(lines) + "\n"
