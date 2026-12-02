"""Greek bumps as framework scenario cells (spec 2026-07-20).

Mirrors ``EquityPosition.get_trade_risk`` and
``GreeksCalculator.calculate_numerical_greeks`` OPERATION-FOR-OPERATION so
greeks assembled from cell values are bitwise-equal to the originals
(``test/execution/test_greek_bump_cells.py``). Any numerical difference
introduced here is a parity bug by definition — diagnose, never tolerate.

Shape: a registered factory resolves one row/trade into a ``TradeState``
(the per-plan base); the same-type transformer ``greek-bump/v1`` applies
one bump per cell (real component attribution: spot/vol/rate/div/time);
the float runner ``greek-value/v1`` performs exactly one solve per cell.
Assembly back into greek dictionaries is plain arithmetic on the parent.
"""
import dataclasses
from copy import deepcopy
from typing import Sequence

from quantark.execution.scenario import registries
from quantark.util.fixings import freeze_missing_fixings
from quantark.util.numerical import is_zero

__all__ = [
    "GREEK_BUMP_TRANSFORMER_ID",
    "GREEK_VALUE_RUNNER_ID",
    "GreekBumpCell",
    "TradeState",
    "apply_greek_bump",
    "assemble_product_greeks",
    "assemble_trade_greeks",
    "greek_bump_cells",
    "greek_bump_transform",
    "run_greek_bump",
]

GREEK_BUMP_TRANSFORMER_ID = "greek-bump/v1"
GREEK_VALUE_RUNNER_ID = "greek-value/v1"

_BUMP_IDS = ("base", "spot_up", "spot_down", "vol_up", "rate_up", "div_up",
             "theta")


@dataclasses.dataclass
class TradeState:
    """Resolved per-trade base the bump transformer mutates (same type in,
    same type out; never in place — the planner's purity check verifies).

    ``cash_legs`` are resolved to ``pricing_env``'s valuation date (the
    ``LegClock.VALUATION`` frame): for a dated position whose legs count from
    the trade's initial date, pass ``position.on_valuation_clock(env).cash_legs``."""

    product: object
    pricing_env: object
    cash_legs: tuple
    engine: object
    streams: object
    quantity: float
    greeks_params: object
    warnings: tuple = ()
    theta_degenerate: bool = False
    theta_shift: object = None
    #: ``FoldMode`` to fold the cash legs into each cell's solve (cash-leg folding spec D11d);
    #: ``None`` keeps the event-distribution cells, bitwise.
    fold_mode: object = None


@dataclasses.dataclass(frozen=True)
class GreekBumpCell:
    bump_id: str
    greeks_served: frozenset
    mutation_tags: frozenset


_CELL_TABLE = {
    "spot_up": (frozenset({"delta", "gamma"}), frozenset({"spot"})),
    "spot_down": (frozenset({"delta", "gamma"}), frozenset({"spot"})),
    "vol_up": (frozenset({"vega"}), frozenset({"vol"})),
    "rate_up": (frozenset({"rho"}), frozenset({"rate"})),
    "div_up": (frozenset({"dividend_rho"}), frozenset({"div"})),
    "theta": (frozenset({"theta"}), frozenset({"time"})),
}


def greek_bump_cells(greeks: Sequence[str]) -> tuple:
    """Minimal cell set serving the requested greeks; base always first.

    Unknown greek names fail closed (code-gate finding 2026-07-20) —
    the calculator raises ValidationError for them, and a silently
    dropped greek would be an incomplete risk report."""
    requested = set(greeks)
    supported = {"price"}
    for served, _tags in _CELL_TABLE.values():
        supported |= served
    unknown = requested - supported
    if unknown:
        from quantark.util.exceptions import ValidationError

        raise ValidationError(
            f"Unknown greek name(s) for bump cells: {sorted(unknown)}; "
            f"supported: {sorted(supported)}"
        )
    cells = [GreekBumpCell("base", frozenset({"price"}), frozenset())]
    for bump_id in _BUMP_IDS[1:]:
        served, tags = _CELL_TABLE[bump_id]
        if served & requested:
            cells.append(GreekBumpCell(bump_id, served, tags))
    return tuple(cells)


def _greeks_calculator(state: TradeState):
    from quantark.asset.equity.riskmeasures import GreeksCalculator

    return GreeksCalculator(params=state.greeks_params)


def _is_mtm_futures(product, engine) -> bool:
    """True when ``engine`` prices ``product`` as an active mark-to-market Futures."""
    fn = getattr(engine, "is_mtm_futures", None)
    return bool(callable(fn) and fn(product))


def apply_greek_bump(bump_id: str, state: TradeState, gc) -> TradeState:
    """Same-type bump application; every mutation is the verbatim
    convention of get_trade_risk / calculate_numerical_* (see module doc)."""
    bc = gc._bump_config
    env = state.pricing_env
    product = state.product
    if bump_id == "base":
        return state
    # Linear products and active MTM futures short-circuit BEFORE any bump
    # logic in the calculator (including theta's date validation) — mirror
    # that: no mutation is ever applied, the runner emits the marker.
    if not state.cash_legs and (
        getattr(product, "is_linear", False)
        or _is_mtm_futures(product, state.engine)
    ):
        return state
    if bump_id in ("spot_up", "spot_down"):
        direction = 1.0 if bump_id == "spot_up" else -1.0
        env2 = deepcopy(env)
        env2.spot_quote.spot *= 1.0 + direction * bc.spot_bump
        # A missing past fixing is history: decided at the BASE spot, never the bumped one (user decision
        # 2026-10-09). The base cell's own pricing has already warned about it.
        product2 = freeze_missing_fixings(product, env, warn=False)
        return dataclasses.replace(state, pricing_env=env2, product=product2)
    T = product.get_maturity(env)
    if bump_id == "vol_up":
        from quantark.asset.equity.product.deltaone import BaseDeltaOneProduct

        if env.vol_surface is None and isinstance(product, BaseDeltaOneProduct):
            return state
        strike = getattr(product, "strike", env.spot)
        cur_vol = gc._bump_unit_vol(env, strike, T)
        env2 = gc._build_vol_bumped_env(
            env, product, cur_vol, bc.vol_bump, direction=1.0
        )
        return dataclasses.replace(state, pricing_env=env2)
    if bump_id == "rate_up":
        env2 = gc._build_rate_bumped_env(env, bc.rate_bump, direction=1.0)
        return dataclasses.replace(state, pricing_env=env2)
    if bump_id == "div_up":
        cur_div = 0.0 if is_zero(T) else env.get_div_yield(T)
        env2 = gc._build_div_bumped_env(
            env, product, cur_div, bc.div_bump, direction=1.0
        )
        return dataclasses.replace(state, pricing_env=env2)
    if bump_id == "theta":
        return _apply_theta_bump(state, gc)
    raise ValueError(f"unknown bump_id {bump_id!r}")


def _apply_theta_bump(state: TradeState, gc) -> TradeState:
    """Verbatim _trade_theta / calculate_numerical_theta time shift,
    including every degenerate early-out (returned as a flag so the
    assembler can emit the identical 0.0)."""
    from quantark.asset.equity.riskmeasures.greeks.theta_shift import (
        shift_cash_legs,
        shift_for_theta,
    )

    bc = gc._bump_config
    env = state.pricing_env
    product = state.product
    bumped_date, time_bump, resolved_mode = gc._advance_theta_bump(
        env, bc.time_bump_days, getattr(bc, "time_bump_mode", "auto")
    )
    current_maturity = product.get_maturity(env)
    if time_bump <= 0.0:
        if current_maturity <= 0.0:
            return dataclasses.replace(state, theta_degenerate=True)
        if resolved_mode == "business_days":
            from quantark.util.exceptions import ValidationError

            raise ValidationError(
                "Business-day theta bump did not advance time: "
                f"valuation_date={env.valuation_date}, "
                f"bumped_date={bumped_date}, "
                f"time_bump_days={bc.time_bump_days}"
            )
        return dataclasses.replace(state, theta_degenerate=True)
    if current_maturity <= time_bump:
        return dataclasses.replace(state, theta_degenerate=True)
    # spec 2026-10-07 theta boundary: t0's outcome carried, t1's observation
    # kept; the cell prices the shift (bumped_value / bumped_trade_value).
    shift = shift_for_theta(product, env, time_bump, bumped_date)
    return dataclasses.replace(
        state, product=shift.product, pricing_env=shift.env,
        cash_legs=tuple(shift_cash_legs(state.cash_legs, time_bump)),
        theta_shift=shift,
    )


def greek_bump_transform(base: TradeState, parameters: dict) -> TradeState:
    gc = _greeks_calculator(base)
    return apply_greek_bump(parameters["bump_id"], base, gc)


def _describe(obj):
    """A params market object's fingerprintable VALUE identity: its ``describe()`` (spec 0.19.0 T9 -- params
    declares it, execution does not test classes); an object without one is returned AS IS (the fingerprinter
    canonicalises it when it can, else reports None, which the planner reads as conservative invalidation)."""
    probe = getattr(obj, "describe", None)
    return probe() if callable(probe) else obj


def _vol_summary(env):
    """Fingerprintable VALUE identity of the vol surface (see _rate_summary): a flat vol is its float, a
    default-menu term vol its pillars, an adjusted surface never its unadjusted base's description."""
    return _describe(env.vol_surface)


def _rate_summary(env):
    """Fingerprintable VALUE identity of the rate curve.

    The planner attributes a cell's mutation to a tag by fingerprinting each
    declared component before and after the bump (spec 10.2), so a summary
    must differ whenever the curve's VALUES differ: a flat curve is its rate
    (a float, bitwise the legacy summary), a pillar curve is its class, (tenor,
    rate) pillars, scheme and clock anchor — the rates alone would read two
    curves with the same rates at different tenors as equal — and a
    zero-shifted curve is its unshifted identity plus the shift, so a bumped
    term curve is distinguishable from its base and from another bump size
    (``RateCurve.describe``).

    A family that declares no description is returned AS IS: the
    fingerprinter canonicalises it when it can (a value dataclass) and
    otherwise reports None, which the planner reads as conservative
    invalidation. Returning None here would be wrong — None fingerprints
    fine, so two unknown objects would compare "unchanged".
    """
    return _rate_curve_summary(env.rate_curve)


def _rate_curve_summary(curve):
    """See ``_rate_summary``: the curve's ``describe()`` (a non-zero ``zero_shift`` wraps the unadjusted
    description as ``("zero_shift", description, shift)``)."""
    return _describe(curve)


def _div_summary(env):
    """Fingerprintable VALUE identity of the carry object (see _rate_summary);
    no dividend and a zero flat yield are the same value. A flat yield is its
    constant and a default-menu dividend curve its nodes (the values the
    pre-0.19.0 classes summarised to); anything else is the object itself."""
    dy = env.div_yield
    if dy is None:
        return 0.0
    return _describe(dy)


_COMPONENTS = (
    ("spot", lambda s: float(s.pricing_env.spot)),
    ("vol", lambda s: _vol_summary(s.pricing_env)),
    ("rate", lambda s: _rate_summary(s.pricing_env)),
    ("div", lambda s: _div_summary(s.pricing_env)),
    ("time", lambda s: str(s.pricing_env.valuation_date)),
)


def _unit_notional(state: TradeState, env) -> float:
    """Mirror EquityPosition._get_unit_notional (per-solve, on the env the
    solve used — exactly as get_trade_risk's reprice())."""
    from quantark.portfolio.equity.position import EquityPosition

    pos = EquityPosition(
        product=state.product,
        quantity=state.quantity,
        entry_price=float(getattr(state.product, "initial_price", 0.0) or 0.0),
        underlying="OTC",
        engine=state.engine,
        entry_timestamp=env.valuation_date,
        cash_legs=list(state.cash_legs),
    )
    return pos._get_unit_notional(env)


def run_greek_bump(bump_id: str, base: TradeState, bumped: TradeState,
                   gc) -> dict:
    """Exactly one solve, mirroring the source loops:

    - cash-leg trades: ``price_with_events`` on the FROZEN bump context
      resolved against the BASE state (get_trade_risk §11.4) for every
      cell including base;
    - legless trades: base cell prices on the ORIGINAL engine (v023's
      ``raw_price``), bump cells on the resolved bump context
      (calculate_numerical_greeks).
    """
    from quantark.asset.equity.riskmeasures.greeks.theta_shift import (
        bumped_trade_value,
        bumped_value,
    )
    from quantark.cashleg.leg_valuator import value_leg

    if bumped.theta_degenerate:
        if base.cash_legs and base.fold_mode is not None:
            return {"degenerate": 1.0, "npv": 0.0, "leg_sum": 0.0, "total": 0.0, "per_leg": ()}
        return {"degenerate": 1.0, "npv": 0.0, "leg_sum": 0.0}
    if base.cash_legs and base.fold_mode is not None:
        return _run_folded_greek_bump(bump_id, base, bumped, gc)
    if base.cash_legs:
        bump_engine = gc._resolve_bump_engine(
            base.product, base.pricing_env, base.engine
        )
        mtm_meta = {}
        if _is_mtm_futures(base.product, bump_engine):
            mtm = bump_engine.mtm_futures_greeks(base.product, base.pricing_env)
            mtm_meta = {
                "mtm_futures": 1.0,
                "mtm_delta": float(mtm["delta"]),
                "mtm_div_rho": float(mtm["dividend_rho"]),
            }
        if bumped.theta_shift is not None:
            npv, leg_sum = bumped_trade_value(
                bump_engine, bumped.theta_shift, base.cash_legs,
                streams=base.streams,
                unit_of=lambda env: _unit_notional(base, env),
            )
            return {"degenerate": 0.0, "npv": npv, "leg_sum": leg_sum, **mtm_meta}
        result = bump_engine.price_with_events(
            bumped.product, bumped.pricing_env, streams=base.streams
        )
        unit = _unit_notional(base, bumped.pricing_env)
        legs = bumped.cash_legs if bump_id == "theta" else base.cash_legs
        out = {"degenerate": 0.0, "npv": float(result.npv), **mtm_meta}
        leg_sum = 0.0
        # Ordered (name, direction, pv) tuples — leg_id is a per-instance
        # UUID and cannot key anything across process rebuilds; v023 itself
        # aggregates leg PVs by NAME.
        per_leg = []
        for leg in legs:
            pv = float(
                value_leg(leg, result.event_distribution,
                          bumped.pricing_env, unit)
            )
            leg_sum += pv
            per_leg.append((str(leg.name), str(leg.direction), pv))
        out["leg_sum"] = leg_sum
        if bump_id == "base":
            out["per_leg"] = tuple(per_leg)
        return out
    # Linear (delta-one) products: mirror calculate_numerical_greeks'
    # is_linear short circuit (code-gate finding 2026-07-20) — bump cells
    # never solve, and assembly reproduces _greeks_for_linear.
    if getattr(base.product, "is_linear", False):
        if bump_id == "base":
            price = float(base.engine.price(base.product, base.pricing_env))
            return {"degenerate": 0.0, "npv": price, "leg_sum": 0.0,
                    "linear": 1.0}
        return {"degenerate": 0.0, "npv": 0.0, "leg_sum": 0.0, "linear": 1.0}
    if _is_mtm_futures(base.product, base.engine):
        mtm = base.engine.mtm_futures_greeks(base.product, base.pricing_env)
        npv = float(mtm["price"]) if bump_id == "base" else 0.0
        return {
            "degenerate": 0.0,
            "npv": npv,
            "leg_sum": 0.0,
            "mtm_futures": 1.0,
            "mtm_delta": float(mtm["delta"]),
            "mtm_div_rho": float(mtm["dividend_rho"]),
        }
    if bump_id == "base":
        price = float(base.engine.price(base.product, base.pricing_env))
    else:
        bump_engine = gc._resolve_bump_engine(
            base.product, base.pricing_env, base.engine
        )
        if bumped.theta_shift is not None:
            price = bumped_value(bump_engine, bumped.theta_shift)
        else:
            price = float(
                bump_engine.price(bumped.product, bumped.pricing_env)
            )
    return {"degenerate": 0.0, "npv": price, "leg_sum": 0.0}


def _run_folded_greek_bump(bump_id, base, bumped, gc) -> dict:
    """One folded cell: ``EquityPosition._folded_trade_risk``'s valuation of this bump.

    TOTAL is one folded solve; DRILLDOWN adds the plain solve and one folded solve per
    event-dependent leg (the "exactly one solve" contract is the event route's). ``per_leg``
    holds ``(name, direction, value)`` in leg order on every cell.
    """
    from quantark.asset.equity.riskmeasures.greeks.theta_shift import bumped_trade_value_folded
    from quantark.cashleg.folding import FoldMode, folded_trade_value

    mode = base.fold_mode
    bump_engine = gc._resolve_bump_engine(base.product, base.pricing_env, base.engine)
    if bumped.theta_shift is not None:
        value = bumped_trade_value_folded(
            bump_engine, bumped.theta_shift, base.cash_legs, quantity=base.quantity,
            unit_of=lambda env: _unit_notional(base, env), mode=mode,
        )
    else:
        value = folded_trade_value(
            bump_engine, bumped.product, bumped.pricing_env, base.cash_legs,
            quantity=base.quantity, unit_notional=_unit_notional(base, bumped.pricing_env), mode=mode,
        )
    per_leg = ()
    if mode is FoldMode.DRILLDOWN:
        per_leg = tuple(
            (str(leg.name), str(leg.direction), float(value.per_leg.get(leg.leg_id, 0.0)))
            for leg in base.cash_legs
        )
    return {
        "degenerate": 0.0,
        "npv": 0.0 if value.npv is None else float(value.npv),
        "leg_sum": 0.0,
        "total": float(value.total),
        "per_leg": per_leg,
    }


def _assemble_folded_trade_greeks(base_values, bump_values, *, quantity, spot,
                                  bump_config, requested, fold_mode) -> dict:
    """Verbatim ``EquityPosition._folded_trade_risk`` arithmetic on folded cell values."""
    from quantark.cashleg.folding import FoldMode

    bc = bump_config
    q = float(quantity)
    drill = fold_mode is FoldMode.DRILLDOWN
    base = base_values
    n_legs = len(base["per_leg"])
    total_g = {"price": base["total"]}
    product_g = {"price": q * base["npv"]} if drill else {}
    leg_g = [{} for _ in range(n_legs)]

    def leg(values, i):
        return values["per_leg"][i][2]

    def record(name, f_total, f_npv, f_leg):
        total_g[name] = f_total
        if drill:
            product_g[name] = q * f_npv
            for i in range(n_legs):
                leg_g[i][name] = f_leg(i)

    if {"delta", "gamma"} & requested:
        h = spot * bc.spot_bump
        up, dn = bump_values["spot_up"], bump_values["spot_down"]
        if "delta" in requested:
            record(
                "delta", (up["total"] - dn["total"]) / (2.0 * h),
                drill and (up["npv"] - dn["npv"]) / (2.0 * h),
                lambda i: (leg(up, i) - leg(dn, i)) / (2.0 * h),
            )
        if "gamma" in requested:
            record(
                "gamma", (up["total"] - 2.0 * base["total"] + dn["total"]) / h**2,
                drill and (up["npv"] - 2.0 * base["npv"] + dn["npv"]) / h**2,
                lambda i: (leg(up, i) - 2.0 * leg(base, i) + leg(dn, i)) / h**2,
            )

    def one_sided(name, bumped, scale):
        record(
            name, (bumped["total"] - base["total"]) * scale,
            drill and (bumped["npv"] - base["npv"]) * scale,
            lambda i: (leg(bumped, i) - leg(base, i)) * scale,
        )

    if "vega" in requested:
        one_sided("vega", bump_values["vol_up"], 1.0)
    if "rho" in requested:
        one_sided("rho", bump_values["rate_up"], 0.01 / bc.rate_bump)
    if "dividend_rho" in requested:
        one_sided("dividend_rho", bump_values["div_up"], 0.01 / bc.div_bump)
    if "theta" in requested:
        tv = bump_values["theta"]
        if tv["degenerate"]:
            record("theta", 0.0, drill and 0.0, lambda i: 0.0)
        else:
            record(
                "theta", tv["total"] - base["total"],
                drill and (tv["npv"] - base["npv"]),
                lambda i: leg(tv, i) - leg(base, i),
            )
    if not drill:
        return {"product": {}, "total": total_g, "leg_pvs": (), "leg_greeks": ()}
    return {
        "product": product_g,
        "total": total_g,
        "leg_pvs": tuple(base["per_leg"]),
        "leg_greeks": tuple(
            (name, direction, leg_g[i]) for i, (name, direction, _pv) in enumerate(base["per_leg"])
        ),
    }


def assemble_trade_greeks(base_values, bump_values, *, quantity, spot,
                          bump_config, requested, fold_mode=None) -> dict:
    """Verbatim get_trade_risk arithmetic on (npv, leg_sum) pairs.

    With ``fold_mode`` the cells are folded ones and the arithmetic is the folded
    position's (cash-leg folding spec D11d); ``leg_greeks`` then lists each leg's greeks.
    """
    if fold_mode is not None:
        return _assemble_folded_trade_greeks(
            base_values, bump_values, quantity=quantity, spot=spot,
            bump_config=bump_config, requested=requested, fold_mode=fold_mode,
        )
    bc = bump_config
    q = float(quantity)
    base_npv = base_values["npv"]
    base_legs = base_values["leg_sum"]
    product_g = {"price": q * base_npv}
    total_g = {"price": q * base_npv + base_legs}
    mtm_sample = next(
        (v for v in (base_values, *bump_values.values()) if v.get("mtm_futures")),
        None,
    )

    def record(name, d_npv, d_legs):
        product_g[name] = q * d_npv
        total_g[name] = q * d_npv + d_legs

    if {"delta", "gamma"} & requested:
        h = spot * bc.spot_bump
        nu = bump_values["spot_up"]["npv"]
        lu = bump_values["spot_up"]["leg_sum"]
        nd = bump_values["spot_down"]["npv"]
        ld = bump_values["spot_down"]["leg_sum"]
        if "delta" in requested:
            d_npv = (
                float(mtm_sample["mtm_delta"])
                if mtm_sample is not None
                else (nu - nd) / (2.0 * h)
            )
            record("delta", d_npv, (lu - ld) / (2.0 * h))
        if "gamma" in requested:
            d_npv = (
                0.0
                if mtm_sample is not None
                else (nu - 2.0 * base_npv + nd) / h**2
            )
            record("gamma", d_npv, (lu - 2.0 * base_legs + ld) / h**2)
    if "vega" in requested:
        nv = bump_values["vol_up"]["npv"]
        lv = bump_values["vol_up"]["leg_sum"]
        d_npv = 0.0 if mtm_sample is not None else nv - base_npv
        record("vega", d_npv, lv - base_legs)
    if "rho" in requested:
        nr = bump_values["rate_up"]["npv"]
        lr = bump_values["rate_up"]["leg_sum"]
        scale = 0.01 / bc.rate_bump
        d_npv = 0.0 if mtm_sample is not None else (nr - base_npv) * scale
        record("rho", d_npv, (lr - base_legs) * scale)
    if "dividend_rho" in requested:
        nd_ = bump_values["div_up"]["npv"]
        ld_ = bump_values["div_up"]["leg_sum"]
        scale = 0.01 / bc.div_bump
        d_npv = (
            float(mtm_sample["mtm_div_rho"])
            if mtm_sample is not None
            else (nd_ - base_npv) * scale
        )
        record("dividend_rho", d_npv, (ld_ - base_legs) * scale)
    if "theta" in requested:
        tv = bump_values["theta"]
        if tv["degenerate"]:
            product_g["theta"], total_g["theta"] = 0.0, 0.0
        else:
            npv_t, legs_t = tv["npv"], tv["leg_sum"]
            if mtm_sample is not None:
                product_g["theta"] = 0.0
                total_g["theta"] = legs_t - base_legs
            else:
                product_g["theta"] = q * (npv_t - base_npv)
                total_g["theta"] = q * (npv_t - base_npv) + (legs_t - base_legs)
    return {
        "product": product_g,
        "total": total_g,
        "leg_pvs": tuple(base_values.get("per_leg", ())),
    }


def assemble_product_greeks(*, base_price, bump_values, spot, bump_config,
                            requested) -> dict:
    """Verbatim calculate_numerical_greeks arithmetic (BUMP mode):
    central delta/gamma via _calculate_sensitivity(scale=spot), one-sided
    vega raw P&L, one-sided rho/dividend_rho with the single 0.01/bump
    rescale, theta as a difference with degenerate zero."""
    bc = bump_config
    # Linear short circuit (code-gate finding 2026-07-20): verbatim
    # _greeks_for_linear + the requested-set filtering of
    # calculate_numerical_greeks (missing keys default to 0.0).
    if any(v.get("linear") for v in bump_values.values()):
        linear = {
            "price": base_price,
            "delta": 1.0,
            "gamma": 0.0,
            "vega": 0.0,
            "theta": 0.0,
            "convexity_theta": 0.0,
            "r_theta": 0.0,
            "q_theta": 0.0,
            "rho": 0.0,
            "dividend_rho": 0.0,
        }
        for extra in sorted(requested):
            linear.setdefault(extra, 0.0)
        return {key: linear[key] for key in linear if key in requested}
    if any(v.get("mtm_futures") for v in bump_values.values()):
        sample = next(v for v in bump_values.values() if v.get("mtm_futures"))
        mtm = {
            "price": base_price,
            "delta": float(sample["mtm_delta"]),
            "gamma": 0.0,
            "vega": 0.0,
            "theta": 0.0,
            "convexity_theta": 0.0,
            "r_theta": 0.0,
            "q_theta": 0.0,
            "rho": 0.0,
            "dividend_rho": float(sample["mtm_div_rho"]),
        }
        for extra in sorted(requested):
            mtm.setdefault(extra, 0.0)
        return {key: mtm[key] for key in mtm if key in requested}
    out = {}
    if "price" in requested:
        out["price"] = base_price
    if {"delta", "gamma"} & requested:
        up = bump_values["spot_up"]["npv"]
        down = bump_values["spot_down"]["npv"]
        if "delta" in requested:
            out["delta"] = (up - down) / (2.0 * spot * bc.spot_bump)
        if "gamma" in requested:
            out["gamma"] = (up - 2.0 * base_price + down) / (
                spot * bc.spot_bump
            ) ** 2
    if "vega" in requested:
        out["vega"] = bump_values["vol_up"]["npv"] - base_price
    if "theta" in requested:
        tv = bump_values["theta"]
        out["theta"] = 0.0 if tv["degenerate"] else tv["npv"] - base_price
    if "rho" in requested:
        raw = bump_values["rate_up"]["npv"] - base_price
        out["rho"] = raw * (0.01 / bc.rate_bump)
    if "dividend_rho" in requested:
        raw = bump_values["div_up"]["npv"] - base_price
        out["dividend_rho"] = raw * (0.01 / bc.div_bump)
    return out


def greek_value_runner(cell, resolved, child_context):
    """value_kind='float' cell runner: one solve + deterministic manifest."""
    parameters = dict(cell.parameters)
    base = resolved.base_inputs
    bumped = resolved.transformed
    gc = _greeks_calculator(base)
    values = run_greek_bump(parameters["bump_id"], base, bumped, gc)
    economics = [
        ("npv", values["npv"]),
        ("leg_sum", values["leg_sum"]),
        ("degenerate", values["degenerate"]),
        ("linear", values.get("linear", 0.0)),
        ("spot", float(base.pricing_env.spot)),
    ]
    if values.get("mtm_futures"):
        economics.append(("mtm_futures", values["mtm_futures"]))
        economics.append(("mtm_delta", values["mtm_delta"]))
        economics.append(("mtm_div_rho", values["mtm_div_rho"]))
    if "total" in values:                               # a folded cell (spec D11d) only
        economics.append(("total", values["total"]))
    for i, (name, direction, pv) in enumerate(values.get("per_leg", ())):
        economics.append((f"leg_pv::{i}", pv))
        economics.append((f"leg_name::{i}", name))
        economics.append((f"leg_dir::{i}", direction))
    for i, warning in enumerate(base.warnings):
        economics.append((f"warning::{i}", str(warning)))
    from quantark.execution.cache.fingerprint import try_fingerprint
    from quantark.execution.manifest import build_versions, platform_tag

    manifest_fp = try_fingerprint(
        (GREEK_VALUE_RUNNER_ID, parameters["bump_id"], cell.cell_fingerprint,
         build_versions(), platform_tag())
    )
    # a folded cell's value is its trade total (spec D11d); event cells keep the npv
    return values.get("total", values["npv"]), tuple(economics), manifest_fp


if __name__ == "quantark.execution.greeks":
    registries.register_transformer(
        GREEK_BUMP_TRANSFORMER_ID, greek_bump_transform,
        allowed_tags=frozenset({"spot", "vol", "rate", "div", "time"}),
        components=_COMPONENTS,
        covered_fields=None,
    )
    registries.register_runner(
        GREEK_VALUE_RUNNER_ID, greek_value_runner, value_kind="float"
    )
