"""VOL_TENOR_VEGA bucketed points: PILLAR (default) or FORWARD_BUCKET bumps of the vol surface (spec 0.19.0 C7 / A6)."""

from copy import deepcopy
from typing import List

from quantark.asset.equity.riskmeasures.bucketed_coordinates.bump_plans import bucket_label, vol_plan
from quantark.asset.equity.riskmeasures.bucketed_greeks import (
    BucketedGreekCoordinate,
    BucketedGreekDifferenceMode,
    BucketedGreekPoint,
    default_tenor_buckets,
)
from quantark.util.exceptions import NumericalError, ValidationError


def calculate_points(
    calc, product, pricing_env, engine, request, mode
) -> List[BucketedGreekPoint]:
    """VOL_TENOR_VEGA points under ``request.bump_shape`` (spec 0.19.0 C7 / A6; plans in ``bump_plans``)."""
    from quantark.volmodels.heston import HestonParams

    if isinstance(getattr(engine, "model_params", None), HestonParams):
        engine_name = type(engine).__name__
        if "SLV" in engine_name:
            raise ValidationError(
                "VOL_TENOR_VEGA bumps pricing_env.vol_surface directly; "
                "SLV market vega requires local-vol/leverage recalibration. "
                "Request MARKET_IV_VEGA instead."
            )
        raise ValidationError(
            "VOL_TENOR_VEGA bumps pricing_env.vol_surface directly; "
            "Heston uses model params calibrated from market IV. "
            "Request MARKET_IV_VEGA instead."
        )
    if pricing_env.vol_surface is None:
        raise ValidationError("vol_surface is required for bucketed vega.")
    if mode not in (
        BucketedGreekDifferenceMode.ONE_SIDED_UP,
        BucketedGreekDifferenceMode.CENTRAL,
    ):
        raise ValidationError(
            f"unsupported VOL_TENOR_VEGA difference mode: {mode.value}"
        )

    maturity = product.get_maturity(pricing_env)
    explicit = request.tenor_buckets is not None
    buckets = tuple(request.tenor_buckets) if explicit else tuple(default_tenor_buckets(maturity))
    plan = vol_plan(pricing_env.vol_surface, request.bump_shape, buckets, explicit, maturity,
                    float(request.vol_bump))
    if plan.native:
        # spec WP3.3: no explicit buckets on a market with pillars -- central node bumps (no window-step
        # calendar-arb discontinuities on dense grids), one-sided fallback recorded
        return _node_aligned_points(calc, product, pricing_env, engine, request, plan)
    return _bucket_points(calc, product, pricing_env, engine, request, mode, plan)


def _bucket_points(calc, product, pricing_env, engine, request, mode, plan) -> List[BucketedGreekPoint]:
    """One point per slot of a converted plan (D10 pillar form, A9 forward buckets, a grid's rows at explicit
    bucket ends), in the requested difference mode; both legs price on ``plan.base``."""
    base_env = deepcopy(pricing_env)
    plan.assign(base_env, plan.base)
    bump_engine = calc._resolve_bump_engine(product, base_env, engine)
    base_price = bump_engine.price(product, base_env)
    vol_bump = float(request.vol_bump)
    points: List[BucketedGreekPoint] = []
    for slot in plan.slots:
        up_env = deepcopy(pricing_env)
        plan.assign(up_env, slot.up)
        up_price = bump_engine.price(product, up_env)
        if mode == BucketedGreekDifferenceMode.ONE_SIDED_UP:
            down_price = None
            derivative = (up_price - base_price) / vol_bump
            diff_mode = BucketedGreekDifferenceMode.ONE_SIDED_UP.value
        else:
            down_env = deepcopy(pricing_env)
            plan.assign(down_env, slot.down)
            down_price = bump_engine.price(product, down_env)
            derivative = (up_price - down_price) / (2.0 * vol_bump)
            diff_mode = BucketedGreekDifferenceMode.CENTRAL.value
        points.append(
            _vol_tenor_vega_point(
                slot=slot,
                derivative=derivative,
                bump_size=vol_bump,
                base_price=base_price,
                up_price=up_price,
                down_price=down_price,
                difference_mode=diff_mode,
                plan=plan,
            )
        )
    return points


def _node_aligned_points(
    calc, product, pricing_env, engine, request, plan
) -> List[BucketedGreekPoint]:
    """Central node-vol bumps on the market's own pillars (term ATM curve nodes, grid maturity rows), one point
    per CALIBRATED node, reported per +1 vol pt (spec WP3.3). If a down bump
    produces negative forward variance (calendar arbitrage on the pricing
    grid), fall back to one-sided-up and record the adjustment."""
    vol_bump = float(request.vol_bump)
    bump_engine = calc._resolve_bump_engine(product, pricing_env, engine)
    base_price = bump_engine.price(product, pricing_env)
    points: List[BucketedGreekPoint] = []
    for slot in plan.slots:
        def _try_price(surface):
            env = deepcopy(pricing_env)
            plan.assign(env, surface)
            try:
                return bump_engine.price(product, env), None
            except NumericalError as exc:
                # negative forward variance: this bump direction is not
                # representable on the pricing grid (calendar arbitrage)
                return None, str(exc)

        up_price, up_error = _try_price(slot.up)
        down_price, down_error = _try_price(slot.down)
        adjusted = up_price is None or down_price is None
        status, error = "ok", None
        if up_price is not None and down_price is not None:
            derivative = (up_price - down_price) / (2.0 * vol_bump)
            pnl = (up_price - down_price) / 2.0
            diff_mode = BucketedGreekDifferenceMode.CENTRAL.value
        elif up_price is not None:
            # one-sided-up is explicitly allowed when recorded (§6.3)
            derivative = (up_price - base_price) / vol_bump
            pnl = up_price - base_price
            diff_mode = BucketedGreekDifferenceMode.ONE_SIDED_UP.value
        elif down_price is not None:
            derivative = (base_price - down_price) / vol_bump
            pnl = base_price - down_price
            diff_mode = "one_sided_down"
        else:
            derivative, pnl = None, None
            diff_mode = BucketedGreekDifferenceMode.CENTRAL.value
            status = "failed"
            error = f"up: {up_error}; down: {down_error}"
        points.append(
            BucketedGreekPoint(
                coordinate=BucketedGreekCoordinate.VOL_TENOR_VEGA,
                name=f"vol_tenor_vega.{slot.label}",
                reported=(
                    None if derivative is None else derivative * 0.01
                ),
                derivative=derivative,
                pnl=pnl,
                bump_size=vol_bump,
                convention_scale=0.01,
                base_price=float(base_price),
                up_price=None if up_price is None else float(up_price),
                down_price=(
                    None if down_price is None else float(down_price)
                ),
                difference_mode=diff_mode,
                status=status,
                error=error,
                maturity=slot.maturity,
                extrapolated_tail=slot.extrapolated_tail,
                metadata={
                    "unit": "per_1volpt",
                    "source": plan.source,
                    "rebuild_rule": plan.rebuild_rule,
                    "adjusted_to_one_sided": adjusted,
                    "roles_inferred": plan.roles_inferred,
                },
            )
        )
    return points


def _vol_tenor_vega_point(
    *,
    slot,
    derivative,
    bump_size,
    base_price,
    up_price,
    down_price,
    difference_mode,
    plan,
) -> BucketedGreekPoint:
    if difference_mode == BucketedGreekDifferenceMode.CENTRAL.value:
        pnl = (up_price - down_price) / 2.0
    else:
        pnl = up_price - base_price
    return BucketedGreekPoint(
        coordinate=BucketedGreekCoordinate.VOL_TENOR_VEGA,
        name=f"vol_tenor_vega.{slot.label}",
        reported=derivative * 0.01,
        derivative=derivative,
        pnl=pnl,
        bump_size=float(bump_size),
        convention_scale=0.01,
        base_price=float(base_price),
        up_price=float(up_price),
        down_price=None if down_price is None else float(down_price),
        difference_mode=difference_mode,
        bucket=None if slot.bucket is None else bucket_label(slot.bucket),
        maturity=slot.maturity,
        metadata={"source": plan.source, "rebuild_rule": plan.rebuild_rule},
    )
