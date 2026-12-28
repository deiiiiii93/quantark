"""CARRY_RHOQ bucketed points + public futures rhoq bucket table: PILLAR (default) or FORWARD_BUCKET bumps of the
carry object (spec 0.19.0 C7 / A6; plans in ``bump_plans``)."""

from copy import deepcopy
from typing import Dict, List, Optional

from quantark.asset.equity.engine.base_engine import BaseEngine
from quantark.asset.equity.product.base_equity_product import BaseEquityProduct
from quantark.asset.equity.riskmeasures.bucketed_coordinates.bump_plans import bucket_label, carry_plan
from quantark.asset.equity.riskmeasures.bucketed_greeks import (
    BucketedBumpShape,
    BucketedGreekCoordinate,
    BucketedGreekDifferenceMode,
    BucketedGreekPoint,
    TenorBucket,
    default_tenor_buckets,
)
from quantark.priceenv import PricingEnvironment
from quantark.util.exceptions import ValidationError


def calculate_points(
    calc, product, pricing_env, engine, request, mode
) -> List[BucketedGreekPoint]:
    div_bump = request.carry_bump or calc._bump_config.div_bump
    if request.futures_curve is not None:
        if mode == BucketedGreekDifferenceMode.ONE_SIDED_UP:
            return _futures_one_sided_points(
                calc, product, pricing_env, engine, request, div_bump
            )
        if mode == BucketedGreekDifferenceMode.CENTRAL:
            return _futures_central_points(
                calc, product, pricing_env, engine, request, div_bump
            )
        raise ValidationError(
            f"unsupported CARRY_RHOQ difference mode: {mode.value}"
        )
    return _generic_points(
        calc, product, pricing_env, engine, request, mode, div_bump
    )


def _futures_one_sided_points(
    calc, product, pricing_env, engine, request, div_bump
) -> List[BucketedGreekPoint]:
    rows = calculate_futures_rhoq_buckets(
        calc,
        product,
        pricing_env,
        engine,
        request.futures_curve,
        mode=request.futures_carry_mode,
        div_bump=div_bump,
        bump_shape=request.bump_shape,
    )
    points: List[BucketedGreekPoint] = []
    for row in rows:
        reported = float(row["rhoq_bucket"])
        derivative = reported / 0.01
        points.append(
            BucketedGreekPoint(
                coordinate=BucketedGreekCoordinate.CARRY_RHOQ,
                name=f"carry_rhoq.{row['contract']}",
                reported=reported,
                derivative=derivative,
                pnl=derivative * float(row["div_bump"]),
                bump_size=float(row["div_bump"]),
                convention_scale=0.01,
                base_price=0.0,
                difference_mode=BucketedGreekDifferenceMode.ONE_SIDED_UP.value,
                contract=str(row["contract"]),
                maturity=float(row["maturity"]),
                future_price=float(row["future_price"]),
                extrapolated_tail=bool(row["extrapolated_tail"]),
                metadata={"source": "calculate_futures_rhoq_buckets"},
            )
        )
    return points


def _futures_buckets(futures_curve, maturity: float):
    """One bucket per contract on ``(T_{i-1}, T_i]`` (the first from 0); a product maturing beyond the last contract
    keeps its tail in the last contract's bucket (roll-hedge convention), so the last edge is the maturity."""
    edges = [0.0] + [q.maturity for q in futures_curve.quotes]
    if maturity > edges[-1]:
        edges[-1] = maturity
    return tuple(
        TenorBucket(label=quote.contract, start=edges[i], end=edges[i + 1])
        for i, quote in enumerate(futures_curve.quotes)
    )


def _futures_plan(pricing_env, futures_curve, resolved_mode, bump_shape, maturity, div_bump, base_div=None):
    """The plan of a futures rho-q table that is not the implied curve's own node bump: THEORETICAL_CARRY (the
    environment's dividend at the contract buckets, PILLAR or FORWARD_BUCKET) or IMPLIED_FUTURES_CARRY under
    FORWARD_BUCKET (the implied curve's forward over each contract bucket; refused for its linear-in-q scheme,
    D11)."""
    buckets = _futures_buckets(futures_curve, maturity)
    return carry_plan(pricing_env, bump_shape, buckets, True, maturity, div_bump, div=base_div)


def _futures_central_points(
    calc, product, pricing_env, engine, request, div_bump
) -> List[BucketedGreekPoint]:
    from quantark.asset.equity.market import bump_term_yield_node
    from quantark.util.enum import FuturesCarryRiskMode

    futures_curve = request.futures_curve
    resolved_mode = (
        request.futures_carry_mode
        if request.futures_carry_mode is not None
        else futures_curve.mode
    )
    if resolved_mode is FuturesCarryRiskMode.MARKET_PRICE:
        raise ValidationError(
            "calculate_futures_rhoq_buckets does not support MARKET_PRICE "
            "mode (it supplies no carry curve for repricing the option)"
        )

    if resolved_mode is FuturesCarryRiskMode.IMPLIED_FUTURES_CARRY:
        # quotes beyond 100 % implied yield have no node and no bucket
        futures_curve = futures_curve.admitted(pricing_env.rate_curve)
    maturity = product.get_maturity(pricing_env)
    last_index = len(futures_curve.quotes) - 1

    def _tail_flag(i, quote):
        return (i == last_index and maturity > quote.maturity) or (
            i == 0 and maturity < quote.maturity
        )

    points: List[BucketedGreekPoint] = []
    implied = resolved_mode is FuturesCarryRiskMode.IMPLIED_FUTURES_CARRY
    if implied and request.bump_shape is BucketedBumpShape.PILLAR:
        bump_engine = calc._resolve_bump_engine(product, pricing_env, engine)
        base_div = futures_curve.to_dividend_yield_curve(pricing_env.rate_curve)
        base_env = deepcopy(pricing_env)
        base_env.div_yield = base_div
        base_price = bump_engine.price(product, base_env)
        for i, quote in enumerate(futures_curve.quotes):
            up_env = deepcopy(pricing_env)
            up_env.div_yield = bump_term_yield_node(base_div, i, div_bump)
            down_env = deepcopy(pricing_env)
            down_env.div_yield = bump_term_yield_node(base_div, i, -div_bump)
            up_price = bump_engine.price(product, up_env)
            down_price = bump_engine.price(product, down_env)
            derivative = (up_price - down_price) / (2.0 * div_bump)
            points.append(
                carry_rhoq_point(
                    name=f"carry_rhoq.{quote.contract}",
                    derivative=derivative,
                    bump_size=div_bump,
                    base_price=base_price,
                    up_price=up_price,
                    down_price=down_price,
                    difference_mode=BucketedGreekDifferenceMode.CENTRAL.value,
                    contract=quote.contract,
                    maturity=quote.maturity,
                    future_price=quote.price,
                    extrapolated_tail=_tail_flag(i, quote),
                    source="central_futures_implied_carry_node_bump",
                )
            )
        return points

    base_div = futures_curve.to_dividend_yield_curve(pricing_env.rate_curve) if implied else None
    plan = _futures_plan(pricing_env, futures_curve, resolved_mode, request.bump_shape, maturity, div_bump,
                         base_div=base_div)
    base_env = deepcopy(pricing_env)
    plan.assign(base_env, plan.base)
    bump_engine = calc._resolve_bump_engine(product, base_env, engine)
    base_price = bump_engine.price(product, base_env)
    prefix = "central_futures_implied_carry_" if implied else "central_theoretical_carry_"
    for i, (quote, slot) in enumerate(zip(futures_curve.quotes, plan.slots)):
        up_env = deepcopy(pricing_env)
        plan.assign(up_env, slot.up)
        down_env = deepcopy(pricing_env)
        plan.assign(down_env, slot.down)
        up_price = bump_engine.price(product, up_env)
        down_price = bump_engine.price(product, down_env)
        derivative = (up_price - down_price) / (2.0 * div_bump)
        points.append(
            carry_rhoq_point(
                name=f"carry_rhoq.{quote.contract}",
                derivative=derivative,
                bump_size=div_bump,
                base_price=base_price,
                up_price=up_price,
                down_price=down_price,
                difference_mode=BucketedGreekDifferenceMode.CENTRAL.value,
                contract=quote.contract,
                maturity=quote.maturity,
                future_price=quote.price,
                extrapolated_tail=_tail_flag(i, quote),
                source=prefix + plan.source,
            )
        )
    return points


def _generic_points(
    calc, product, pricing_env, engine, request, mode, div_bump
) -> List[BucketedGreekPoint]:
    if mode not in (
        BucketedGreekDifferenceMode.ONE_SIDED_UP,
        BucketedGreekDifferenceMode.CENTRAL,
    ):
        raise ValidationError(
            f"unsupported CARRY_RHOQ difference mode: {mode.value}"
        )
    maturity = product.get_maturity(pricing_env)
    explicit = request.tenor_buckets is not None
    buckets = tuple(request.tenor_buckets) if explicit else tuple(default_tenor_buckets(maturity))
    plan = carry_plan(pricing_env, request.bump_shape, buckets, explicit, maturity, float(div_bump))
    if plan.native:
        # spec WP3.3: no explicit buckets and a term carry curve -- buckets align to the curve's calibrated NODES
        # (node bumps rebuild the curve; no window-step discontinuities), central
        return _node_aligned_points(calc, product, pricing_env, engine, div_bump, plan)
    base_env = deepcopy(pricing_env)
    plan.assign(base_env, plan.base)
    bump_engine = calc._resolve_bump_engine(product, base_env, engine)
    base_price = bump_engine.price(product, base_env)
    points: List[BucketedGreekPoint] = []
    for slot in plan.slots:
        up_env = deepcopy(pricing_env)
        plan.assign(up_env, slot.up)
        up_price = bump_engine.price(product, up_env)
        if mode == BucketedGreekDifferenceMode.ONE_SIDED_UP:
            down_price = None
            derivative = (up_price - base_price) / div_bump
            diff_mode = BucketedGreekDifferenceMode.ONE_SIDED_UP.value
        else:
            down_env = deepcopy(pricing_env)
            plan.assign(down_env, slot.down)
            down_price = bump_engine.price(product, down_env)
            derivative = (up_price - down_price) / (2.0 * div_bump)
            diff_mode = BucketedGreekDifferenceMode.CENTRAL.value
        points.append(
            carry_rhoq_point(
                name=f"carry_rhoq.{slot.label}",
                derivative=derivative,
                bump_size=div_bump,
                base_price=base_price,
                up_price=up_price,
                down_price=down_price,
                difference_mode=diff_mode,
                bucket=bucket_label(slot.bucket),
                maturity=slot.maturity,
                source=plan.source,
            )
        )
    return points


def _node_aligned_points(
    calc, product, pricing_env, engine, div_bump, plan
) -> List[BucketedGreekPoint]:
    """Central node bumps on the carry object's own pillars (a dividend curve's q nodes, a carry curve's ``B_i``
    nodes), one point per CALIBRATED node (spec WP3.3). The curve's own interpolation rebuilds carry between
    nodes."""
    bump_engine = calc._resolve_bump_engine(product, pricing_env, engine)
    base_price = bump_engine.price(product, pricing_env)
    points: List[BucketedGreekPoint] = []
    for slot in plan.slots:
        up_env = deepcopy(pricing_env)
        plan.assign(up_env, slot.up)
        down_env = deepcopy(pricing_env)
        plan.assign(down_env, slot.down)
        up_price = bump_engine.price(product, up_env)
        down_price = bump_engine.price(product, down_env)
        derivative = (up_price - down_price) / (2.0 * div_bump)
        point = carry_rhoq_point(
            name=f"carry_rhoq.{slot.label}",
            derivative=derivative,
            bump_size=div_bump,
            base_price=base_price,
            up_price=up_price,
            down_price=down_price,
            difference_mode=BucketedGreekDifferenceMode.CENTRAL.value,
            maturity=slot.maturity,
            extrapolated_tail=slot.extrapolated_tail,
            source=plan.source,
        )
        points.append(point)
    return points


def carry_rhoq_point(
    *,
    name,
    derivative,
    bump_size,
    base_price,
    up_price,
    down_price,
    difference_mode,
    source,
    bucket=None,
    contract=None,
    maturity=None,
    future_price=None,
    extrapolated_tail=None,
) -> BucketedGreekPoint:
    reported = derivative * 0.01
    if difference_mode == BucketedGreekDifferenceMode.CENTRAL.value:
        pnl = (up_price - down_price) / 2.0
    else:
        pnl = up_price - base_price
    return BucketedGreekPoint(
        coordinate=BucketedGreekCoordinate.CARRY_RHOQ,
        name=name,
        reported=reported,
        derivative=derivative,
        pnl=pnl,
        bump_size=float(bump_size),
        convention_scale=0.01,
        base_price=float(base_price),
        up_price=None if up_price is None else float(up_price),
        down_price=None if down_price is None else float(down_price),
        difference_mode=difference_mode,
        bucket=bucket,
        contract=contract,
        maturity=None if maturity is None else float(maturity),
        future_price=None if future_price is None else float(future_price),
        extrapolated_tail=extrapolated_tail,
        metadata={"source": source},
    )


def calculate_futures_rhoq_buckets(
    calc,
    product: BaseEquityProduct,
    pricing_env: PricingEnvironment,
    engine: BaseEngine,
    futures_curve,
    *,
    mode=None,
    div_bump: Optional[float] = None,
    bump_shape: BucketedBumpShape = BucketedBumpShape.PILLAR,
) -> List[Dict[str, object]]:
    """
    Bucketed rhoq diagnostics per futures tenor (carry coordinate).
    The base PV is always computed internally (per-mode base environment);
    no ``base_price`` parameter — see calculate_futures_delta_buckets.

    One-sided **up** dividend bump, matching the scalar
    ``calculate_numerical_dividend_rho`` convention; output scaled to
    per-1% yield change via ``* (0.01 / div_bump)``.

    IMPLIED_FUTURES_CARRY: PILLAR bumps the dividend at one futures pillar at a time on the carry curve rebuilt
    from ``futures_curve`` (carry input, A16); FORWARD_BUCKET raises its forward over each contract bucket (refused
    for the linear-in-q implied curve, D11). THEORETICAL_CARRY: ``pricing_env.div_yield`` at the contract buckets
    ``(T_{i-1}, T_i]`` (the last one extended to a later product maturity) -- PILLAR at the bucket ends (a flat
    yield converted, both legs on the pillar form, spec D10), FORWARD_BUCKET over each bucket (A9); the futures
    curve supplies metadata only. MARKET_PRICE is rejected: a zero bucket table can look like a real hedge result.
    """
    from quantark.asset.equity.market import bump_term_yield_node
    from quantark.util.enum import FuturesCarryRiskMode

    resolved_mode = mode if mode is not None else futures_curve.mode
    if resolved_mode is FuturesCarryRiskMode.MARKET_PRICE:
        raise ValidationError(
            "calculate_futures_rhoq_buckets does not support MARKET_PRICE "
            "mode (it supplies no carry curve for repricing the option)"
        )
    if not isinstance(bump_shape, BucketedBumpShape):
        raise ValidationError("bump_shape must be a BucketedBumpShape")
    div_bump = div_bump if div_bump is not None else calc._bump_config.div_bump
    if div_bump <= 0.0:
        raise ValidationError("div_bump must be positive")

    if resolved_mode is FuturesCarryRiskMode.IMPLIED_FUTURES_CARRY:
        # quotes beyond 100 % implied yield have no node and no bucket
        futures_curve = futures_curve.admitted(pricing_env.rate_curve)
    maturity = product.get_maturity(pricing_env)
    last_index = len(futures_curve.quotes) - 1

    def _tail_flag(i: int, quote) -> bool:
        return (i == last_index and maturity > quote.maturity) or (
            i == 0 and maturity < quote.maturity
        )

    rows: List[Dict[str, object]] = []
    implied = resolved_mode is FuturesCarryRiskMode.IMPLIED_FUTURES_CARRY
    if implied and bump_shape is BucketedBumpShape.PILLAR:
        engine = calc._resolve_bump_engine(product, pricing_env, engine)
        base_div = futures_curve.to_dividend_yield_curve(pricing_env.rate_curve)
        base_env = deepcopy(pricing_env)
        base_env.div_yield = base_div
        base_price = engine.price(product, base_env)
        for i, quote in enumerate(futures_curve.quotes):
            bumped_env = deepcopy(pricing_env)
            bumped_env.div_yield = bump_term_yield_node(base_div, i, div_bump)
            bumped_price = engine.price(product, bumped_env)
            rows.append(
                _rhoq_bucket_row(
                    quote, div_bump, base_price, bumped_price, _tail_flag(i, quote)
                )
            )
        return rows

    base_div = futures_curve.to_dividend_yield_curve(pricing_env.rate_curve) if implied else None
    plan = _futures_plan(pricing_env, futures_curve, resolved_mode, bump_shape, maturity, div_bump,
                         base_div=base_div)
    base_env = deepcopy(pricing_env)
    plan.assign(base_env, plan.base)
    engine = calc._resolve_bump_engine(product, base_env, engine)
    base_price = engine.price(product, base_env)
    for i, (quote, slot) in enumerate(zip(futures_curve.quotes, plan.slots)):
        bumped_env = deepcopy(pricing_env)
        plan.assign(bumped_env, slot.up)
        bumped_price = engine.price(product, bumped_env)
        rows.append(
            _rhoq_bucket_row(
                quote, div_bump, base_price, bumped_price, _tail_flag(i, quote)
            )
        )
    return rows


def _rhoq_bucket_row(quote, div_bump, base_price, bumped_price, extrapolated_tail):
    return {
        "contract": quote.contract,
        "maturity": quote.maturity,
        "future_price": quote.price,
        "div_bump": div_bump,
        "rhoq_bucket": (bumped_price - base_price) * (0.01 / div_bump),
        "extrapolated_tail": extrapolated_tail,
    }
