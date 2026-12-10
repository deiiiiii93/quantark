# Market parameters (`quantark.param`) — Usage Guide

Since 0.19.0 `quantark.param` is the only source of market inputs. Engines, risk measures, reports, replay,
intraday and SA-CVA read rates, carry and vol from params objects, derive bumped or stressed markets through params
operations, and ask a market what it is through capabilities instead of testing its class. A test
(`test/test_param/test_params_only_guards.py`) fails on any market class defined outside `quantark/param`.

The classes that 0.19.0 removed, and the call that replaces each, are listed in the CHANGELOG (0.19.0, "Migration").
Curve construction (the interpolation kernel, `ZeroCurve`, `CarryCurve`, bootstrapping) is in
`docs/curve-construction.md`; trading-clock quoting is in `docs/trading-clock.md`.

Every snippet below runs as written, in order, from the repository root.

## Three families

| family | base class | constant | term structure | other |
|---|---|---|---|---|
| rate | `RateCurve` | `FlatRateCurve(rate)` | `ZeroCurve(pillars, interpolation, extrapolation)` | `TradingClockRateCurve` |
| carry | `Carry` | `FlatDividendYield(q)`, `FlatCarryYield(b)` | `DividendCurve(times, yields, …)`, `CarryCurve(nodes, …)` | `TradingClockDividendYield` |
| vol | `BlackImpliedVolSurface` | `FlatVolSurface(sigma)` | `TermVolSurface(times, vols, interpolation, extrapolation)` | `GridVolSurface`, SVI, SABR, Vanna-Volga, trading-clock wrappers |

Each term structure carries an interpolation and an extrapolation choice:

| class | interpolation (default first) | extrapolation (default first) |
|---|---|---|
| `ZeroCurve` | `CurveInterpolation`: `LOG_LINEAR_DF`, `LINEAR_ZERO`, `CUBIC_ZERO`, `LOG_CUBIC_DF`, `MONOTONE_CONVEX` | `RateExtrapolation`: `FLAT_FORWARD_RATE`, `FLAT_ZERO_RATE` |
| `DividendCurve` | `CurveInterpolation` on `q`: `LINEAR_ZERO`, the others except `MONOTONE_CONVEX` | `CarryExtrapolation`: `FLAT_CARRY_YIELD`, `FLAT_FORWARD_CARRY`, `ZERO_FORWARD_CARRY` |
| `CarryCurve` | `CurveInterpolation` on `B = ln(F/S)`: `LOG_LINEAR_DF`, the others except `MONOTONE_CONVEX` | `CarryExtrapolation`: `FLAT_FORWARD_CARRY`, `ZERO_FORWARD_CARRY`, `FLAT_CARRY_YIELD` |
| `TermVolSurface` | `VolInterpolation`: `LINEAR_TOTAL_VARIANCE`, `LINEAR_VOL` | `VolExtrapolation`: `FLAT_TOTAL_IMPLIED_VOL`, `FLAT_FORWARD_VOL` |

The enums live in `quantark.param` (`CurveInterpolation`) and `quantark.param.extrapolation` (the rest).

## Inputs

- **Rate:** zero rates (`ZeroCurve` pillars, or a bootstrap from deposit / swap / bond quotes).
- **Carry, dividend input:** dividend yields (`FlatDividendYield`, `DividendCurve`).
- **Carry, carry input:** carry yields (`FlatCarryYield`, `CarryCurve.from_yields`), cumulative carry nodes
  `B = ln(F/S)` (`CarryCurve`, `CarryCurve.from_forward_nodes`), or futures prices (`CarryCurve.from_index_futures`,
  `CarryCurve.from_futures_quotes`, `IndexFuturesCurve.to_dividend_yield_curve`).
- **Vol:** vol values (`FlatVolSurface`, `TermVolSurface`, `GridVolSurface`) or option quotes (the SVI / SABR /
  Vanna-Volga calibrators and `volcalibration`).

Carry is one object with two views. `dividend_yield(T, rate_curve)` is `q(T)` and `carry_yield(T, rate_curve)` is
`b(T) = r(T) − q(T)`. Each object stores its curve in its input space (`input_kind` is `CarryInput.DIVIDEND` or
`CarryInput.CARRY`) and derives the other view from the rate curve it is given.

```python
from datetime import datetime

from quantark.param import (
    CarryCurve, CurveInterpolation, DividendCurve, FlatCarryYield, FlatDividendYield,
    FlatRateCurve, FlatVolSurface, SpotQuote, TermVolSurface, ZeroCurve,
)
from quantark.param.extrapolation import RateExtrapolation, VolExtrapolation, VolInterpolation
from quantark.priceenv import PricingEnvironment

rate = ZeroCurve([(0.25, 0.020), (0.5, 0.024), (1.0, 0.030), (2.0, 0.034)])   # LOG_LINEAR_DF, FLAT_FORWARD_RATE
rate_lin = ZeroCurve([(0.25, 0.020), (1.0, 0.030)],
                     CurveInterpolation.LINEAR_ZERO, RateExtrapolation.FLAT_ZERO_RATE)
vol = TermVolSurface([0.25, 0.5, 1.0, 2.0], [0.22, 0.21, 0.20, 0.19])          # LINEAR_TOTAL_VARIANCE
vol_lv = TermVolSurface([0.25, 1.0], [0.22, 0.20],
                        interpolation=VolInterpolation.LINEAR_VOL,
                        extrapolation=VolExtrapolation.FLAT_FORWARD_VOL)

div_q = DividendCurve([0.25, 0.5, 1.0, 2.0], [0.012, 0.011, 0.010, 0.009])   # dividend input
carry_b = CarryCurve([(0.25, 0.005), (0.5, 0.009), (1.0, 0.020)])             # carry input, B = ln(F/S)
carry_y = CarryCurve.from_yields([0.25, 1.0], [0.02, 0.019])                  # carry input, quoted as b(T)

for c in (FlatDividendYield(0.01), div_q, carry_b, carry_y, FlatCarryYield(0.02)):
    print(type(c).__name__, c.input_kind.name,
          round(c.dividend_yield(1.0, rate), 6), round(c.carry_yield(1.0, rate), 6))
# FlatDividendYield DIVIDEND 0.01 0.02
# DividendCurve DIVIDEND 0.01 0.02
# CarryCurve CARRY 0.01 0.02
# CarryCurve CARRY 0.011 0.019
# FlatCarryYield CARRY 0.01 0.02
```

## `PricingEnvironment`

`div_yield` holds any `Carry` (or `None`, a zero dividend). There is no separate basis field: the basis is derived,
`env.get_basis_yield(T) = div_yield.carry_yield(T, env.rate_curve)` (with `div_yield=None` it is `r(T)`), and
`env.get_div_yield(T) = div_yield.dividend_yield(T, env.rate_curve)`. The environment reads both views from its own
rate curve at call time, so a rate bump holds a dividend-input object's `q` and a carry-input object's forward:

```python
env = PricingEnvironment(
    rate_curve=rate, valuation_date=datetime(2026, 2, 9), spot_quote=SpotQuote(100.0),
    vol_surface=vol, div_yield=carry_b,
)
print(env.get_div_yield(1.0), env.get_basis_yield(1.0))   # 0.009999999999999998 0.02

bumped = rate.adjusted(0.0001)
dq_div = div_q.dividend_yield(1.0, bumped) - div_q.dividend_yield(1.0, rate)
dq_carry = carry_b.dividend_yield(1.0, bumped) - carry_b.dividend_yield(1.0, rate)
print(f"{dq_div:.1e} {dq_carry:.1e}")   # 0.0e+00 1.0e-04
```

The environment refuses (`ValidationError`, naming the field) a market field that is not a family object: a rate that
is not a `RateCurve`, a carry that is not a `Carry`, a vol that is not a params vol surface, a spot that is not a
`SpotQuote`. The check runs on construction, on `dataclasses.replace` and on assignment. The rate curve and the carry
object must share one `valuation_date` anchor; move them together with
`dataclasses.replace(env, rate_curve=..., div_yield=...)`.

## Operations

Operations return a new params object of the same family; none mutates. Consumers (risk, stress, VaR, reports,
replay, intraday, SA-CVA) derive every bumped or stressed market through them and never build a market class from
another market's data.

| operation | families | result |
|---|---|---|
| `parallel_shifted(s)` | all | rate: zero rate + `s`; carry: dividend yield + `s` (a carry-input object's carry moves by `−s`); vol: implied vol + `s` |
| `adjusted(shift=, scale=)` | all | sets the post-interpolation fields: rate `zero_shift` (`DF·exp(−sT)`), carry `q_shift`, vol `iv_scale` / `iv_shift` (`vol = model·scale + shift`); identity by default |
| `scaled(k)` | vol | implied vol × `k` |
| `rolled(dt)` | all | the market seen `dt` later: `DF'(t) = DF(t+dt)/DF(dt)`, `w'(t) = w(t+dt) − w(dt)`, carry likewise |
| `pillar_bumped(tenor, h)` | pillar curves, grid | one pillar (or grid maturity row) + `h`; the tenor must match a pillar |
| `with_knots(tenors)` | flat and pillar curves | the same curve with knots inserted (curve-preserving where the scheme is linear in level or cumulative; cubic / monotone refuse) |
| `forward_bucket_bumped(start, end, h)` | vol, carry | the forward over `(start, end]` raised by `h`; exact where the scheme is linear in the cumulative quantity, `ValidationError` elsewhere |
| `node_values`, `with_node_values`, `with_pillar_inserted` | pillar and flat curves | stress code computes numbers and hands them back |
| `flattened(tenor, …)` | all | the flat market at the effective level read at `tenor` |
| `with_skew_smile(skew, smile)` | vol | `vol + skew·m + smile·m²`, `m = ln(K/S)` (a smile surface) |
| `tail_stressed`, `shape_stressed`, `carry_invariant`, `dividend_held` | carry | the replay carry stresses and the key-rate conventions |
| `resampled_on(vertices)` | rate | the curve re-expressed on `vertices`: `ZeroCurve(LINEAR_ZERO, FLAT_ZERO_RATE)` of its zero rates there (equal at the vertices only; a `zero_shift` or clock map is sampled in, not carried) |
| `quote_vols_shifted(change, floor)` | Vanna-Volga | ATM / 25C / 25P quote vols each + `change`, floored, ATM / RR / BF rebuilt |

```python
print(rate.parallel_shifted(0.001).get_rate(1.0))                    # 0.031
print(vol.pillar_bumped(1.0, 0.01).get_vol(100.0, 1.0, 100.0))       # 0.21000000000000002
print(vol.forward_bucket_bumped(0.5, 1.0, 0.01).get_vol(100.0, 0.5, 100.0)
      == vol.get_vol(100.0, 0.5, 100.0))                             # True: nothing moves outside the bucket
print(FlatVolSurface(0.2).adjusted(scale=1.1).get_vol(100.0, 1.0, 100.0))                  # 0.22000000000000003
print(FlatVolSurface(0.2).with_skew_smile(skew=-0.1, smile=0.05).get_vol(90.0, 1.0, 100.0))  # 0.2110910934787668
print(rate.rolled(0.25).get_discount_factor(0.5)
      == rate.get_discount_factor(0.75) / rate.get_discount_factor(0.25))                  # True
print(div_q.with_knots([0.75]).node_values)   # (0.012, 0.011, 0.010499999999999999, 0.01, 0.009)
```

## Capabilities

`quantark.param.capabilities` answers what a market is; engines ask it (QUAD V2 admission, continuous knock-in
refinement, intraday coefficients, the digital engine) instead of testing class names.

- `deterministic_variance(surface)`: strike-independent and deterministic in time. The adjustment fields keep the
  model's answer (`model·iv_scale + iv_shift` is deterministic exactly when the model is), so QUAD V2 prices an
  `adjusted(scale=…)` flat or term vol; a scaled term vol still declares no knots and no law (0.19.1). A
  `rolled(dt)` flat or term vol follows the same rule: its inner's adjustment fields keep the inner's determinism.
- `total_variance_law(surface)`, `log_discount_law(curve)`, `dividend_law(carry, rate_curve)`: a `CumulativeLaw`
  (`knots`, `degree`) when the cumulative quantity is declared a polynomial of `degree` between consecutive knots,
  else `None`. `None` means "no declared law", not "not polynomial": laws are declared for the configurations whose
  exactness was established in 0.18: the flat members, `TermVolSurface` with its defaults, `ZeroCurve` with
  `FLAT_ZERO_RATE` and `LOG_LINEAR_DF` (degree 1) or `LINEAR_ZERO` (degree 2), the default `DividendCurve`
  (degree 2), and the default `CarryCurve` read under a rate curve with a declared degree-1 law -- plus, since the
  external pricer cross-check, the default `ZeroCurve` (`LOG_LINEAR_DF` + `FLAT_FORWARD_RATE`, the bootstrappers'
  output): degree 1, its last discrete forward continuing beyond the last pillar; and every `LOG_LINEAR_DF`
  `DividendCurve` and `CarryCurve` (any long-end rule): degree 1, the carry curve read under a degree-1 rate. That
  includes the form a `FORWARD_BUCKET` rho-q prices both legs on. `LINEAR_ZERO` off the default tail (degree 2) and
  the splines stay undeclared. Continuous knock-in is exact when the rate, dividend and vol laws are all degree ≤ 1.
- `vol_knots`, `rate_knots`, `dividend_knots`: the pillar times refinement uses, declared law or not.

```python
from quantark.param import capabilities as cap

print(cap.deterministic_variance(vol), cap.total_variance_law(vol))
# True CumulativeLaw(knots=(0.25, 0.5, 1.0, 2.0), degree=1)
print(cap.log_discount_law(rate), cap.log_discount_law(rate_lin))
# CumulativeLaw(knots=(0.25, 0.5, 1.0, 2.0), degree=1) CumulativeLaw(knots=(0.25, 1.0), degree=2)
print(cap.dividend_law(div_q, rate))
# CumulativeLaw(knots=(0.25, 0.5, 1.0, 2.0), degree=2)
print(cap.total_variance_law(vol.adjusted(scale=1.1)))   # None: a scaled term vol declares no law
```

A few engines read a model's own data and still require its class (local vol, SLV and Heston-SLV need a
`GridVolSurface`; SABR MC needs a `SABRVolSurface`; the Vanna-Volga engines need the VV surfaces). These are listed,
with reasons, in the guard's `D12_ALLOWLIST`. Such an engine refuses a surface whose `iv_scale` / `iv_shift` is not the
identity, because it would price the unadjusted model.

## Bucketed vega and rho-q

`BucketedGreeksRequest.bump_shape` (`quantark.asset.equity.riskmeasures.bucketed_greeks.BucketedBumpShape`) selects
the bump for `VOL_TENOR_VEGA` and `CARRY_RHOQ`:

- **`PILLAR` (default).** One pillar is bumped at a time; the pillar is the hedge instrument and the pillar greeks sum
  to the parallel greek to first order. Term curves bump their own pillars (`TermVolSurface` / `DividendCurve` nodes,
  `CarryCurve` nodes as `B_i − h·T_i`, `GridVolSurface` maturity rows). A flat market, `div_yield=None`, or a request
  with explicit `tenor_buckets` uses the bucket END tenors as pillars; the base and every bumped leg then price on
  that converted market, so a greek never mixes two engine paths. Explicit buckets must be ordered and
  non-overlapping, and each bucket `(start, end]` bumps its end knot and every pillar inside it, so the buckets
  partition the pillars they cover. Gaps between buckets are allowed: a pillar in a gap, at or before the first
  bucket's start, or after the last bucket's end is bumped by no bucket. Points are named `vol_tenor_vega.node_{tenor:g}y` / `carry_rhoq.node_{tenor:g}y`.
- **`FORWARD_BUCKET` (opt-in).** The forward vol (or forward dividend) over each bucket is raised by the bump, through
  `forward_bucket_bumped`. It is exact where the scheme is linear in the cumulative quantity and refuses elsewhere
  (`TermVolSurface` `LINEAR_VOL`, the default `DividendCurve`'s `LINEAR_ZERO`, grids). Points are named by bucket
  label.

`VOL_TENOR_VEGA` on a smile model surface (SABR, SVI, Vanna-Volga, the sticky-moneyness view) raises
`ValidationError` naming `MARKET_IV_VEGA`. `TenorBucket` and `default_tenor_buckets` are exported from
`quantark.asset.equity.riskmeasures`.

```python
from quantark.asset.equity.engine.analytical.black_scholes_engine import BlackScholesEngine
from quantark.asset.equity.product.option import EuropeanVanillaOption
from quantark.asset.equity.riskmeasures import GreeksCalculator, TenorBucket
from quantark.asset.equity.riskmeasures.bucketed_greeks import (
    BucketedBumpShape, BucketedGreekCoordinate, BucketedGreeksRequest,
)
from quantark.util.enum import OptionType

call = EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0, contract_multiplier=1.0)
flat_env = PricingEnvironment(
    rate_curve=FlatRateCurve(0.03), valuation_date=datetime(2026, 2, 9), spot_quote=SpotQuote(100.0),
    vol_surface=FlatVolSurface(0.2), div_yield=FlatDividendYield(0.01),
)
calc, engine = GreeksCalculator(), BlackScholesEngine()
vega = (BucketedGreekCoordinate.VOL_TENOR_VEGA,)

pillar = calc.calculate_bucketed_greeks(call, flat_env, engine, BucketedGreeksRequest(coordinates=vega))
print([(p.name, round(float(p.reported), 5)) for p in pillar.points])
# node_0.0833333y 0.0, node_0.25y 0.0, node_0.5y 0.0, node_1y 0.38715

forward = calc.calculate_bucketed_greeks(
    call, flat_env, engine, BucketedGreeksRequest(coordinates=vega, bump_shape=BucketedBumpShape.FORWARD_BUCKET))
print([(p.name, round(float(p.reported), 5)) for p in forward.points])
# 1M 0.03226, 3M 0.06451, 6M 0.09677, 1Y 0.19351

buckets = (TenorBucket("0-6M", 0.0, 0.5), TenorBucket("6M-1Y", 0.5, 1.0))
explicit = calc.calculate_bucketed_greeks(
    call, flat_env, engine, BucketedGreeksRequest(coordinates=vega, tenor_buckets=buckets))
print([(p.name, p.bucket, round(float(p.reported), 5)) for p in explicit.points])
# node_0.5y 0.0, node_1y 0.38715
```

`RATE_KEYRATE` is unchanged: it bumps `ZeroCurve` pillars under its explicit conventions (`CARRY_INVARIANT` default,
`DIVIDEND_HELD`), which are the carry operations `carry_invariant` / `dividend_held`.
