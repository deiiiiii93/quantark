# Analytical barrier family on a term carry curve — design

Date: 2026-12-09 · Branch: `worktree-quantark-xcheck-fixes` · Status: implemented

## Defect

`BarrierAnalyticalEngine`, `OneTouchAnalyticalEngine`, `SingleSharkfinOptionAnalyticalEngine`,
`DoubleBarrierOptionAnalyticalEngine` and `DoubleSharkfinOptionAnalyticalEngine` read `r(T)` and `q(T)` once and
price a CONTINUOUS barrier with the flat-coefficient closed form. A barrier is path dependent: the hit probability
depends on where the forward drift sits in time, not only on its average. On the stress carry curve (forward q 0 %
to 6M, 20 % after; r 2 %, sigma 22 %, 1Y) the engines return exactly the flat-10 % price; the term-aware PDE differs
by +18.5 (UO call), -35.8 (DO put), +35.7 (DI put), +21.2 (DKO call) bp of spot and -819.6 bp of notional (one-touch
up 110 paid at hit). These engines are the defaults in backtest replay, the RFQ registry, the scenario grid and
intraday.

## Method

No closed form exists for a barrier under time-varying drift. Under PIECEWISE-CONSTANT forward r and q (and a flat
sigma) the price is exact up to a refinable 1-D integration:

* inside each constant segment the killed transition density, the survival probability and the first-passage
  (pay-at-hit) value are closed form (reflection with drift; for two barriers the image series);
* across the knots `0 < t_1 < ... < t_m < T` the value is carried backwards: at the last knot the engines' own
  closed form for the last segment (KO payoff, survival, pay-at-hit touch; Ikeda-Kunitomo / `double_no_touch` for
  two barriers) evaluated on a log-spot grid; at each earlier knot
  `V_{j-1}(x) = D_j [ int K_j(x, y) (V_j(y) - c) dy + c S_j(x) ] + H_j(x)`,
  `K_j` the killed density of segment j, `c` the leg's value on the barrier (0 for a payoff or a survival, 1 for a
  hit-paid touch), `S_j` the segment survival, `H_j` the segment's own hit value, `D_j = exp(-r_j dt_j)` for
  discounted legs; the last step is evaluated at the spot.

Legs: `ko` (payoff, no rebate), `survival` (undiscounted), `hit` (E[DF(tau) 1{tau <= T}]). Every rebate and touch is
one of them: a rebate at expiry is `R DF(T) (1 - survival)`, a no-touch `R DF(T) survival`, a knock-in the vanilla
(exact on a term curve) less the knock-out.

Quadrature: per knot a uniform grid anchored on the barrier(s), spacing `min(s_j, s_{j+1}) / KAPPA`
(`s = sigma sqrt(dt)`), support `NSD` total standard deviations around the drifted spot. The trapezoid rule on the
killed kernel is the trapezoid rule of the odd (image) extension, spectrally accurate except for one term: a drift
change at the knot (and a hit leg's discounting) gives the extended integrand a jump in its third derivative at the
barrier, an `h^4` error. That term is removed exactly (Euler-Maclaurin): its coefficient is
`3 dK/dy(x, b) [U''(b) + 2 nu_j U'(b) / sigma^2]` with `U''(b)` from the next segment's PDE at the barrier and
`U'(b)` a 5-point one-sided difference. Residual `O(h^6)`.

With NO knot inside `(0, T)` — or knots whose forwards are equal on both sides (within `Tolerance.ZERO`) — the
engines run today's closed form, bitwise.

## Which curves (the gate, `carry_segments`)

Asked of params (`quantark.param.capabilities`, spec 0.19.0 C6):

1. Rate `log_discount_law` and dividend `dividend_law` both declared with degree <= 1 (piecewise-constant forwards;
   e.g. `FlatRateCurve`, log-linear `ZeroCurve` with flat-zero tail, `CarryCurve` LOG_LINEAR_DF +
   FLAT/ZERO_FORWARD_CARRY): EXACT. Segment boundaries = the union of the declared knots in `(0, T)`.
2. Anything else (degree 2, e.g. a LINEAR_ZERO curve or a `DividendCurve`; undeclared, e.g. a clock wrapper): the
   existing `EngineParams.continuous_term_structure` switch, the one the continuous-KI PDE / QUAD routes read:
   * `"exact"` refuses (PricingError naming BarrierPDESolver / OneTouchPDESolver / DoubleBarrierPDESolver / QUAD);
   * `"piecewise_constant"` (the library default) holds each forward at its interval average between the curve's
     declared knots, refined by `continuous_steps_per_year`. A curve that declares no knots (a clock wrapper) is
     one segment: today's price. This is the same model representation the PDE / QUAD continuous-KI routes use.

Rationale for 2: the conservative law declarations leave out curves that ARE piecewise-constant forward (the default
`ZeroCurve` LOG_LINEAR_DF + FLAT_FORWARD_RATE declares none), for which the piecewise model on the declared knots is
exact; refusing them by default would break the default rate curve. The refusal stays one switch away.
Update (a6c1ea28): the default `ZeroCurve` (LOG_LINEAR_DF under either long-end rule) now declares its degree-1 law,
so it takes path 1 (EXACT); prices are bitwise the same, since its knots were already the pillars.

Out of scope, kept as today:

* volatility term structure: sigma is read at `(K, T)` as before;
* EXPIRY monitoring needs only the terminal law: exact already;
* a constant first-hit settlement lag still needs a FLAT rate curve (`constant_hit_lag_year_fraction`); with a flat
  rate and a term carry `exp(-r L)` is exact.

## Defaults and measured residuals (prototype, scratchpad `term/`)

`KAPPA = 3`, `NSD = 10`. Over sigma 12/22/40 % x four curves (stress, IM-like 15/43/134/225 d, harsh r & q with 3
knots, knots 1 day after 0 and 1 day before T) x six products x three legs, against a KAPPA 10 / NSD 12
self-reference (itself within 0.003 bp of an independent scipy.quad one-knot reference and within MC standard
errors): max 0.017 bp, median 4e-4 bp of notional; 0.2-1 ms per single-barrier price, 1-3 ms per double barrier
(5-10 ms for a double pay-at-hit leg).

Grid guards: each knot's grid reaches at most 300 in log-spot either side of the drifted spot (finite `exp`); a
grid hung from one barrier that would run past the other spans the corridor; a knot needing more than 50 000 grid
points (a segment far shorter than its neighbour) raises `NumericalError` naming the numerical engines.

## Results through the engines (after implementation)

Against the term-aware PDE (`accuracy="high"`), 1Y, S = 100, sigma 22 %, r 2 % (the test file's curves; an earlier
version of this table mislabelled the stress curve as "q 8 % -> 12 %, sigma 25 %"):

| case | stress (q 0 % -> 20 % at 6M): before / after | IM-like (15/43/134/225 d): before / after |
|---|---|---|
| UO call 120 | +18.5 bp / +0.00 bp of S | -3.6 / +0.00 |
| DO put 80, rebate at expiry | -27.1 / +0.01 | +5.7 / +0.00 |
| DI put 80, rebate | +29.3 / -0.01 | -6.3 / -0.00 |
| one-touch up 110 at hit | -819.6 / +0.01 bp of notional | +139.0 / +0.01 |
| no-touch up 110 | +803.8 / -0.01 | -136.5 / -0.01 |
| DKO call 80/125 | +21.2 / -0.00 | -3.1 / +0.00 |

Against the independent one-knot quadrature reference (stress): at most 7e-4 bp of S for barriers and DKO, 9e-3 bp
of notional for touches. The IM-like curve's flat-forward tail continues its 134-225 d forward, so the 225 d node
is merged: three knots. Runtime per price: 0.1-0.6 ms single barrier / touch, 1-1.6 ms DKO, 4-8 ms double sharkfin
with a pay-at-hit leg (closed form before: 0.01-0.1 ms, 1.6 ms). Flat and knot-free curves are bitwise unchanged
(68 pinned prices).


## DISCRETE monitoring (follow-up, 2026-12-10)

Before: every DISCRETE route read `r(T)`, `q(T)`. Two routes exist:

* the main route (taken only when no record lies after the valuation instant and the spot is inside the level): the
  BGK-shifted level priced by the continuous closed form;
* through the first future record `t1` (`first_observation.through_first_observation`, the route every live schedule
  takes): a Gaussian step to `t1`, the breach decided at the record's own level, the continuation the shifted
  closed form on `(t1, T)`.

The BGK shift `B exp(+-0.5826 sigma sqrt(dt))` reads only `sigma sqrt(dt)`, so the price is the SAME approximation
placed on the term carry:

* main route: the shifted level carried over `carry_segments(0, T)`, exactly as for continuous monitoring;
* first-observation route: the Gaussian step to `t1` on the zero rates at `t1` (`forward_carry(0, t1)`: exact for
  any curve, nothing is monitored before `t1`), discounting `exp(-r(t1) t1)`; the continuation on the forwards of
  `(t1, T)`: the closed form at their averages when no knot is left in `(t1, T)`, else carried over
  `carry_segments(start=t1)`. `segment_values` takes the whole array of spots at `t1` in one pass (each knot's grid
  spans them all); no interpolation.
* the gate is the continuous one: it decides once on `(0, T)`; `None` (no forward change in the life) keeps every
  line of the old flat route, bitwise.

Per engine:

| engine | main discrete route | through the first observation |
|---|---|---|
| `BarrierAnalyticalEngine` | KO on segments at the shifted level (rebate leg via the one-touch engine) | step on `r(t1)`, `q(t1)`; KO, touch probability, hit-paid touch on forward segments; vanilla, `terminal_df` on the `(t1, T)` forwards |
| `OneTouchAnalyticalEngine` | `_price_on_segments(barrier=shifted)` | step on `r(t1)`, `q(t1)`; hit-paid touch / survival on forward segments |
| `DoubleBarrierOptionAnalyticalEngine` | `_price_continuous(segments=...)` on the shifted corridor | step on `r(t1)`, `q(t1)`; `_price_continuous` on an array of spots with forward segments (`_continuous_on_segments` vectorised) |
| `DoubleSharkfinOptionAnalyticalEngine` | survival on segments; hit-paid cash ladder on segments | step on `r(t1)`, `q(t1)`; DKO + no-touch on forward segments; hit-paid ladder on forward segments, each record's cash discounted `t1 -> settlement` on the curve |
| `SingleSharkfinOptionAnalyticalEngine` | composes the barrier and one-touch engines | likewise |

The double sharkfin's hit-paid cash on a discrete schedule is the ladder `sum_j [P(h_{j-1}) - P(h_j)] DF_j` (`P` the
shifted corridor's no-touch to each record). Summed by parts, `DF_1 + sum_j P(h_j) (DF_{j+1} - DF_j) - P(h_n) DF_n`:
one survival-type leg, zero on the barrier, whose hit value in each segment is the weighted no-touch to the records
falling in it -- one backward pass for all records. `segment_values` gained per-knot barrier values and per-segment
hit functions for it (unused there: the leg is zero on the barrier); measured against the flat ladder on fake knots:
1.9e-8 (a knot on a record date) / 1.1e-6 (knots between records: a barrier layer of amplitude `DF_j - DF_{j+1}`
just before a record) at KAPPA 3, 4e-13 at KAPPA 12.

### Results (scratchpad `disc/`)

References: (1) `DiscreteQuadEngine` (per-interval forwards on the observation grid -- exact for a Gaussian step;
the 4-cells floor; stable to 0.11 bp under refinement to 8 cells), the sharkfins composed from its legs; (2) an
independent "BGK on the term curve" assembly: scipy quad over the exact Gaussian step to `t1`, the continuation the
CONTINUOUS engine on the shifted level in a forward-start environment.

* Engine vs (2), stress curve, weekly and daily, six products: at most 9e-12 bp: the engine IS BGK on the term
  curve.
* Engine vs (1): the residual is BGK's own error, of the size it has on a flat curve at q(T). It is not identical:
  the BGK error depends on the drift where the paths reach the level, so it changes with the carry's timing (stress
  weekly one-touch down 90 at expiry -16.1 against -10.1 flat; neither flat q 0 % nor flat q 20 % brackets every
  case). It scales with the record interval as BGK does (daily / weekly about 1 / 5).
* 15 products, 4 curves (stress, IM-like, and flat at each one's q(T)), daily and weekly records: the 60 flat prices
  are bitwise those of c97d894b; the 60 term prices moved. The 34 continuous term prices from the previous commit are
  bitwise unchanged.
* Greeks (bump path, daily, stress) vs QUAD: delta within 1e-5, gamma within 4e-5, at or below the same gaps on the
  flat q(T) curve. Before, the UO call's delta was the flat-q(T) value, +0.0042 against -0.0038.


daily records -- gap to QUAD, bp (of notional for touches, of spot otherwise): before / after / BGK error on the flat q(T) curve

| case | stress | IM-like |
|---|---|---|
| UO call 120 | +20.35 / +0.18 / +0.28 | -3.55 / +0.29 / +0.27 |
| UO call 120 rebate at hit | +1.27 / +0.15 / +0.24 | -0.34 / +0.25 / +0.23 |
| DO put 80 rebate at expiry | -28.19 / +0.88 / +0.63 | +6.81 / +0.60 / +0.64 |
| DI put 80 rebate | +30.23 / -0.92 / -0.66 | -7.36 / -0.63 / -0.68 |
| UI call 120 | -20.37 / -0.19 / -0.30 | +3.54 / -0.31 / -0.29 |
| OT up 110 at hit | -827.06 / -0.59 / -1.16 | +141.41 / -1.24 / -1.12 |
| OT down 90 at expiry | +488.17 / -3.28 / -2.08 | -101.77 / -1.88 / -2.08 |
| NT up 110 | +811.50 / +0.70 / +1.25 | -138.74 / +1.33 / +1.21 |
| DKO call 80/125 | +23.20 / +0.21 / +0.32 | -3.09 / +0.32 / +0.30 |
| DKO put 80/125 rebate | -24.19 / +0.85 / +0.63 | +6.76 / +0.60 / +0.64 |
| DKI put 80/125 rebate | +24.17 / -0.87 / -0.64 | -6.78 / -0.61 / -0.66 |
| single sharkfin at hit | +9.93 / +0.15 / +0.23 | -1.69 / +0.23 / +0.22 |
| single sharkfin at expiry | +10.15 / +0.15 / +0.23 | -1.73 / +0.23 / +0.22 |
| double sharkfin at hit | +18.02 / +0.09 / +0.18 | -3.01 / +0.18 / +0.17 |
| double sharkfin at expiry | +17.97 / +0.09 / +0.18 | -2.98 / +0.19 / +0.17 |

weekly records -- gap to QUAD, bp (of notional for touches, of spot otherwise): before / after / BGK error on the flat q(T) curve

| case | stress | IM-like |
|---|---|---|
| UO call 120 | +23.01 / +0.89 / +1.41 | -2.71 / +1.44 / +1.33 |
| UO call 120 rebate at hit | +4.91 / +0.77 / +1.21 | +0.13 / +1.24 / +1.15 |
| DO put 80 rebate at expiry | -26.85 / +4.31 / +3.13 | +9.75 / +2.98 / +3.20 |
| DI put 80 rebate | +28.72 / -4.44 / -3.23 | -10.35 / -3.08 / -3.30 |
| UI call 120 | -23.03 / -0.91 / -1.42 | +2.69 / -1.46 / -1.35 |
| OT up 110 at hit | -828.90 / -2.26 / -5.15 | +139.16 / -5.57 / -4.94 |
| OT down 90 at expiry | +484.51 / -16.10 / -10.08 | -114.00 / -9.08 / -10.10 |
| NT up 110 | +814.03 / +2.78 / +5.58 | -136.14 / +5.98 / +5.36 |
| DKO call 80/125 | +25.94 / +1.05 / +1.56 | -2.16 / +1.56 / +1.47 |
| DKO put 80/125 rebate | -23.84 / +4.28 / +3.16 | +9.88 / +3.02 / +3.24 |
| DKI put 80/125 rebate | +23.83 / -4.30 / -3.18 | -9.90 / -3.04 / -3.25 |
| single sharkfin at hit | +12.39 / +0.75 / +1.13 | -1.06 / +1.14 / +1.06 |
| single sharkfin at expiry | +12.59 / +0.75 / +1.12 | -1.10 / +1.13 / +1.06 |
| double sharkfin at hit | +20.05 / +0.44 / +0.90 | -2.56 / +0.92 / +0.83 |
| double sharkfin at expiry | +20.02 / +0.45 / +0.92 | -2.53 / +0.93 / +0.84 |

runtime per price, ms (min of 5), before -> after:

| case | stress daily | stress weekly | IM-like daily | IM-like weekly |
|---|---|---|---|---|
| UO call 120 | 1.27 -> 1.46 | 0.34 -> 0.57 | 1.23 -> 1.68 | 0.33 -> 0.82 |
| UO call 120 rebate at hit | 1.25 -> 1.67 | 0.36 -> 0.80 | 1.28 -> 2.11 | 0.36 -> 1.38 |
| DO put 80 rebate at expiry | 1.26 -> 1.63 | 0.36 -> 0.80 | 1.20 -> 2.07 | 0.34 -> 1.46 |
| DI put 80 rebate | 1.24 -> 1.60 | 0.37 -> 0.81 | 1.26 -> 2.06 | 0.38 -> 1.46 |
| UI call 120 | 1.19 -> 1.39 | 0.36 -> 0.60 | 1.14 -> 1.64 | 0.38 -> 0.90 |
| OT up 110 at hit | 1.20 -> 1.44 | 0.32 -> 0.57 | 1.18 -> 1.68 | 0.32 -> 0.81 |
| OT down 90 at expiry | 1.15 -> 1.36 | 0.31 -> 0.56 | 1.18 -> 1.62 | 0.28 -> 0.74 |
| NT up 110 | 1.18 -> 1.35 | 0.30 -> 0.58 | 1.11 -> 1.62 | 0.29 -> 0.76 |
| DKO call 80/125 | 2.58 -> 2.38 | 1.51 -> 1.59 | 2.49 -> 3.02 | 1.52 -> 1.85 |
| DKO put 80/125 rebate | 2.99 -> 2.69 | 1.98 -> 1.88 | 3.13 -> 3.27 | 1.90 -> 2.10 |
| DKI put 80/125 rebate | 3.00 -> 2.68 | 1.92 -> 1.80 | 2.99 -> 3.31 | 1.95 -> 2.16 |
| single sharkfin at hit | 6.26 -> 6.83 | 1.51 -> 2.44 | 6.45 -> 7.76 | 1.59 -> 3.36 |
| single sharkfin at expiry | 6.21 -> 6.87 | 1.58 -> 2.46 | 6.32 -> 7.47 | 1.51 -> 3.22 |
| double sharkfin at hit | 49.59 -> 22.75 | 9.66 -> 6.02 | 48.72 -> 9.92 | 9.83 -> 4.62 |
| double sharkfin at expiry | 3.00 -> 2.80 | 1.95 -> 1.79 | 3.17 -> 3.46 | 1.91 -> 2.15 |

Runtimes: before and after measured back-to-back, one process each, minimum of 5. Single-barrier and touch prices go
from about 1.2 to 1.4-2.1 ms (daily) and from 0.3 to 0.6-1.5 ms (weekly). DKO is 2.4-3.3 ms daily either way. The
double sharkfin with hit-paid cash gets faster: 49 -> 10-23 ms daily and 9.7 -> 4.6-6.0 ms weekly, because one
backward pass replaces the per-record survival matrix.

Open: volatility term structure (sigma still read at `(K, T)`); BGK's own error (0.2-1 bp of spot, 1-3 bp of a touch
notional daily; 5x weekly) is the approximation's, not the carry's -- a QUAD / PDE route removes it.
