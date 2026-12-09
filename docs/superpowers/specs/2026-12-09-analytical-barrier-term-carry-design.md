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

Out of scope, kept as today:

* volatility term structure: sigma is read at `(K, T)` as before;
* DISCRETE monitoring (BGK shift through the first observation) still reads `r(T)`, `q(T)`: open item;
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

Against the term-aware PDE (`accuracy="high"`), 1Y, S = 100, sigma 25 %, r 2 %:

| case | stress (q 8 % -> 12 % at 6M): before / after | IM-like (15/43/134/225 d): before / after |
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
