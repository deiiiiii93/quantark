# PnL explain (`quantark.pnlexplain`)

Two-snapshot PnL explain for equity option products: a **full-revaluation
waterfall** (exact, sequential by default, Shapley opt-in) and a
**greeks-based Taylor** explain, both on one factor model, with lifecycle
cash flows as an explicit event term, position / portfolio aggregation with
trade and cost rows, and a daily explain series from both backtest engines.
Design: `docs/superpowers/specs/2026-09-02-pnl-explain-design.md`.

## What it does

A `ValuationSnapshot` pins one position on one date: product, engine, pricing
environment, quantity, optional lifecycle state. `explain(snapshot_t0,
snapshot_t1)` attributes the change of the **value identity**

    value = contingent MTM (quantity × engine.price) + pending receivable PV + paid cash

to the seven market factors `time → spot → vol → rate → dividend → basis →
model`, the lifecycle event, and (for Taylor) an explicit `unexplained`
residual. Both methods read the same `FactorMoves` (scalar moves sampled at
the product coordinate: the strike and the alive-at-t1 tenor) and share one
`ScenarioCache`, so every scenario value of a call is priced once.

## Quick start

`example/pnlexplain/pnl_explain_demo.py` runs one risk day at desk notionals on a delta-hedged
index book: a vanilla, an American put whose engine changes pricing method, a barrier
put near its barrier, a snowball and a front-future hedge, plus a snowball knock-out
day. The move is driven by the rate and the futures basis, with the dividend yield
implied by cost of carry (`q = r - b`) rather than moved on its own. Pass
`--html-output` for a self-contained teaching page drawing each as a waterfall bridge.

```python
from datetime import datetime
from quantark.asset.equity.engine.analytical.black_scholes_engine import BlackScholesEngine
from quantark.asset.equity.product.option.european_vanilla_option import EuropeanVanillaOption
from quantark.param import FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.param.carry import FlatDividendYield
from quantark.pnlexplain import ExplainMethod, ValuationSnapshot, explain
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import OptionType

def env(spot, vol, date):
    return PricingEnvironment(spot_quote=SpotQuote(spot=spot), vol_surface=FlatVolSurface(vol),
                              rate_curve=FlatRateCurve(rate=0.03),
                              div_yield=FlatDividendYield(div_yield=0.01), valuation_date=date)

engine = BlackScholesEngine()                       # ONE engine object on both sides
fri, mon = datetime(2026, 6, 26), datetime(2026, 6, 29)
s0 = ValuationSnapshot(EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0),
                       engine, env(100.0, 0.20, fri), date=fri, quantity=10.0)
s1 = ValuationSnapshot(EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0 - 3 / 365),
                       engine, env(103.0, 0.22, mon), date=mon, quantity=10.0)
res = explain(s0, s1)
print(res.to_frame()[["method", "kind", "factor", "term", "pnl", "greek", "cash_greek", "spot_return", "vol_pts", "days"]])
assert abs(res.reconcile(ExplainMethod.WATERFALL)) < 1e-9 and abs(res.reconcile(ExplainMethod.TAYLOR)) < 1e-9
```

The contract at t1 must be the t0 contract **rolled** by the calendar gap
(a float maturity shortened by `days / 365`, or the same date-based
product). Anything else is a contract replacement and raises
`ValidationError`.

## Reading a result

`PnLExplainResult.rows` is a tuple of `ExplainRow`s. Three row kinds:

| kind | meaning | summed? |
|---|---|---|
| `COMPONENT` | an attribution row of one method (`waterfall`, `taylor`) or of both (`shared`) | yes, per method |
| `INFORMATIONAL` | a sub-decomposition (theta sub-rows, key-rate view) | never |
| `SUMMARY` | the `total` row | never |

**Additivity contract:** for a method `M`, the `COMPONENT` rows with method
in `{M, shared}` sum to `total_pnl` (`res.reconcile(M) == 0`). The lifecycle
event row is `shared`; the Taylor `unexplained` row is a `taylor` component
so that method reconciles exactly too. Summing every row is **not** the
total.

Every row carries `pnl` (money, whole position), and Taylor rows also carry
`greek` (the raw position derivative) and `cash_greek` (desk convention, see
the table below). `moves` holds the factor move in display units:
`spot_return`, `vol_pts` (Δσ × 100), `rate_pct`, `div_pct`, `basis_pct`,
`days`, `trading_days` (only with a calendar), `tenor` (bucket rows).

The waterfall `time` row is `time_pure` = V(alive contract at t1, t0 market)
− V(t0) when time is the first step of the order (the default); other orders
sum exactly too but the time row then carries interaction. Metadata reports
`time_pure`, `effective_factors`, the coordinate, `route`, `n_steps`, and
`contract_roll_days`.

## Lifecycle days

For tracker-backed products (snowball, phoenix, barrier families) pass a
`LifecycleTransition(product_alive_t1, engine_alive_t1, state_before,
state_after, events)`: the contract as it would have been priced at t1 had
nothing fired, the engine that prices it, deep copies of the state on both
sides and the events of `(t0, t1]`. The event row is
`V(t1 as booked) − V(alive contract, t1 market)`: KO/KI/coupon/maturity cash,
the contingent leg dropping to zero, and any engine substitution on a KI (a
`model` step needs no event; an engine swap **without** an event is
rejected). Receivable payments are not events: a pending receivable becomes
paid cash inside the `time` step. A terminal position keeps a tombstone
until its cash is paid; its contract is never priced and never rolled.

The lifecycle fingerprint is computed over every state field except the
trackers' bookkeeping (`observed_*_indices`, the `valuation_point` clock
stamp, and the replay's `pending_settlement_cashflow` / `settled` mirrors).
Float-schedule products keep their ledger in contract time; give the
snapshot the tracker's `valuation_point` (the recorders do this for you).

`contract_roll_days=0` on a transition declares, explicitly, that the same
float-maturity contract was repriced without rolling. The equity
`BacktestEngine` does this for untracked positions without a roll rule
(Futures hedges by design, schedule-bearing float products); the time row
then carries only the valuation-date effect and no contract theta.
Schedule-free float contracts (vanilla, American, cash-or-nothing digital)
are rolled daily by the shared lifecycle manager and take the ordinary roll
check.

### DCN positions

A DCN has no float maturity to roll. It ages by its schedule's valuation date: the t1 contract is the t0 contract with
the same terms and schedule spec, valued on t1, holding exactly the rows and daily knock-in dates still ahead. Anything
else raises `ValidationError`, the unmoved t0 contract included. For the t1 snapshot pass the tracker's
`product_for_pricing(date)` after `observe`; for the transition's alive contract pass `contract_before_events(date)`
taken before it. The backtest and replay recorders do both.

- **An observation on a run date** is decided by the engine at that close, so a coupon, knock-in or knock-out shows in
  the market and `time` rows and the event row is about 0.
- **An observation the run did not visit** (another market's holiday) is dropped from the alive contract. Its expected
  value leaves through `time` and the cash decided at the previous close enters through the event row: a coupon of
  10,000 can read as -8,000 of time and +10,000 of event on that day.
- **A coupon row that pays nothing** is bookkeeping, not an event.

## Position and portfolio

`explain_position(pos_t0, pos_t1, trades=...)` handles the §9 case table:
unchanged, quantity change with trades, opened today, closed by trading
(tombstone), terminated by lifecycle (tombstone + transition). Quantities are
**units** (`engine.price` is per unit; multipliers belong to the recorders).
`ExplainTrade(position_id, quantity, price)` uses signed units (buy > 0) and
`cash = −quantity × price`; a trade row is `quantity × (unit PV at t1 −
price)`. Hedge futures legs are `QuotedLegSnapshot`s valued at a quoted
price with contract-specific ids (`hedge:IF2401`), so a roll is a close on
one id and an open on the next. `explain_portfolio(book_t0, book_t1,
trades=, transaction_costs=, transitions=)` aggregates per underlying and
book-wide; display columns survive aggregation only when every constituent
shares one coordinate and step. Books are single-currency (labels are
checked, never converted).

## Backtests

Both engines take `pnl_explain=PnLExplainConfig(...)` on their configs
(`None` leaves the run byte-identical). Results expose `explain_df` (one row
per explain row per day, `date` first) and `explain_reconciliation_df`
(`RECON_COLUMNS`: per day, method and level `expected`, `explained`, `gap`,
`ok`, and at portfolio level `expected_states` / `gap_states`). `expected`
is the value identity; `expected_states` is the engine's own booked PnL
change. `gap` is zero by construction. `gap_states` is zero for all three
hedge paths (the simple `HedgeExecutor` books hedges at average cost with
realised PnL, like the multi-instrument executor and the replay engine) on
engines without a bump context; on PDE and (since 0.16.0) QUAD V1 the explain
values the t1 endpoint on the t0 bump context's frozen grid, so `gap_states`
carries the day's re-meshing (QUAD V1 books measured <= 1e-6 of book value).

## Vol-model engines

The replay engine calibrates a fresh vol-model engine per day; the recorder
passes that day's engine as `engine_alive_t1`, so the recalibration lands in
the `model` row and the surface swap is ~0 (the model prices from its own
calibrated state). MODEL is detected by engine **equivalence**: identity,
or the same class with equal `model_fingerprint()`s (the params-only
analytical engines declare `MODEL_FINGERPRINT_ATTRS`); engines without a
fingerprint (MC, PDE, QUAD, vol-model) compare by identity, so keep one
engine object across snapshots for those when nothing changed.
`engines_equivalent(a, b)` is exported for callers.

## Conventions (cash columns and move keys)

| Term | Raw | Cash greek | Move keys |
|---|---|---|---|
| delta | dV/dS | Δ·S | `spot_return` |
| gamma | d²V/dS² | Γ·S²/100 | `spot_return` |
| speed | d³V/dS³ | ·S³/10⁴ | `spot_return` |
| vega | dV/dσ | ×0.01 (per 1 vol pt) | `vol_pts` |
| volga | d²V/dσ² | ×10⁻⁴ | `vol_pts` |
| vanna | d²V/dSdσ | ·S·0.01 | `spot_return`, `vol_pts` |
| zomma | d³V/dS²dσ | ·S²/100·0.01 | `spot_return`, `vol_pts` |
| theta family | per step | per day | `days`, `trading_days` |
| charm / color / vega_theta | dΔ/dt, dΓ/dt, dvega/dt | ·S, ·S²/100, ×0.01 per day | + `days` |
| rho / dividend_rho | dV/dr, dV/dq | ×0.01 (per 1%) | `rate_pct`, `div_pct` |
| dividend_volga / delta_q | d²V/dq², dΔ/dq | ×10⁻⁴, ·S·0.01 | `div_pct` (+ `spot_return`) |

PnL always comes from the raw derivatives; the cash columns are display only.
Built-in stencils (`first_order`, `standard`, `extended`) route a vanilla
numerically (vanna / volga and the theta sub-rows have no closed form); an
explicit closed-form stencil such as `["delta", "gamma", "vega", "theta",
"rho"]` routes analytically. `time_term="exact_gap"` (default) uses the exact
`time_pure` as the theta component with `theta_contract` / `ledger_carry` /
`r_theta` / `q_theta` / `convexity_theta` as informational sub-rows;
`time_term="per_step"` with `clock="1d"|"1td"` uses the calculator's
per-step theta × steps.

Those carry rows are the *zeroed-carry view* of theta. The *equation view*
is opt-in through an explicit stencil: add any of `diffusion_theta`,
`funding_theta`, `dividend_theta`, `event_theta`, `theta_residual`,
`carry_theta`, `discount_theta` next to `theta`, e.g.
`stencil=["delta", "gamma", "vega", "theta", "rho", "dividend_rho",
"diffusion_theta", "funding_theta", "dividend_theta", "event_theta",
"theta_residual"]`. The rows are informational, numerical (they route like
an `r_theta` stencil) and scaled like exact-mode `r_theta` (×1 over the gap
under `exact_gap`, × steps under `per_step`, where one step's event flag
applies to every step). `diffusion + funding + dividend + event_theta +
theta_residual` equals the time base (`theta_contract`, or the per-step
theta row) exactly; `carry_theta` and `discount_theta` regroup funding and
dividend. Both views can share one stencil. Named stencils are unchanged,
and the `gamma_theta` row keeps its `theta_residual` metadata key (the
zeroed-carry `convexity - gamma_theta`, a different quantity from the
equation view's `theta_residual` row). Formulas: the calculator docstring,
"Two views of theta".

## Bucketed (opt-in, experimental)

`bucketed=True` replaces the scalar `vega` row by `vega.<τ>` tenor rows on
the t0 pillars (the t1 surface is sampled there) that sum to the scalar
vega, and the scalar `rho` row by `rate_keyrate.<τ>` rows requested under
the calculator's opt-in `RateKeyrateConvention.DIVIDEND_HELD` (dividend
yield held, the forward moves with the rate: this factor model's rate step
split by pillar), tagged `convention="dividend_held"`. The desk-default
carry-invariant key-rate rho (forward held, dividend re-derived) is a
different sensitivity and is never booked here. `rate_keyrate.parallel`
stays informational with its `sum_of_buckets` / `reconciles` view.

## TradingClock-wrapped environments

`TradingClockVolSurface` / `TradingClockRateCurve` /
`TradingClockDividendYield` (0.19.0: the one carry wrapper; the basis is its carry view) are supported on the
waterfall: wrappers compare by (class, inner, clock), each scenario state
re-anchors its maps at its own valuation date (TIME = the same inner objects
seen from the new date), and a wrapper on one side only, two clocks, or a
float-maturity product on a `BUSINESS_DAYS` environment is a
`ValidationError`. Since 0.15.0 a `PricingEnvironment` re-anchors its wrappers
at its own valuation date itself, so a wrapped field anchored elsewhere can
only reach explain by bypassing the environment; it is still refused.

Since 0.16.0 the Taylor method runs on a wrapped environment too. Its greeks
are forced onto the numerical route whatever `greeks_method` says: the
analytical formulas read `env.get_vol` / `env.get_rate` on the environment's
axis, while the factor moves are in the inners' units. Every numerical bump
moves the wrapper's inner (`parallel_shifted`) and theta advances the date
(the environment re-anchors). Delta, vega, rho and rho-q each equal an
independent finite difference on the inner-shifted environment at the
calculator's bump size, stencil and bump engine. The carry split of theta
(`r_theta` / `q_theta`) is repriced: `theta_decomposition_mode="exact"` is
forced, because the estimate split reads r, q and T on the environment's axis.
Bucketed Taylor (`bucketed=True`) is still refused
on a wrapped environment: key-rate and bucket bumps need the curve's tenors
and windows on its own axis, which a wrapper does not expose.

A wrapped factor is SAMPLED on its inner's own axis, at the t1 coordinate
mapped there by the t1 wrapper (`to_inner_time`). Reading through the
environment instead would convert with each snapshot's own anchor and report a
market move on an unchanged market, because the two snapshots are anchored at
their own valuation dates by construction. The anchor slide belongs to TIME,
where the waterfall already books it by re-anchoring on the time step, exactly
as the shared t1 coordinate keeps the ordinary tenor slide out of the market
moves. So on a wrapped environment `vol_pts` is a move of the trading-quoted
`sigma_td`, and `rate_pct` / `div_pct` are moves of the calendar-quoted inner
`r` and `q`. Those are the units the corresponding bumps move.

## Limitations

- Untracked products carry no cashflow ledger. Futures hedges and
  schedule-bearing untracked products are repriced with a constant maturity
  (declared via `contract_roll_days=0`); schedule-free float contracts are
  rolled. Run-fixings participants (range accruals, record-schedule Asians)
  are rolled by the run clock (`quantark.util.run_fixings`); a fixing that
  passes strictly inside a step is decided at t0's spot, and any difference
  from t1's own record shows in the `fixing_refill` row.
- Engines are used as given (mutated in place by the backtests).
- Bucketed Taylor on clock-wrapped environments is rejected (parallel
  Taylor and the waterfall run).
- Bucketed mode is experimental and never on the default path.
- Funded (prepaid) positions are not modelled. An OTC trade booked with
  `capitalParticipation` and a `PRE_PAYMENT_INITIAL` cashflow carries a
  deposit leg repaid when the structure terminates; for a seller its rho is
  roughly the size of the option's and of the opposite sign. Every rate row
  here, like the calculator's rho, is the unfunded derivative's. A desk's
  quoted position rho therefore reconciles to this rho plus the deposit
  leg's, not to this rho alone; compare like with like before reading a rate
  row as wrong. `quantark.cashleg` and `EquityPosition.get_trade_risk` price
  the deposit leg when it is attached to the position.
