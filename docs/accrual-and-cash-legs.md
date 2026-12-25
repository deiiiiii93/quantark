# Accrual time and cash legs

How an autocallable's cash accrues, and how to price cash legs together with the product.

## Accrual time (since 0.5.5)

An autocallable's cash depends on its accrual terms only. Each knock-out, coupon and knock-in
record carries an `AccrualPeriod` derived when the product is built: a numeric schedule accrues
its quoted fraction (`k/12` is 1/12 per period), a dated one the contract's day count from
`initial_date`. Ageing or re-timing an observation never moves the cash.

```python
from quantark.asset.equity.product.option.snowball_config import AccrualConfig
from quantark.util.enum import AccrualEndType

AccrualConfig(accrual_end=AccrualEndType.SETTLEMENT)          # accrue to the payment date, not the fixing
AccrualConfig(accrual_calendar=cal, accrual_bus_days_in_year=244)   # required for a BUSINESS_DAYS accrual
```

A dated contract with annualized cash needs `initial_date`. After changing a built product's
accrual terms or schedules, call `product.validate()` to derive its periods again.

## Cash-leg folding (since 0.11.0)

Cash legs on an autocallable position normally price on the event route: one
`price_with_events` solve per bump, the legs valued on its event distribution. With
`cash_leg_folding` set, the legs are folded into the product's own payoff instead (cash on each
knock-out record and maturity branch), so one plain solve prices product and legs together.
Snowball, Phoenix and KO-reset fold on PDE (1D, local vol, Heston/SLV 2D), Monte Carlo (incl.
its vol-model subclasses), QUAD v1 and QUAD V2; DCN folds on its MC and PDE engines.

```python
from quantark.asset.equity.riskmeasures import GreeksCalculator
from quantark.cashleg import FoldMode
from quantark.portfolio import EquityPosition

pos = EquityPosition(product=snowball, engine=engine, quantity=1, cash_legs=legs,
                     entry_price=0.0, underlying="CSI500", entry_timestamp=valuation_date,
                     cash_leg_folding=FoldMode.TOTAL)       # or FoldMode.DRILLDOWN
risk = pos.get_trade_risk(env, GreeksCalculator())
risk.total                    # trade greeks; DRILLDOWN adds risk.product, risk.leg_pvs, risk.leg_greeks
```

- `None` (default) keeps the event route exactly; a position without legs ignores the flag.
- `TOTAL` reports trade totals only — 1.75–4× faster than the event route on QUAD and PDE
  (`example/case_studies/engine_benchmarks/cash_leg_folding_benchmark.py`), about even on MC (one simulation either way).
- `DRILLDOWN` also reports the product and each leg: per bump one plain solve, one folded
  solve with all legs and one per event-dependent leg — slower than the event route, which
  values every leg from one solve. It is refused where two solves may not share a
  discretization (MC RQMC / Dask, QUAD v1 `auto_converge`).
- Folding is exact: a leg's cash per event comes from its own `value()` probed on unit event
  distributions. `DeterministicLeg`, `AccrualLeg`, `FixedPayoffLeg` (knock-out / maturity
  triggers) and `AutocallableCashLeg` (knock-out / maturity basis) fold.
- These refuse instead of approximating — price them on the event route: an `AT_KI` trigger
  or a COUPON-basis leg (`CapabilityError`); a REBASED KO-reset; QUAD V2 with
  `event_phase="after"` or a terminated lifecycle state; the Heston conditional-moment / SLV
  control MC routes on a product with a terminal settlement lag; and a KO-reset handed to the
  2D Heston Snowball PDE, which marches one knock-out schedule (its cash cannot bind).
- The execution kernel takes the same switch: `TradeState(..., fold_mode=FoldMode.TOTAL)`.
