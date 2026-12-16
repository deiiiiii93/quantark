# RFQ

`quantark.rfq` answers a request for quote: which value of one term makes a trade worth a given amount? The unknown is
a product term (`ko_rate`, `strike`, …), a market input (`vol`, `q`) or a term of a cash leg (a premium, a margin rate).

A trade is a product, a signed size and, if you want, cash legs. Its value is exactly
`EquityPosition.get_trade_value(pricing_env)`:

```
trade value = product price × quantity + the sum of the cash legs
```

Everything is seen by the **holder**: money in is positive. The legs are cash for the whole trade, so the quantity does
not scale them, and selling the product does not flip them.

## Three ways to ask

| Input | Use it when |
|---|---|
| a position (`RFQPositionInput`) | you have an `EquityPosition`, with or without legs |
| a term sheet (`RFQTermsheetInput`) | you have the arguments of a product; `quantity` and `cash_legs` are optional |
| a row (`row_to_request`) | a trader fills a sheet or a form; every cell is checked and errors name the cell |

The older object input (`RFQObjectInput`: product, engine, market) still works and quotes one unit without legs.

### A position

```python
from datetime import datetime

from quantark.asset.equity.engine.analytical import BlackScholesEngine
from quantark.asset.equity.product.option import EuropeanVanillaOption
from quantark.cashleg import DeterministicLeg, LegDirection
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.portfolio import EquityPosition
from quantark.priceenv import PricingEnvironment
from quantark.rfq import (RFQInputMode, RFQPositionInput, RFQRequest, RFQService, RFQTarget, RFQTargetBasis,
                          RFQTargetLabel, RFQUnknownSpec)
from quantark.util.enum import OptionType

env = PricingEnvironment(valuation_date=datetime(2026, 12, 16), spot_quote=SpotQuote(spot=100.0),
                         rate_curve=FlatRateCurve(rate=0.02), vol_surface=FlatVolSurface(volatility=0.2),
                         div_yield=FlatDividendYield(div_yield=0.0))
fee = DeterministicLeg(LegDirection.BUYER_PAYS, name="fee", amount=50.0, payment_time=0.25)
position = EquityPosition(
    product=EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0),
    quantity=200.0, entry_price=0.0, underlying="UND", engine=BlackScholesEngine(),
    entry_timestamp=datetime(2026, 12, 16), cash_legs=[fee])

quote = RFQService().quote(RFQRequest(
    input_mode=RFQInputMode.POSITION, position_input=RFQPositionInput(position, env),
    unknown=RFQUnknownSpec("strike", 80.0, 120.0),
    target=RFQTarget(RFQTargetLabel.PRICE, 1500.0)))            # the whole trade, legs included, in cash

assert quote.converged
for leg in quote.leg_values:
    print(leg.name, leg.direction, leg.value)                   # fee pay -49.75...
print(quote.solved_value, quote.trade_value, quote.product_value)
```

The quote never changes your position, product, legs or market.

### A leg's term as the unknown

Address a leg by its index, its `leg_id` or its name (which must then be the only one of that name). `amount` is a term
of fixed payments, `rate` of interest and autocallable legs. The leg's direction gives the sign, so an amount is never
negative.

```python
fair_fee = RFQService().quote(RFQRequest(
    input_mode=RFQInputMode.POSITION, position_input=RFQPositionInput(position, env),
    unknown=RFQUnknownSpec("cash_legs[fee].amount", 0.0, 5000.0),
    target=RFQTarget(RFQTargetLabel.PRICE, 0.0)))
assert abs(fair_fee.trade_value) < 1e-6
```

### A row

```python
from datetime import date

from quantark.rfq import PRODUCT_SPECS, quote_outputs, row_to_request

row = row_to_request("snowball_option", {
    **PRODUCT_SPECS["snowball_option"].example,                 # a 1Y snowball on 6150, solving ko_rate
    "side": "buy", "notional": 10_000_000,
    "target_basis": "notional", "target_value": "99%",          # worth 99% of the notional to the holder
    "premium": "0.5%", "premium_dir": "receive",
    "margin_rate": "2%", "margin_dir": "pay", "margin_frequency": "quarterly",
}, today=date(2026, 12, 16))
quote = RFQService().quote(row.request)
print(quote_outputs(row, quote))                                # solved_value, trade_value, leg_values, ...
```

The workbook (`quantark.rfq.workbook`) has one sheet per product with the same columns. `build_template`,
`read_workbook` and `fill_results` write, read and answer it; its README sheet explains the columns.

## Target basis

| `RFQTargetBasis` | row text | `target_value` is |
|---|---|---|
| `TRADE_VALUE` (default) | `trade` | the trade value in cash |
| `PER_UNIT` | `unit` | trade value / signed quantity; without legs, the product's price on either side |
| `NOTIONAL_FRACTION` | `notional` | trade value / notional; positive is the holder's gain on either side |

`achieved_price` and `residual` come back in the same basis. `trade_value`, `product_value` and `leg_values` are always
cash. A percentage is refused as a target unless the basis is `notional`. `converged` is judged in cash per unit
(`unit_residual`): to 1e-8, or to 1e-9 of the size of one unit (its notional or its value, whichever is larger).

## Legs of a row

| Column | Leg | Paid |
|---|---|---|
| `premium` | a fixed amount | on `premium_date`, else the trade date |
| `margin_rate` | interest on `margin_base` (a fraction of the notional) | `margin_frequency`: at the end or periodically |
| `backend_premium` | a flat amount | when the note ends |
| `backend_interest` | interest on the notional | when the note ends |
| `rebate_leg`, `min_return` | flat or annual (`_accrual`) | when the note ends |
| `event_amount` | a fixed amount | `event_offset_days` after the event `event_trigger` |

- The first two are on every sheet except futures; the rest are on the autocallable sheets.
- Every leg needs its `_dir` cell: `pay` or `receive`, for the holder. There is no default.
- Amounts are fractions of the **whole trade's** notional, or cash with `leg_amounts` = `abs`. Rates and `margin_base`
  are always fractions.
- Interest counts calendar days over 365 from the trade date, and stops at the observation that ends the note. On a
  product that cannot end early it runs to maturity.
- A periodic margin payment is made on its own date, also after the note has ended inside that period, for the days the
  note was alive.
- A knock-in termination snowball can also end at a knock-in, so its sheet has no leg that accrues interest to that end
  and is paid there: no `backend_interest`, no `_accrual` cells, no `at_end` margin. Its event triggers are `ko`, `ki`
  (which ends the note) and `maturity` (neither happened).
- On a KO-reset with a `reset_trigger_barrier`, an amount on `ki` needs the Monte Carlo engine: the others do not report
  that knock-in.

`quantark.rfq.legs` builds the same legs from Python.

## Two traps when you build legs yourself

- **A fractional base is one unit's.** An `AccrualLeg` whose base is a fraction of the notional uses the notional of
  one unit, whatever the quantity. On a sized trade give the base as `BaseAmountMode.ABSOLUTE` cash. The quote warns, and
  keeps the value `get_trade_value` gives.
- **Interest inside a lock-out.** An `AccrualLeg` that truncates at a knock-out reads survival through its
  `survival_until` anchor. The default interpolates between knock-out dates, so it loses interest before the first
  one. `SurvivalAnchor.PAYMENT` reads the exact step; the rows use it.

## How a trade with legs is solved

Legs that depend on the note's events need event probabilities, which cost several times a price. So the search takes a
shortcut where one is exact, and the answer is then valued once the full way. If that check misses the target, the
search is done again the full way. `quote.engine_summary["valuation"]` says which route was used:

| Route | When |
|---|---|
| `product` | no legs |
| `fixed_product` | a leg term is the unknown: the product is solved once |
| `folded_search` | the legs fold into the product's own solve |
| `fixed_events` | they do not fold, but the unknown is a coupon or a payout, which cannot move an event |
| `event_route` | anything else, e.g. `vol` on a knock-in termination snowball |
| `position_folding` | the position sets its own `cash_leg_folding` |
