# Asset Classes & Products

What you can book, and where to find it. Constructor arguments are in the API reference.

## Equity

| Family | Classes |
|---|---|
| Vanilla | `EuropeanVanillaOption`, `AmericanOption` |
| Path-dependent | `AsianOption`, `BarrierOption`, `DoubleBarrierOption`, `OneTouchOption`, `DoubleOneTouchOption`, `RangeAccrualOption`, `AccumulatorOption` |
| Digital and sharkfin | `CashOrNothingDigitalOption`, `SingleSharkfinOption`, `DoubleSharkfinOption` |
| Autocallables | `SnowballOption`, `KnockInTerminationSnowballOption`, `KnockOutResetSnowballOption`, `PhoenixOption`, `DCNOption` |
| Swaps | `OneAssetTotalReturnSwap`, `MultiAssetTRS`, `OneAssetTotalReturnSwapDualCcy` |
| Delta-one | `SpotInstrument`, `Futures` |

### Building an autocallable

Start from a helper instead of the constructor. It fills in the observation schedule and the usual defaults.

| Contract | Helper |
|---|---|
| Standard, step-down, parachute or airbag snowball | `create_standard_snowball`, `create_stepdown_snowball`, `create_parachute_snowball`, `create_airbag_snowball` |
| Snowball observed for knock-in at maturity only | `create_european_ki_snowball` |
| Knock-in ends the note | `create_ki_termination_snowball`, `create_ki_fixed_loss_snowball` |
| Knock-in pays a rebate | `create_ki_rebate_snowball_legs` |
| Knock-out terms change after a trigger | `create_conditional_snowball`, `create_ko_reset_snowball` |
| Booster | `create_booster_legs` |
| Phoenix | `create_standard_phoenix` |

The helpers are in `snowball_helpers.py`, `phoenix_helpers.py` and `autocallable_package_helpers.py` under [product/option](../quantark/asset/equity/product/option/). The two helpers whose names end in “legs” return two products each, to price and add up.

## FX

Quotes are domestic per foreign: for EUR/USD, USD is domestic. Quanto products settle in a third currency and need `FxQuantoMarketData` in the environment.

| Family | Classes |
|---|---|
| Delta-one | `FxSpot`, `FxForward`, `FxSwap` |
| Options | `FxVanillaOption`, `FxDigitalOption`, `FxBarrierOption`, `FxOneTouchOption`, `FxSharkfinOption` |
| Quanto | `FxQuantoVanillaOption`, `FxQuantoDigitalOption` |
| Range accrual | `FxRangeAccrualOption`, `FxQuantoRangeAccrualOption`, `FxForeignRangeAccrualOption` |
| Target redemption | `FxTargetRedemptionForward` (TARF), `FxTargetRedemptionNote` (TARN) |

## Bonds

| Family | Classes |
|---|---|
| Coupon bonds | `FixedBond`, `FloatingRateBond` |
| Convertibles | `ConvertibleBond` |
| Forwards and futures | `BondForward`, `BondFutures` |
| Options | `EuroShortTermBondOption` |

Read the [bond guide](../quantark/asset/bond/README.md) for the engines and yield measures.

## Rates and credit

| Family | Classes |
|---|---|
| Swaps | `InterestRateSwap`, `BasisSwap` |
| Options and FRAs | `CapFloor`, `Collar`, `Swaption`, `ForwardRateAgreement` |
| Credit | `CDS`, `BasketCDS` |

## Cash legs

Premiums, margin interest and fees are cash legs attached to a position, not part of the product. Use `DeterministicLeg` for a fixed payment, `AccrualLeg` for interest, `FixedPayoffLeg` for an amount paid on an event, and `AutocallableCashLeg` for legs that follow the note's own events. See [accrual and cash legs](../docs/accrual-and-cash-legs.md).

## Requests for quote

`quantark.rfq` solves for the one missing term of a trade: a knock-out rate, a strike, a vol, or an amount on a cash leg. See the [RFQ guide](../quantark/rfq/README.md).
