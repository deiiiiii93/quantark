# Migrating to `EventStatistics` (0.11.0)

0.11.0 replaces the five event-statistics result types with one, `EventStatistics`
(`quantark.asset.equity.engine.event_stats`). There are no deprecated aliases: code that reads an
old type or field breaks at import or attribute access. This note maps every old type and field to
its replacement, lists the behaviour changes callers will see, and names the tracked study outputs
that still carry the old definitions.

The new type is documented in
[`autocallable_event_stats_api.md`](../quantark/asset/equity/engine/docs/autocallable_event_stats_api.md).

Notation: `obs = stats.observations`, `ko = obs.is_ko_obs`, `pre = (np.array(obs.schedule) == "pre")`,
`post = (np.array(obs.schedule) == "post")`.

## 1. Types and functions

| Old | New |
|---|---|
| `AutocallableEventStats` | `EventStatistics` (`product_family="snowball"`) |
| `PhoenixEventStats` | `EventStatistics` (`product_family="phoenix"`, `coupons` filled) |
| `KOResetEventStats` | `EventStatistics` (`product_family="ko_reset"`, `observations.schedule` tags; REBASED adds `post_ki_offsets` and `termination`) |
| `DCNEventStats` | `EventStatistics` (`product_family="dcn"`, `coupons` filled) |
| `RiskNeutralSnowballEventStats` (path analyzer) | `EventStatistics`; `AutocallablePathAnalyzer.analyze_snowball_risk_neutral` returns it |
| `EventDistribution.from_autocallable_stats(stats)` | `EventDistribution.from_statistics(stats)` |
| `EventDistribution.from_dcn_stats(stats)` | `EventDistribution.from_statistics(stats)` |
| `EventDistribution._from_ko_reset` (private) | removed; `from_statistics` handles KO-reset ABSOLUTE and REBASED |
| `_as_event_statistics` | never public (a transition helper inside the 0.11.0 development branch); removed |
| `payment_aware_cashflow_fields` | removed with the old types it served (it recovered undiscounted cash as discounted / DF, wrong on path-dependent rows). Producers use `build_cash_ledger` / `build_rebased_cash_ledger`. |
| `DCNEventStats.to_dict()` | removed. `DCNMCResult.to_dict()` serialises its `event_stats` (an `EventStatistics`) field by field. |
| `engine.calculate_event_stats(...)` | same name; returns `Optional[EventStatistics]`. DCN engines (all 8) now implement it, with `lifecycle_state=`. |
| `engine.price_with_events(...)` | same name and `PricingResult(npv, event_distribution)`; `npv == price()` bitwise on every engine |

## 2. Fields of `AutocallableEventStats` (and the Snowball part of every old autocallable type)

| Old field | New path | Notes |
|---|---|---|
| `pv` | `pv` | Now `price()` bitwise on every engine (MC: the value of `price()` on the same paths; ADI was 1–2 ULP off). |
| `ko_times` | `obs.times[ko]` | Rows are the union of KO and coupon observations; filter with `is_ko_obs`. |
| `ko_probability` | `obs.probability` | 0 on coupon-only rows. |
| `survival_probability` | `obs.survival` | P(alive after the row). KO-reset ABSOLUTE also drops the never-knocked-in maturity mass at its determination time. |
| `expected_discounted_ko_cashflow` | `obs.discounted_cash` | **Coupons excluded.** A Phoenix coupon (and released arrears) paid with a KO is now in `coupons.discounted_cash`. |
| `ki_probability` | removed | Its definition differed by engine (PDE/QUAD: settles knocked in; MC and legacy QUAD V1 KO-reset: ever breached). Use `ki_settlement.probability` for "settles knocked in", or `knock_in.probability` for P(KI before any KO). Neither is the old MC number. |
| `expected_discounted_maturity_cashflow` | `maturity.discounted_cash + ki_settlement.discounted_cash` | The old no-KO maturity total, now split into its two outcomes, each computed directly. |
| `reconciliation_error` | `reconciliation_error` | Computed by the type: `pv − Σ outcome cash − Σ coupon cash − Σ receivables`. Never passed in, never absorbed. |
| `ki_times` | `ki_table.times` | One row per product KI observation; continuous KI one row per trading day. |
| `ki_event_probability` | `ki_table.probability` | **Definition change:** P(first KI at the row, **before any KO**). |
| `ki_survival_probability` | `ki_table.survival` | **Definition change:** P(not knocked in and not knocked out after the row). |
| `ki_ever_probability` | removed → `knock_in.probability` | **Definition change.** The old field counted a breach *after* a knock-out ("including after a knock-out"). `knock_in.probability` is P(KI before any KO), smaller wherever paths knock out first. No field reports KI-ever. |
| `ki_survive_knocked_in_probability` | `ki_settlement.probability` (== `knock_in.probability_no_ko`) | Same meaning: KI and no KO. |
| `determination_times` | `ledger.determination_times` | |
| `payment_times` | `ledger.payment_times` | |
| `expected_undiscounted_cashflows` | `ledger.cash_to_pay` | Now computed directly. The old value was discounted / DF(payment), wrong on EXPIRY coupons, memory arrears and REBASED rows. |
| `expected_discounted_cashflows` | `ledger.discounted_cash` | |
| `determination_dates`, `payment_dates` | `ledger.determination_dates`, `ledger.payment_dates` | |
| `provenance` | `provenance` | Required (was `Optional`). |

New fields with no old counterpart: `maturity` and `ki_settlement` rows (time, payment time,
dates, `cash_to_pay`), `knock_in.expected_time`, `knock_in.expected_loss`, `expected_lifetime`,
`receivables`, `total_discounted_cash`, `total_cash_to_pay`, `probability_residual`,
`unavailable`, `standard_errors` (MC), per-row `payment_is_path_dependent`, the KI table's
`dates`, `payment_times`, `interpolated`, `interpolation_scheme`.

## 3. Fields of `PhoenixEventStats`

| Old field | New path | Notes |
|---|---|---|
| `coupon_probability` | `coupons.probability` | P(alive just before the row and barrier met, a simultaneous KO included). `None` when pruned. |
| `expected_discounted_coupon_cashflow` | `coupons.discounted_cash` | Now includes the coupon and arrears paid with a KO (moved out of KO cash). |
| `coupon_payment_is_path_dependent` | `coupons.payment_is_path_dependent` | Now a per-row array; True on every row of an EXPIRY coupon on every engine. |

## 4. Fields of `KOResetEventStats`

| Old field | New path | Notes |
|---|---|---|
| `ko_times`, `ko_probability`, `survival_probability`, `expected_discounted_ko_cashflow` | `obs.*` | Both schedules in one table, tagged; select with `pre` / `post`. |
| `pre_ko_times` | `obs.times[pre]` | |
| `pre_ko_probability` | `obs.probability[pre]` | |
| `post_ko_times` | ABSOLUTE: `obs.times[post]`; REBASED: `post_ki_offsets.offsets[kind == "ko_post"]` (offsets) or the `"ko_post"` rows of `termination` (absolute) | |
| `post_ko_probability` | ABSOLUTE: `obs.probability[post]`; REBASED: `post_ki_offsets.probability[kind == "ko_post"]` | |
| `pre_ko_probability_total` | `obs.probability[pre].sum()` | |
| `post_ko_probability_total` | ABSOLUTE: `obs.probability[post].sum()`; REBASED: the offset `ko_post` rows' sum | |
| `expected_discounted_post_ko_cashflow` | ABSOLUTE: `obs.discounted_cash[post].sum()`; REBASED: the offset `ko_post` rows' cash sum | |
| `pre_ko_payment_times` | `obs.payment_times[pre]` | |
| `post_ko_payment_times` | `obs.payment_times[post]` (ABSOLUTE); REBASED: `termination.payment_times` of the `ko_post` rows | |
| `expected_discounted_pre_maturity_cashflow` | `maturity.discounted_cash` | |
| `expected_discounted_post_maturity_cashflow` | `ki_settlement.discounted_cash` | |
| `pre_maturity_probability` | `maturity.probability` | |
| `post_maturity_probability` | `ki_settlement.probability` | |
| `pre_maturity_time`, `pre_maturity_payment_time` | `maturity.time`, `maturity.payment_time` | |
| `post_maturity_time`, `post_maturity_payment_time` | `ki_settlement.time`, `ki_settlement.payment_time` | REBASED: the totals row at the latest candidate knocked-in settlement; actual dates in the `termination` `ki_settlement` rows. Since 0.16.0 every knocked-in note settles at the product terminal (the exercise date; item 24), so both are that one date. |
| `post_ko_times_are_offsets` | `stats.rebased` | REBASED results carry `post_ki_offsets` and `termination`; `from_statistics` converts them instead of raising `NotImplementedError`. |

## 5. Fields of `DCNEventStats`

| Old field | New path | Notes |
|---|---|---|
| `ki_probability` | `knock_in.probability` | P(KI before any KO); the DCN already stopped KI monitoring at a KO, so the meaning is unchanged. |
| `ko_probability` | `obs.probability.sum()` | |
| `ko_timing_distribution` | `obs.probability` | Array on the shared monthly grid; rows inside `ko_lock_months` are 0. |
| `coupon_probability` | `coupons.probability` | P(the row's fixed coupon is paid), on the observation grid. |
| `expected_life_years` | `expected_lifetime` | Same quantity, on the DCN's ACT/365F axis (0.14.0: on the pricing environment's axis, like every other DCN time; identical on CALENDAR_DAYS / ACT_365 environments). |
| `prob_survive_no_ki` | `maturity.probability` | |
| `prob_survive_ki` | `ki_settlement.probability` | |
| `expected_discounted_loss_leg` | `ki_settlement.discounted_cash` (signed by `direction_sign`) | Its magnitude is also `knock_in.expected_loss` (unsigned, ≥ 0). |
| `pv` | `pv` | `price()`, signed by `direction_sign`. |
| `determination_times`, `payment_times`, `expected_undiscounted_cashflows`, `expected_discounted_cashflows`, `determination_dates`, `payment_dates` | `ledger.*` | As in section 2. |
| `to_dict()` | removed | See section 1. |

## 6. Fields of `RiskNeutralSnowballEventStats` (path analyzer)

| Old field | New path | Notes |
|---|---|---|
| `pv_mc` | `total_discounted_cash` | The analyzer's cash sum. `pv` is now `SnowballMCEngine.price()`. |
| `std_error`, `num_paths` | removed | One path set is one batch: `standard_errors is None`, `unavailable["standard_errors"] == "undefined: single batch"`. |
| `ko_times`, `ko_prob`, `survive_prob`, `expected_discounted_ko_cf` | `obs.times`, `obs.probability`, `obs.survival`, `obs.discounted_cash` | |
| `ki_probability` | `knock_in.probability` (KI before any KO) or `ki_settlement.probability` | Was KI-ever. |
| `expected_discounted_maturity_cf` | `maturity.discounted_cash + ki_settlement.discounted_cash` | |
| `reconciliation_error` | `reconciliation_error` | **Sign flipped:** old `pv_mc − price`, new `pv − Σ cash`. |

## 7. `EventDistribution`

| Old | New | Notes |
|---|---|---|
| `event_times` | `stream_times[event_type]` | One axis per stream. KO and COUPON share the observation grid; KI has the KI table's axis. |
| `event_dates` | `stream_dates[event_type]` | |
| `mc_ko_times` | removed | Nothing read it. |
| `survival_probability` (n + 1 values with a leading 1) | `survival_times`, `survival_probability` | Own axis starting at 0. Values are unchanged when the first observation is after 0; an observation at 0 gives its post-event survival as the first value. |
| positional construction | keyword-only | |
| — | `probability_residual`, `rebased`, `terminated`, `determination_time(event)`, `ended()`, `ensure_live()` | New. |
| — | `survival_after(t)` | New. Survival just after `t`: `survival_at(t)` less the maturity-type terminations determined at `t`. |
| — | `survival_at(t, anchor=)`, `survival_after(t, anchor=)`, `SurvivalAnchor` | New (D32). `anchor=SurvivalAnchor.PAYMENT` counts every termination as alive until its payment time; default `DETERMINATION` is D29. Raises `ValidationError` without termination payment times. |
| — | `knock_in_carried` (field and `from_statistics(..., knock_in_carried=)`), `knock_in_was_carried(product, lifecycle_state)` | New. A carried knock-in is a past event: empty KI stream. |

## 8. Replay schema (product replay frames)

Column names and types are unchanged; the meanings follow the new type.

| Column | New source |
|---|---|
| `ki_probability_to_maturity` | `ki_settlement.probability` (was the engine-dependent `ki_probability`) |
| `expected_discounted_maturity_cashflow` | `maturity.discounted_cash + ki_settlement.discounted_cash` |
| `next_ko_probability`, `total_remaining_ko_probability`, `survival_probability`, `expected_discounted_ko_cashflow` | the KO rows (`is_ko_obs`) of `observations` |
| KI event rows | `ki_table` rows only. The old row invented at the maturity date with the scalar `ki_probability` is gone. |

A statistic listed in `unavailable` is recorded as NaN, never as a stand-in.

## 9. Behaviour changes callers will see

1. **KI is never triggered after a KO** on any engine (DCN already behaved so). P(KI) and the KI
   table shrink wherever paths knock out before the barrier is crossed; `FixedPayoffLeg` AT_KI
   values move accordingly.
2. **KO wins a same-instant tie** with a discrete KI, on every engine.
3. **Phoenix coupons paid with a KO** are coupon cash, not KO cash.
4. **Maturity outcomes are computed directly**, not as `1 − ΣKO − ki`. The difference is
   `probability_residual`, which `from_statistics` absorbs into MATURITY_NO_KO and carries on the
   distribution. Grid KO-reset MATURITY_NO_KO moves by up to about 3e-9.
5. **The KI stream has its own axis.** AT_KI legs pay on KI dates (KI observation time plus the
   leg's `payment_offset_days`) where they used to raise or the stream was dropped for having a
   different length from the KO grid.
6. **REBASED KO-reset on MC** converts to an `EventDistribution` on the absolute candidate axis; cash
   legs value it (an `AutocallableCashLeg` must list every candidate time that carries mass). Folding
   a REBASED note is still refused (`CapabilityError`).
7. **`price_with_events(...).npv == price()` bitwise** on every engine. MC trade PVs moved by MC
   noise to the `price()` value (statistics are now recorded on `price()`'s paths); Heston ADI moved
   by 1–2 ULP.
8. **MC statistics come from `price()`'s paths**, so MC event numbers differ from 0.5.5 by sampling
   noise. MC `calculate_event_stats` on an expired note returns `None` (was `ValueError`).
9. **Terminated notes** (QUAD V2, DCN with `lifecycle_state`): receivables-only statistics when cash
   is unpaid, `None` when settled; `price_with_events` returns `EventDistribution.ended()`, which
   event-dependent legs refuse. QUAD V2 used to raise; DCN returned no statistics.
10. **DCN:** every engine implements `calculate_event_stats`. COUPON-basis legs on a DCN now value
    (they raised). DCN PDE produces native statistics (it used to fall back to a maturity-only
    distribution).
11. **EXPIRY coupon rows are path-dependent on every engine**, not just QUAD V2 and PDE; asking the
    distribution for one fixed coupon payment time raises.
12. **KO-reset ABSOLUTE on MC:** the never-knocked-in maturity is determined at the first
    schedule's end with its own settlement, and the survival drops it there (was the one-maturity
    layout at the last KO record). Probabilities do not move.
13. **QUAD V1:** Phoenix KO-at-valuation now emits its coupon stream. `event_stats_mode=
    "forward_density"` reports no KI path statistics and raises `StatisticsRefused` for memory or
    EXPIRY Phoenix (it used to return empty coupon cash).
14. **Unavailable instead of wrong.** Routes that cannot compute the KI path statistics (ADI scalar
    / sparse / semi-Lagrangian transport, coarse ADI meshes with a negative first-KI row, QUAD V2
    non-default continuous routes, QUAD V1 BGK, the path analyzer on continuous KI) return `None`
    with a reason. Read such fields with `stats.require(path)`.
15. **QUAD V2 memory Phoenix with `initial_coupon_arrears > 0`** now pays the arrears (price
    moves; see the CHANGELOG). A lifecycle count plus a different non-zero amount raises
    `ValidationError`.
16. **Heston-SLV conditional-control MC** raises `PricingError` when a control-corrected outcome
    probability breaks its bound (seen below about 256 paths per batch).
17. **Risk report:** "P(KI before maturity)" is replaced by "P(KI before any KO)"
    (`knock_in.probability`) and "P(matured knocked in)" (`ki_settlement.probability`). The MC
    "PV ± SE, paths" line is replaced by "PV (event statistics; statistics: <model>)"; unavailable
    statistics are listed by path.
18. **Settled notes leave the survival at their determination time (D29).** A knock-out leaves at
    its observation row. A maturity-type termination (never-knocked-in maturity, knocked-in
    settlement, each REBASED path's own settlement) is alive at its determination time and gone right
    after it, even while its redemption is still unpaid. It is never revived, and it stays
    gone past the last node. Accrual legs running past a settled note's end now pay nothing on it
    (aged DCN quarterly ENTER leg to 2.0: MC 6598.93 → 3453.33). A KO-reset ABSOLUTE COMPLETE_PERIOD
    leg pays its period ending at the first schedule's maturity on the notes that mature there. A
    COMPLETE_PERIOD leg whose last period ends on a later settlement date pays nothing on the matured
    mass (`test/cashleg/test_d29_determination_time.py`).
19. **A carried knock-in has no KI stream (R1).** Build the distribution with
    `from_statistics(stats, knock_in_carried=knock_in_was_carried(product, lifecycle_state))`; the
    engine facades do. An AT_KI leg on an already-knocked-in note values 0, and an unpaid past KI
    leg payment has no engine-side value.

20. **KO-reset with EXPIRY coupon pay: a first-schedule knock-out pays at the first schedule's
    maturity** (plus the terminal delay, with the never-knocked-in maturity) on every engine. PDE 1D,
    local-vol PDE, Heston/SLV ADI, QUAD V1 and QUAD V2 paid it at the product maturity; MC already
    paid it there. Prices of those contracts rise (+1.957 on the 2-year matrix contract, 91.34 →
    93.29, now within 0.3 SE of MC; see the CHANGELOG), and `observations.payment_times` /
    `payment_dates` of the `pre` rows move to the maturity row's. Probabilities and cash amounts do
    not move.
21. **PDE / ADI partial protection without an airbag: the knocked-in edge row reads the payoff
    where the floor does not bind on the edge cell.** Partially protected Snowball, reverse,
    Phoenix and KO-reset notes whose floor does not bind at the grid's knock-in edge (deep floors,
    e.g. a 90% maximum loss) price higher where paths reach that edge: local vol on the default
    grid +0.63 to +0.70 on the 90% test notes (from −19 to −25 SE to within 1 SE of MC), flat vol and
    Heston ADI below 2e-3. Notes whose floor binds there (e.g. 10–30% maximum loss) are bitwise
    unchanged (see the CHANGELOG).
22. **KO-reset settlement precedence: an explicit `settlement_date` comes first (D33).** A KO-reset
    note that ends with the first schedule (the never-knocked-in maturity; under EXPIRY pay also a
    first-schedule knock-out) is paid on the product's `settlement_date` when one is booked, else at
    the first schedule's maturity plus the settlement delay. MC already paid it there; PDE 1D,
    local-vol PDE, Heston/SLV ADI, QUAD V1, QUAD V2 and the fold structure paid it at the first
    schedule's maturity plus (settlement date − product maturity). Dated notes with a
    `settlement_date` and a first schedule shorter than the product price lower on the grid engines
    (−2.47 EXPIRY / −0.52 INSTANT on the 2-year matrix note on dates, now within 1.9 SE of MC; see the
    CHANGELOG), the `maturity` row's `payment_time` / `payment_date` become the settlement date's (and
    the EXPIRY `pre` rows' with it), and the MC fold route on these notes values instead of raising a
    binding mismatch. Notes without a `settlement_date`, numeric notes (they cannot carry one) and
    notes whose first schedule runs to the product maturity are bitwise unchanged. The rule lives in
    `settlement_support.first_schedule_settlement` (dated: `first_schedule_terminal_timing`).
23. **Booking of a KO-reset note that ends with the first schedule (D30, D33).** The lifecycle
    tracker books a first-schedule knock-out under EXPIRY pay on that note's payment (the
    `settlement_date` when booked, else the first schedule's maturity plus the settlement
    convention), as it books the never-knocked-in maturity; it used to book the record's own
    settlement date. Its calendar schedule (simulated paths) places the same settlement day and
    delay. The intraday timeline's pre-KI KO events under EXPIRY pay carry that payment instant
    instead of the product terminal's. Booking only; the intraday price follows in item 25.
24. **KO-reset MC: the knocked-in redemption reads the spot at the second schedule's end (D31; replaced
    in 0.16.0, see the end of this item).** On
    an ABSOLUTE second schedule (a carried knock-in included), BSM, local-vol, Heston and Heston-SLV MC
    paid the knocked-in redemption at the second schedule's end but read its spot at the grid's last
    node: the first schedule's end when that runs past the second schedule. They now read it at the
    second schedule's end node, as REBASED MC, PDE and QUAD do. Paths are unchanged. MC prices of
    ABSOLUTE KO-reset notes whose second schedule ends before the grid move. The main case is the
    tracker's ABSOLUTE copy of a REBASED note knocked in early: −0.085 on a 2-year note knocked in on
    0.25 and aged 0.3, moving from +8 SE to −1 SE against PDE. The `ki_settlement` cash moves with
    them. The REBASED/ABSOLUTE pair now prices the same (the former 0.0252 "tenor" gap was this
    readout). Those two examples are contract shapes refused since item 26 (the second schedule ends
    before the first); on valid contracts the readout moves only where the product `maturity` runs past
    the second schedule's end. A knock-in after the second schedule's end can no longer occur (item 26):
    every knocked-in path reads at the second schedule's end.
    **Replaced in 0.16.0 (owner ruling 2026-11-27).** A knocked-in KO-reset observes the second
    schedule's knock-outs up to its last observation; if none fires, it is a live put to the
    product's exercise date. Every engine, MC included, on ABSOLUTE, carried and REBASED notes, reads
    the put on the spot at the exercise date and pays it at the exercise settlement (an explicit
    `settlement_date` when booked, else exercise + settlement delay; `resolve_terminal_timing`). The
    `ki_settlement` row and EXPIRY-paid second-schedule knock-outs sit there too. A KO-reset whose
    exercise date precedes the latest possible end of the second schedule is refused at construction.
    The readout above therefore differs from 0.16.0 only where the exercise date is after the second
    schedule's end; there MC moved (see the 0.16.0 CHANGELOG, "Knocked-in KO-reset put at the
    exercise date").
25. **KO-reset intraday twin: the first schedule is paid on the settlement date (D34).** The float-time
    twin of a dated KO-reset note now carries the payment of a note that ends with the first schedule
    as `first_schedule_settlement_time`, a new numeric-clock argument of
    `KnockOutResetSnowballOption`. It is resolved once from the dated contract per D33
    (`ContractTimeline.first_schedule_payment`), and every engine reads it through
    `first_schedule_settlement` / `first_schedule_terminal_timing`. The twin used to keep only the
    terminal's lag (settlement − maturity), so its engines paid the never-knocked-in maturity (and an
    EXPIRY first-schedule knock-out) at the first schedule's maturity plus that lag. Intraday prices of
    dated notes with a `settlement_date` whose first schedule ends before the product maturity, not
    knocked in, are lower. Example: −2.55 EXPIRY / −0.34 INSTANT on a fresh 2-year note with principal,
    first schedule to one year, settled 20 days after the exercise date. They now equal the dated note
    on the same engine on the twin's clock, to the bit. Every other intraday price and every
    non-intraday price is bitwise unchanged. A numeric contract may set the argument itself; a dated
    contract that sets it is refused (clock rule).
26. **KO-reset validity: the second schedule ends last (D35, breaking).** `KnockOutResetSnowballOption`
    refuses at construction (`ValidationError`, on the numeric and the dated clock) a contract whose
    second schedule's last date falls before the first schedule's last date. ABSOLUTE: the booked
    dates (times). REBASED: the second schedule hangs from the knock-in, so the first knock-in
    observation plus the second schedule's last offset (dated: `add_months`) must not fall before the
    first schedule's last date. Equality is allowed. The message names the dates. Such a contract had
    a knock-in with no second schedule in force (the late knock-in left open in 0.11.0 development);
    callers holding one must rebook it with a second schedule that reaches the first schedule's end.
    A valid REBASED note always converts (`with_absolute_schedule_2`, the lifecycle tracker) to a valid
    ABSOLUTE copy; on the tracker's day grid a REBASED note booked exactly on the boundary with off-day
    times keeps its last offset on the next day when rounding would put it a day short
    (`snapping._keep_schedule_two_last`). The builder `create_ko_reset_snowball` follows the product.
27. **Theta of a KO-reset knocked out at the as-of date under EXPIRY pay (D30 completion).** Theta
    decides an observation at `t0` and carries a contract ended there as its `t0` value re-discounted
    from its payment. A first-schedule knock-out under EXPIRY pay is paid with the note that ends with
    the first schedule (D30, D33: `first_schedule_payment_time`), as every engine prices it; theta used
    the record's own settlement (the observation day plus its lag), so a note whose first schedule runs
    on past the knock-out was booked as paid within the bump and its theta was minus its whole value
    (−113.29 on a principal note, now +0.0093). INSTANT pay and second-schedule knock-outs are
    unchanged. Monte Carlo's knock-out decided at zero time to maturity reads the same rule; there the
    first schedule ends at the product terminal, so its price is unchanged.
28. **Opt-in accrual to the payment date (D32).** `AccrualLeg` gains `survival_until:
    SurvivalAnchor`. The default `DETERMINATION` keeps D29 (item 18) bit for bit; nothing changes for
    an existing leg. `PAYMENT` counts every termination -- knock-out, never-knocked-in maturity,
    knocked-in settlement, each REBASED path's own settlement -- as alive until its own payment time
    (`observations.payment_times`, the maturity / `ki_settlement` `payment_time`, the REBASED
    `termination.payment_times`) and gone after it: a COMPLETE_PERIOD period ending on a settlement
    date pays on the matured mass, a period ending on a T+k knock-out's payment pays on it, and under
    EXPIRY coupon pay a knock-out accrues until the maturity payment. Survival is then a step
    (`1 − mass paid strictly before t`). The leg also reads
    the maturity streams (`required_event_types`), folds as before, and `LegCashBook` truncates a
    knock-out at its settlement time. Missing termination payment times raise `ValidationError`;
    `PAYMENT` on a `PAY_FULL_SCHEDULE` leg is refused.

29. **0.13.0: QUAD V1 `event_stats_mode` removed (breaking).** The opt-in
    `event_stats_mode="forward_density"` diagnostic (provenance `("quad_v1_forward_density",
    "quad_v1")`, item 13) is gone, and with it the `QuadParams.event_stats_mode` field: QUAD V1
    event statistics have one model, riding the price's own operator. Passing the field at all
    (`"stacked"` included) raises `TypeError` from the constructor and `ValidationError` ("Unknown
    parameter keys") from `QuadParams.from_config` / a config file; drop it. KO-reset used to ignore the flag
    silently; it now fails the same way at `QuadParams` construction. Prices and the default
    statistics are unchanged, bit for bit.

30. **After 0.20.3: survival is held between observations.** `survival_at` and `survival_after` under the
    default anchor interpolated the knock-out part between observation dates, so a truncating
    `AccrualLeg` lost interest while the note could not end: before the first knock-out date (a
    lock-out), and between two dates when its periods do not start or end on them. Survival is now
    held at the last observation, which is how `LegCashBook` always booked the cash. A knock-in
    termination still leaves at its own record. Legs whose periods all fall on observation dates, with
    none inside a lock-out, do not move; on a 1Y snowball with a two-month lock-out and 3% monthly interest the
    leg is worth 6% more, and 11-12% more with weekly or daily periods. A knock-in termination decided
    on the valuation date itself also ends the survival there.
31. **After 0.20.3: a dated note's legs are read on the environment's clock.** Leg times are booked as days / 365
    from the contract's start. On an environment with another day count (`BUSINESS_DAYS`, `ACT_360`) the note's
    observations sit at other times, so a period next to a knock-out date could count, or miss, a whole period, legs
    were discounted from the wrong time, and an `AutocallableCashLeg` was refused. `EquityPosition.on_valuation_clock`
    now places each leg time, as the calendar date it stands for, where the environment puts that date, and marks the
    legs `LegClock.ENVIRONMENT`; accrual fractions stay as booked. The same holds for a valuation inside the day
    (a valuation date with a time), where the note's dates are one day nearer than its legs', **also on a days / 365
    environment**. Nothing changes on a days / 365 environment valued at midnight, or for a numeric note. Legs you
    booked on the environment's own clock must now say so (`cash_legs_clock=LegClock.ENVIRONMENT`, times from the
    valuation date); a multi-day run refuses them, because it books flows on their dates, and it now honours
    `LegClock.VALUATION` instead of reading such legs from the contract's start.
32. **After 0.20.3: statistics with no knock-out date left.** A snowball, Phoenix or knock-in termination whose last
    knock-out date is behind now has full statistics (an empty knock-out table, the knock-ins ahead and both maturity
    outcomes). QUAD V1 and PDE returned `None`, so legs saw the plain maturity as certain; Monte Carlo raised.

## 10. Known limitations in 0.11.0

- DCN statistics stay on the DCN's own ACT/365F axis, like DCN `price()`. Under `BUSINESS_DAYS` or
  `ACT_360` environments both are mis-discounted; the fix moves prices and is left to a separate
  release. DCN receivable rows mix axes until then (decision on the DCN axis, payment on the
  environment axis).
- REBASED KO-reset statistics exist on MC only.
- Local-vol MC `estimator="one_step_survival"` has no statistics.
- `PricingSession` `EVENT_STATS` is refused for `DCNPDEEngine` and `LocalVolDCNPDEEngine`.
- Continuous KI `knock_in.expected_time` sits about half a trading day below MC on the grid engines. The field
  is E[first crossing time] (DESIGN §4.5); QUAD V1/V2 place each day's crossing mass at the day's midpoint and
  PDE 1D / ADI at the crossing step's midpoint, while MC books a crossing at the end of its MC step (one trading
  day). The table rows themselves sit at each trading day's end on every engine (spec D18). The gap is inside
  spec AC13's continuous-KI tolerance (one trading day; plus one MC step on MC). On the flat continuous-KI
  Snowball of the cross-engine smoke (`test/event_statistics`) the grid engines read 1.7e-3 years (0.43 trading
  day) below the MC reference, whose standard error there is 1.7e-3 years.
- QUAD V1 Phoenix EXPIRY `reconciliation_error` is about 7e-9 × pv at 401 nodes, shrinking under
  refinement (a pre-existing price-side projection difference).
- No KI after a certain KO (AC9) holds on grid engines up to truncated-domain edge mass: with the KO
  barrier below the grid, the knocked-in far-edge row counts edge-reaching mass as knocked in (LV
  PDE 1.07e-5 at width 4, 4.9e-9 at 6, 2.6e-13 at 8; ADI ≤ 5e-9). P(KI) = 1 − ΣP(KO) holds.
  Recorded deviation.
- Local-vol MC default stepping is biased on skewed surfaces; references use
  `max_sde_step_days=1`.
- A protection floor whose kink lies just beyond the PDE grid edge is invisible to the knocked-in
  edge row, closed-form or payoff-read; on skewed local vol at maximum losses of about 50–78% the
  default-grid price keeps up to about 0.14 of domain-width dependence (2-year monthly Snowball).
  Pre-existing; a wider domain removes it.
- PDE 1D and QUAD V1/V2 depend on the product `maturity` for a carried-knock-in ABSOLUTE contract
  whose second schedule ends before it; MC does not. On a valid note (both schedules monthly to 6
  months, KI 80, spot 90) the grid engines give 94.43 with maturity 1.0 and 95.06 with maturity 0.5;
  MC gives 95.07 either way. Tracker copies end with their second schedule and agree across engines.
- D29's determination-time rule: a COMPLETE_PERIOD funding leg ending on a settlement date after the
  determination pays nothing on the matured mass. Opt in to `AccrualLeg(survival_until=SurvivalAnchor.PAYMENT)` (D32) where the
  trade accrues to the payment date.
- `AutocallablePathAnalyzer` prices a KO-reset Snowball with Snowball semantics (one KO schedule,
  no reset at knock-in) and labels its statistics family `snowball`. It does not refuse the product;
  use an engine for KO-reset statistics.
- Model-validation certificates: the intraday study's `implementation_fingerprint`s moved with this
  release (they were already stale at 0.5.5). The certified numbers are unchanged, but the next amend
  of those certificates must re-run their references.

## 11. Tracked study outputs still on the old definitions

These files were produced before 0.11.0 and were not re-run (each is a long study run). Their
prices stand; their KI numbers use the old KI-ever or the old maturity split. Re-run the study to
refresh them.

| File | Stale content |
|---|---|
| `example/case_studies/snowball_q_term_structure/data/*` (`static_risk.csv`, `static_summary.json`, `fleet_summary.json`, `ki_probe_roll_window.csv`, `q_term_structure_report.html`, ...) | `p_ki` was P(KI ever); the scripts now write P(KI before any KO) |
| `example/case_studies/snowball_q_term_structure/README.md` §2b | P(KI) tables and text on the KI-ever definition |
| `example/case_studies/snowball_2y_carry_curve/README.md` | "P(KI) 62.9% vs 61.6%" is KI-ever; `results/pricing.json` was regenerated (P(KI before KO) 0.354) |
| `example/case_studies/gaussian_quad_comparison/results/events_*.json`, `REPORT.md` | maturity numbers on the old `expected_discounted_maturity_cashflow` split |
| `example/case_studies/quad_v2_validation/README.md` | says continuous KI-ever is unavailable on V2; V2 now reports P(KI before any KO) and a continuous KI table |
| `docs/autocall-engine-perf/demos/capture_stats_goldens.py` | reads the removed event-statistics fields and raises `AttributeError` on 0.11.0 |
| `docs/research/continuous-ki-consistency/`, `docs/research/vol-model-ki-consistency/` | measure the old KI-ever field; pricing results stand. Their scripts read the removed `ki_ever_probability` / `ki_survive_knocked_in_probability` fields and now raise `AttributeError` on 0.11.0 |
