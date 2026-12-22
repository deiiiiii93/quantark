# Holiday files

Each file lists the days the market is closed, weekends included, one `YYYY-MM-DD` per line under a `date` header.
`china_sse.csv` is the Shanghai Stock Exchange's (`CalendarType.CHINA_SSE`); `china.csv` (`CalendarType.CHINA`)
is the same trading-day calendar, kept identical to `china_sse.csv` over the years both cover.

The SSE closes on every day of the State Council's holiday arrangement (国务院办公厅关于部分节假日安排的通知) and on
every weekend, make-up working weekends included. The State Council announces a year's arrangement in the autumn of
the year before, and the SSE publishes its closures (关于上海证券交易所XXXX年全年休市安排的通知) in December.

| Years | What the dates are | Checked against |
|---|---|---|
| 2019 | official | SSE 上证公告〔2018〕39号 and the 2019-04-18 Labour Day adjustment (05-01..03) |
| 2020–2026 | official | the SSE's yearly notices and their adjustments (2020 Spring Festival extended to 01-31; 2024-02-09 added) |
| 2027 | official holidays | State Council 国办发明电〔2026〕10号 (2026-11-05); the SSE's own 2027 notice was not out on 2026-12-22 — check it when it is |
| 2028–2030 | **estimates** | none yet: lunar dates and the 2025 holiday rules, with guessed make-up days; replace each year when its notice is out |
| 2031–2035 (`china.csv` only) | **estimates, incomplete** | none: several festivals are missing; do not rely on these years |

To refresh both files from the exchange's published trading days (Sina, through akshare), run

    python -m quantark.util.calendar.update_holidays            # show what would change
    python -m quantark.util.calendar.update_holidays --apply    # write it

It rewrites only the years the source covers whole and keeps the later estimates; run it each December once the
exchange has published the next year's closures, and update the table above.

Checked and corrected on 2026-12-22: `china_sse.csv` lacked ten 2019 closures; `china.csv` lacked 2026-05-05,
2027-02-12, 2027-05-04 and 2027-05-05 and had a different 2028–2030 estimate.
