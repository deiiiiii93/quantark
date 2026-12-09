# Certification report: snowball-localvol-1d

Evidence digest: `6026e70bf9fd94f977b5cd605086331ed9d70bc418f925c0f1e0fca512b566c5`

Machine: `arm64` / macOS-27.2.1-arm64-arm-64bit - Python 3.11.8, NumPy 2.4.6, quantark `82d9ba12adab5a78fa718735076f46b60c351bcc`

## Amendment

| field | value |
|---|---|
| parent | /Users/fuxinyao/quant-ark/.claude/worktrees/pde-ki-interface/docs/modelvalidation/certificates/snowball-localvol-1d/2026-10-06/certificate.json |
| parent digest | `718ef591cc9dafc03f32afa15055eb59dba2b9159241a2ebcf65911d025fd552` |
| reason | The 1D PDE routes solve a continuous knock-in as a Dirichlet interface of the implicit step (Shortley-Weller row at the first live node) and drop the FIRST_PASSAGE correction (spec 2026-12-08-pde-1d-continuous-ki-interface). Discrete-KI cells re-run unchanged. |
| re-priced | 48 cell(s) |
| carried forward | 0 cell(s) |

## Decisions

| candidate | decision |
|---|---|
| equity.snowball.localvol_pde | ADMITTED |

Bounds: cell 0.5 c, mean signed bias 0.1 c, standard-error budget 0.25 x cell, interval k 2.

## Engine configuration

Resolved rather than named: a profile such as `standard` is an indirection whose meaning can change between releases. These are the requested settings.

| engine | setting | value |
|---|---|---|
| equity.snowball.localvol_pde | accuracy | standard |
| equity.snowball.localvol_pde | engine | LocalVolSnowballPDESolver |
| equity.snowball.localvol_pde | grid.bounds | (None, None) |
| equity.snowball.localvol_pde | grid.day_count | 252 |
| equity.snowball.localvol_pde | grid.discrete_monitoring_damping | ['half_step', 1, 1] |
| equity.snowball.localvol_pde | grid.eps_crit | 0.003 |
| equity.snowball.localvol_pde | grid.event_damping_steps | 2 |
| equity.snowball.localvol_pde | grid.max_points | 2000 |
| equity.snowball.localvol_pde | grid.max_steps | 12000 |
| equity.snowball.localvol_pde | grid.num_std | 4 |
| equity.snowball.localvol_pde | grid.points | 400 |
| equity.snowball.localvol_pde | grid.steps_per_day | 4 |
| equity.snowball.localvol_pde | grid.terminal_damping_steps | 1 |
| (benchmark) | engine | LocalVolSnowballMCEngine |
| (benchmark) | estimator | plain |
| (benchmark) | greeks | paired central difference (common random numbers) |
| (benchmark) | lv_time_sampling | integrated |
| (benchmark) | method | randomized_quasi |
| (benchmark) | paths_per_batch | 65536 |
| (benchmark) | substeps_per_interval | 8 |

## Benchmark sampling

| case | batches | stopped because | standard errors (raw) |
|---|---|---|---|
| calm_discrete_ki | 4 | se_budget_met | delta: 0.00661, gamma: 7.79e-05, pv: 1.19 |
| calm_european_ki | 4 | se_budget_met | delta: 0.00713, gamma: 0.00014, pv: 0.968 |
| calm_inside_listed_grid | 4 | se_budget_met | delta: 0.00489, gamma: 7.32e-05, pv: 0.806 |
| calm_near_expiry | 4 | se_budget_met | delta: 0.00544, gamma: 0.000151, pv: 0.0986 |
| calm_near_ki | 4 | se_budget_met | delta: 0.0027, gamma: 0.000134, pv: 0.549 |
| calm_near_ko | 4 | se_budget_met | delta: 0.00348, gamma: 0.000239, pv: 0.51 |
| calm_ordinary | 4 | se_budget_met | delta: 0.00504, gamma: 0.000133, pv: 0.422 |
| calm_stepdown_ko | 4 | se_budget_met | delta: 0.00648, gamma: 0.000138, pv: 0.298 |
| crash_discrete_ki | 4 | se_budget_met | delta: 0.00246, gamma: 0.000238, pv: 0.614 |
| crash_european_ki | 4 | se_budget_met | delta: 0.00308, gamma: 0.00012, pv: 1.24 |
| crash_inside_listed_grid | 4 | se_budget_met | delta: 0.00463, gamma: 0.000188, pv: 0.261 |
| crash_near_expiry | 4 | se_budget_met | delta: 0.00181, gamma: 0.000226, pv: 0.197 |
| crash_near_ki | 4 | se_budget_met | delta: 0.00156, gamma: 0.000215, pv: 0.835 |
| crash_near_ko | 4 | se_budget_met | delta: 0.00705, gamma: 0.00018, pv: 0.666 |
| crash_ordinary | 4 | se_budget_met | delta: 0.00487, gamma: 0.00014, pv: 0.864 |
| crash_stepdown_ko | 4 | se_budget_met | delta: 0.00299, gamma: 0.000294, pv: 1.55 |

Sampling policy: 65536 paths/batch, 4-32 batches, seed 20260828, bump 0.01.

## Cells

| candidate | case | quantity | reference | SE | candidate | err (c) | interval (c) | envelope (c) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| equity.snowball.localvol_pde | crash_ordinary | pv | 4570.2 | 0.864 | 4570.61 | 0.008185 | 0.04279 | 0.0008279 | PASS |
| equity.snowball.localvol_pde | crash_ordinary | delta | 0.597314 | 0.00487 | 0.593784 | -0.00353 | 0.01327 | 3.139e-05 | PASS |
| equity.snowball.localvol_pde | crash_ordinary | gamma | -0.00046755 | 0.00014 | -0.000703538 | -0.01178 | 0.02578 | 4.033e-06 | PASS |
| equity.snowball.localvol_pde | crash_inside_listed_grid | pv | 4578.34 | 0.261 | 4579.32 | 0.01975 | 0.03023 | 0.0006286 | PASS |
| equity.snowball.localvol_pde | crash_inside_listed_grid | delta | 0.584974 | 0.00463 | 0.586322 | 0.001348 | 0.01061 | 2.107e-05 | PASS |
| equity.snowball.localvol_pde | crash_inside_listed_grid | gamma | -0.000673772 | 0.000188 | -0.000700937 | -0.001356 | 0.02018 | 1.085e-06 | PASS |
| equity.snowball.localvol_pde | crash_near_ko | pv | 4639.39 | 0.666 | 4639.2 | -0.003689 | 0.03036 | 0.0007471 | PASS |
| equity.snowball.localvol_pde | crash_near_ko | delta | 0.507707 | 0.00705 | 0.504952 | -0.002755 | 0.01686 | 7.131e-05 | PASS |
| equity.snowball.localvol_pde | crash_near_ko | gamma | -0.000874733 | 0.00018 | -0.000703774 | 0.008536 | 0.02653 | 1.837e-05 | PASS |
| equity.snowball.localvol_pde | crash_near_ki | pv | 4034.54 | 0.835 | 4034.77 | 0.004609 | 0.03807 | 5.584e-05 | PASS |
| equity.snowball.localvol_pde | crash_near_ki | delta | 0.876515 | 0.00156 | 0.875064 | -0.001451 | 0.004573 | 4.424e-05 | PASS |
| equity.snowball.localvol_pde | crash_near_ki | gamma | -0.000364237 | 0.000215 | -0.000182384 | 0.00908 | 0.03054 | 1.09e-06 | PASS |
| equity.snowball.localvol_pde | crash_discrete_ki | pv | 4581.18 | 0.614 | 4579.12 | -0.04126 | 0.06584 | 0.0006875 | PASS |
| equity.snowball.localvol_pde | crash_discrete_ki | delta | 0.60551 | 0.00246 | 0.590473 | -0.01504 | 0.01996 | 3.406e-05 | PASS |
| equity.snowball.localvol_pde | crash_discrete_ki | gamma | -0.00124101 | 0.000238 | -0.000713937 | 0.02632 | 0.05004 | 4.53e-06 | PASS |
| equity.snowball.localvol_pde | crash_european_ki | pv | 4666.66 | 1.24 | 4664.96 | -0.03414 | 0.08386 | 0.0001097 | PASS |
| equity.snowball.localvol_pde | crash_european_ki | delta | 0.526647 | 0.00308 | 0.515424 | -0.01122 | 0.01738 | 5.026e-05 | PASS |
| equity.snowball.localvol_pde | crash_european_ki | gamma | -0.000976611 | 0.00012 | -0.000705735 | 0.01353 | 0.02551 | 4.785e-06 | PASS |
| equity.snowball.localvol_pde | crash_stepdown_ko | pv | 4600.92 | 1.55 | 4600.74 | -0.003699 | 0.06583 | 0.0007559 | PASS |
| equity.snowball.localvol_pde | crash_stepdown_ko | delta | 0.571464 | 0.00299 | 0.572082 | 0.0006181 | 0.0066 | 7.652e-05 | PASS |
| equity.snowball.localvol_pde | crash_stepdown_ko | gamma | -0.000706261 | 0.000294 | -0.000713641 | -0.0003685 | 0.02974 | 6.199e-06 | PASS |
| equity.snowball.localvol_pde | crash_near_expiry | pv | 4707.05 | 0.197 | 4706.85 | -0.004155 | 0.01206 | 0.0005409 | PASS |
| equity.snowball.localvol_pde | crash_near_expiry | delta | 0.553424 | 0.00181 | 0.554149 | 0.0007259 | 0.004345 | 2.087e-06 | PASS |
| equity.snowball.localvol_pde | crash_near_expiry | gamma | -0.000724003 | 0.000226 | -0.000895391 | -0.008558 | 0.03108 | 1.045e-06 | PASS |
| equity.snowball.localvol_pde | calm_ordinary | pv | 4889.97 | 0.422 | 4889.11 | -0.01729 | 0.0342 | 0.0001465 | PASS |
| equity.snowball.localvol_pde | calm_ordinary | delta | 0.579795 | 0.00504 | 0.585838 | 0.006043 | 0.01612 | 2.609e-05 | PASS |
| equity.snowball.localvol_pde | calm_ordinary | gamma | -0.00131317 | 0.000133 | -0.0014181 | -0.005239 | 0.01856 | 7.703e-06 | PASS |
| equity.snowball.localvol_pde | calm_inside_listed_grid | pv | 4978.21 | 0.806 | 4979.35 | 0.02281 | 0.05511 | 0.0001562 | PASS |
| equity.snowball.localvol_pde | calm_inside_listed_grid | delta | 0.457397 | 0.00489 | 0.459101 | 0.001704 | 0.01149 | 9.432e-06 | PASS |
| equity.snowball.localvol_pde | calm_inside_listed_grid | gamma | -0.00167567 | 7.32e-05 | -0.00184724 | -0.008566 | 0.01588 | 2.277e-06 | PASS |
| equity.snowball.localvol_pde | calm_near_ko | pv | 4963.43 | 0.51 | 4963.16 | -0.005355 | 0.02578 | 0.0008096 | PASS |
| equity.snowball.localvol_pde | calm_near_ko | delta | 0.369924 | 0.00348 | 0.372942 | 0.003018 | 0.009983 | 2.558e-05 | PASS |
| equity.snowball.localvol_pde | calm_near_ko | gamma | -0.00116247 | 0.000239 | -0.00126268 | -0.005004 | 0.02888 | 8.247e-06 | PASS |
| equity.snowball.localvol_pde | calm_near_ki | pv | 4069.22 | 0.549 | 4068.93 | -0.005715 | 0.0277 | 0.0002451 | PASS |
| equity.snowball.localvol_pde | calm_near_ki | delta | 1.04989 | 0.0027 | 1.05206 | 0.002174 | 0.007565 | 2.523e-05 | PASS |
| equity.snowball.localvol_pde | calm_near_ki | gamma | -0.000176712 | 0.000134 | 0.000139213 | 0.01577 | 0.02917 | 1.855e-06 | PASS |
| equity.snowball.localvol_pde | calm_discrete_ki | pv | 4949.12 | 1.19 | 4950.2 | 0.02164 | 0.06918 | 0.000283 | PASS |
| equity.snowball.localvol_pde | calm_discrete_ki | delta | 0.47076 | 0.00661 | 0.473746 | 0.002986 | 0.0162 | 1.66e-05 | PASS |
| equity.snowball.localvol_pde | calm_discrete_ki | gamma | -0.00135738 | 7.79e-05 | -0.00155365 | -0.0098 | 0.01758 | 7.651e-06 | PASS |
| equity.snowball.localvol_pde | calm_european_ki | pv | 5045.68 | 0.968 | 5045.67 | -0.0001923 | 0.03898 | 0.0001285 | PASS |
| equity.snowball.localvol_pde | calm_european_ki | delta | 0.245769 | 0.00713 | 0.244811 | -0.0009575 | 0.01521 | 1.731e-05 | PASS |
| equity.snowball.localvol_pde | calm_european_ki | gamma | -0.0013305 | 0.00014 | -0.00141644 | -0.004291 | 0.0183 | 1.372e-05 | PASS |
| equity.snowball.localvol_pde | calm_stepdown_ko | pv | 4896.98 | 0.298 | 4896.13 | -0.01712 | 0.02906 | 0.0008353 | PASS |
| equity.snowball.localvol_pde | calm_stepdown_ko | delta | 0.555371 | 0.00648 | 0.553117 | -0.002254 | 0.01522 | 1.091e-05 | PASS |
| equity.snowball.localvol_pde | calm_stepdown_ko | gamma | -0.00109511 | 0.000138 | -0.00130715 | -0.01059 | 0.02441 | 5.934e-06 | PASS |
| equity.snowball.localvol_pde | calm_near_expiry | pv | 5376.42 | 0.0986 | 5375.67 | -0.01493 | 0.01887 | 0.001325 | PASS |
| equity.snowball.localvol_pde | calm_near_expiry | delta | -0.154595 | 0.00544 | -0.156676 | -0.002081 | 0.01295 | 9.797e-05 | PASS |
| equity.snowball.localvol_pde | calm_near_expiry | gamma | -0.00372323 | 0.000151 | -0.0035768 | 0.007311 | 0.02243 | 0.0002412 | PASS |

## Aggregate bias

| candidate | quantity | cells | mean bias (c) | SE (c) | passed |
|---|---|---|---|---|---|
| equity.snowball.localvol_pde | pv | 16 | -0.004408 | 0.00399 | yes |
| equity.snowball.localvol_pde | delta | 16 | -0.001292 | 0.00119 | yes |
| equity.snowball.localvol_pde | gamma | 16 | 0.000937 | 0.00222 | yes |
