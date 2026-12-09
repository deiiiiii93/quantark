# Certification report: snowball-localvol-1d

Evidence digest: `d9eeddf78b8d1573c501a1f00a5973ad1e33a41826dae7bdd2f97885d2eb64ca`

Machine: `arm64` / macOS-27.2.1-arm64-arm-64bit - Python 3.11.8, NumPy 2.4.6, quantark `7b5df1c138b2a2887d63e1baf1c12e2e1baac992`

## Amendment

| field | value |
|---|---|
| parent | docs/modelvalidation/certificates/snowball-localvol-1d/2026-12-09/certificate.json |
| parent digest | `6026e70bf9fd94f977b5cd605086331ed9d70bc418f925c0f1e0fca512b566c5` |
| reason | The PDE candidate's delta and gamma are the risk module's central-difference bump (GreeksCalculator BUMP: S(1 +- spot_bump) on the frozen base layout, spot_bump = sampling.bump = 0.01), the stencil the MC benchmark and the QUAD candidates certify; the parent reported the solver's local readout, which differs by about (h^2/6) V''' at the same price (owner decision 2026-12-09, item 2). PV is unchanged; the MC benchmark is carried. |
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
| equity.snowball.localvol_pde | greeks | risk-module bump: central difference at S(1 +- spot_bump) on the frozen base layout |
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
| equity.snowball.localvol_pde | crash_ordinary | delta | 0.597314 | 0.00487 | 0.593542 | -0.003773 | 0.01352 | 5.955e-05 | PASS |
| equity.snowball.localvol_pde | crash_ordinary | gamma | -0.00046755 | 0.00014 | -0.00070093 | -0.01165 | 0.02565 | 2.61e-05 | PASS |
| equity.snowball.localvol_pde | crash_inside_listed_grid | pv | 4578.34 | 0.261 | 4579.32 | 0.01975 | 0.03023 | 0.0006286 | PASS |
| equity.snowball.localvol_pde | crash_inside_listed_grid | delta | 0.584974 | 0.00463 | 0.586073 | 0.0011 | 0.01036 | 9.249e-05 | PASS |
| equity.snowball.localvol_pde | crash_inside_listed_grid | gamma | -0.000673772 | 0.000188 | -0.000701191 | -0.001369 | 0.02019 | 0.0001986 | PASS |
| equity.snowball.localvol_pde | crash_near_ko | pv | 4639.39 | 0.666 | 4639.2 | -0.003689 | 0.03036 | 0.0007471 | PASS |
| equity.snowball.localvol_pde | crash_near_ko | delta | 0.507707 | 0.00705 | 0.505177 | -0.00253 | 0.01664 | 1.39e-05 | PASS |
| equity.snowball.localvol_pde | crash_near_ko | gamma | -0.000874733 | 0.00018 | -0.000705158 | 0.008467 | 0.02646 | 0.000227 | PASS |
| equity.snowball.localvol_pde | crash_near_ki | pv | 4034.54 | 0.835 | 4034.77 | 0.004609 | 0.03807 | 5.584e-05 | PASS |
| equity.snowball.localvol_pde | crash_near_ki | delta | 0.876515 | 0.00156 | 0.874954 | -0.001561 | 0.004683 | 3.783e-05 | PASS |
| equity.snowball.localvol_pde | crash_near_ki | gamma | -0.000364237 | 0.000215 | -0.000182299 | 0.009084 | 0.03054 | 8.642e-06 | PASS |
| equity.snowball.localvol_pde | crash_discrete_ki | pv | 4581.18 | 0.614 | 4579.12 | -0.04126 | 0.06584 | 0.0006875 | PASS |
| equity.snowball.localvol_pde | crash_discrete_ki | delta | 0.60551 | 0.00246 | 0.59024 | -0.01527 | 0.0202 | 6.276e-05 | PASS |
| equity.snowball.localvol_pde | crash_discrete_ki | gamma | -0.00124101 | 0.000238 | -0.000711283 | 0.02645 | 0.05017 | 2.686e-05 | PASS |
| equity.snowball.localvol_pde | crash_european_ki | pv | 4666.66 | 1.24 | 4664.96 | -0.03414 | 0.08386 | 0.0001097 | PASS |
| equity.snowball.localvol_pde | crash_european_ki | delta | 0.526647 | 0.00308 | 0.51531 | -0.01134 | 0.01749 | 7.929e-05 | PASS |
| equity.snowball.localvol_pde | crash_european_ki | gamma | -0.000976611 | 0.00012 | -0.000703145 | 0.01365 | 0.02564 | 2.601e-05 | PASS |
| equity.snowball.localvol_pde | crash_stepdown_ko | pv | 4600.92 | 1.55 | 4600.74 | -0.003699 | 0.06583 | 0.0007559 | PASS |
| equity.snowball.localvol_pde | crash_stepdown_ko | delta | 0.571464 | 0.00299 | 0.571926 | 0.0004614 | 0.006443 | 6.877e-05 | PASS |
| equity.snowball.localvol_pde | crash_stepdown_ko | gamma | -0.000706261 | 0.000294 | -0.000712641 | -0.0003186 | 0.02969 | 1.497e-05 | PASS |
| equity.snowball.localvol_pde | crash_near_expiry | pv | 4707.05 | 0.197 | 4706.85 | -0.004155 | 0.01206 | 0.0005409 | PASS |
| equity.snowball.localvol_pde | crash_near_expiry | delta | 0.553424 | 0.00181 | 0.554087 | 0.0006637 | 0.004283 | 0.0001247 | PASS |
| equity.snowball.localvol_pde | crash_near_expiry | gamma | -0.000724003 | 0.000226 | -0.000879884 | -0.007783 | 0.03031 | 0.0004962 | PASS |
| equity.snowball.localvol_pde | calm_ordinary | pv | 4889.97 | 0.422 | 4889.11 | -0.01729 | 0.0342 | 0.0001465 | PASS |
| equity.snowball.localvol_pde | calm_ordinary | delta | 0.579795 | 0.00504 | 0.585651 | 0.005856 | 0.01593 | 0.000225 | PASS |
| equity.snowball.localvol_pde | calm_ordinary | gamma | -0.00131317 | 0.000133 | -0.0014212 | -0.005394 | 0.01872 | 0.0007986 | PASS |
| equity.snowball.localvol_pde | calm_inside_listed_grid | pv | 4978.21 | 0.806 | 4979.35 | 0.02281 | 0.05511 | 0.0001562 | PASS |
| equity.snowball.localvol_pde | calm_inside_listed_grid | delta | 0.457397 | 0.00489 | 0.46017 | 0.002773 | 0.01256 | 0.0001202 | PASS |
| equity.snowball.localvol_pde | calm_inside_listed_grid | gamma | -0.00167567 | 7.32e-05 | -0.00181707 | -0.00706 | 0.01437 | 0.0006386 | PASS |
| equity.snowball.localvol_pde | calm_near_ko | pv | 4963.43 | 0.51 | 4963.16 | -0.005355 | 0.02578 | 0.0008096 | PASS |
| equity.snowball.localvol_pde | calm_near_ko | delta | 0.369924 | 0.00348 | 0.374213 | 0.004289 | 0.01125 | 0.0001414 | PASS |
| equity.snowball.localvol_pde | calm_near_ko | gamma | -0.00116247 | 0.000239 | -0.00123981 | -0.003862 | 0.02774 | 0.001022 | PASS |
| equity.snowball.localvol_pde | calm_near_ki | pv | 4069.22 | 0.549 | 4068.93 | -0.005715 | 0.0277 | 0.0002451 | PASS |
| equity.snowball.localvol_pde | calm_near_ki | delta | 1.04989 | 0.0027 | 1.05053 | 0.0006382 | 0.006029 | 0.001157 | PASS |
| equity.snowball.localvol_pde | calm_near_ki | gamma | -0.000176712 | 0.000134 | 0.000184414 | 0.01803 | 0.03142 | 0.002557 | PASS |
| equity.snowball.localvol_pde | calm_discrete_ki | pv | 4949.12 | 1.19 | 4950.2 | 0.02164 | 0.06918 | 0.000283 | PASS |
| equity.snowball.localvol_pde | calm_discrete_ki | delta | 0.47076 | 0.00661 | 0.474315 | 0.003555 | 0.01677 | 0.0002701 | PASS |
| equity.snowball.localvol_pde | calm_discrete_ki | gamma | -0.00135738 | 7.79e-05 | -0.00155654 | -0.009944 | 0.01773 | 0.0008684 | PASS |
| equity.snowball.localvol_pde | calm_european_ki | pv | 5045.68 | 0.968 | 5045.67 | -0.0001923 | 0.03898 | 0.0001285 | PASS |
| equity.snowball.localvol_pde | calm_european_ki | delta | 0.245769 | 0.00713 | 0.246065 | 0.0002965 | 0.01455 | 0.000229 | PASS |
| equity.snowball.localvol_pde | calm_european_ki | gamma | -0.0013305 | 0.00014 | -0.0014183 | -0.004384 | 0.0184 | 0.00078 | PASS |
| equity.snowball.localvol_pde | calm_stepdown_ko | pv | 4896.98 | 0.298 | 4896.13 | -0.01712 | 0.02906 | 0.0008353 | PASS |
| equity.snowball.localvol_pde | calm_stepdown_ko | delta | 0.555371 | 0.00648 | 0.5527 | -0.00267 | 0.01563 | 0.0001452 | PASS |
| equity.snowball.localvol_pde | calm_stepdown_ko | gamma | -0.00109511 | 0.000138 | -0.00130553 | -0.01051 | 0.02433 | 0.0003443 | PASS |
| equity.snowball.localvol_pde | calm_near_expiry | pv | 5376.42 | 0.0986 | 5375.67 | -0.01493 | 0.01887 | 0.001325 | PASS |
| equity.snowball.localvol_pde | calm_near_expiry | delta | -0.154595 | 0.00544 | -0.149258 | 0.005337 | 0.01621 | 9.2e-05 | PASS |
| equity.snowball.localvol_pde | calm_near_expiry | gamma | -0.00372323 | 0.000151 | -0.00353712 | 0.009292 | 0.02441 | 0.0005774 | PASS |

## Aggregate bias

| candidate | quantity | cells | mean bias (c) | SE (c) | passed |
|---|---|---|---|---|---|
| equity.snowball.localvol_pde | pv | 16 | -0.004408 | 0.00399 | yes |
| equity.snowball.localvol_pde | delta | 16 | -0.0007606 | 0.00119 | yes |
| equity.snowball.localvol_pde | gamma | 16 | 0.001419 | 0.00222 | yes |
