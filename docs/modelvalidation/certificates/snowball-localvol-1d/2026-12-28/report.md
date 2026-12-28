# Certification report: snowball-localvol-1d

Evidence digest: `eb702418f0217d43496e6065e6520eae7fe6ef4df1ff4b88cbe0beb74501b01d`

Machine: `arm64` / macOS-27.2.1-arm64-arm-64bit - Python 3.11.8, NumPy 2.4.6, quantark `f25914f5133fb5ade44a181e98f8ba55f0a0bcff`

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
| calm_discrete_ki | 4 | se_budget_met | delta: 0.00665, gamma: 6.33e-05, pv: 1.19 |
| calm_european_ki | 4 | se_budget_met | delta: 0.00784, gamma: 0.000152, pv: 1.01 |
| calm_inside_listed_grid | 4 | se_budget_met | delta: 0.00469, gamma: 0.000203, pv: 0.506 |
| calm_near_expiry | 4 | se_budget_met | delta: 0.00363, gamma: 0.000157, pv: 0.556 |
| calm_near_ki | 4 | se_budget_met | delta: 0.00217, gamma: 7.41e-05, pv: 0.384 |
| calm_near_ko | 4 | se_budget_met | delta: 0.00364, gamma: 9.73e-05, pv: 0.928 |
| calm_ordinary | 4 | se_budget_met | delta: 0.00452, gamma: 0.000171, pv: 0.905 |
| calm_stepdown_ko | 4 | se_budget_met | delta: 0.00765, gamma: 0.000169, pv: 0.891 |
| crash_discrete_ki | 4 | se_budget_met | delta: 0.00216, gamma: 0.000222, pv: 0.88 |
| crash_european_ki | 4 | se_budget_met | delta: 0.00768, gamma: 0.000127, pv: 1.19 |
| crash_inside_listed_grid | 4 | se_budget_met | delta: 0.0059, gamma: 0.00013, pv: 0.472 |
| crash_near_expiry | 4 | se_budget_met | delta: 0.00293, gamma: 0.000288, pv: 0.626 |
| crash_near_ki | 4 | se_budget_met | delta: 0.00306, gamma: 0.000278, pv: 0.798 |
| crash_near_ko | 4 | se_budget_met | delta: 0.00439, gamma: 0.000119, pv: 0.803 |
| crash_ordinary | 4 | se_budget_met | delta: 0.00253, gamma: 0.000224, pv: 1.14 |
| crash_stepdown_ko | 4 | se_budget_met | delta: 0.00607, gamma: 0.000293, pv: 0.794 |

Sampling policy: 65536 paths/batch, 4-32 batches, seed 20260828, bump 0.01.

## Cells

| candidate | case | quantity | reference | SE | candidate | err (c) | interval (c) | envelope (c) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| equity.snowball.localvol_pde | crash_ordinary | pv | 4640.92 | 1.14 | 4641.05 | 0.002656 | 0.04824 | 0.0007706 | PASS |
| equity.snowball.localvol_pde | crash_ordinary | delta | 0.670499 | 0.00253 | 0.670926 | 0.0004272 | 0.005484 | 5.632e-05 | PASS |
| equity.snowball.localvol_pde | crash_ordinary | gamma | -0.000589404 | 0.000224 | -0.000858253 | -0.01342 | 0.03581 | 3.559e-05 | PASS |
| equity.snowball.localvol_pde | crash_inside_listed_grid | pv | 4650.16 | 0.472 | 4649.58 | -0.01158 | 0.03049 | 0.0005523 | PASS |
| equity.snowball.localvol_pde | crash_inside_listed_grid | delta | 0.662002 | 0.0059 | 0.661592 | -0.0004102 | 0.01222 | 9.699e-05 | PASS |
| equity.snowball.localvol_pde | crash_inside_listed_grid | gamma | -0.00106829 | 0.00013 | -0.000863548 | 0.01022 | 0.02321 | 0.0002587 | PASS |
| equity.snowball.localvol_pde | crash_near_ko | pv | 4718.13 | 0.803 | 4717.86 | -0.005456 | 0.03764 | 0.0006218 | PASS |
| equity.snowball.localvol_pde | crash_near_ko | delta | 0.56052 | 0.00439 | 0.557128 | -0.003392 | 0.01217 | 3.739e-06 | PASS |
| equity.snowball.localvol_pde | crash_near_ko | gamma | -0.000895048 | 0.000119 | -0.000948169 | -0.002652 | 0.01457 | 0.0003144 | PASS |
| equity.snowball.localvol_pde | crash_near_ki | pv | 4050.52 | 0.798 | 4051.51 | 0.01997 | 0.05194 | 0.0001115 | PASS |
| equity.snowball.localvol_pde | crash_near_ki | delta | 0.916824 | 0.00306 | 0.924939 | 0.008115 | 0.01423 | 4.643e-05 | PASS |
| equity.snowball.localvol_pde | crash_near_ki | gamma | -0.000307136 | 0.000278 | -8.98968e-05 | 0.01085 | 0.0386 | 3.713e-05 | PASS |
| equity.snowball.localvol_pde | crash_discrete_ki | pv | 4651.73 | 0.88 | 4650.79 | -0.01874 | 0.05397 | 0.0006143 | PASS |
| equity.snowball.localvol_pde | crash_discrete_ki | delta | 0.679067 | 0.00216 | 0.664009 | -0.01506 | 0.01937 | 6.207e-05 | PASS |
| equity.snowball.localvol_pde | crash_discrete_ki | gamma | -0.00109224 | 0.000222 | -0.000876417 | 0.01078 | 0.03292 | 3.671e-05 | PASS |
| equity.snowball.localvol_pde | crash_european_ki | pv | 4733.41 | 1.19 | 4732.82 | -0.01184 | 0.05957 | 6.562e-05 | PASS |
| equity.snowball.localvol_pde | crash_european_ki | delta | 0.578046 | 0.00768 | 0.564452 | -0.01359 | 0.02896 | 8.574e-05 | PASS |
| equity.snowball.localvol_pde | crash_european_ki | gamma | -0.00108443 | 0.000127 | -0.000883249 | 0.01005 | 0.02268 | 3.468e-05 | PASS |
| equity.snowball.localvol_pde | crash_stepdown_ko | pv | 4671.57 | 0.794 | 4671.53 | -0.0008351 | 0.03265 | 0.0006858 | PASS |
| equity.snowball.localvol_pde | crash_stepdown_ko | delta | 0.638555 | 0.00607 | 0.639553 | 0.000998 | 0.01315 | 6.995e-05 | PASS |
| equity.snowball.localvol_pde | crash_stepdown_ko | gamma | -0.000896486 | 0.000293 | -0.000882295 | 0.0007086 | 0.03001 | 1.791e-05 | PASS |
| equity.snowball.localvol_pde | crash_near_expiry | pv | 4801.38 | 0.626 | 4800.23 | -0.02312 | 0.0482 | 0.0005056 | PASS |
| equity.snowball.localvol_pde | crash_near_expiry | delta | 0.582263 | 0.00293 | 0.587977 | 0.005714 | 0.01158 | 0.0001659 | PASS |
| equity.snowball.localvol_pde | crash_near_expiry | gamma | -0.00144105 | 0.000288 | -0.00124435 | 0.009822 | 0.03858 | 0.0007222 | PASS |
| equity.snowball.localvol_pde | calm_ordinary | pv | 4886.23 | 0.905 | 4886.64 | 0.008286 | 0.04455 | 0.0001368 | PASS |
| equity.snowball.localvol_pde | calm_ordinary | delta | 0.573862 | 0.00452 | 0.572516 | -0.001346 | 0.01038 | 0.0002382 | PASS |
| equity.snowball.localvol_pde | calm_ordinary | gamma | -0.00125374 | 0.000171 | -0.00150153 | -0.01237 | 0.0295 | 0.0008381 | PASS |
| equity.snowball.localvol_pde | calm_inside_listed_grid | pv | 4978.75 | 0.506 | 4977.72 | -0.02068 | 0.04097 | 0.0001213 | PASS |
| equity.snowball.localvol_pde | calm_inside_listed_grid | delta | 0.447086 | 0.00469 | 0.455993 | 0.008907 | 0.01829 | 0.0001315 | PASS |
| equity.snowball.localvol_pde | calm_inside_listed_grid | gamma | -0.00197496 | 0.000203 | -0.00186675 | 0.005403 | 0.02566 | 0.0006561 | PASS |
| equity.snowball.localvol_pde | calm_near_ko | pv | 4957.75 | 0.928 | 4957.94 | 0.003876 | 0.04103 | 0.0008145 | PASS |
| equity.snowball.localvol_pde | calm_near_ko | delta | 0.348237 | 0.00364 | 0.354938 | 0.006701 | 0.01398 | 0.0001673 | PASS |
| equity.snowball.localvol_pde | calm_near_ko | gamma | -0.00122692 | 9.73e-05 | -0.00122915 | -0.0001111 | 0.009826 | 0.001025 | PASS |
| equity.snowball.localvol_pde | calm_near_ki | pv | 4073.74 | 0.384 | 4072.68 | -0.02108 | 0.03646 | 0.0002457 | PASS |
| equity.snowball.localvol_pde | calm_near_ki | delta | 1.04641 | 0.00217 | 1.03817 | -0.008236 | 0.01258 | 0.001128 | PASS |
| equity.snowball.localvol_pde | calm_near_ki | gamma | -0.000181273 | 7.41e-05 | 0.000143657 | 0.01622 | 0.02363 | 0.002467 | PASS |
| equity.snowball.localvol_pde | calm_discrete_ki | pv | 4947.46 | 1.19 | 4948.56 | 0.02208 | 0.06972 | 0.0002938 | PASS |
| equity.snowball.localvol_pde | calm_discrete_ki | delta | 0.460936 | 0.00665 | 0.465431 | 0.004495 | 0.0178 | 0.0002741 | PASS |
| equity.snowball.localvol_pde | calm_discrete_ki | gamma | -0.00147507 | 6.33e-05 | -0.00160311 | -0.006393 | 0.01272 | 0.0008854 | PASS |
| equity.snowball.localvol_pde | calm_european_ki | pv | 5044.65 | 1.01 | 5044.67 | 0.000529 | 0.04102 | 0.0001403 | PASS |
| equity.snowball.localvol_pde | calm_european_ki | delta | 0.249809 | 0.00784 | 0.249103 | -0.0007054 | 0.01639 | 0.0002283 | PASS |
| equity.snowball.localvol_pde | calm_european_ki | gamma | -0.00144285 | 0.000152 | -0.0014494 | -0.0003268 | 0.01549 | 0.0007826 | PASS |
| equity.snowball.localvol_pde | calm_stepdown_ko | pv | 4893.82 | 0.891 | 4893.82 | -1.024e-05 | 0.03571 | 0.0008659 | PASS |
| equity.snowball.localvol_pde | calm_stepdown_ko | delta | 0.542295 | 0.00765 | 0.539729 | -0.002566 | 0.01787 | 0.000157 | PASS |
| equity.snowball.localvol_pde | calm_stepdown_ko | gamma | -0.00137087 | 0.000169 | -0.00137985 | -0.0004482 | 0.01735 | 0.0003647 | PASS |
| equity.snowball.localvol_pde | calm_near_expiry | pv | 5376.88 | 0.556 | 5375.71 | -0.02334 | 0.04562 | 0.00145 | PASS |
| equity.snowball.localvol_pde | calm_near_expiry | delta | -0.105894 | 0.00363 | -0.103586 | 0.002308 | 0.009577 | 9.387e-05 | PASS |
| equity.snowball.localvol_pde | calm_near_expiry | gamma | -0.00366528 | 0.000157 | -0.00349076 | 0.008714 | 0.02437 | 0.0005381 | PASS |

## Aggregate bias

| candidate | quantity | cells | mean bias (c) | SE (c) | passed |
|---|---|---|---|---|---|
| equity.snowball.localvol_pde | pv | 16 | -0.004955 | 0.00427 | yes |
| equity.snowball.localvol_pde | delta | 16 | -0.0004777 | 0.00128 | yes |
| equity.snowball.localvol_pde | gamma | 16 | 0.00294 | 0.00233 | yes |
