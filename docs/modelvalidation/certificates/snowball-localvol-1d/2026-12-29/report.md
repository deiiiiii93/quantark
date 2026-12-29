# Certification report: snowball-localvol-1d

Evidence digest: `0a1581559143b1d480401e6ff10b3f03eb8e257da3252d950fba76723649fcb4`

Machine: `arm64` / macOS-27.2.1-arm64-arm-64bit - Python 3.11.8, NumPy 2.4.6, quantark `61e40bea103baf535c22a9b30bc254ab66718911`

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
| calm_svi_loss_cap | 4 | se_budget_met | delta: 0.000895, gamma: 0.000181, pv: 0.725 |
| calm_svi_loss_cap_near_ki | 4 | se_budget_met | delta: 0.00504, gamma: 0.000121, pv: 0.98 |
| calm_svi_two_year | 4 | se_budget_met | delta: 0.00334, gamma: 0.000142, pv: 0.664 |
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
| equity.snowball.localvol_pde | crash_ordinary | pv | 4640.92 | 1.14 | 4641.06 | 0.002782 | 0.04836 | 0.0005822 | PASS |
| equity.snowball.localvol_pde | crash_ordinary | delta | 0.670499 | 0.00253 | 0.671035 | 0.0005366 | 0.005594 | 2.665e-05 | PASS |
| equity.snowball.localvol_pde | crash_ordinary | gamma | -0.000589404 | 0.000224 | -0.000856469 | -0.01333 | 0.03572 | 1.638e-05 | PASS |
| equity.snowball.localvol_pde | crash_inside_listed_grid | pv | 4650.16 | 0.472 | 4649.58 | -0.01167 | 0.03057 | 0.0007276 | PASS |
| equity.snowball.localvol_pde | crash_inside_listed_grid | delta | 0.662002 | 0.0059 | 0.661645 | -0.0003572 | 0.01217 | 2.812e-05 | PASS |
| equity.snowball.localvol_pde | crash_inside_listed_grid | gamma | -0.00106829 | 0.00013 | -0.000858774 | 0.01046 | 0.02345 | 6.166e-05 | PASS |
| equity.snowball.localvol_pde | crash_near_ko | pv | 4718.13 | 0.803 | 4717.86 | -0.005515 | 0.03769 | 0.0007532 | PASS |
| equity.snowball.localvol_pde | crash_near_ko | delta | 0.56052 | 0.00439 | 0.557077 | -0.003443 | 0.01222 | 8.356e-05 | PASS |
| equity.snowball.localvol_pde | crash_near_ko | gamma | -0.000895048 | 0.000119 | -0.00094477 | -0.002483 | 0.0144 | 6.918e-05 | PASS |
| equity.snowball.localvol_pde | crash_near_ki | pv | 4050.52 | 0.798 | 4051.5 | 0.01975 | 0.05172 | 1.548e-05 | PASS |
| equity.snowball.localvol_pde | crash_near_ki | delta | 0.916824 | 0.00306 | 0.924933 | 0.008109 | 0.01422 | 2.522e-05 | PASS |
| equity.snowball.localvol_pde | crash_near_ki | gamma | -0.000307136 | 0.000278 | -8.94904e-05 | 0.01087 | 0.03862 | 0.0001104 | PASS |
| equity.snowball.localvol_pde | crash_discrete_ki | pv | 4651.73 | 0.88 | 4650.8 | -0.01863 | 0.05387 | 0.0004152 | PASS |
| equity.snowball.localvol_pde | crash_discrete_ki | delta | 0.679067 | 0.00216 | 0.66412 | -0.01495 | 0.01926 | 3.274e-05 | PASS |
| equity.snowball.localvol_pde | crash_discrete_ki | gamma | -0.00109224 | 0.000222 | -0.000874613 | 0.01087 | 0.03301 | 1.754e-05 | PASS |
| equity.snowball.localvol_pde | crash_european_ki | pv | 4733.41 | 1.19 | 4732.83 | -0.01172 | 0.05945 | 0.000132 | PASS |
| equity.snowball.localvol_pde | crash_european_ki | delta | 0.578046 | 0.00768 | 0.564558 | -0.01349 | 0.02885 | 6.324e-05 | PASS |
| equity.snowball.localvol_pde | crash_european_ki | gamma | -0.00108443 | 0.000127 | -0.000881579 | 0.01013 | 0.02277 | 1.702e-05 | PASS |
| equity.snowball.localvol_pde | crash_stepdown_ko | pv | 4671.57 | 0.794 | 4671.53 | -0.0008337 | 0.03265 | 0.0006844 | PASS |
| equity.snowball.localvol_pde | crash_stepdown_ko | delta | 0.638555 | 0.00607 | 0.639637 | 0.001083 | 0.01323 | 1.887e-05 | PASS |
| equity.snowball.localvol_pde | crash_stepdown_ko | gamma | -0.000896486 | 0.000293 | -0.000877179 | 0.000964 | 0.03026 | 0.0002097 | PASS |
| equity.snowball.localvol_pde | crash_near_expiry | pv | 4801.38 | 0.626 | 4800.25 | -0.02274 | 0.04782 | 2.854e-05 | PASS |
| equity.snowball.localvol_pde | crash_near_expiry | delta | 0.582263 | 0.00293 | 0.587946 | 0.005684 | 0.01155 | 3.876e-05 | PASS |
| equity.snowball.localvol_pde | crash_near_expiry | gamma | -0.00144105 | 0.000288 | -0.00127682 | 0.0082 | 0.03696 | 0.0008779 | PASS |
| equity.snowball.localvol_pde | calm_ordinary | pv | 4886.23 | 0.905 | 4886.61 | 0.007721 | 0.04398 | 0.0007254 | PASS |
| equity.snowball.localvol_pde | calm_ordinary | delta | 0.573862 | 0.00452 | 0.572342 | -0.00152 | 0.01055 | 0.0002623 | PASS |
| equity.snowball.localvol_pde | calm_ordinary | gamma | -0.00125374 | 0.000171 | -0.00147588 | -0.01109 | 0.02822 | 0.0004761 | PASS |
| equity.snowball.localvol_pde | calm_inside_listed_grid | pv | 4978.75 | 0.506 | 4977.72 | -0.02062 | 0.04091 | 8.915e-05 | PASS |
| equity.snowball.localvol_pde | calm_inside_listed_grid | delta | 0.447086 | 0.00469 | 0.455704 | 0.008618 | 0.018 | 0.0002315 | PASS |
| equity.snowball.localvol_pde | calm_inside_listed_grid | gamma | -0.00197496 | 0.000203 | -0.00185555 | 0.005962 | 0.02622 | 0.001225 | PASS |
| equity.snowball.localvol_pde | calm_near_ko | pv | 4957.75 | 0.928 | 4957.96 | 0.004117 | 0.04127 | 0.0006694 | PASS |
| equity.snowball.localvol_pde | calm_near_ko | delta | 0.348237 | 0.00364 | 0.355251 | 0.007013 | 0.01429 | 0.0002429 | PASS |
| equity.snowball.localvol_pde | calm_near_ko | gamma | -0.00122692 | 9.73e-05 | -0.00124216 | -0.0007607 | 0.01048 | 0.0002912 | PASS |
| equity.snowball.localvol_pde | calm_near_ki | pv | 4073.74 | 0.384 | 4072.68 | -0.02111 | 0.03649 | 0.0001804 | PASS |
| equity.snowball.localvol_pde | calm_near_ki | delta | 1.04641 | 0.00217 | 1.03832 | -0.00809 | 0.01244 | 0.001002 | PASS |
| equity.snowball.localvol_pde | calm_near_ki | gamma | -0.000181273 | 7.41e-05 | 0.00013255 | 0.01567 | 0.02307 | 0.00152 | PASS |
| equity.snowball.localvol_pde | calm_discrete_ki | pv | 4947.46 | 1.19 | 4948.53 | 0.02146 | 0.06911 | 0.0002826 | PASS |
| equity.snowball.localvol_pde | calm_discrete_ki | delta | 0.460936 | 0.00665 | 0.465222 | 0.004286 | 0.01759 | 0.0003296 | PASS |
| equity.snowball.localvol_pde | calm_discrete_ki | gamma | -0.00147507 | 6.33e-05 | -0.001575 | -0.00499 | 0.01131 | 0.000541 | PASS |
| equity.snowball.localvol_pde | calm_european_ki | pv | 5044.65 | 1.01 | 5044.65 | 1.094e-05 | 0.04051 | 0.0001385 | PASS |
| equity.snowball.localvol_pde | calm_european_ki | delta | 0.249809 | 0.00784 | 0.248881 | -0.0009277 | 0.01662 | 0.0003309 | PASS |
| equity.snowball.localvol_pde | calm_european_ki | gamma | -0.00144285 | 0.000152 | -0.0014231 | 0.0009859 | 0.01615 | 0.000535 | PASS |
| equity.snowball.localvol_pde | calm_stepdown_ko | pv | 4893.82 | 0.891 | 4893.84 | 0.0004228 | 0.03613 | 0.0005587 | PASS |
| equity.snowball.localvol_pde | calm_stepdown_ko | delta | 0.542295 | 0.00765 | 0.539831 | -0.002464 | 0.01776 | 3.399e-05 | PASS |
| equity.snowball.localvol_pde | calm_stepdown_ko | gamma | -0.00137087 | 0.000169 | -0.00138986 | -0.0009481 | 0.01785 | 0.0007375 | PASS |
| equity.snowball.localvol_pde | calm_near_expiry | pv | 5376.88 | 0.556 | 5375.73 | -0.0229 | 0.04518 | 0.0003409 | PASS |
| equity.snowball.localvol_pde | calm_near_expiry | delta | -0.105894 | 0.00363 | -0.103417 | 0.002477 | 0.009746 | 0.0002866 | PASS |
| equity.snowball.localvol_pde | calm_near_expiry | gamma | -0.00366528 | 0.000157 | -0.00351394 | 0.007557 | 0.02321 | 0.001594 | PASS |
| equity.snowball.localvol_pde | calm_svi_loss_cap | pv | 3910.31 | 0.725 | 3913.36 | 0.0612 | 0.09024 | 0.005721 | PASS |
| equity.snowball.localvol_pde | calm_svi_loss_cap | delta | 0.82058 | 0.000895 | 0.82257 | 0.00199 | 0.00378 | 0.0002684 | PASS |
| equity.snowball.localvol_pde | calm_svi_loss_cap | gamma | 6.60826e-05 | 0.000181 | 5.2466e-05 | -0.0006799 | 0.01878 | 5.664e-06 | PASS |
| equity.snowball.localvol_pde | calm_svi_loss_cap_near_ki | pv | 3979.89 | 0.98 | 3981.08 | 0.02385 | 0.06309 | 0.001349 | PASS |
| equity.snowball.localvol_pde | calm_svi_loss_cap_near_ki | delta | 0.850067 | 0.00504 | 0.849635 | -0.0004325 | 0.01052 | 0.0002072 | PASS |
| equity.snowball.localvol_pde | calm_svi_loss_cap_near_ki | gamma | 0.00030258 | 0.000121 | 0.000143174 | -0.007959 | 0.02008 | 0.0001157 | PASS |
| equity.snowball.localvol_pde | calm_svi_two_year | pv | 4736.68 | 0.664 | 4736.5 | -0.003568 | 0.03018 | 0.0002655 | PASS |
| equity.snowball.localvol_pde | calm_svi_two_year | delta | 0.775677 | 0.00334 | 0.762695 | -0.01298 | 0.01966 | 0.0001581 | PASS |
| equity.snowball.localvol_pde | calm_svi_two_year | gamma | -0.000710342 | 0.000142 | -0.000988088 | -0.01387 | 0.02805 | 0.0001929 | PASS |

## Aggregate bias

| candidate | quantity | cells | mean bias (c) | SE (c) | passed |
|---|---|---|---|---|---|
| equity.snowball.localvol_pde | pv | 19 | 0.0001063 | 0.00388 | yes |
| equity.snowball.localvol_pde | delta | 19 | -0.0009924 | 0.00112 | yes |
| equity.snowball.localvol_pde | gamma | 19 | 0.001345 | 0.00208 | yes |
