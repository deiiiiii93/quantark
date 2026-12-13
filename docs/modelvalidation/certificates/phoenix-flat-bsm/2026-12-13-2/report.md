# Certification report: phoenix-flat-bsm

Evidence digest: `4f92f603bdb7f07d9ad7d7aa15e2366b3312e579d9ebd880ae8ae86d532f38b8`

Machine: `arm64` / macOS-27.2.1-arm64-arm-64bit - Python 3.11.8, NumPy 2.4.6, quantark `89b9669cae83cb408956bd3275a61720ec3417dc`

## Amendment

| field | value |
|---|---|
| parent | docs/modelvalidation/certificates/phoenix-flat-bsm/2026-12-13/certificate.json |
| parent digest | `5bdc081d1f7ecbd538a05b06f539c36fcbcaa64348c3ad6fdd3b71b64bd6df9f` |
| reason | QUAD V1 cubic spot readout: QuadParams.readout now defaults to 'cubic' (a four-node Lagrange row at log spot, kept on the alive side of a continuous knock-in; the forward adjoint shares it). Two new candidate arms certify it (equity.phoenix.quad.cubic and equity.phoenix.quad.cubic.stretch_0.02). The existing QUAD arms keep readout legacy_linear explicitly through the builder and are re-run against the carried benchmark to prove they reproduce. |
| re-priced | 168 cell(s) |
| carried forward | 42 cell(s) |

## Decisions

| candidate | decision |
|---|---|
| equity.phoenix.pde | ADMITTED |
| equity.phoenix.quad | ADMITTED |
| equity.phoenix.quad.cubic | ADMITTED |
| equity.phoenix.quad.cubic.stretch_0.02 | ADMITTED |
| equity.phoenix.quad.stretch_0.02 | ADMITTED |

Bounds: cell 0.5 c, mean signed bias 0.1 c, standard-error budget 0.25 x cell, interval k 2.

## Engine configuration

Resolved rather than named: a profile such as `standard` is an indirection whose meaning can change between releases. These are the requested settings.

| engine | setting | value |
|---|---|---|
| equity.phoenix.pde | accuracy | standard |
| equity.phoenix.pde | engine | PhoenixPDESolver |
| equity.phoenix.pde | greeks | risk-module bump: central difference at S(1 +- spot_bump) on the frozen base layout |
| equity.phoenix.pde | grid.bounds | (None, None) |
| equity.phoenix.pde | grid.day_count | 252 |
| equity.phoenix.pde | grid.discrete_monitoring_damping | ['half_step', 1, 1] |
| equity.phoenix.pde | grid.eps_crit | 0.003 |
| equity.phoenix.pde | grid.event_damping_steps | 2 |
| equity.phoenix.pde | grid.max_points | 2000 |
| equity.phoenix.pde | grid.max_steps | 12000 |
| equity.phoenix.pde | grid.num_std | 4 |
| equity.phoenix.pde | grid.points | 400 |
| equity.phoenix.pde | grid.steps_per_day | 4 |
| equity.phoenix.pde | grid.terminal_damping_steps | 1 |
| equity.phoenix.quad | engine | PhoenixQuadEngine |
| equity.phoenix.quad | grid.align_cell_stretch | -- |
| equity.phoenix.quad | grid.align_priority | auto |
| equity.phoenix.quad | grid.barrier_reach_stddevs | -- |
| equity.phoenix.quad | grid.bgk_min_ki_observations | 100 |
| equity.phoenix.quad | grid.bus_days_in_year | 252 |
| equity.phoenix.quad | grid.continuous_steps_per_year | 0 |
| equity.phoenix.quad | grid.continuous_term_structure | piecewise_constant |
| equity.phoenix.quad | grid.event_projection | cell_average |
| equity.phoenix.quad | grid.event_smoothing_cells | 1 |
| equity.phoenix.quad | grid.event_smoothing_kernel | cosine |
| equity.phoenix.quad | grid.event_smoothing_log_width | 0.002 |
| equity.phoenix.quad | grid.event_smoothing_mode | fixed |
| equity.phoenix.quad | grid.fft_filter_alpha | 12 |
| equity.phoenix.quad | grid.fft_filter_power | 8 |
| equity.phoenix.quad | grid.fft_padding_factor | 2 |
| equity.phoenix.quad | grid.filter_unreachable_barriers | True |
| equity.phoenix.quad | grid.grid_points | 1001 |
| equity.phoenix.quad | grid.integration_rule | trapezoid |
| equity.phoenix.quad | grid.ki_monitoring_mode | exact_discrete |
| equity.phoenix.quad | grid.max_adaptive_grid_points | 5001 |
| equity.phoenix.quad | grid.min_diffusion_stddev_cells | 2.5 |
| equity.phoenix.quad | grid.num_std_devs | 10 |
| equity.phoenix.quad | grid.readout | legacy_linear |
| equity.phoenix.quad | grid.stability_preset | -- |
| equity.phoenix.quad | grid_points | 1001 |
| equity.phoenix.quad.stretch_0.02 | align_cell_stretch | 0.02 |
| equity.phoenix.quad.stretch_0.02 | engine | PhoenixQuadEngine |
| equity.phoenix.quad.stretch_0.02 | grid.align_cell_stretch | 0.02 |
| equity.phoenix.quad.stretch_0.02 | grid.align_priority | auto |
| equity.phoenix.quad.stretch_0.02 | grid.barrier_reach_stddevs | -- |
| equity.phoenix.quad.stretch_0.02 | grid.bgk_min_ki_observations | 100 |
| equity.phoenix.quad.stretch_0.02 | grid.bus_days_in_year | 252 |
| equity.phoenix.quad.stretch_0.02 | grid.continuous_steps_per_year | 0 |
| equity.phoenix.quad.stretch_0.02 | grid.continuous_term_structure | piecewise_constant |
| equity.phoenix.quad.stretch_0.02 | grid.event_projection | cell_average |
| equity.phoenix.quad.stretch_0.02 | grid.event_smoothing_cells | 1 |
| equity.phoenix.quad.stretch_0.02 | grid.event_smoothing_kernel | cosine |
| equity.phoenix.quad.stretch_0.02 | grid.event_smoothing_log_width | 0.002 |
| equity.phoenix.quad.stretch_0.02 | grid.event_smoothing_mode | fixed |
| equity.phoenix.quad.stretch_0.02 | grid.fft_filter_alpha | 12 |
| equity.phoenix.quad.stretch_0.02 | grid.fft_filter_power | 8 |
| equity.phoenix.quad.stretch_0.02 | grid.fft_padding_factor | 2 |
| equity.phoenix.quad.stretch_0.02 | grid.filter_unreachable_barriers | True |
| equity.phoenix.quad.stretch_0.02 | grid.grid_points | 1001 |
| equity.phoenix.quad.stretch_0.02 | grid.integration_rule | trapezoid |
| equity.phoenix.quad.stretch_0.02 | grid.ki_monitoring_mode | exact_discrete |
| equity.phoenix.quad.stretch_0.02 | grid.max_adaptive_grid_points | 5001 |
| equity.phoenix.quad.stretch_0.02 | grid.min_diffusion_stddev_cells | 2.5 |
| equity.phoenix.quad.stretch_0.02 | grid.num_std_devs | 10 |
| equity.phoenix.quad.stretch_0.02 | grid.readout | legacy_linear |
| equity.phoenix.quad.stretch_0.02 | grid.stability_preset | -- |
| equity.phoenix.quad.stretch_0.02 | grid_points | 1001 |
| equity.phoenix.quad.cubic | engine | PhoenixQuadEngine |
| equity.phoenix.quad.cubic | grid.align_cell_stretch | -- |
| equity.phoenix.quad.cubic | grid.align_priority | auto |
| equity.phoenix.quad.cubic | grid.barrier_reach_stddevs | -- |
| equity.phoenix.quad.cubic | grid.bgk_min_ki_observations | 100 |
| equity.phoenix.quad.cubic | grid.bus_days_in_year | 252 |
| equity.phoenix.quad.cubic | grid.continuous_steps_per_year | 0 |
| equity.phoenix.quad.cubic | grid.continuous_term_structure | piecewise_constant |
| equity.phoenix.quad.cubic | grid.event_projection | cell_average |
| equity.phoenix.quad.cubic | grid.event_smoothing_cells | 1 |
| equity.phoenix.quad.cubic | grid.event_smoothing_kernel | cosine |
| equity.phoenix.quad.cubic | grid.event_smoothing_log_width | 0.002 |
| equity.phoenix.quad.cubic | grid.event_smoothing_mode | fixed |
| equity.phoenix.quad.cubic | grid.fft_filter_alpha | 12 |
| equity.phoenix.quad.cubic | grid.fft_filter_power | 8 |
| equity.phoenix.quad.cubic | grid.fft_padding_factor | 2 |
| equity.phoenix.quad.cubic | grid.filter_unreachable_barriers | True |
| equity.phoenix.quad.cubic | grid.grid_points | 1001 |
| equity.phoenix.quad.cubic | grid.integration_rule | trapezoid |
| equity.phoenix.quad.cubic | grid.ki_monitoring_mode | exact_discrete |
| equity.phoenix.quad.cubic | grid.max_adaptive_grid_points | 5001 |
| equity.phoenix.quad.cubic | grid.min_diffusion_stddev_cells | 2.5 |
| equity.phoenix.quad.cubic | grid.num_std_devs | 10 |
| equity.phoenix.quad.cubic | grid.readout | cubic |
| equity.phoenix.quad.cubic | grid.stability_preset | -- |
| equity.phoenix.quad.cubic | grid_points | 1001 |
| equity.phoenix.quad.cubic | readout | cubic |
| equity.phoenix.quad.cubic.stretch_0.02 | align_cell_stretch | 0.02 |
| equity.phoenix.quad.cubic.stretch_0.02 | engine | PhoenixQuadEngine |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.align_cell_stretch | 0.02 |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.align_priority | auto |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.barrier_reach_stddevs | -- |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.bgk_min_ki_observations | 100 |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.bus_days_in_year | 252 |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.continuous_steps_per_year | 0 |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.continuous_term_structure | piecewise_constant |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.event_projection | cell_average |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.event_smoothing_cells | 1 |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.event_smoothing_kernel | cosine |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.event_smoothing_log_width | 0.002 |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.event_smoothing_mode | fixed |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.fft_filter_alpha | 12 |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.fft_filter_power | 8 |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.fft_padding_factor | 2 |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.filter_unreachable_barriers | True |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.grid_points | 1001 |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.integration_rule | trapezoid |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.ki_monitoring_mode | exact_discrete |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.max_adaptive_grid_points | 5001 |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.min_diffusion_stddev_cells | 2.5 |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.num_std_devs | 10 |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.readout | cubic |
| equity.phoenix.quad.cubic.stretch_0.02 | grid.stability_preset | -- |
| equity.phoenix.quad.cubic.stretch_0.02 | grid_points | 1001 |
| equity.phoenix.quad.cubic.stretch_0.02 | readout | cubic |
| (benchmark) | engine | PhoenixMCEngine |
| (benchmark) | greeks | paired central difference (common random numbers) |
| (benchmark) | method | randomized_quasi |
| (benchmark) | paths_per_batch | 65536 |

## Benchmark sampling

| case | batches | stopped because | standard errors (raw) |
|---|---|---|---|
| coupon_at_expiry | 4 | se_budget_met | delta: 0.000844, gamma: 0.00451, pv: 0.00425 |
| coupon_at_expiry_memory | 4 | se_budget_met | delta: 0.000904, gamma: 0.0044, pv: 0.00453 |
| disable_ko_after_ki | 4 | se_budget_met | delta: 0.00105, gamma: 0.00415, pv: 0.00402 |
| discrete_ki | 4 | se_budget_met | delta: 0.00246, gamma: 0.00682, pv: 0.00314 |
| ki_stepdown | 4 | se_budget_met | delta: 0.00141, gamma: 0.00623, pv: 0.00407 |
| low_vol | 4 | se_budget_met | delta: 0.00269, gamma: 0.00211, pv: 0.00105 |
| memory | 4 | se_budget_met | delta: 0.000903, gamma: 0.0044, pv: 0.00452 |
| near_coupon | 4 | se_budget_met | delta: 0.00425, gamma: 0.0216, pv: 0.00517 |
| near_expiry | 4 | se_budget_met | delta: 0.000659, gamma: 0.00317, pv: 0.00199 |
| near_ki | 4 | se_budget_met | delta: 0.00424, gamma: 0.00491, pv: 0.00146 |
| near_ko | 4 | se_budget_met | delta: 0.00292, gamma: 0.00687, pv: 0.00358 |
| ordinary | 4 | se_budget_met | delta: 0.000842, gamma: 0.00451, pv: 0.00424 |
| reverse | 4 | se_budget_met | delta: 0.0042, gamma: 0.00925, pv: 0.0111 |
| stepdown | 4 | se_budget_met | delta: 0.00108, gamma: 0.0103, pv: 0.00389 |

Sampling policy: 65536 paths/batch, 4-32 batches, seed 20260818, bump 0.01.

## Cells

| candidate | case | quantity | reference | SE | candidate | err (c) | interval (c) | envelope (c) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| equity.phoenix.pde | ordinary | pv | -3.42614 | 0.00424 | -3.42446 | 0.001679 | 0.01017 | 0.0003745 | PASS |
| equity.phoenix.pde | ordinary | delta | 0.488242 | 0.000842 | 0.48754 | -0.0007021 | 0.002386 | 0.0001389 | PASS |
| equity.phoenix.pde | ordinary | gamma | -0.0432388 | 0.00451 | -0.0353358 | 0.007903 | 0.01692 | 0.0001075 | PASS |
| equity.phoenix.pde | near_ko | pv | -2.31343 | 0.00358 | -2.31855 | -0.005123 | 0.01229 | 0.000325 | PASS |
| equity.phoenix.pde | near_ko | delta | 0.400328 | 0.00292 | 0.395685 | -0.004643 | 0.01049 | 1.924e-05 | PASS |
| equity.phoenix.pde | near_ko | gamma | -0.0493471 | 0.00687 | -0.0379972 | 0.01135 | 0.0251 | 5.167e-06 | PASS |
| equity.phoenix.pde | near_coupon | pv | -13.8608 | 0.00517 | -13.8659 | -0.005039 | 0.01538 | 0.0002132 | PASS |
| equity.phoenix.pde | near_coupon | delta | 0.948728 | 0.00425 | 0.947273 | -0.001455 | 0.009953 | 9.936e-06 | PASS |
| equity.phoenix.pde | near_coupon | gamma | -0.0437926 | 0.0216 | -0.0295912 | 0.0142 | 0.05736 | 1.782e-05 | PASS |
| equity.phoenix.pde | near_ki | pv | -23.9184 | 0.00146 | -23.9186 | -0.000184 | 0.003108 | 3.085e-05 | PASS |
| equity.phoenix.pde | near_ki | delta | 1.13636 | 0.00424 | 1.13189 | -0.004468 | 0.01294 | 5.403e-06 | PASS |
| equity.phoenix.pde | near_ki | gamma | -0.00717388 | 0.00491 | -0.0066662 | 0.0005077 | 0.01033 | 8.795e-05 | PASS |
| equity.phoenix.pde | low_vol | pv | 0.526131 | 0.00105 | 0.528215 | 0.002084 | 0.004178 | 0.0004434 | PASS |
| equity.phoenix.pde | low_vol | delta | 0.00547519 | 0.00269 | 0.0057408 | 0.0002656 | 0.005651 | 5.954e-05 | PASS |
| equity.phoenix.pde | low_vol | gamma | -0.0266412 | 0.00211 | -0.032653 | -0.006012 | 0.01022 | 3.585e-05 | PASS |
| equity.phoenix.pde | near_expiry | pv | 0.0923547 | 0.00199 | 0.0910321 | -0.001323 | 0.005294 | 0.0002338 | PASS |
| equity.phoenix.pde | near_expiry | delta | 0.0556837 | 0.000659 | 0.0554117 | -0.000272 | 0.00159 | 0.0001102 | PASS |
| equity.phoenix.pde | near_expiry | gamma | -0.0205876 | 0.00317 | -0.0180146 | 0.002573 | 0.008908 | 0.000175 | PASS |
| equity.phoenix.pde | memory | pv | -3.34946 | 0.00452 | -3.3479 | 0.001557 | 0.0106 | 0.0003749 | PASS |
| equity.phoenix.pde | memory | delta | 0.477563 | 0.000903 | 0.476847 | -0.0007166 | 0.002523 | 0.0001347 | PASS |
| equity.phoenix.pde | memory | gamma | -0.0428127 | 0.0044 | -0.0344469 | 0.008366 | 0.01717 | 0.0001049 | PASS |
| equity.phoenix.pde | stepdown | pv | -3.26049 | 0.00389 | -3.25627 | 0.004222 | 0.01201 | 0.001006 | PASS |
| equity.phoenix.pde | stepdown | delta | 0.470443 | 0.00108 | 0.47258 | 0.002136 | 0.004292 | 8.724e-05 | PASS |
| equity.phoenix.pde | stepdown | gamma | -0.0345018 | 0.0103 | -0.0362408 | -0.001739 | 0.02241 | 0.0002922 | PASS |
| equity.phoenix.pde | discrete_ki | pv | -2.90513 | 0.00314 | -2.89927 | 0.005853 | 0.01214 | 6.014e-05 | PASS |
| equity.phoenix.pde | discrete_ki | delta | 0.422553 | 0.00246 | 0.426915 | 0.004362 | 0.009282 | 0.0001582 | PASS |
| equity.phoenix.pde | discrete_ki | gamma | -0.0337775 | 0.00682 | -0.0337974 | -1.989e-05 | 0.01366 | 9.881e-05 | PASS |
| equity.phoenix.pde | ki_stepdown | pv | -1.90855 | 0.00407 | -1.90772 | 0.0008356 | 0.008976 | 0.0006134 | PASS |
| equity.phoenix.pde | ki_stepdown | delta | 0.309466 | 0.00141 | 0.31309 | 0.003625 | 0.006446 | 0.0001384 | PASS |
| equity.phoenix.pde | ki_stepdown | gamma | -0.040774 | 0.00623 | -0.0307938 | 0.00998 | 0.02244 | 0.0008097 | PASS |
| equity.phoenix.pde | disable_ko_after_ki | pv | -3.42908 | 0.00402 | -3.42715 | 0.001926 | 0.009969 | 0.0003742 | PASS |
| equity.phoenix.pde | disable_ko_after_ki | delta | 0.489054 | 0.00105 | 0.488034 | -0.001021 | 0.003129 | 0.0001392 | PASS |
| equity.phoenix.pde | disable_ko_after_ki | gamma | -0.0427926 | 0.00415 | -0.0354126 | 0.00738 | 0.01567 | 0.0001077 | PASS |
| equity.phoenix.pde | reverse | pv | -4.00024 | 0.0111 | -4.00342 | -0.003188 | 0.02541 | 0.0001289 | PASS |
| equity.phoenix.pde | reverse | delta | -0.593336 | 0.0042 | -0.590723 | 0.002613 | 0.01102 | 8.275e-05 | PASS |
| equity.phoenix.pde | reverse | gamma | -0.0290847 | 0.00925 | -0.0358771 | -0.006792 | 0.02529 | 0.00059 | PASS |
| equity.phoenix.pde | coupon_at_expiry | pv | -3.43198 | 0.00425 | -3.4303 | 0.001681 | 0.01019 | 0.0003754 | PASS |
| equity.phoenix.pde | coupon_at_expiry | delta | 0.488815 | 0.000844 | 0.488117 | -0.0006974 | 0.002386 | 0.0001389 | PASS |
| equity.phoenix.pde | coupon_at_expiry | gamma | -0.0432232 | 0.00451 | -0.0353217 | 0.007901 | 0.01692 | 0.0001075 | PASS |
| equity.phoenix.pde | coupon_at_expiry_memory | pv | -3.35582 | 0.00453 | -3.35426 | 0.001561 | 0.01062 | 0.0003757 | PASS |
| equity.phoenix.pde | coupon_at_expiry_memory | delta | 0.478215 | 0.000904 | 0.477504 | -0.0007112 | 0.00252 | 0.0001348 | PASS |
| equity.phoenix.pde | coupon_at_expiry_memory | gamma | -0.042803 | 0.0044 | -0.0344416 | 0.008361 | 0.01717 | 0.000105 | PASS |
| equity.phoenix.quad | ordinary | pv | -3.42614 | 0.00424 | -3.42432 | 0.001816 | 0.0103 | 1.299e-06 | PASS |
| equity.phoenix.quad | ordinary | delta | 0.488242 | 0.000842 | 0.487595 | -0.0006476 | 0.002332 | 1.252e-06 | PASS |
| equity.phoenix.quad | ordinary | gamma | -0.0432388 | 0.00451 | -0.0353526 | 0.007886 | 0.0169 | 3.778e-07 | PASS |
| equity.phoenix.quad | near_ko | pv | -2.31343 | 0.00358 | -2.31852 | -0.005083 | 0.01225 | 7.594e-07 | PASS |
| equity.phoenix.quad | near_ko | delta | 0.400328 | 0.00292 | 0.395592 | -0.004736 | 0.01058 | 4.683e-07 | PASS |
| equity.phoenix.quad | near_ko | gamma | -0.0493471 | 0.00687 | -0.0379844 | 0.01136 | 0.02511 | 2.451e-07 | PASS |
| equity.phoenix.quad | near_coupon | pv | -13.8608 | 0.00517 | -13.8659 | -0.005028 | 0.01537 | 0.0001102 | PASS |
| equity.phoenix.quad | near_coupon | delta | 0.948728 | 0.00425 | 0.947264 | -0.001464 | 0.009962 | 9.938e-06 | PASS |
| equity.phoenix.quad | near_coupon | gamma | -0.0437926 | 0.0216 | -0.0296133 | 0.01418 | 0.05734 | 8.843e-07 | PASS |
| equity.phoenix.quad | near_ki | pv | -23.9184 | 0.00146 | -23.9187 | -0.0002619 | 0.003186 | 5.457e-05 | PASS |
| equity.phoenix.quad | near_ki | delta | 1.13636 | 0.00424 | 1.1319 | -0.004464 | 0.01293 | 2.254e-05 | PASS |
| equity.phoenix.quad | near_ki | gamma | -0.00717388 | 0.00491 | -0.00677917 | 0.0003947 | 0.01022 | 4.238e-07 | PASS |
| equity.phoenix.quad | low_vol | pv | 0.526131 | 0.00105 | 0.528481 | 0.00235 | 0.004443 | 4.936e-06 | PASS |
| equity.phoenix.quad | low_vol | delta | 0.00547519 | 0.00269 | 0.00566976 | 0.0001946 | 0.00558 | 2.378e-06 | PASS |
| equity.phoenix.quad | low_vol | gamma | -0.0266412 | 0.00211 | -0.0326445 | -0.006003 | 0.01022 | 1.653e-06 | PASS |
| equity.phoenix.quad | near_expiry | pv | 0.0923547 | 0.00199 | 0.0913478 | -0.001007 | 0.004978 | 5.855e-05 | PASS |
| equity.phoenix.quad | near_expiry | delta | 0.0556837 | 0.000659 | 0.0554373 | -0.0002464 | 0.001564 | 4.659e-05 | PASS |
| equity.phoenix.quad | near_expiry | gamma | -0.0205876 | 0.00317 | -0.0183709 | 0.002217 | 0.008551 | 0.0001651 | PASS |
| equity.phoenix.quad | memory | pv | -3.34946 | 0.00452 | -3.34777 | 0.00169 | 0.01074 | 8.72e-07 | PASS |
| equity.phoenix.quad | memory | delta | 0.477563 | 0.000903 | 0.4769 | -0.0006634 | 0.00247 | 1.148e-06 | PASS |
| equity.phoenix.quad | memory | gamma | -0.0428127 | 0.0044 | -0.034463 | 0.00835 | 0.01715 | 3.616e-07 | PASS |
| equity.phoenix.quad | stepdown | pv | -3.26049 | 0.00389 | -3.25623 | 0.004268 | 0.01206 | 1.001e-05 | PASS |
| equity.phoenix.quad | stepdown | delta | 0.470443 | 0.00108 | 0.472558 | 0.002115 | 0.00427 | 3.751e-06 | PASS |
| equity.phoenix.quad | stepdown | gamma | -0.0345018 | 0.0103 | -0.0359805 | -0.001479 | 0.02215 | 1.416e-05 | PASS |
| equity.phoenix.quad | discrete_ki | pv | -2.90513 | 0.00314 | -2.89915 | 0.005982 | 0.01227 | 4.168e-06 | PASS |
| equity.phoenix.quad | discrete_ki | delta | 0.422553 | 0.00246 | 0.426973 | 0.004421 | 0.009341 | 3.745e-07 | PASS |
| equity.phoenix.quad | discrete_ki | gamma | -0.0337775 | 0.00682 | -0.0338149 | -3.742e-05 | 0.01368 | 2.743e-07 | PASS |
| equity.phoenix.quad | ki_stepdown | pv | -1.90855 | 0.00407 | -1.90744 | 0.001111 | 0.009252 | 2.084e-06 | PASS |
| equity.phoenix.quad | ki_stepdown | delta | 0.309466 | 0.00141 | 0.313117 | 0.003651 | 0.006473 | 3.491e-07 | PASS |
| equity.phoenix.quad | ki_stepdown | gamma | -0.040774 | 0.00623 | -0.0312144 | 0.00956 | 0.02202 | 1.854e-07 | PASS |
| equity.phoenix.quad | disable_ko_after_ki | pv | -3.42908 | 0.00402 | -3.42701 | 0.002065 | 0.01011 | 2.262e-06 | PASS |
| equity.phoenix.quad | disable_ko_after_ki | delta | 0.489054 | 0.00105 | 0.488088 | -0.0009664 | 0.003075 | 1.418e-06 | PASS |
| equity.phoenix.quad | disable_ko_after_ki | gamma | -0.0427926 | 0.00415 | -0.0354294 | 0.007363 | 0.01566 | 4.006e-07 | PASS |
| equity.phoenix.quad | reverse | pv | -4.00024 | 0.0111 | -4.0033 | -0.003063 | 0.02529 | 7.808e-05 | PASS |
| equity.phoenix.quad | reverse | delta | -0.593336 | 0.0042 | -0.590713 | 0.002623 | 0.01103 | 9.265e-06 | PASS |
| equity.phoenix.quad | reverse | gamma | -0.0290847 | 0.00925 | -0.0352249 | -0.00614 | 0.02464 | 2.159e-07 | PASS |
| equity.phoenix.quad | coupon_at_expiry | pv | -3.43198 | 0.00425 | -3.43016 | 0.001818 | 0.01032 | 1.226e-06 | PASS |
| equity.phoenix.quad | coupon_at_expiry | delta | 0.488815 | 0.000844 | 0.488172 | -0.0006429 | 0.002332 | 1.245e-06 | PASS |
| equity.phoenix.quad | coupon_at_expiry | gamma | -0.0432232 | 0.00451 | -0.0353384 | 0.007885 | 0.0169 | 3.784e-07 | PASS |
| equity.phoenix.quad | coupon_at_expiry_memory | pv | -3.35582 | 0.00453 | -3.35413 | 0.001694 | 0.01076 | 8.016e-07 | PASS |
| equity.phoenix.quad | coupon_at_expiry_memory | delta | 0.478215 | 0.000904 | 0.477557 | -0.0006581 | 0.002467 | 1.142e-06 | PASS |
| equity.phoenix.quad | coupon_at_expiry_memory | gamma | -0.042803 | 0.0044 | -0.0344577 | 0.008345 | 0.01715 | 3.624e-07 | PASS |
| equity.phoenix.quad.stretch_0.02 | ordinary | pv | -3.42614 | 0.00424 | -3.42432 | 0.001816 | 0.0103 | 1.402e-06 | PASS |
| equity.phoenix.quad.stretch_0.02 | ordinary | delta | 0.488242 | 0.000842 | 0.487595 | -0.0006476 | 0.002332 | 1.257e-06 | PASS |
| equity.phoenix.quad.stretch_0.02 | ordinary | gamma | -0.0432388 | 0.00451 | -0.0353526 | 0.007886 | 0.0169 | 3.761e-07 | PASS |
| equity.phoenix.quad.stretch_0.02 | near_ko | pv | -2.31343 | 0.00358 | -2.31852 | -0.005083 | 0.01225 | 6.728e-07 | PASS |
| equity.phoenix.quad.stretch_0.02 | near_ko | delta | 0.400328 | 0.00292 | 0.395592 | -0.004736 | 0.01058 | 4.761e-07 | PASS |
| equity.phoenix.quad.stretch_0.02 | near_ko | gamma | -0.0493471 | 0.00687 | -0.0379844 | 0.01136 | 0.02511 | 2.443e-07 | PASS |
| equity.phoenix.quad.stretch_0.02 | near_coupon | pv | -13.8608 | 0.00517 | -13.8658 | -0.005 | 0.01534 | 0.0001389 | PASS |
| equity.phoenix.quad.stretch_0.02 | near_coupon | delta | 0.948728 | 0.00425 | 0.947262 | -0.001467 | 0.009964 | 1.235e-05 | PASS |
| equity.phoenix.quad.stretch_0.02 | near_coupon | gamma | -0.0437926 | 0.0216 | -0.0296131 | 0.01418 | 0.05734 | 1.013e-06 | PASS |
| equity.phoenix.quad.stretch_0.02 | near_ki | pv | -23.9184 | 0.00146 | -23.9187 | -0.0002673 | 0.003191 | 4.919e-05 | PASS |
| equity.phoenix.quad.stretch_0.02 | near_ki | delta | 1.13636 | 0.00424 | 1.1319 | -0.004463 | 0.01293 | 2.223e-05 | PASS |
| equity.phoenix.quad.stretch_0.02 | near_ki | gamma | -0.00717388 | 0.00491 | -0.00677916 | 0.0003947 | 0.01022 | 4.286e-07 | PASS |
| equity.phoenix.quad.stretch_0.02 | low_vol | pv | 0.526131 | 0.00105 | 0.528481 | 0.002349 | 0.004443 | 4.865e-06 | PASS |
| equity.phoenix.quad.stretch_0.02 | low_vol | delta | 0.00547519 | 0.00269 | 0.00566976 | 0.0001946 | 0.00558 | 2.378e-06 | PASS |
| equity.phoenix.quad.stretch_0.02 | low_vol | gamma | -0.0266412 | 0.00211 | -0.0326445 | -0.006003 | 0.01022 | 1.647e-06 | PASS |
| equity.phoenix.quad.stretch_0.02 | near_expiry | pv | 0.0923547 | 0.00199 | 0.0913478 | -0.001007 | 0.004978 | 5.847e-05 | PASS |
| equity.phoenix.quad.stretch_0.02 | near_expiry | delta | 0.0556837 | 0.000659 | 0.0554373 | -0.0002464 | 0.001564 | 4.658e-05 | PASS |
| equity.phoenix.quad.stretch_0.02 | near_expiry | gamma | -0.0205876 | 0.00317 | -0.0183709 | 0.002217 | 0.008551 | 0.0001651 | PASS |
| equity.phoenix.quad.stretch_0.02 | memory | pv | -3.34946 | 0.00452 | -3.34777 | 0.00169 | 0.01074 | 9.724e-07 | PASS |
| equity.phoenix.quad.stretch_0.02 | memory | delta | 0.477563 | 0.000903 | 0.4769 | -0.0006635 | 0.00247 | 1.152e-06 | PASS |
| equity.phoenix.quad.stretch_0.02 | memory | gamma | -0.0428127 | 0.0044 | -0.0344631 | 0.00835 | 0.01715 | 3.599e-07 | PASS |
| equity.phoenix.quad.stretch_0.02 | stepdown | pv | -3.26049 | 0.00389 | -3.25623 | 0.004268 | 0.01206 | 9.233e-06 | PASS |
| equity.phoenix.quad.stretch_0.02 | stepdown | delta | 0.470443 | 0.00108 | 0.472558 | 0.002115 | 0.00427 | 2.144e-05 | PASS |
| equity.phoenix.quad.stretch_0.02 | stepdown | gamma | -0.0345018 | 0.0103 | -0.0359805 | -0.001479 | 0.02215 | 4.428e-05 | PASS |
| equity.phoenix.quad.stretch_0.02 | discrete_ki | pv | -2.90513 | 0.00314 | -2.89915 | 0.005982 | 0.01227 | 3.759e-06 | PASS |
| equity.phoenix.quad.stretch_0.02 | discrete_ki | delta | 0.422553 | 0.00246 | 0.426973 | 0.00442 | 0.009341 | 4.21e-07 | PASS |
| equity.phoenix.quad.stretch_0.02 | discrete_ki | gamma | -0.0337775 | 0.00682 | -0.0338149 | -3.741e-05 | 0.01368 | 2.754e-07 | PASS |
| equity.phoenix.quad.stretch_0.02 | ki_stepdown | pv | -1.90855 | 0.00407 | -1.90744 | 0.001111 | 0.009252 | 9.587e-07 | PASS |
| equity.phoenix.quad.stretch_0.02 | ki_stepdown | delta | 0.309466 | 0.00141 | 0.313117 | 0.003651 | 0.006473 | 8.156e-07 | PASS |
| equity.phoenix.quad.stretch_0.02 | ki_stepdown | gamma | -0.040774 | 0.00623 | -0.0312144 | 0.00956 | 0.02202 | 2.197e-07 | PASS |
| equity.phoenix.quad.stretch_0.02 | disable_ko_after_ki | pv | -3.42908 | 0.00402 | -3.42701 | 0.002065 | 0.01011 | 2.286e-06 | PASS |
| equity.phoenix.quad.stretch_0.02 | disable_ko_after_ki | delta | 0.489054 | 0.00105 | 0.488088 | -0.0009664 | 0.003075 | 1.411e-06 | PASS |
| equity.phoenix.quad.stretch_0.02 | disable_ko_after_ki | gamma | -0.0427926 | 0.00415 | -0.0354294 | 0.007363 | 0.01566 | 3.977e-07 | PASS |
| equity.phoenix.quad.stretch_0.02 | reverse | pv | -4.00024 | 0.0111 | -4.0033 | -0.003068 | 0.02529 | 7.269e-05 | PASS |
| equity.phoenix.quad.stretch_0.02 | reverse | delta | -0.593336 | 0.0042 | -0.590713 | 0.002622 | 0.01103 | 8.272e-06 | PASS |
| equity.phoenix.quad.stretch_0.02 | reverse | gamma | -0.0290847 | 0.00925 | -0.035225 | -0.00614 | 0.02464 | 9.677e-08 | PASS |
| equity.phoenix.quad.stretch_0.02 | coupon_at_expiry | pv | -3.43198 | 0.00425 | -3.43016 | 0.001818 | 0.01032 | 1.329e-06 | PASS |
| equity.phoenix.quad.stretch_0.02 | coupon_at_expiry | delta | 0.488815 | 0.000844 | 0.488172 | -0.0006429 | 0.002332 | 1.25e-06 | PASS |
| equity.phoenix.quad.stretch_0.02 | coupon_at_expiry | gamma | -0.0432232 | 0.00451 | -0.0353384 | 0.007885 | 0.0169 | 3.768e-07 | PASS |
| equity.phoenix.quad.stretch_0.02 | coupon_at_expiry_memory | pv | -3.35582 | 0.00453 | -3.35413 | 0.001695 | 0.01076 | 9.021e-07 | PASS |
| equity.phoenix.quad.stretch_0.02 | coupon_at_expiry_memory | delta | 0.478215 | 0.000904 | 0.477557 | -0.0006581 | 0.002467 | 1.146e-06 | PASS |
| equity.phoenix.quad.stretch_0.02 | coupon_at_expiry_memory | gamma | -0.042803 | 0.0044 | -0.0344577 | 0.008345 | 0.01715 | 3.607e-07 | PASS |
| equity.phoenix.quad.cubic | ordinary | pv | -3.42614 | 0.00424 | -3.42432 | 0.001816 | 0.0103 | 1.299e-06 | PASS |
| equity.phoenix.quad.cubic | ordinary | delta | 0.488242 | 0.000842 | 0.487595 | -0.0006476 | 0.002332 | 1.252e-06 | PASS |
| equity.phoenix.quad.cubic | ordinary | gamma | -0.0432388 | 0.00451 | -0.0353526 | 0.007886 | 0.0169 | 3.778e-07 | PASS |
| equity.phoenix.quad.cubic | near_ko | pv | -2.31343 | 0.00358 | -2.31852 | -0.005083 | 0.01225 | 7.594e-07 | PASS |
| equity.phoenix.quad.cubic | near_ko | delta | 0.400328 | 0.00292 | 0.395592 | -0.004736 | 0.01058 | 4.683e-07 | PASS |
| equity.phoenix.quad.cubic | near_ko | gamma | -0.0493471 | 0.00687 | -0.0379844 | 0.01136 | 0.02511 | 2.451e-07 | PASS |
| equity.phoenix.quad.cubic | near_coupon | pv | -13.8608 | 0.00517 | -13.8659 | -0.005028 | 0.01537 | 0.0001102 | PASS |
| equity.phoenix.quad.cubic | near_coupon | delta | 0.948728 | 0.00425 | 0.947264 | -0.001464 | 0.009962 | 9.938e-06 | PASS |
| equity.phoenix.quad.cubic | near_coupon | gamma | -0.0437926 | 0.0216 | -0.0296133 | 0.01418 | 0.05734 | 8.843e-07 | PASS |
| equity.phoenix.quad.cubic | near_ki | pv | -23.9184 | 0.00146 | -23.9187 | -0.0002619 | 0.003186 | 5.457e-05 | PASS |
| equity.phoenix.quad.cubic | near_ki | delta | 1.13636 | 0.00424 | 1.1319 | -0.004464 | 0.01293 | 2.254e-05 | PASS |
| equity.phoenix.quad.cubic | near_ki | gamma | -0.00717388 | 0.00491 | -0.00677917 | 0.0003947 | 0.01022 | 4.238e-07 | PASS |
| equity.phoenix.quad.cubic | low_vol | pv | 0.526131 | 0.00105 | 0.528481 | 0.00235 | 0.004443 | 4.936e-06 | PASS |
| equity.phoenix.quad.cubic | low_vol | delta | 0.00547519 | 0.00269 | 0.00566976 | 0.0001946 | 0.00558 | 2.378e-06 | PASS |
| equity.phoenix.quad.cubic | low_vol | gamma | -0.0266412 | 0.00211 | -0.0326445 | -0.006003 | 0.01022 | 1.653e-06 | PASS |
| equity.phoenix.quad.cubic | near_expiry | pv | 0.0923547 | 0.00199 | 0.0914058 | -0.000949 | 0.00492 | 5.157e-07 | PASS |
| equity.phoenix.quad.cubic | near_expiry | delta | 0.0556837 | 0.000659 | 0.0553907 | -0.0002929 | 0.00161 | 2.95e-08 | PASS |
| equity.phoenix.quad.cubic | near_expiry | gamma | -0.0205876 | 0.00317 | -0.0182057 | 0.002382 | 0.008717 | 5.932e-08 | PASS |
| equity.phoenix.quad.cubic | memory | pv | -3.34946 | 0.00452 | -3.34777 | 0.00169 | 0.01074 | 8.72e-07 | PASS |
| equity.phoenix.quad.cubic | memory | delta | 0.477563 | 0.000903 | 0.4769 | -0.0006634 | 0.00247 | 1.148e-06 | PASS |
| equity.phoenix.quad.cubic | memory | gamma | -0.0428127 | 0.0044 | -0.034463 | 0.00835 | 0.01715 | 3.616e-07 | PASS |
| equity.phoenix.quad.cubic | stepdown | pv | -3.26049 | 0.00389 | -3.25623 | 0.004268 | 0.01206 | 1.001e-05 | PASS |
| equity.phoenix.quad.cubic | stepdown | delta | 0.470443 | 0.00108 | 0.472558 | 0.002115 | 0.00427 | 3.751e-06 | PASS |
| equity.phoenix.quad.cubic | stepdown | gamma | -0.0345018 | 0.0103 | -0.0359805 | -0.001479 | 0.02215 | 1.416e-05 | PASS |
| equity.phoenix.quad.cubic | discrete_ki | pv | -2.90513 | 0.00314 | -2.89915 | 0.005982 | 0.01227 | 4.168e-06 | PASS |
| equity.phoenix.quad.cubic | discrete_ki | delta | 0.422553 | 0.00246 | 0.426973 | 0.004421 | 0.009341 | 3.745e-07 | PASS |
| equity.phoenix.quad.cubic | discrete_ki | gamma | -0.0337775 | 0.00682 | -0.0338149 | -3.742e-05 | 0.01368 | 2.743e-07 | PASS |
| equity.phoenix.quad.cubic | ki_stepdown | pv | -1.90855 | 0.00407 | -1.90744 | 0.001111 | 0.009252 | 2.084e-06 | PASS |
| equity.phoenix.quad.cubic | ki_stepdown | delta | 0.309466 | 0.00141 | 0.313117 | 0.003651 | 0.006473 | 3.491e-07 | PASS |
| equity.phoenix.quad.cubic | ki_stepdown | gamma | -0.040774 | 0.00623 | -0.0312144 | 0.00956 | 0.02202 | 1.854e-07 | PASS |
| equity.phoenix.quad.cubic | disable_ko_after_ki | pv | -3.42908 | 0.00402 | -3.42701 | 0.002065 | 0.01011 | 2.262e-06 | PASS |
| equity.phoenix.quad.cubic | disable_ko_after_ki | delta | 0.489054 | 0.00105 | 0.488088 | -0.0009664 | 0.003075 | 1.418e-06 | PASS |
| equity.phoenix.quad.cubic | disable_ko_after_ki | gamma | -0.0427926 | 0.00415 | -0.0354294 | 0.007363 | 0.01566 | 4.006e-07 | PASS |
| equity.phoenix.quad.cubic | reverse | pv | -4.00024 | 0.0111 | -4.0033 | -0.003063 | 0.02529 | 7.808e-05 | PASS |
| equity.phoenix.quad.cubic | reverse | delta | -0.593336 | 0.0042 | -0.590713 | 0.002623 | 0.01103 | 9.265e-06 | PASS |
| equity.phoenix.quad.cubic | reverse | gamma | -0.0290847 | 0.00925 | -0.0352249 | -0.00614 | 0.02464 | 2.159e-07 | PASS |
| equity.phoenix.quad.cubic | coupon_at_expiry | pv | -3.43198 | 0.00425 | -3.43016 | 0.001818 | 0.01032 | 1.226e-06 | PASS |
| equity.phoenix.quad.cubic | coupon_at_expiry | delta | 0.488815 | 0.000844 | 0.488172 | -0.0006429 | 0.002332 | 1.245e-06 | PASS |
| equity.phoenix.quad.cubic | coupon_at_expiry | gamma | -0.0432232 | 0.00451 | -0.0353384 | 0.007885 | 0.0169 | 3.784e-07 | PASS |
| equity.phoenix.quad.cubic | coupon_at_expiry_memory | pv | -3.35582 | 0.00453 | -3.35413 | 0.001694 | 0.01076 | 8.016e-07 | PASS |
| equity.phoenix.quad.cubic | coupon_at_expiry_memory | delta | 0.478215 | 0.000904 | 0.477557 | -0.0006581 | 0.002467 | 1.142e-06 | PASS |
| equity.phoenix.quad.cubic | coupon_at_expiry_memory | gamma | -0.042803 | 0.0044 | -0.0344577 | 0.008345 | 0.01715 | 3.624e-07 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | ordinary | pv | -3.42614 | 0.00424 | -3.42432 | 0.001816 | 0.0103 | 1.402e-06 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | ordinary | delta | 0.488242 | 0.000842 | 0.487595 | -0.0006476 | 0.002332 | 1.257e-06 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | ordinary | gamma | -0.0432388 | 0.00451 | -0.0353526 | 0.007886 | 0.0169 | 3.761e-07 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | near_ko | pv | -2.31343 | 0.00358 | -2.31852 | -0.005083 | 0.01225 | 6.728e-07 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | near_ko | delta | 0.400328 | 0.00292 | 0.395592 | -0.004736 | 0.01058 | 4.761e-07 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | near_ko | gamma | -0.0493471 | 0.00687 | -0.0379844 | 0.01136 | 0.02511 | 2.443e-07 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | near_coupon | pv | -13.8608 | 0.00517 | -13.8658 | -0.005 | 0.01534 | 0.0001389 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | near_coupon | delta | 0.948728 | 0.00425 | 0.947262 | -0.001467 | 0.009964 | 1.235e-05 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | near_coupon | gamma | -0.0437926 | 0.0216 | -0.0296131 | 0.01418 | 0.05734 | 1.013e-06 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | near_ki | pv | -23.9184 | 0.00146 | -23.9187 | -0.0002673 | 0.003191 | 4.919e-05 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | near_ki | delta | 1.13636 | 0.00424 | 1.1319 | -0.004463 | 0.01293 | 2.223e-05 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | near_ki | gamma | -0.00717388 | 0.00491 | -0.00677916 | 0.0003947 | 0.01022 | 4.286e-07 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | low_vol | pv | 0.526131 | 0.00105 | 0.528481 | 0.002349 | 0.004443 | 4.865e-06 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | low_vol | delta | 0.00547519 | 0.00269 | 0.00566976 | 0.0001946 | 0.00558 | 2.378e-06 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | low_vol | gamma | -0.0266412 | 0.00211 | -0.0326445 | -0.006003 | 0.01022 | 1.647e-06 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | near_expiry | pv | 0.0923547 | 0.00199 | 0.0914058 | -0.000949 | 0.00492 | 4.349e-07 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | near_expiry | delta | 0.0556837 | 0.000659 | 0.0553907 | -0.0002929 | 0.00161 | 2.771e-08 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | near_expiry | gamma | -0.0205876 | 0.00317 | -0.0182057 | 0.002382 | 0.008717 | 5.488e-08 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | memory | pv | -3.34946 | 0.00452 | -3.34777 | 0.00169 | 0.01074 | 9.724e-07 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | memory | delta | 0.477563 | 0.000903 | 0.4769 | -0.0006635 | 0.00247 | 1.152e-06 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | memory | gamma | -0.0428127 | 0.0044 | -0.0344631 | 0.00835 | 0.01715 | 3.599e-07 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | stepdown | pv | -3.26049 | 0.00389 | -3.25623 | 0.004268 | 0.01206 | 9.233e-06 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | stepdown | delta | 0.470443 | 0.00108 | 0.472558 | 0.002115 | 0.00427 | 2.144e-05 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | stepdown | gamma | -0.0345018 | 0.0103 | -0.0359805 | -0.001479 | 0.02215 | 4.428e-05 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | discrete_ki | pv | -2.90513 | 0.00314 | -2.89915 | 0.005982 | 0.01227 | 3.759e-06 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | discrete_ki | delta | 0.422553 | 0.00246 | 0.426973 | 0.00442 | 0.009341 | 4.21e-07 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | discrete_ki | gamma | -0.0337775 | 0.00682 | -0.0338149 | -3.741e-05 | 0.01368 | 2.754e-07 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | ki_stepdown | pv | -1.90855 | 0.00407 | -1.90744 | 0.001111 | 0.009252 | 9.587e-07 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | ki_stepdown | delta | 0.309466 | 0.00141 | 0.313117 | 0.003651 | 0.006473 | 8.156e-07 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | ki_stepdown | gamma | -0.040774 | 0.00623 | -0.0312144 | 0.00956 | 0.02202 | 2.197e-07 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | disable_ko_after_ki | pv | -3.42908 | 0.00402 | -3.42701 | 0.002065 | 0.01011 | 2.286e-06 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | disable_ko_after_ki | delta | 0.489054 | 0.00105 | 0.488088 | -0.0009664 | 0.003075 | 1.411e-06 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | disable_ko_after_ki | gamma | -0.0427926 | 0.00415 | -0.0354294 | 0.007363 | 0.01566 | 3.977e-07 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | reverse | pv | -4.00024 | 0.0111 | -4.0033 | -0.003068 | 0.02529 | 7.269e-05 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | reverse | delta | -0.593336 | 0.0042 | -0.590713 | 0.002622 | 0.01103 | 8.272e-06 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | reverse | gamma | -0.0290847 | 0.00925 | -0.035225 | -0.00614 | 0.02464 | 9.677e-08 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | coupon_at_expiry | pv | -3.43198 | 0.00425 | -3.43016 | 0.001818 | 0.01032 | 1.329e-06 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | coupon_at_expiry | delta | 0.488815 | 0.000844 | 0.488172 | -0.0006429 | 0.002332 | 1.25e-06 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | coupon_at_expiry | gamma | -0.0432232 | 0.00451 | -0.0353384 | 0.007885 | 0.0169 | 3.768e-07 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | coupon_at_expiry_memory | pv | -3.35582 | 0.00453 | -3.35413 | 0.001695 | 0.01076 | 9.021e-07 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | coupon_at_expiry_memory | delta | 0.478215 | 0.000904 | 0.477557 | -0.0006581 | 0.002467 | 1.146e-06 | PASS |
| equity.phoenix.quad.cubic.stretch_0.02 | coupon_at_expiry_memory | gamma | -0.042803 | 0.0044 | -0.0344577 | 0.008345 | 0.01715 | 3.607e-07 | PASS |

## Aggregate bias

| candidate | quantity | cells | mean bias (c) | SE (c) | passed |
|---|---|---|---|---|---|
| equity.phoenix.pde | pv | 14 | 0.0004674 | 0.00125 | yes |
| equity.phoenix.pde | delta | 14 | -0.0001203 | 0.000652 | yes |
| equity.phoenix.pde | gamma | 14 | 0.004569 | 0.00217 | yes |
| equity.phoenix.quad | pv | 14 | 0.0005964 | 0.00125 | yes |
| equity.phoenix.quad | delta | 14 | -0.0001061 | 0.000652 | yes |
| equity.phoenix.quad | gamma | 14 | 0.004563 | 0.00217 | yes |
| equity.phoenix.quad.stretch_0.02 | pv | 14 | 0.0005979 | 0.00125 | yes |
| equity.phoenix.quad.stretch_0.02 | delta | 14 | -0.0001063 | 0.000652 | yes |
| equity.phoenix.quad.stretch_0.02 | gamma | 14 | 0.004563 | 0.00217 | yes |
| equity.phoenix.quad.cubic | pv | 14 | 0.0006006 | 0.00125 | yes |
| equity.phoenix.quad.cubic | delta | 14 | -0.0001094 | 0.000652 | yes |
| equity.phoenix.quad.cubic | gamma | 14 | 0.004575 | 0.00217 | yes |
| equity.phoenix.quad.cubic.stretch_0.02 | pv | 14 | 0.000602 | 0.00125 | yes |
| equity.phoenix.quad.cubic.stretch_0.02 | delta | 14 | -0.0001096 | 0.000652 | yes |
| equity.phoenix.quad.cubic.stretch_0.02 | gamma | 14 | 0.004575 | 0.00217 | yes |
