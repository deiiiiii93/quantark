# Certification report: snowball-flat-bsm

Evidence digest: `0b4068c66d89774da0f3d1502580dc278d28ba8adbdde3b3cc5945b9f339d600`

Machine: `arm64` / macOS-27.2.1-arm64-arm-64bit - Python 3.11.8, NumPy 2.4.6, quantark `89b9669cae83cb408956bd3275a61720ec3417dc`

## Amendment

| field | value |
|---|---|
| parent | docs/modelvalidation/certificates/snowball-flat-bsm/2026-12-13/certificate.json |
| parent digest | `b58ee455a4bf49b2f31ac56c12139cbb7da95016ab56a6050778003ef827f836` |
| reason | QUAD V1 cubic spot readout: QuadParams.readout now defaults to 'cubic' (a four-node Lagrange row at log spot, kept on the alive side of a continuous knock-in; the forward adjoint shares it). Two new candidate arms certify it (equity.snowball.quad.cubic and equity.snowball.quad.cubic.stretch_0.02). The existing QUAD arms keep readout legacy_linear explicitly through the builder and are re-run against the carried benchmark to prove they reproduce. |
| re-priced | 276 cell(s) |
| carried forward | 69 cell(s) |

## Decisions

| candidate | decision |
|---|---|
| equity.snowball.pde | ADMITTED |
| equity.snowball.quad | ADMITTED |
| equity.snowball.quad.cubic | ADMITTED |
| equity.snowball.quad.cubic.stretch_0.02 | ADMITTED |
| equity.snowball.quad.stretch_0.02 | ADMITTED |

Bounds: cell 0.5 c, mean signed bias 0.1 c, standard-error budget 0.25 x cell, interval k 2.

## Engine configuration

Resolved rather than named: a profile such as `standard` is an indirection whose meaning can change between releases. These are the requested settings.

| engine | setting | value |
|---|---|---|
| equity.snowball.pde | accuracy | standard |
| equity.snowball.pde | engine | SnowballPDESolver |
| equity.snowball.pde | greeks | risk-module bump: central difference at S(1 +- spot_bump) on the frozen base layout |
| equity.snowball.pde | grid.bounds | (None, None) |
| equity.snowball.pde | grid.day_count | 252 |
| equity.snowball.pde | grid.discrete_monitoring_damping | ['half_step', 1, 1] |
| equity.snowball.pde | grid.eps_crit | 0.003 |
| equity.snowball.pde | grid.event_damping_steps | 2 |
| equity.snowball.pde | grid.max_points | 2000 |
| equity.snowball.pde | grid.max_steps | 12000 |
| equity.snowball.pde | grid.num_std | 4 |
| equity.snowball.pde | grid.points | 400 |
| equity.snowball.pde | grid.steps_per_day | 4 |
| equity.snowball.pde | grid.terminal_damping_steps | 1 |
| equity.snowball.quad | engine | SnowballQuadEngine |
| equity.snowball.quad | grid.align_cell_stretch | -- |
| equity.snowball.quad | grid.align_priority | auto |
| equity.snowball.quad | grid.barrier_reach_stddevs | -- |
| equity.snowball.quad | grid.bgk_min_ki_observations | 100 |
| equity.snowball.quad | grid.bus_days_in_year | 252 |
| equity.snowball.quad | grid.continuous_steps_per_year | 0 |
| equity.snowball.quad | grid.continuous_term_structure | piecewise_constant |
| equity.snowball.quad | grid.event_projection | cell_average |
| equity.snowball.quad | grid.event_smoothing_cells | 1 |
| equity.snowball.quad | grid.event_smoothing_kernel | cosine |
| equity.snowball.quad | grid.event_smoothing_log_width | 0.002 |
| equity.snowball.quad | grid.event_smoothing_mode | fixed |
| equity.snowball.quad | grid.fft_filter_alpha | 12 |
| equity.snowball.quad | grid.fft_filter_power | 8 |
| equity.snowball.quad | grid.fft_padding_factor | 2 |
| equity.snowball.quad | grid.filter_unreachable_barriers | True |
| equity.snowball.quad | grid.grid_points | 1001 |
| equity.snowball.quad | grid.integration_rule | trapezoid |
| equity.snowball.quad | grid.ki_monitoring_mode | exact_discrete |
| equity.snowball.quad | grid.max_adaptive_grid_points | 5001 |
| equity.snowball.quad | grid.min_diffusion_stddev_cells | 2.5 |
| equity.snowball.quad | grid.num_std_devs | 10 |
| equity.snowball.quad | grid.readout | legacy_linear |
| equity.snowball.quad | grid.stability_preset | -- |
| equity.snowball.quad | grid_points | 1001 |
| equity.snowball.quad.stretch_0.02 | align_cell_stretch | 0.02 |
| equity.snowball.quad.stretch_0.02 | engine | SnowballQuadEngine |
| equity.snowball.quad.stretch_0.02 | grid.align_cell_stretch | 0.02 |
| equity.snowball.quad.stretch_0.02 | grid.align_priority | auto |
| equity.snowball.quad.stretch_0.02 | grid.barrier_reach_stddevs | -- |
| equity.snowball.quad.stretch_0.02 | grid.bgk_min_ki_observations | 100 |
| equity.snowball.quad.stretch_0.02 | grid.bus_days_in_year | 252 |
| equity.snowball.quad.stretch_0.02 | grid.continuous_steps_per_year | 0 |
| equity.snowball.quad.stretch_0.02 | grid.continuous_term_structure | piecewise_constant |
| equity.snowball.quad.stretch_0.02 | grid.event_projection | cell_average |
| equity.snowball.quad.stretch_0.02 | grid.event_smoothing_cells | 1 |
| equity.snowball.quad.stretch_0.02 | grid.event_smoothing_kernel | cosine |
| equity.snowball.quad.stretch_0.02 | grid.event_smoothing_log_width | 0.002 |
| equity.snowball.quad.stretch_0.02 | grid.event_smoothing_mode | fixed |
| equity.snowball.quad.stretch_0.02 | grid.fft_filter_alpha | 12 |
| equity.snowball.quad.stretch_0.02 | grid.fft_filter_power | 8 |
| equity.snowball.quad.stretch_0.02 | grid.fft_padding_factor | 2 |
| equity.snowball.quad.stretch_0.02 | grid.filter_unreachable_barriers | True |
| equity.snowball.quad.stretch_0.02 | grid.grid_points | 1001 |
| equity.snowball.quad.stretch_0.02 | grid.integration_rule | trapezoid |
| equity.snowball.quad.stretch_0.02 | grid.ki_monitoring_mode | exact_discrete |
| equity.snowball.quad.stretch_0.02 | grid.max_adaptive_grid_points | 5001 |
| equity.snowball.quad.stretch_0.02 | grid.min_diffusion_stddev_cells | 2.5 |
| equity.snowball.quad.stretch_0.02 | grid.num_std_devs | 10 |
| equity.snowball.quad.stretch_0.02 | grid.readout | legacy_linear |
| equity.snowball.quad.stretch_0.02 | grid.stability_preset | -- |
| equity.snowball.quad.stretch_0.02 | grid_points | 1001 |
| equity.snowball.quad.cubic | engine | SnowballQuadEngine |
| equity.snowball.quad.cubic | grid.align_cell_stretch | -- |
| equity.snowball.quad.cubic | grid.align_priority | auto |
| equity.snowball.quad.cubic | grid.barrier_reach_stddevs | -- |
| equity.snowball.quad.cubic | grid.bgk_min_ki_observations | 100 |
| equity.snowball.quad.cubic | grid.bus_days_in_year | 252 |
| equity.snowball.quad.cubic | grid.continuous_steps_per_year | 0 |
| equity.snowball.quad.cubic | grid.continuous_term_structure | piecewise_constant |
| equity.snowball.quad.cubic | grid.event_projection | cell_average |
| equity.snowball.quad.cubic | grid.event_smoothing_cells | 1 |
| equity.snowball.quad.cubic | grid.event_smoothing_kernel | cosine |
| equity.snowball.quad.cubic | grid.event_smoothing_log_width | 0.002 |
| equity.snowball.quad.cubic | grid.event_smoothing_mode | fixed |
| equity.snowball.quad.cubic | grid.fft_filter_alpha | 12 |
| equity.snowball.quad.cubic | grid.fft_filter_power | 8 |
| equity.snowball.quad.cubic | grid.fft_padding_factor | 2 |
| equity.snowball.quad.cubic | grid.filter_unreachable_barriers | True |
| equity.snowball.quad.cubic | grid.grid_points | 1001 |
| equity.snowball.quad.cubic | grid.integration_rule | trapezoid |
| equity.snowball.quad.cubic | grid.ki_monitoring_mode | exact_discrete |
| equity.snowball.quad.cubic | grid.max_adaptive_grid_points | 5001 |
| equity.snowball.quad.cubic | grid.min_diffusion_stddev_cells | 2.5 |
| equity.snowball.quad.cubic | grid.num_std_devs | 10 |
| equity.snowball.quad.cubic | grid.readout | cubic |
| equity.snowball.quad.cubic | grid.stability_preset | -- |
| equity.snowball.quad.cubic | grid_points | 1001 |
| equity.snowball.quad.cubic | readout | cubic |
| equity.snowball.quad.cubic.stretch_0.02 | align_cell_stretch | 0.02 |
| equity.snowball.quad.cubic.stretch_0.02 | engine | SnowballQuadEngine |
| equity.snowball.quad.cubic.stretch_0.02 | grid.align_cell_stretch | 0.02 |
| equity.snowball.quad.cubic.stretch_0.02 | grid.align_priority | auto |
| equity.snowball.quad.cubic.stretch_0.02 | grid.barrier_reach_stddevs | -- |
| equity.snowball.quad.cubic.stretch_0.02 | grid.bgk_min_ki_observations | 100 |
| equity.snowball.quad.cubic.stretch_0.02 | grid.bus_days_in_year | 252 |
| equity.snowball.quad.cubic.stretch_0.02 | grid.continuous_steps_per_year | 0 |
| equity.snowball.quad.cubic.stretch_0.02 | grid.continuous_term_structure | piecewise_constant |
| equity.snowball.quad.cubic.stretch_0.02 | grid.event_projection | cell_average |
| equity.snowball.quad.cubic.stretch_0.02 | grid.event_smoothing_cells | 1 |
| equity.snowball.quad.cubic.stretch_0.02 | grid.event_smoothing_kernel | cosine |
| equity.snowball.quad.cubic.stretch_0.02 | grid.event_smoothing_log_width | 0.002 |
| equity.snowball.quad.cubic.stretch_0.02 | grid.event_smoothing_mode | fixed |
| equity.snowball.quad.cubic.stretch_0.02 | grid.fft_filter_alpha | 12 |
| equity.snowball.quad.cubic.stretch_0.02 | grid.fft_filter_power | 8 |
| equity.snowball.quad.cubic.stretch_0.02 | grid.fft_padding_factor | 2 |
| equity.snowball.quad.cubic.stretch_0.02 | grid.filter_unreachable_barriers | True |
| equity.snowball.quad.cubic.stretch_0.02 | grid.grid_points | 1001 |
| equity.snowball.quad.cubic.stretch_0.02 | grid.integration_rule | trapezoid |
| equity.snowball.quad.cubic.stretch_0.02 | grid.ki_monitoring_mode | exact_discrete |
| equity.snowball.quad.cubic.stretch_0.02 | grid.max_adaptive_grid_points | 5001 |
| equity.snowball.quad.cubic.stretch_0.02 | grid.min_diffusion_stddev_cells | 2.5 |
| equity.snowball.quad.cubic.stretch_0.02 | grid.num_std_devs | 10 |
| equity.snowball.quad.cubic.stretch_0.02 | grid.readout | cubic |
| equity.snowball.quad.cubic.stretch_0.02 | grid.stability_preset | -- |
| equity.snowball.quad.cubic.stretch_0.02 | grid_points | 1001 |
| equity.snowball.quad.cubic.stretch_0.02 | readout | cubic |
| (benchmark) | engine | SnowballMCEngine |
| (benchmark) | greeks | paired central difference (common random numbers) |
| (benchmark) | method | randomized_quasi |
| (benchmark) | paths_per_batch | 65536 |

## Benchmark sampling

| case | batches | stopped because | standard errors (raw) |
|---|---|---|---|
| airbag | 4 | se_budget_met | delta: 0.00267, gamma: 0.00556, pv: 0.00749 |
| call_rebate | 4 | se_budget_met | delta: 0.004, gamma: 0.0046, pv: 0.0061 |
| coupon_at_expiry | 4 | se_budget_met | delta: 0.00401, gamma: 0.00577, pv: 0.00863 |
| disable_ko_after_ki | 4 | se_budget_met | delta: 0.00634, gamma: 0.0119, pv: 0.0051 |
| disable_ko_after_ki_knocked_in | 4 | se_budget_met | delta: 1.3e-07, gamma: 4.91e-08, pv: 1.02e-05 |
| discrete_ki | 4 | se_budget_met | delta: 0.00551, gamma: 0.0102, pv: 0.00376 |
| european_ki | 4 | se_budget_met | delta: 0.00596, gamma: 0.0111, pv: 0.0032 |
| ki_stepdown | 4 | se_budget_met | delta: 0.00638, gamma: 0.00645, pv: 0.00526 |
| ko_rate_step | 4 | se_budget_met | delta: 0.00427, gamma: 0.00609, pv: 0.00951 |
| low_vol | 4 | se_budget_met | delta: 0.00449, gamma: 0.00785, pv: 0.00392 |
| near_expiry | 4 | se_budget_met | delta: 0.005, gamma: 0.0177, pv: 0.00783 |
| near_ki | 4 | se_budget_met | delta: 0.00588, gamma: 0.0111, pv: 0.00342 |
| near_ko | 4 | se_budget_met | delta: 0.0043, gamma: 0.0128, pv: 0.00502 |
| not_annualized | 4 | se_budget_met | delta: 0.00736, gamma: 0.0126, pv: 0.00886 |
| ordinary | 4 | se_budget_met | delta: 0.00447, gamma: 0.00663, pv: 0.00863 |
| parachute | 4 | se_budget_met | delta: 0.00352, gamma: 0.00547, pv: 0.00387 |
| parachute_near_ki | 4 | se_budget_met | delta: 0.00419, gamma: 0.00214, pv: 0.00532 |
| participation | 4 | se_budget_met | delta: 0.00264, gamma: 0.00475, pv: 0.00697 |
| protection_full | 4 | se_budget_met | delta: 0.000962, gamma: 0.00421, pv: 0.00533 |
| protection_partial | 4 | se_budget_met | delta: 0.00444, gamma: 0.00665, pv: 0.00861 |
| reverse | 4 | se_budget_met | delta: 0.00817, gamma: 0.0106, pv: 0.0133 |
| stepdown_ko | 4 | se_budget_met | delta: 0.00611, gamma: 0.0102, pv: 0.00272 |
| stepdown_near_last_ko | 4 | se_budget_met | delta: 0.00352, gamma: 0.0158, pv: 0.00547 |

Sampling policy: 65536 paths/batch, 4-32 batches, seed 20260814, bump 0.01.

## Cells

| candidate | case | quantity | reference | SE | candidate | err (c) | interval (c) | envelope (c) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| equity.snowball.pde | ordinary | pv | 96.4619 | 0.00863 | 96.4613 | -0.0006358 | 0.01789 | 3.886e-05 | PASS |
| equity.snowball.pde | ordinary | delta | 0.636873 | 0.00447 | 0.636955 | 8.188e-05 | 0.009013 | 0.0001842 | PASS |
| equity.snowball.pde | ordinary | gamma | -0.0350358 | 0.00663 | -0.0476797 | -0.01264 | 0.0259 | 0.0006703 | PASS |
| equity.snowball.pde | near_ko | pv | 97.8973 | 0.00502 | 97.9016 | 0.004291 | 0.01433 | 0.0002927 | PASS |
| equity.snowball.pde | near_ko | delta | 0.517695 | 0.0043 | 0.512826 | -0.00487 | 0.01348 | 4.386e-05 | PASS |
| equity.snowball.pde | near_ko | gamma | -0.0394148 | 0.0128 | -0.051833 | -0.01242 | 0.03797 | 0.0003691 | PASS |
| equity.snowball.pde | near_ki | pv | 84.2677 | 0.00342 | 84.2666 | -0.001124 | 0.007966 | 0.0001534 | PASS |
| equity.snowball.pde | near_ki | delta | 1.01836 | 0.00588 | 1.01634 | -0.002019 | 0.01377 | 1.844e-05 | PASS |
| equity.snowball.pde | near_ki | gamma | -0.013149 | 0.0111 | -0.00936395 | 0.003785 | 0.02591 | 7.103e-05 | PASS |
| equity.snowball.pde | low_vol | pv | 101.737 | 0.00392 | 101.737 | 0.0003725 | 0.008204 | 3.682e-05 | PASS |
| equity.snowball.pde | low_vol | delta | 0.187698 | 0.00449 | 0.187702 | 4.497e-06 | 0.008985 | 7.787e-05 | PASS |
| equity.snowball.pde | low_vol | gamma | -0.124929 | 0.00785 | -0.13738 | -0.01245 | 0.02815 | 0.001039 | PASS |
| equity.snowball.pde | near_expiry | pv | 103.261 | 0.00783 | 103.263 | 0.001385 | 0.01705 | 0.0003077 | PASS |
| equity.snowball.pde | near_expiry | delta | 0.120079 | 0.005 | 0.114788 | -0.005291 | 0.01528 | 0.0002147 | PASS |
| equity.snowball.pde | near_expiry | gamma | -0.10491 | 0.0177 | -0.110496 | -0.005585 | 0.041 | 0.0002906 | PASS |
| equity.snowball.pde | discrete_ki | pv | 96.909 | 0.00376 | 96.9067 | -0.002283 | 0.009796 | 0.0003262 | PASS |
| equity.snowball.pde | discrete_ki | delta | 0.600136 | 0.00551 | 0.595997 | -0.004139 | 0.01516 | 0.0002208 | PASS |
| equity.snowball.pde | discrete_ki | gamma | -0.031217 | 0.0102 | -0.0498332 | -0.01862 | 0.03908 | 0.0007027 | PASS |
| equity.snowball.pde | european_ki | pv | 98.5502 | 0.0032 | 98.5448 | -0.005423 | 0.01182 | 0.0003028 | PASS |
| equity.snowball.pde | european_ki | delta | 0.401999 | 0.00596 | 0.401157 | -0.0008414 | 0.01276 | 0.0001846 | PASS |
| equity.snowball.pde | european_ki | gamma | -0.039412 | 0.0111 | -0.0429444 | -0.003532 | 0.02575 | 0.0006066 | PASS |
| equity.snowball.pde | stepdown_ko | pv | 97.1182 | 0.00272 | 97.1207 | 0.002482 | 0.007925 | 0.0006258 | PASS |
| equity.snowball.pde | stepdown_ko | delta | 0.56238 | 0.00611 | 0.568848 | 0.006469 | 0.01869 | 7.336e-05 | PASS |
| equity.snowball.pde | stepdown_ko | gamma | -0.0469975 | 0.0102 | -0.0475083 | -0.0005108 | 0.02094 | 5.401e-05 | PASS |
| equity.snowball.pde | stepdown_near_last_ko | pv | 95.2078 | 0.00547 | 95.2078 | -2.187e-05 | 0.01095 | 0.0006889 | PASS |
| equity.snowball.pde | stepdown_near_last_ko | delta | 0.705585 | 0.00352 | 0.702711 | -0.002874 | 0.009923 | 0.0001342 | PASS |
| equity.snowball.pde | stepdown_near_last_ko | gamma | -0.0608893 | 0.0158 | -0.0413928 | 0.0195 | 0.05113 | 0.0001354 | PASS |
| equity.snowball.pde | parachute | pv | 98.5509 | 0.00387 | 98.5448 | -0.006175 | 0.01392 | 0.0002781 | PASS |
| equity.snowball.pde | parachute | delta | 0.402179 | 0.00352 | 0.401165 | -0.001015 | 0.008064 | 0.0001818 | PASS |
| equity.snowball.pde | parachute | gamma | -0.0426591 | 0.00547 | -0.0429454 | -0.0002863 | 0.01123 | 0.0006067 | PASS |
| equity.snowball.pde | parachute_near_ki | pv | 88.8357 | 0.00532 | 88.8352 | -0.0005353 | 0.01117 | 0.0005407 | PASS |
| equity.snowball.pde | parachute_near_ki | delta | 0.962974 | 0.00419 | 0.9599 | -0.003074 | 0.01145 | 4.413e-05 | PASS |
| equity.snowball.pde | parachute_near_ki | gamma | -0.0306684 | 0.00214 | -0.0319951 | -0.001327 | 0.005608 | 5.616e-05 | PASS |
| equity.snowball.pde | ki_stepdown | pv | 97.793 | 0.00526 | 97.7936 | 0.0006887 | 0.01122 | 0.0009674 | PASS |
| equity.snowball.pde | ki_stepdown | delta | 0.518504 | 0.00638 | 0.516441 | -0.002063 | 0.01483 | 0.0004122 | PASS |
| equity.snowball.pde | ki_stepdown | gamma | -0.0485229 | 0.00645 | -0.0536428 | -0.00512 | 0.01802 | 0.0007913 | PASS |
| equity.snowball.pde | reverse | pv | 96.9637 | 0.0133 | 96.9648 | 0.001085 | 0.02774 | 0.0008049 | PASS |
| equity.snowball.pde | reverse | delta | -0.620071 | 0.00817 | -0.618258 | 0.001813 | 0.01815 | 0.0001685 | PASS |
| equity.snowball.pde | reverse | gamma | -0.0223816 | 0.0106 | -0.0455798 | -0.0232 | 0.0444 | 0.000506 | PASS |
| equity.snowball.pde | airbag | pv | 98.9502 | 0.00749 | 98.948 | -0.002199 | 0.01717 | 0.005836 | PASS |
| equity.snowball.pde | airbag | delta | 0.326244 | 0.00267 | 0.326408 | 0.0001636 | 0.005511 | 0.0005427 | PASS |
| equity.snowball.pde | airbag | gamma | -0.0215876 | 0.00556 | -0.031861 | -0.01027 | 0.02139 | 0.0004646 | PASS |
| equity.snowball.pde | protection_partial | pv | 96.4653 | 0.00861 | 96.4647 | -0.0006218 | 0.01784 | 0.0001161 | PASS |
| equity.snowball.pde | protection_partial | delta | 0.636258 | 0.00444 | 0.636339 | 8.154e-05 | 0.008966 | 0.0001718 | PASS |
| equity.snowball.pde | protection_partial | gamma | -0.034932 | 0.00665 | -0.0475838 | -0.01265 | 0.02596 | 0.0006703 | PASS |
| equity.snowball.pde | protection_full | pv | 101.701 | 0.00533 | 101.703 | 0.002312 | 0.01297 | 6.095e-05 | PASS |
| equity.snowball.pde | protection_full | delta | -0.0145239 | 0.000962 | -0.0146545 | -0.0001306 | 0.002054 | 4.658e-05 | PASS |
| equity.snowball.pde | protection_full | gamma | -0.00949786 | 0.00421 | -0.0153941 | -0.005896 | 0.01432 | 0.0002248 | PASS |
| equity.snowball.pde | participation | pv | 99.0814 | 0.00697 | 99.0823 | 0.000838 | 0.01478 | 1.105e-05 | PASS |
| equity.snowball.pde | participation | delta | 0.311175 | 0.00264 | 0.31115 | -2.436e-05 | 0.005298 | 0.0001154 | PASS |
| equity.snowball.pde | participation | gamma | -0.0222669 | 0.00475 | -0.0315369 | -0.00927 | 0.01877 | 0.0004475 | PASS |
| equity.snowball.pde | call_rebate | pv | 96.3056 | 0.0061 | 96.3004 | -0.005249 | 0.01744 | 6.358e-05 | PASS |
| equity.snowball.pde | call_rebate | delta | 0.64663 | 0.004 | 0.648437 | 0.001807 | 0.009806 | 0.0001789 | PASS |
| equity.snowball.pde | call_rebate | gamma | -0.0418866 | 0.0046 | -0.0459161 | -0.004029 | 0.01324 | 0.0006445 | PASS |
| equity.snowball.pde | disable_ko_after_ki | pv | 95.6655 | 0.0051 | 95.6681 | 0.002569 | 0.01278 | 0.0001285 | PASS |
| equity.snowball.pde | disable_ko_after_ki | delta | 0.747742 | 0.00634 | 0.744644 | -0.003098 | 0.01578 | 0.0002027 | PASS |
| equity.snowball.pde | disable_ko_after_ki | gamma | -0.0391323 | 0.0119 | -0.0557082 | -0.01658 | 0.04046 | 0.0007829 | PASS |
| equity.snowball.pde | disable_ko_after_ki_knocked_in | pv | 76.1557 | 1.02e-05 | 76.1557 | 2.988e-06 | 2.333e-05 | 0.0002187 | PASS |
| equity.snowball.pde | disable_ko_after_ki_knocked_in | delta | 0.798655 | 1.3e-07 | 0.798654 | -1.358e-06 | 1.619e-06 | 1.451e-06 | PASS |
| equity.snowball.pde | disable_ko_after_ki_knocked_in | gamma | -0.0143123 | 4.91e-08 | -0.0143376 | -2.524e-05 | 2.534e-05 | 1.996e-05 | PASS |
| equity.snowball.pde | coupon_at_expiry | pv | 95.0884 | 0.00863 | 95.0882 | -0.0001583 | 0.01741 | 2.262e-05 | PASS |
| equity.snowball.pde | coupon_at_expiry | delta | 0.539489 | 0.00401 | 0.539477 | -1.172e-05 | 0.008036 | 0.0001739 | PASS |
| equity.snowball.pde | coupon_at_expiry | gamma | -0.0345602 | 0.00577 | -0.0470012 | -0.01244 | 0.02399 | 0.0006637 | PASS |
| equity.snowball.pde | not_annualized | pv | 104.568 | 0.00886 | 104.564 | -0.00341 | 0.02113 | 0.0001381 | PASS |
| equity.snowball.pde | not_annualized | delta | 1.22899 | 0.00736 | 1.22958 | 0.0005868 | 0.01531 | 0.0002431 | PASS |
| equity.snowball.pde | not_annualized | gamma | -0.0362235 | 0.0126 | -0.0504807 | -0.01426 | 0.0395 | 0.0006903 | PASS |
| equity.snowball.pde | ko_rate_step | pv | 96.8561 | 0.00951 | 96.8551 | -0.001007 | 0.02004 | 1.897e-05 | PASS |
| equity.snowball.pde | ko_rate_step | delta | 0.60049 | 0.00427 | 0.600985 | 0.000495 | 0.009043 | 0.0001873 | PASS |
| equity.snowball.pde | ko_rate_step | gamma | -0.0368043 | 0.00609 | -0.0492542 | -0.01245 | 0.02463 | 0.0006939 | PASS |
| equity.snowball.quad | ordinary | pv | 96.4619 | 0.00863 | 96.4611 | -0.0008101 | 0.01806 | 1.432e-06 | PASS |
| equity.snowball.quad | ordinary | delta | 0.636873 | 0.00447 | 0.637004 | 0.0001305 | 0.009061 | 2.187e-06 | PASS |
| equity.snowball.quad | ordinary | gamma | -0.0350358 | 0.00663 | -0.0471474 | -0.01211 | 0.02537 | 7.306e-07 | PASS |
| equity.snowball.quad | near_ko | pv | 97.8973 | 0.00502 | 97.9015 | 0.004171 | 0.01421 | 2.001e-06 | PASS |
| equity.snowball.quad | near_ko | delta | 0.517695 | 0.0043 | 0.512894 | -0.004801 | 0.01341 | 7.195e-07 | PASS |
| equity.snowball.quad | near_ko | gamma | -0.0394148 | 0.0128 | -0.0514911 | -0.01208 | 0.03763 | 4.412e-07 | PASS |
| equity.snowball.quad | near_ki | pv | 84.2677 | 0.00342 | 84.2668 | -0.0009356 | 0.007777 | 0.0003739 | PASS |
| equity.snowball.quad | near_ki | delta | 1.01836 | 0.00588 | 1.01647 | -0.001887 | 0.01364 | 1.46e-05 | PASS |
| equity.snowball.quad | near_ki | gamma | -0.013149 | 0.0111 | -0.00967561 | 0.003473 | 0.0256 | 1.511e-06 | PASS |
| equity.snowball.quad | low_vol | pv | 101.737 | 0.00392 | 101.737 | 0.000277 | 0.008108 | 4.986e-05 | PASS |
| equity.snowball.quad | low_vol | delta | 0.187698 | 0.00449 | 0.187684 | -1.399e-05 | 0.008994 | 3.458e-07 | PASS |
| equity.snowball.quad | low_vol | gamma | -0.124929 | 0.00785 | -0.137361 | -0.01243 | 0.02813 | 4.949e-06 | PASS |
| equity.snowball.quad | near_expiry | pv | 103.261 | 0.00783 | 103.263 | 0.001401 | 0.01707 | 0.0003558 | PASS |
| equity.snowball.quad | near_expiry | delta | 0.120079 | 0.005 | 0.115211 | -0.004868 | 0.01486 | 0.0002454 | PASS |
| equity.snowball.quad | near_expiry | gamma | -0.10491 | 0.0177 | -0.112673 | -0.007763 | 0.04318 | 0.0009879 | PASS |
| equity.snowball.quad | discrete_ki | pv | 96.909 | 0.00376 | 96.9064 | -0.002613 | 0.01013 | 1.597e-05 | PASS |
| equity.snowball.quad | discrete_ki | delta | 0.600136 | 0.00551 | 0.596073 | -0.004063 | 0.01508 | 3.006e-06 | PASS |
| equity.snowball.quad | discrete_ki | gamma | -0.031217 | 0.0102 | -0.0492699 | -0.01805 | 0.03851 | 4.585e-07 | PASS |
| equity.snowball.quad | european_ki | pv | 98.5502 | 0.0032 | 98.5447 | -0.005465 | 0.01186 | 1.654e-06 | PASS |
| equity.snowball.quad | european_ki | delta | 0.401999 | 0.00596 | 0.401191 | -0.0008083 | 0.01272 | 4.238e-07 | PASS |
| equity.snowball.quad | european_ki | gamma | -0.039412 | 0.0111 | -0.0424476 | -0.003036 | 0.02525 | 8.063e-08 | PASS |
| equity.snowball.quad | stepdown_ko | pv | 97.1182 | 0.00272 | 97.1209 | 0.002714 | 0.008157 | 1.082e-05 | PASS |
| equity.snowball.quad | stepdown_ko | delta | 0.56238 | 0.00611 | 0.568739 | 0.006359 | 0.01858 | 8.152e-07 | PASS |
| equity.snowball.quad | stepdown_ko | gamma | -0.0469975 | 0.0102 | -0.0473934 | -0.0003959 | 0.02083 | 2.278e-05 | PASS |
| equity.snowball.quad | stepdown_near_last_ko | pv | 95.2078 | 0.00547 | 95.2083 | 0.0004287 | 0.01136 | 9.324e-06 | PASS |
| equity.snowball.quad | stepdown_near_last_ko | delta | 0.705585 | 0.00352 | 0.702752 | -0.002832 | 0.009882 | 3.443e-06 | PASS |
| equity.snowball.quad | stepdown_near_last_ko | gamma | -0.0608893 | 0.0158 | -0.0414881 | 0.0194 | 0.05103 | 1.027e-05 | PASS |
| equity.snowball.quad | parachute | pv | 98.5509 | 0.00387 | 98.5447 | -0.006256 | 0.014 | 0.0003377 | PASS |
| equity.snowball.quad | parachute | delta | 0.402179 | 0.00352 | 0.401194 | -0.0009852 | 0.008034 | 2.44e-05 | PASS |
| equity.snowball.quad | parachute | gamma | -0.0426591 | 0.00547 | -0.042447 | 0.0002121 | 0.01116 | 3.551e-06 | PASS |
| equity.snowball.quad | parachute_near_ki | pv | 88.8357 | 0.00532 | 88.8354 | -0.0003086 | 0.01094 | 6.908e-05 | PASS |
| equity.snowball.quad | parachute_near_ki | delta | 0.962974 | 0.00419 | 0.959887 | -0.003087 | 0.01146 | 7.556e-05 | PASS |
| equity.snowball.quad | parachute_near_ki | gamma | -0.0306684 | 0.00214 | -0.0322486 | -0.00158 | 0.005861 | 1.477e-06 | PASS |
| equity.snowball.quad | ki_stepdown | pv | 97.793 | 0.00526 | 97.7939 | 0.0008938 | 0.01142 | 3.903e-05 | PASS |
| equity.snowball.quad | ki_stepdown | delta | 0.518504 | 0.00638 | 0.516529 | -0.001975 | 0.01474 | 5.412e-06 | PASS |
| equity.snowball.quad | ki_stepdown | gamma | -0.0485229 | 0.00645 | -0.0542736 | -0.005751 | 0.01865 | 3.458e-07 | PASS |
| equity.snowball.quad | reverse | pv | 96.9637 | 0.0133 | 96.9653 | 0.0016 | 0.02826 | 0.0001315 | PASS |
| equity.snowball.quad | reverse | delta | -0.620071 | 0.00817 | -0.618202 | 0.001869 | 0.01821 | 1.648e-05 | PASS |
| equity.snowball.quad | reverse | gamma | -0.0223816 | 0.0106 | -0.0449678 | -0.02259 | 0.04379 | 4.351e-07 | PASS |
| equity.snowball.quad | airbag | pv | 98.9502 | 0.00749 | 98.9591 | 0.008884 | 0.02386 | 0.009287 | PASS |
| equity.snowball.quad | airbag | delta | 0.326244 | 0.00267 | 0.325171 | -0.001074 | 0.006421 | 0.001051 | PASS |
| equity.snowball.quad | airbag | gamma | -0.0215876 | 0.00556 | -0.0314684 | -0.009881 | 0.021 | 2.094e-05 | PASS |
| equity.snowball.quad | protection_partial | pv | 96.4653 | 0.00861 | 96.4645 | -0.0008066 | 0.01802 | 8.97e-06 | PASS |
| equity.snowball.quad | protection_partial | delta | 0.636258 | 0.00444 | 0.636389 | 0.0001317 | 0.009016 | 3.427e-06 | PASS |
| equity.snowball.quad | protection_partial | gamma | -0.034932 | 0.00665 | -0.0470527 | -0.01212 | 0.02543 | 8.87e-07 | PASS |
| equity.snowball.quad | protection_full | pv | 101.701 | 0.00533 | 101.703 | 0.002174 | 0.01283 | 1.586e-05 | PASS |
| equity.snowball.quad | protection_full | delta | -0.0145239 | 0.000962 | -0.0146393 | -0.0001154 | 0.002039 | 1.649e-06 | PASS |
| equity.snowball.quad | protection_full | gamma | -0.00949786 | 0.00421 | -0.0151954 | -0.005697 | 0.01412 | 3.695e-09 | PASS |
| equity.snowball.quad | participation | pv | 99.0814 | 0.00697 | 99.0821 | 0.000682 | 0.01463 | 7.216e-06 | PASS |
| equity.snowball.quad | participation | delta | 0.311175 | 0.00264 | 0.311182 | 7.543e-06 | 0.005281 | 2.69e-07 | PASS |
| equity.snowball.quad | participation | gamma | -0.0222669 | 0.00475 | -0.0311714 | -0.008905 | 0.01841 | 3.671e-07 | PASS |
| equity.snowball.quad | call_rebate | pv | 96.3056 | 0.0061 | 96.3003 | -0.005318 | 0.01751 | 2.811e-06 | PASS |
| equity.snowball.quad | call_rebate | delta | 0.64663 | 0.004 | 0.648477 | 0.001846 | 0.009846 | 2.422e-06 | PASS |
| equity.snowball.quad | call_rebate | gamma | -0.0418866 | 0.0046 | -0.0454081 | -0.003521 | 0.01273 | 7.424e-07 | PASS |
| equity.snowball.quad | disable_ko_after_ki | pv | 95.6655 | 0.0051 | 95.6679 | 0.002393 | 0.0126 | 1.253e-06 | PASS |
| equity.snowball.quad | disable_ko_after_ki | delta | 0.747742 | 0.00634 | 0.744701 | -0.003041 | 0.01572 | 2.108e-06 | PASS |
| equity.snowball.quad | disable_ko_after_ki | gamma | -0.0391323 | 0.0119 | -0.055088 | -0.01596 | 0.03984 | 1.04e-06 | PASS |
| equity.snowball.quad | disable_ko_after_ki_knocked_in | pv | 76.1557 | 1.02e-05 | 76.1557 | 2.417e-05 | 4.451e-05 | 0.0005746 | PASS |
| equity.snowball.quad | disable_ko_after_ki_knocked_in | delta | 0.798655 | 1.3e-07 | 0.798656 | 7.622e-07 | 1.023e-06 | 3.704e-05 | PASS |
| equity.snowball.quad | disable_ko_after_ki_knocked_in | gamma | -0.0143123 | 4.91e-08 | -0.0143124 | -7.195e-08 | 1.702e-07 | 6.543e-08 | PASS |
| equity.snowball.quad | coupon_at_expiry | pv | 95.0884 | 0.00863 | 95.088 | -0.0003493 | 0.0176 | 8.831e-06 | PASS |
| equity.snowball.quad | coupon_at_expiry | delta | 0.539489 | 0.00401 | 0.539524 | 3.505e-05 | 0.008059 | 2.679e-06 | PASS |
| equity.snowball.quad | coupon_at_expiry | gamma | -0.0345602 | 0.00577 | -0.0464661 | -0.01191 | 0.02345 | 6.159e-07 | PASS |
| equity.snowball.quad | not_annualized | pv | 104.568 | 0.00886 | 104.564 | -0.00348 | 0.0212 | 4.296e-05 | PASS |
| equity.snowball.quad | not_annualized | delta | 1.22899 | 0.00736 | 1.22964 | 0.0006458 | 0.01537 | 7.267e-07 | PASS |
| equity.snowball.quad | not_annualized | gamma | -0.0362235 | 0.0126 | -0.049982 | -0.01376 | 0.039 | 1.432e-06 | PASS |
| equity.snowball.quad | ko_rate_step | pv | 96.8561 | 0.00951 | 96.8549 | -0.001197 | 0.02023 | 4.919e-06 | PASS |
| equity.snowball.quad | ko_rate_step | delta | 0.60049 | 0.00427 | 0.601034 | 0.000544 | 0.009092 | 2.372e-06 | PASS |
| equity.snowball.quad | ko_rate_step | gamma | -0.0368043 | 0.00609 | -0.0486977 | -0.01189 | 0.02407 | 6.554e-07 | PASS |
| equity.snowball.quad.stretch_0.02 | ordinary | pv | 96.4619 | 0.00863 | 96.4611 | -0.0008101 | 0.01806 | 1.432e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | ordinary | delta | 0.636873 | 0.00447 | 0.637004 | 0.0001305 | 0.009061 | 2.187e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | ordinary | gamma | -0.0350358 | 0.00663 | -0.0471474 | -0.01211 | 0.02537 | 7.306e-07 | PASS |
| equity.snowball.quad.stretch_0.02 | near_ko | pv | 97.8973 | 0.00502 | 97.9015 | 0.004171 | 0.01421 | 2.001e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | near_ko | delta | 0.517695 | 0.0043 | 0.512894 | -0.004801 | 0.01341 | 7.195e-07 | PASS |
| equity.snowball.quad.stretch_0.02 | near_ko | gamma | -0.0394148 | 0.0128 | -0.0514911 | -0.01208 | 0.03763 | 4.412e-07 | PASS |
| equity.snowball.quad.stretch_0.02 | near_ki | pv | 84.2677 | 0.00342 | 84.2668 | -0.0009356 | 0.007777 | 0.0003739 | PASS |
| equity.snowball.quad.stretch_0.02 | near_ki | delta | 1.01836 | 0.00588 | 1.01647 | -0.001887 | 0.01364 | 1.46e-05 | PASS |
| equity.snowball.quad.stretch_0.02 | near_ki | gamma | -0.013149 | 0.0111 | -0.00967561 | 0.003473 | 0.0256 | 1.511e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | low_vol | pv | 101.737 | 0.00392 | 101.737 | 0.0002764 | 0.008107 | 4.929e-05 | PASS |
| equity.snowball.quad.stretch_0.02 | low_vol | delta | 0.187698 | 0.00449 | 0.187684 | -1.385e-05 | 0.008994 | 4.798e-07 | PASS |
| equity.snowball.quad.stretch_0.02 | low_vol | gamma | -0.124929 | 0.00785 | -0.137361 | -0.01243 | 0.02813 | 4.952e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | near_expiry | pv | 103.261 | 0.00783 | 103.262 | 0.001039 | 0.01671 | 0.0007199 | PASS |
| equity.snowball.quad.stretch_0.02 | near_expiry | delta | 0.120079 | 0.005 | 0.115327 | -0.004752 | 0.01474 | 0.000362 | PASS |
| equity.snowball.quad.stretch_0.02 | near_expiry | gamma | -0.10491 | 0.0177 | -0.111843 | -0.006933 | 0.04235 | 0.0001582 | PASS |
| equity.snowball.quad.stretch_0.02 | discrete_ki | pv | 96.909 | 0.00376 | 96.9064 | -0.002613 | 0.01013 | 1.597e-05 | PASS |
| equity.snowball.quad.stretch_0.02 | discrete_ki | delta | 0.600136 | 0.00551 | 0.596073 | -0.004063 | 0.01508 | 3.006e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | discrete_ki | gamma | -0.031217 | 0.0102 | -0.0492699 | -0.01805 | 0.03851 | 4.585e-07 | PASS |
| equity.snowball.quad.stretch_0.02 | european_ki | pv | 98.5502 | 0.0032 | 98.5447 | -0.005465 | 0.01186 | 1.654e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | european_ki | delta | 0.401999 | 0.00596 | 0.401191 | -0.0008083 | 0.01272 | 4.238e-07 | PASS |
| equity.snowball.quad.stretch_0.02 | european_ki | gamma | -0.039412 | 0.0111 | -0.0424476 | -0.003036 | 0.02525 | 8.063e-08 | PASS |
| equity.snowball.quad.stretch_0.02 | stepdown_ko | pv | 97.1182 | 0.00272 | 97.1209 | 0.002714 | 0.008157 | 1.172e-05 | PASS |
| equity.snowball.quad.stretch_0.02 | stepdown_ko | delta | 0.56238 | 0.00611 | 0.568739 | 0.006359 | 0.01858 | 5.423e-08 | PASS |
| equity.snowball.quad.stretch_0.02 | stepdown_ko | gamma | -0.0469975 | 0.0102 | -0.0473934 | -0.0003959 | 0.02083 | 2.265e-05 | PASS |
| equity.snowball.quad.stretch_0.02 | stepdown_near_last_ko | pv | 95.2078 | 0.00547 | 95.2083 | 0.0004287 | 0.01136 | 1.022e-05 | PASS |
| equity.snowball.quad.stretch_0.02 | stepdown_near_last_ko | delta | 0.705585 | 0.00352 | 0.702752 | -0.002832 | 0.009882 | 1.867e-05 | PASS |
| equity.snowball.quad.stretch_0.02 | stepdown_near_last_ko | gamma | -0.0608893 | 0.0158 | -0.0414881 | 0.0194 | 0.05103 | 4.158e-05 | PASS |
| equity.snowball.quad.stretch_0.02 | parachute | pv | 98.5509 | 0.00387 | 98.5447 | -0.006256 | 0.014 | 0.0003377 | PASS |
| equity.snowball.quad.stretch_0.02 | parachute | delta | 0.402179 | 0.00352 | 0.401194 | -0.0009852 | 0.008034 | 2.44e-05 | PASS |
| equity.snowball.quad.stretch_0.02 | parachute | gamma | -0.0426591 | 0.00547 | -0.042447 | 0.0002121 | 0.01116 | 3.551e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | parachute_near_ki | pv | 88.8357 | 0.00532 | 88.8354 | -0.0003086 | 0.01094 | 6.908e-05 | PASS |
| equity.snowball.quad.stretch_0.02 | parachute_near_ki | delta | 0.962974 | 0.00419 | 0.959887 | -0.003087 | 0.01146 | 7.556e-05 | PASS |
| equity.snowball.quad.stretch_0.02 | parachute_near_ki | gamma | -0.0306684 | 0.00214 | -0.0322486 | -0.00158 | 0.005861 | 1.477e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | ki_stepdown | pv | 97.793 | 0.00526 | 97.7939 | 0.0008938 | 0.01142 | 3.903e-05 | PASS |
| equity.snowball.quad.stretch_0.02 | ki_stepdown | delta | 0.518504 | 0.00638 | 0.516529 | -0.001975 | 0.01474 | 5.412e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | ki_stepdown | gamma | -0.0485229 | 0.00645 | -0.0542736 | -0.005751 | 0.01865 | 3.458e-07 | PASS |
| equity.snowball.quad.stretch_0.02 | reverse | pv | 96.9637 | 0.0133 | 96.9653 | 0.001582 | 0.02824 | 5.692e-05 | PASS |
| equity.snowball.quad.stretch_0.02 | reverse | delta | -0.620071 | 0.00817 | -0.618204 | 0.001867 | 0.0182 | 9.253e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | reverse | gamma | -0.0223816 | 0.0106 | -0.0449678 | -0.02259 | 0.04379 | 8.937e-07 | PASS |
| equity.snowball.quad.stretch_0.02 | airbag | pv | 98.9502 | 0.00749 | 98.9591 | 0.008884 | 0.02386 | 0.009287 | PASS |
| equity.snowball.quad.stretch_0.02 | airbag | delta | 0.326244 | 0.00267 | 0.325171 | -0.001074 | 0.006421 | 0.001051 | PASS |
| equity.snowball.quad.stretch_0.02 | airbag | gamma | -0.0215876 | 0.00556 | -0.0314684 | -0.009881 | 0.021 | 2.094e-05 | PASS |
| equity.snowball.quad.stretch_0.02 | protection_partial | pv | 96.4653 | 0.00861 | 96.4645 | -0.0008066 | 0.01802 | 8.97e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | protection_partial | delta | 0.636258 | 0.00444 | 0.636389 | 0.0001317 | 0.009016 | 3.427e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | protection_partial | gamma | -0.034932 | 0.00665 | -0.0470527 | -0.01212 | 0.02543 | 8.87e-07 | PASS |
| equity.snowball.quad.stretch_0.02 | protection_full | pv | 101.701 | 0.00533 | 101.703 | 0.002174 | 0.01283 | 1.586e-05 | PASS |
| equity.snowball.quad.stretch_0.02 | protection_full | delta | -0.0145239 | 0.000962 | -0.0146393 | -0.0001154 | 0.002039 | 1.649e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | protection_full | gamma | -0.00949786 | 0.00421 | -0.0151954 | -0.005697 | 0.01412 | 3.695e-09 | PASS |
| equity.snowball.quad.stretch_0.02 | participation | pv | 99.0814 | 0.00697 | 99.0821 | 0.000682 | 0.01463 | 7.216e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | participation | delta | 0.311175 | 0.00264 | 0.311182 | 7.543e-06 | 0.005281 | 2.69e-07 | PASS |
| equity.snowball.quad.stretch_0.02 | participation | gamma | -0.0222669 | 0.00475 | -0.0311714 | -0.008905 | 0.01841 | 3.671e-07 | PASS |
| equity.snowball.quad.stretch_0.02 | call_rebate | pv | 96.3056 | 0.0061 | 96.3003 | -0.005318 | 0.01751 | 2.811e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | call_rebate | delta | 0.64663 | 0.004 | 0.648477 | 0.001846 | 0.009846 | 2.422e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | call_rebate | gamma | -0.0418866 | 0.0046 | -0.0454081 | -0.003521 | 0.01273 | 7.424e-07 | PASS |
| equity.snowball.quad.stretch_0.02 | disable_ko_after_ki | pv | 95.6655 | 0.0051 | 95.6679 | 0.002393 | 0.0126 | 1.253e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | disable_ko_after_ki | delta | 0.747742 | 0.00634 | 0.744701 | -0.003041 | 0.01572 | 2.108e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | disable_ko_after_ki | gamma | -0.0391323 | 0.0119 | -0.055088 | -0.01596 | 0.03984 | 1.04e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | disable_ko_after_ki_knocked_in | pv | 76.1557 | 1.02e-05 | 76.1557 | 2.417e-05 | 4.451e-05 | 0.0005746 | PASS |
| equity.snowball.quad.stretch_0.02 | disable_ko_after_ki_knocked_in | delta | 0.798655 | 1.3e-07 | 0.798656 | 7.622e-07 | 1.023e-06 | 3.704e-05 | PASS |
| equity.snowball.quad.stretch_0.02 | disable_ko_after_ki_knocked_in | gamma | -0.0143123 | 4.91e-08 | -0.0143124 | -7.195e-08 | 1.702e-07 | 6.543e-08 | PASS |
| equity.snowball.quad.stretch_0.02 | coupon_at_expiry | pv | 95.0884 | 0.00863 | 95.088 | -0.0003493 | 0.0176 | 8.831e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | coupon_at_expiry | delta | 0.539489 | 0.00401 | 0.539524 | 3.505e-05 | 0.008059 | 2.679e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | coupon_at_expiry | gamma | -0.0345602 | 0.00577 | -0.0464661 | -0.01191 | 0.02345 | 6.159e-07 | PASS |
| equity.snowball.quad.stretch_0.02 | not_annualized | pv | 104.568 | 0.00886 | 104.564 | -0.00348 | 0.0212 | 4.296e-05 | PASS |
| equity.snowball.quad.stretch_0.02 | not_annualized | delta | 1.22899 | 0.00736 | 1.22964 | 0.0006458 | 0.01537 | 7.267e-07 | PASS |
| equity.snowball.quad.stretch_0.02 | not_annualized | gamma | -0.0362235 | 0.0126 | -0.049982 | -0.01376 | 0.039 | 1.432e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | ko_rate_step | pv | 96.8561 | 0.00951 | 96.8549 | -0.001197 | 0.02023 | 4.919e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | ko_rate_step | delta | 0.60049 | 0.00427 | 0.601034 | 0.000544 | 0.009092 | 2.372e-06 | PASS |
| equity.snowball.quad.stretch_0.02 | ko_rate_step | gamma | -0.0368043 | 0.00609 | -0.0486977 | -0.01189 | 0.02407 | 6.554e-07 | PASS |
| equity.snowball.quad.cubic | ordinary | pv | 96.4619 | 0.00863 | 96.4611 | -0.0008101 | 0.01806 | 1.432e-06 | PASS |
| equity.snowball.quad.cubic | ordinary | delta | 0.636873 | 0.00447 | 0.637004 | 0.0001305 | 0.009061 | 2.187e-06 | PASS |
| equity.snowball.quad.cubic | ordinary | gamma | -0.0350358 | 0.00663 | -0.0471474 | -0.01211 | 0.02537 | 7.306e-07 | PASS |
| equity.snowball.quad.cubic | near_ko | pv | 97.8973 | 0.00502 | 97.9015 | 0.004171 | 0.01421 | 2.001e-06 | PASS |
| equity.snowball.quad.cubic | near_ko | delta | 0.517695 | 0.0043 | 0.512894 | -0.004801 | 0.01341 | 7.195e-07 | PASS |
| equity.snowball.quad.cubic | near_ko | gamma | -0.0394148 | 0.0128 | -0.0514911 | -0.01208 | 0.03763 | 4.412e-07 | PASS |
| equity.snowball.quad.cubic | near_ki | pv | 84.2677 | 0.00342 | 84.2668 | -0.0009356 | 0.007777 | 0.0003739 | PASS |
| equity.snowball.quad.cubic | near_ki | delta | 1.01836 | 0.00588 | 1.01647 | -0.001887 | 0.01364 | 1.46e-05 | PASS |
| equity.snowball.quad.cubic | near_ki | gamma | -0.013149 | 0.0111 | -0.00967561 | 0.003473 | 0.0256 | 1.511e-06 | PASS |
| equity.snowball.quad.cubic | low_vol | pv | 101.737 | 0.00392 | 101.737 | 0.000277 | 0.008108 | 4.986e-05 | PASS |
| equity.snowball.quad.cubic | low_vol | delta | 0.187698 | 0.00449 | 0.187684 | -1.399e-05 | 0.008994 | 3.458e-07 | PASS |
| equity.snowball.quad.cubic | low_vol | gamma | -0.124929 | 0.00785 | -0.137361 | -0.01243 | 0.02813 | 4.949e-06 | PASS |
| equity.snowball.quad.cubic | near_expiry | pv | 103.261 | 0.00783 | 103.263 | 0.001767 | 0.01743 | 9.962e-06 | PASS |
| equity.snowball.quad.cubic | near_expiry | delta | 0.120079 | 0.005 | 0.114964 | -0.005116 | 0.01511 | 2.08e-06 | PASS |
| equity.snowball.quad.cubic | near_expiry | gamma | -0.10491 | 0.0177 | -0.111685 | -0.006775 | 0.04219 | 1.395e-07 | PASS |
| equity.snowball.quad.cubic | discrete_ki | pv | 96.909 | 0.00376 | 96.9064 | -0.002613 | 0.01013 | 1.597e-05 | PASS |
| equity.snowball.quad.cubic | discrete_ki | delta | 0.600136 | 0.00551 | 0.596073 | -0.004063 | 0.01508 | 3.006e-06 | PASS |
| equity.snowball.quad.cubic | discrete_ki | gamma | -0.031217 | 0.0102 | -0.0492699 | -0.01805 | 0.03851 | 4.585e-07 | PASS |
| equity.snowball.quad.cubic | european_ki | pv | 98.5502 | 0.0032 | 98.5447 | -0.005465 | 0.01186 | 1.654e-06 | PASS |
| equity.snowball.quad.cubic | european_ki | delta | 0.401999 | 0.00596 | 0.401191 | -0.0008083 | 0.01272 | 4.238e-07 | PASS |
| equity.snowball.quad.cubic | european_ki | gamma | -0.039412 | 0.0111 | -0.0424476 | -0.003036 | 0.02525 | 8.063e-08 | PASS |
| equity.snowball.quad.cubic | stepdown_ko | pv | 97.1182 | 0.00272 | 97.1209 | 0.002714 | 0.008157 | 1.082e-05 | PASS |
| equity.snowball.quad.cubic | stepdown_ko | delta | 0.56238 | 0.00611 | 0.568739 | 0.006359 | 0.01858 | 8.152e-07 | PASS |
| equity.snowball.quad.cubic | stepdown_ko | gamma | -0.0469975 | 0.0102 | -0.0473934 | -0.0003959 | 0.02083 | 2.278e-05 | PASS |
| equity.snowball.quad.cubic | stepdown_near_last_ko | pv | 95.2078 | 0.00547 | 95.2083 | 0.0004287 | 0.01136 | 9.324e-06 | PASS |
| equity.snowball.quad.cubic | stepdown_near_last_ko | delta | 0.705585 | 0.00352 | 0.702752 | -0.002832 | 0.009882 | 3.443e-06 | PASS |
| equity.snowball.quad.cubic | stepdown_near_last_ko | gamma | -0.0608893 | 0.0158 | -0.0414881 | 0.0194 | 0.05103 | 1.027e-05 | PASS |
| equity.snowball.quad.cubic | parachute | pv | 98.5509 | 0.00387 | 98.5447 | -0.006256 | 0.014 | 0.0003377 | PASS |
| equity.snowball.quad.cubic | parachute | delta | 0.402179 | 0.00352 | 0.401194 | -0.0009852 | 0.008034 | 2.44e-05 | PASS |
| equity.snowball.quad.cubic | parachute | gamma | -0.0426591 | 0.00547 | -0.042447 | 0.0002121 | 0.01116 | 3.551e-06 | PASS |
| equity.snowball.quad.cubic | parachute_near_ki | pv | 88.8357 | 0.00532 | 88.8354 | -0.0003086 | 0.01094 | 6.908e-05 | PASS |
| equity.snowball.quad.cubic | parachute_near_ki | delta | 0.962974 | 0.00419 | 0.959887 | -0.003087 | 0.01146 | 7.556e-05 | PASS |
| equity.snowball.quad.cubic | parachute_near_ki | gamma | -0.0306684 | 0.00214 | -0.0322486 | -0.00158 | 0.005861 | 1.477e-06 | PASS |
| equity.snowball.quad.cubic | ki_stepdown | pv | 97.793 | 0.00526 | 97.7939 | 0.0008938 | 0.01142 | 3.903e-05 | PASS |
| equity.snowball.quad.cubic | ki_stepdown | delta | 0.518504 | 0.00638 | 0.516529 | -0.001975 | 0.01474 | 5.412e-06 | PASS |
| equity.snowball.quad.cubic | ki_stepdown | gamma | -0.0485229 | 0.00645 | -0.0542736 | -0.005751 | 0.01865 | 3.458e-07 | PASS |
| equity.snowball.quad.cubic | reverse | pv | 96.9637 | 0.0133 | 96.9653 | 0.0016 | 0.02826 | 0.0001315 | PASS |
| equity.snowball.quad.cubic | reverse | delta | -0.620071 | 0.00817 | -0.618202 | 0.001869 | 0.01821 | 1.648e-05 | PASS |
| equity.snowball.quad.cubic | reverse | gamma | -0.0223816 | 0.0106 | -0.0449678 | -0.02259 | 0.04379 | 4.351e-07 | PASS |
| equity.snowball.quad.cubic | airbag | pv | 98.9502 | 0.00749 | 98.9591 | 0.008884 | 0.02386 | 0.009287 | PASS |
| equity.snowball.quad.cubic | airbag | delta | 0.326244 | 0.00267 | 0.325171 | -0.001074 | 0.006421 | 0.001051 | PASS |
| equity.snowball.quad.cubic | airbag | gamma | -0.0215876 | 0.00556 | -0.0314684 | -0.009881 | 0.021 | 2.094e-05 | PASS |
| equity.snowball.quad.cubic | protection_partial | pv | 96.4653 | 0.00861 | 96.4645 | -0.0008066 | 0.01802 | 8.97e-06 | PASS |
| equity.snowball.quad.cubic | protection_partial | delta | 0.636258 | 0.00444 | 0.636389 | 0.0001317 | 0.009016 | 3.427e-06 | PASS |
| equity.snowball.quad.cubic | protection_partial | gamma | -0.034932 | 0.00665 | -0.0470527 | -0.01212 | 0.02543 | 8.87e-07 | PASS |
| equity.snowball.quad.cubic | protection_full | pv | 101.701 | 0.00533 | 101.703 | 0.002174 | 0.01283 | 1.586e-05 | PASS |
| equity.snowball.quad.cubic | protection_full | delta | -0.0145239 | 0.000962 | -0.0146393 | -0.0001154 | 0.002039 | 1.649e-06 | PASS |
| equity.snowball.quad.cubic | protection_full | gamma | -0.00949786 | 0.00421 | -0.0151954 | -0.005697 | 0.01412 | 3.695e-09 | PASS |
| equity.snowball.quad.cubic | participation | pv | 99.0814 | 0.00697 | 99.0821 | 0.000682 | 0.01463 | 7.216e-06 | PASS |
| equity.snowball.quad.cubic | participation | delta | 0.311175 | 0.00264 | 0.311182 | 7.543e-06 | 0.005281 | 2.69e-07 | PASS |
| equity.snowball.quad.cubic | participation | gamma | -0.0222669 | 0.00475 | -0.0311714 | -0.008905 | 0.01841 | 3.671e-07 | PASS |
| equity.snowball.quad.cubic | call_rebate | pv | 96.3056 | 0.0061 | 96.3003 | -0.005318 | 0.01751 | 2.811e-06 | PASS |
| equity.snowball.quad.cubic | call_rebate | delta | 0.64663 | 0.004 | 0.648477 | 0.001846 | 0.009846 | 2.422e-06 | PASS |
| equity.snowball.quad.cubic | call_rebate | gamma | -0.0418866 | 0.0046 | -0.0454081 | -0.003521 | 0.01273 | 7.424e-07 | PASS |
| equity.snowball.quad.cubic | disable_ko_after_ki | pv | 95.6655 | 0.0051 | 95.6679 | 0.002393 | 0.0126 | 1.253e-06 | PASS |
| equity.snowball.quad.cubic | disable_ko_after_ki | delta | 0.747742 | 0.00634 | 0.744701 | -0.003041 | 0.01572 | 2.108e-06 | PASS |
| equity.snowball.quad.cubic | disable_ko_after_ki | gamma | -0.0391323 | 0.0119 | -0.055088 | -0.01596 | 0.03984 | 1.04e-06 | PASS |
| equity.snowball.quad.cubic | disable_ko_after_ki_knocked_in | pv | 76.1557 | 1.02e-05 | 76.1557 | 2.417e-05 | 4.451e-05 | 0.0005746 | PASS |
| equity.snowball.quad.cubic | disable_ko_after_ki_knocked_in | delta | 0.798655 | 1.3e-07 | 0.798656 | 7.622e-07 | 1.023e-06 | 3.704e-05 | PASS |
| equity.snowball.quad.cubic | disable_ko_after_ki_knocked_in | gamma | -0.0143123 | 4.91e-08 | -0.0143124 | -7.195e-08 | 1.702e-07 | 6.543e-08 | PASS |
| equity.snowball.quad.cubic | coupon_at_expiry | pv | 95.0884 | 0.00863 | 95.088 | -0.0003493 | 0.0176 | 8.831e-06 | PASS |
| equity.snowball.quad.cubic | coupon_at_expiry | delta | 0.539489 | 0.00401 | 0.539524 | 3.505e-05 | 0.008059 | 2.679e-06 | PASS |
| equity.snowball.quad.cubic | coupon_at_expiry | gamma | -0.0345602 | 0.00577 | -0.0464661 | -0.01191 | 0.02345 | 6.159e-07 | PASS |
| equity.snowball.quad.cubic | not_annualized | pv | 104.568 | 0.00886 | 104.564 | -0.00348 | 0.0212 | 4.296e-05 | PASS |
| equity.snowball.quad.cubic | not_annualized | delta | 1.22899 | 0.00736 | 1.22964 | 0.0006458 | 0.01537 | 7.267e-07 | PASS |
| equity.snowball.quad.cubic | not_annualized | gamma | -0.0362235 | 0.0126 | -0.049982 | -0.01376 | 0.039 | 1.432e-06 | PASS |
| equity.snowball.quad.cubic | ko_rate_step | pv | 96.8561 | 0.00951 | 96.8549 | -0.001197 | 0.02023 | 4.919e-06 | PASS |
| equity.snowball.quad.cubic | ko_rate_step | delta | 0.60049 | 0.00427 | 0.601034 | 0.000544 | 0.009092 | 2.372e-06 | PASS |
| equity.snowball.quad.cubic | ko_rate_step | gamma | -0.0368043 | 0.00609 | -0.0486977 | -0.01189 | 0.02407 | 6.554e-07 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | ordinary | pv | 96.4619 | 0.00863 | 96.4611 | -0.0008101 | 0.01806 | 1.432e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | ordinary | delta | 0.636873 | 0.00447 | 0.637004 | 0.0001305 | 0.009061 | 2.187e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | ordinary | gamma | -0.0350358 | 0.00663 | -0.0471474 | -0.01211 | 0.02537 | 7.306e-07 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | near_ko | pv | 97.8973 | 0.00502 | 97.9015 | 0.004171 | 0.01421 | 2.001e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | near_ko | delta | 0.517695 | 0.0043 | 0.512894 | -0.004801 | 0.01341 | 7.195e-07 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | near_ko | gamma | -0.0394148 | 0.0128 | -0.0514911 | -0.01208 | 0.03763 | 4.412e-07 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | near_ki | pv | 84.2677 | 0.00342 | 84.2668 | -0.0009356 | 0.007777 | 0.0003739 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | near_ki | delta | 1.01836 | 0.00588 | 1.01647 | -0.001887 | 0.01364 | 1.46e-05 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | near_ki | gamma | -0.013149 | 0.0111 | -0.00967561 | 0.003473 | 0.0256 | 1.511e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | low_vol | pv | 101.737 | 0.00392 | 101.737 | 0.0002764 | 0.008107 | 4.929e-05 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | low_vol | delta | 0.187698 | 0.00449 | 0.187684 | -1.385e-05 | 0.008994 | 4.798e-07 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | low_vol | gamma | -0.124929 | 0.00785 | -0.137361 | -0.01243 | 0.02813 | 4.952e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | near_expiry | pv | 103.261 | 0.00783 | 103.263 | 0.001766 | 0.01743 | 6.89e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | near_expiry | delta | 0.120079 | 0.005 | 0.114964 | -0.005115 | 0.01511 | 1.376e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | near_expiry | gamma | -0.10491 | 0.0177 | -0.111685 | -0.006775 | 0.04219 | 2.089e-07 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | discrete_ki | pv | 96.909 | 0.00376 | 96.9064 | -0.002613 | 0.01013 | 1.597e-05 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | discrete_ki | delta | 0.600136 | 0.00551 | 0.596073 | -0.004063 | 0.01508 | 3.006e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | discrete_ki | gamma | -0.031217 | 0.0102 | -0.0492699 | -0.01805 | 0.03851 | 4.585e-07 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | european_ki | pv | 98.5502 | 0.0032 | 98.5447 | -0.005465 | 0.01186 | 1.654e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | european_ki | delta | 0.401999 | 0.00596 | 0.401191 | -0.0008083 | 0.01272 | 4.238e-07 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | european_ki | gamma | -0.039412 | 0.0111 | -0.0424476 | -0.003036 | 0.02525 | 8.063e-08 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | stepdown_ko | pv | 97.1182 | 0.00272 | 97.1209 | 0.002714 | 0.008157 | 1.172e-05 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | stepdown_ko | delta | 0.56238 | 0.00611 | 0.568739 | 0.006359 | 0.01858 | 5.423e-08 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | stepdown_ko | gamma | -0.0469975 | 0.0102 | -0.0473934 | -0.0003959 | 0.02083 | 2.265e-05 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | stepdown_near_last_ko | pv | 95.2078 | 0.00547 | 95.2083 | 0.0004287 | 0.01136 | 1.022e-05 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | stepdown_near_last_ko | delta | 0.705585 | 0.00352 | 0.702752 | -0.002832 | 0.009882 | 1.867e-05 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | stepdown_near_last_ko | gamma | -0.0608893 | 0.0158 | -0.0414881 | 0.0194 | 0.05103 | 4.158e-05 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | parachute | pv | 98.5509 | 0.00387 | 98.5447 | -0.006256 | 0.014 | 0.0003377 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | parachute | delta | 0.402179 | 0.00352 | 0.401194 | -0.0009852 | 0.008034 | 2.44e-05 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | parachute | gamma | -0.0426591 | 0.00547 | -0.042447 | 0.0002121 | 0.01116 | 3.551e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | parachute_near_ki | pv | 88.8357 | 0.00532 | 88.8354 | -0.0003086 | 0.01094 | 6.908e-05 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | parachute_near_ki | delta | 0.962974 | 0.00419 | 0.959887 | -0.003087 | 0.01146 | 7.556e-05 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | parachute_near_ki | gamma | -0.0306684 | 0.00214 | -0.0322486 | -0.00158 | 0.005861 | 1.477e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | ki_stepdown | pv | 97.793 | 0.00526 | 97.7939 | 0.0008938 | 0.01142 | 3.903e-05 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | ki_stepdown | delta | 0.518504 | 0.00638 | 0.516529 | -0.001975 | 0.01474 | 5.412e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | ki_stepdown | gamma | -0.0485229 | 0.00645 | -0.0542736 | -0.005751 | 0.01865 | 3.458e-07 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | reverse | pv | 96.9637 | 0.0133 | 96.9653 | 0.001582 | 0.02824 | 5.692e-05 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | reverse | delta | -0.620071 | 0.00817 | -0.618204 | 0.001867 | 0.0182 | 9.253e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | reverse | gamma | -0.0223816 | 0.0106 | -0.0449678 | -0.02259 | 0.04379 | 8.937e-07 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | airbag | pv | 98.9502 | 0.00749 | 98.9591 | 0.008884 | 0.02386 | 0.009287 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | airbag | delta | 0.326244 | 0.00267 | 0.325171 | -0.001074 | 0.006421 | 0.001051 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | airbag | gamma | -0.0215876 | 0.00556 | -0.0314684 | -0.009881 | 0.021 | 2.094e-05 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | protection_partial | pv | 96.4653 | 0.00861 | 96.4645 | -0.0008066 | 0.01802 | 8.97e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | protection_partial | delta | 0.636258 | 0.00444 | 0.636389 | 0.0001317 | 0.009016 | 3.427e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | protection_partial | gamma | -0.034932 | 0.00665 | -0.0470527 | -0.01212 | 0.02543 | 8.87e-07 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | protection_full | pv | 101.701 | 0.00533 | 101.703 | 0.002174 | 0.01283 | 1.586e-05 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | protection_full | delta | -0.0145239 | 0.000962 | -0.0146393 | -0.0001154 | 0.002039 | 1.649e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | protection_full | gamma | -0.00949786 | 0.00421 | -0.0151954 | -0.005697 | 0.01412 | 3.695e-09 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | participation | pv | 99.0814 | 0.00697 | 99.0821 | 0.000682 | 0.01463 | 7.216e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | participation | delta | 0.311175 | 0.00264 | 0.311182 | 7.543e-06 | 0.005281 | 2.69e-07 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | participation | gamma | -0.0222669 | 0.00475 | -0.0311714 | -0.008905 | 0.01841 | 3.671e-07 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | call_rebate | pv | 96.3056 | 0.0061 | 96.3003 | -0.005318 | 0.01751 | 2.811e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | call_rebate | delta | 0.64663 | 0.004 | 0.648477 | 0.001846 | 0.009846 | 2.422e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | call_rebate | gamma | -0.0418866 | 0.0046 | -0.0454081 | -0.003521 | 0.01273 | 7.424e-07 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | disable_ko_after_ki | pv | 95.6655 | 0.0051 | 95.6679 | 0.002393 | 0.0126 | 1.253e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | disable_ko_after_ki | delta | 0.747742 | 0.00634 | 0.744701 | -0.003041 | 0.01572 | 2.108e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | disable_ko_after_ki | gamma | -0.0391323 | 0.0119 | -0.055088 | -0.01596 | 0.03984 | 1.04e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | disable_ko_after_ki_knocked_in | pv | 76.1557 | 1.02e-05 | 76.1557 | 2.417e-05 | 4.451e-05 | 0.0005746 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | disable_ko_after_ki_knocked_in | delta | 0.798655 | 1.3e-07 | 0.798656 | 7.622e-07 | 1.023e-06 | 3.704e-05 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | disable_ko_after_ki_knocked_in | gamma | -0.0143123 | 4.91e-08 | -0.0143124 | -7.195e-08 | 1.702e-07 | 6.543e-08 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | coupon_at_expiry | pv | 95.0884 | 0.00863 | 95.088 | -0.0003493 | 0.0176 | 8.831e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | coupon_at_expiry | delta | 0.539489 | 0.00401 | 0.539524 | 3.505e-05 | 0.008059 | 2.679e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | coupon_at_expiry | gamma | -0.0345602 | 0.00577 | -0.0464661 | -0.01191 | 0.02345 | 6.159e-07 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | not_annualized | pv | 104.568 | 0.00886 | 104.564 | -0.00348 | 0.0212 | 4.296e-05 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | not_annualized | delta | 1.22899 | 0.00736 | 1.22964 | 0.0006458 | 0.01537 | 7.267e-07 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | not_annualized | gamma | -0.0362235 | 0.0126 | -0.049982 | -0.01376 | 0.039 | 1.432e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | ko_rate_step | pv | 96.8561 | 0.00951 | 96.8549 | -0.001197 | 0.02023 | 4.919e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | ko_rate_step | delta | 0.60049 | 0.00427 | 0.601034 | 0.000544 | 0.009092 | 2.372e-06 | PASS |
| equity.snowball.quad.cubic.stretch_0.02 | ko_rate_step | gamma | -0.0368043 | 0.00609 | -0.0486977 | -0.01189 | 0.02407 | 6.554e-07 | PASS |

## Aggregate bias

| candidate | quantity | cells | mean bias (c) | SE (c) | passed |
|---|---|---|---|---|---|
| equity.snowball.pde | pv | 23 | -0.0005573 | 0.00138 | yes |
| equity.snowball.pde | delta | 23 | -0.0007804 | 0.00102 | yes |
| equity.snowball.pde | gamma | 23 | -0.007403 | 0.00194 | yes |
| equity.snowball.quad | pv | 23 | -8.245e-05 | 0.00138 | yes |
| equity.snowball.quad | delta | 23 | -0.0007818 | 0.00102 | yes |
| equity.snowball.quad | gamma | 23 | -0.007232 | 0.00194 | yes |
| equity.snowball.quad.stretch_0.02 | pv | 23 | -9.899e-05 | 0.00138 | yes |
| equity.snowball.quad.stretch_0.02 | delta | 23 | -0.0007768 | 0.00102 | yes |
| equity.snowball.quad.stretch_0.02 | gamma | 23 | -0.007196 | 0.00194 | yes |
| equity.snowball.quad.cubic | pv | 23 | -6.655e-05 | 0.00138 | yes |
| equity.snowball.quad.cubic | delta | 23 | -0.0007925 | 0.00102 | yes |
| equity.snowball.quad.cubic | gamma | 23 | -0.007189 | 0.00194 | yes |
| equity.snowball.quad.cubic.stretch_0.02 | pv | 23 | -6.739e-05 | 0.00138 | yes |
| equity.snowball.quad.cubic.stretch_0.02 | delta | 23 | -0.0007926 | 0.00102 | yes |
| equity.snowball.quad.cubic.stretch_0.02 | gamma | 23 | -0.007189 | 0.00194 | yes |
