# Certification report: ko-reset-flat-bsm

Evidence digest: `696432996ae96417faaaeafc688f0ca0565814db65ee08ba0c573f4c922a8e1f`

Machine: `arm64` / macOS-27.2.1-arm64-arm-64bit - Python 3.11.8, NumPy 2.4.6, quantark `89b9669cae83cb408956bd3275a61720ec3417dc`

## Amendment

| field | value |
|---|---|
| parent | docs/modelvalidation/certificates/ko-reset-flat-bsm/2026-12-13/certificate.json |
| parent digest | `e9eeab74daede0ae3564039cabc87e61c19d3febab8e1733ce2bbbacb9004a0a` |
| reason | QUAD V1 cubic spot readout: QuadParams.readout now defaults to 'cubic' (a four-node Lagrange row at log spot, kept on the alive side of a continuous knock-in; the forward adjoint shares it). Two new candidate arms certify it (equity.ko_reset_snowball.quad.cubic and equity.ko_reset_snowball.quad.cubic.stretch_0.02). The existing QUAD arms keep readout legacy_linear explicitly through the builder and are re-run against the carried benchmark to prove they reproduce. |
| re-priced | 168 cell(s) |
| carried forward | 42 cell(s) |

## Decisions

| candidate | decision |
|---|---|
| equity.ko_reset_snowball.pde | ADMITTED |
| equity.ko_reset_snowball.quad | ADMITTED |
| equity.ko_reset_snowball.quad.cubic | ADMITTED |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | ADMITTED |
| equity.ko_reset_snowball.quad.stretch_0.02 | ADMITTED |

Bounds: cell 0.5 c, mean signed bias 0.1 c, standard-error budget 0.25 x cell, interval k 2.

## Engine configuration

Resolved rather than named: a profile such as `standard` is an indirection whose meaning can change between releases. These are the requested settings.

| engine | setting | value |
|---|---|---|
| equity.ko_reset_snowball.pde | accuracy | standard |
| equity.ko_reset_snowball.pde | engine | KOResetSnowballPDESolver |
| equity.ko_reset_snowball.pde | greeks | risk-module bump: central difference at S(1 +- spot_bump) on the frozen base layout |
| equity.ko_reset_snowball.pde | grid.bounds | (None, None) |
| equity.ko_reset_snowball.pde | grid.day_count | 252 |
| equity.ko_reset_snowball.pde | grid.discrete_monitoring_damping | ['half_step', 1, 1] |
| equity.ko_reset_snowball.pde | grid.eps_crit | 0.003 |
| equity.ko_reset_snowball.pde | grid.event_damping_steps | 2 |
| equity.ko_reset_snowball.pde | grid.max_points | 2000 |
| equity.ko_reset_snowball.pde | grid.max_steps | 12000 |
| equity.ko_reset_snowball.pde | grid.num_std | 4 |
| equity.ko_reset_snowball.pde | grid.points | 400 |
| equity.ko_reset_snowball.pde | grid.steps_per_day | 4 |
| equity.ko_reset_snowball.pde | grid.terminal_damping_steps | 1 |
| equity.ko_reset_snowball.quad | engine | KOResetSnowballQuadEngine |
| equity.ko_reset_snowball.quad | grid.align_cell_stretch | -- |
| equity.ko_reset_snowball.quad | grid.align_priority | auto |
| equity.ko_reset_snowball.quad | grid.barrier_reach_stddevs | -- |
| equity.ko_reset_snowball.quad | grid.bgk_min_ki_observations | 100 |
| equity.ko_reset_snowball.quad | grid.bus_days_in_year | 252 |
| equity.ko_reset_snowball.quad | grid.continuous_steps_per_year | 0 |
| equity.ko_reset_snowball.quad | grid.continuous_term_structure | piecewise_constant |
| equity.ko_reset_snowball.quad | grid.event_projection | cell_average |
| equity.ko_reset_snowball.quad | grid.event_smoothing_cells | 1 |
| equity.ko_reset_snowball.quad | grid.event_smoothing_kernel | cosine |
| equity.ko_reset_snowball.quad | grid.event_smoothing_log_width | 0.002 |
| equity.ko_reset_snowball.quad | grid.event_smoothing_mode | fixed |
| equity.ko_reset_snowball.quad | grid.fft_filter_alpha | 12 |
| equity.ko_reset_snowball.quad | grid.fft_filter_power | 8 |
| equity.ko_reset_snowball.quad | grid.fft_padding_factor | 2 |
| equity.ko_reset_snowball.quad | grid.filter_unreachable_barriers | True |
| equity.ko_reset_snowball.quad | grid.grid_points | 1001 |
| equity.ko_reset_snowball.quad | grid.integration_rule | trapezoid |
| equity.ko_reset_snowball.quad | grid.ki_monitoring_mode | exact_discrete |
| equity.ko_reset_snowball.quad | grid.max_adaptive_grid_points | 5001 |
| equity.ko_reset_snowball.quad | grid.min_diffusion_stddev_cells | 2.5 |
| equity.ko_reset_snowball.quad | grid.num_std_devs | 10 |
| equity.ko_reset_snowball.quad | grid.readout | legacy_linear |
| equity.ko_reset_snowball.quad | grid.stability_preset | -- |
| equity.ko_reset_snowball.quad | grid_points | 1001 |
| equity.ko_reset_snowball.quad.stretch_0.02 | align_cell_stretch | 0.02 |
| equity.ko_reset_snowball.quad.stretch_0.02 | engine | KOResetSnowballQuadEngine |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.align_cell_stretch | 0.02 |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.align_priority | auto |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.barrier_reach_stddevs | -- |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.bgk_min_ki_observations | 100 |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.bus_days_in_year | 252 |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.continuous_steps_per_year | 0 |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.continuous_term_structure | piecewise_constant |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.event_projection | cell_average |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.event_smoothing_cells | 1 |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.event_smoothing_kernel | cosine |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.event_smoothing_log_width | 0.002 |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.event_smoothing_mode | fixed |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.fft_filter_alpha | 12 |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.fft_filter_power | 8 |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.fft_padding_factor | 2 |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.filter_unreachable_barriers | True |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.grid_points | 1001 |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.integration_rule | trapezoid |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.ki_monitoring_mode | exact_discrete |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.max_adaptive_grid_points | 5001 |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.min_diffusion_stddev_cells | 2.5 |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.num_std_devs | 10 |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.readout | legacy_linear |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid.stability_preset | -- |
| equity.ko_reset_snowball.quad.stretch_0.02 | grid_points | 1001 |
| equity.ko_reset_snowball.quad.cubic | engine | KOResetSnowballQuadEngine |
| equity.ko_reset_snowball.quad.cubic | grid.align_cell_stretch | -- |
| equity.ko_reset_snowball.quad.cubic | grid.align_priority | auto |
| equity.ko_reset_snowball.quad.cubic | grid.barrier_reach_stddevs | -- |
| equity.ko_reset_snowball.quad.cubic | grid.bgk_min_ki_observations | 100 |
| equity.ko_reset_snowball.quad.cubic | grid.bus_days_in_year | 252 |
| equity.ko_reset_snowball.quad.cubic | grid.continuous_steps_per_year | 0 |
| equity.ko_reset_snowball.quad.cubic | grid.continuous_term_structure | piecewise_constant |
| equity.ko_reset_snowball.quad.cubic | grid.event_projection | cell_average |
| equity.ko_reset_snowball.quad.cubic | grid.event_smoothing_cells | 1 |
| equity.ko_reset_snowball.quad.cubic | grid.event_smoothing_kernel | cosine |
| equity.ko_reset_snowball.quad.cubic | grid.event_smoothing_log_width | 0.002 |
| equity.ko_reset_snowball.quad.cubic | grid.event_smoothing_mode | fixed |
| equity.ko_reset_snowball.quad.cubic | grid.fft_filter_alpha | 12 |
| equity.ko_reset_snowball.quad.cubic | grid.fft_filter_power | 8 |
| equity.ko_reset_snowball.quad.cubic | grid.fft_padding_factor | 2 |
| equity.ko_reset_snowball.quad.cubic | grid.filter_unreachable_barriers | True |
| equity.ko_reset_snowball.quad.cubic | grid.grid_points | 1001 |
| equity.ko_reset_snowball.quad.cubic | grid.integration_rule | trapezoid |
| equity.ko_reset_snowball.quad.cubic | grid.ki_monitoring_mode | exact_discrete |
| equity.ko_reset_snowball.quad.cubic | grid.max_adaptive_grid_points | 5001 |
| equity.ko_reset_snowball.quad.cubic | grid.min_diffusion_stddev_cells | 2.5 |
| equity.ko_reset_snowball.quad.cubic | grid.num_std_devs | 10 |
| equity.ko_reset_snowball.quad.cubic | grid.readout | cubic |
| equity.ko_reset_snowball.quad.cubic | grid.stability_preset | -- |
| equity.ko_reset_snowball.quad.cubic | grid_points | 1001 |
| equity.ko_reset_snowball.quad.cubic | readout | cubic |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | align_cell_stretch | 0.02 |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | engine | KOResetSnowballQuadEngine |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.align_cell_stretch | 0.02 |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.align_priority | auto |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.barrier_reach_stddevs | -- |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.bgk_min_ki_observations | 100 |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.bus_days_in_year | 252 |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.continuous_steps_per_year | 0 |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.continuous_term_structure | piecewise_constant |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.event_projection | cell_average |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.event_smoothing_cells | 1 |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.event_smoothing_kernel | cosine |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.event_smoothing_log_width | 0.002 |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.event_smoothing_mode | fixed |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.fft_filter_alpha | 12 |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.fft_filter_power | 8 |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.fft_padding_factor | 2 |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.filter_unreachable_barriers | True |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.grid_points | 1001 |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.integration_rule | trapezoid |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.ki_monitoring_mode | exact_discrete |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.max_adaptive_grid_points | 5001 |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.min_diffusion_stddev_cells | 2.5 |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.num_std_devs | 10 |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.readout | cubic |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid.stability_preset | -- |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | grid_points | 1001 |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | readout | cubic |
| (benchmark) | engine | SnowballMCEngine |
| (benchmark) | greeks | paired central difference (common random numbers) |
| (benchmark) | method | randomized_quasi |
| (benchmark) | paths_per_batch | 65536 |

## Benchmark sampling

| case | batches | stopped because | standard errors (raw) |
|---|---|---|---|
| below_ki | 4 | se_budget_met | delta: 0.00477, gamma: 0.0123, pv: 0.0119 |
| disable_ko_after_ki | 4 | se_budget_met | delta: 0.00814, gamma: 0.0233, pv: 0.0101 |
| discrete_ki | 4 | se_budget_met | delta: 0.00409, gamma: 0.00883, pv: 0.00999 |
| european_ki | 4 | se_budget_met | delta: 0.00303, gamma: 0.0201, pv: 0.00975 |
| ki_stepdown | 4 | se_budget_met | delta: 0.00362, gamma: 0.0264, pv: 0.0132 |
| low_vol | 4 | se_budget_met | delta: 0.00292, gamma: 0.0118, pv: 0.0116 |
| near_expiry | 4 | se_budget_met | delta: 0.00117, gamma: 0.00329, pv: 0.00505 |
| near_ki | 4 | se_budget_met | delta: 0.00536, gamma: 0.0268, pv: 0.00618 |
| near_pre_ko | 4 | se_budget_met | delta: 0.00233, gamma: 0.0126, pv: 0.0132 |
| ordinary | 4 | se_budget_met | delta: 0.00868, gamma: 0.0297, pv: 0.011 |
| parachute | 4 | se_budget_met | delta: 0.0047, gamma: 0.0274, pv: 0.00947 |
| parachute_near_ki | 4 | se_budget_met | delta: 0.00552, gamma: 0.0271, pv: 0.00666 |
| stepdown | 4 | se_budget_met | delta: 0.00639, gamma: 0.0153, pv: 0.0175 |
| stepdown_near_last_pre_ko | 4 | se_budget_met | delta: 0.00784, gamma: 0.00291, pv: 0.0104 |

Sampling policy: 65536 paths/batch, 4-32 batches, seed 20260818, bump 0.01.

## Cells

| candidate | case | quantity | reference | SE | candidate | err (c) | interval (c) | envelope (c) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| equity.ko_reset_snowball.pde | ordinary | pv | 96.6613 | 0.011 | 96.6713 | 0.009971 | 0.032 | 0.0001484 | PASS |
| equity.ko_reset_snowball.pde | ordinary | delta | 0.621389 | 0.00868 | 0.612482 | -0.008907 | 0.02627 | 0.000115 | PASS |
| equity.ko_reset_snowball.pde | ordinary | gamma | -0.0416238 | 0.0297 | -0.0467257 | -0.005102 | 0.0645 | 0.000489 | PASS |
| equity.ko_reset_snowball.pde | near_pre_ko | pv | 98.0475 | 0.0132 | 98.0531 | 0.005594 | 0.03203 | 0.0003497 | PASS |
| equity.ko_reset_snowball.pde | near_pre_ko | delta | 0.487059 | 0.00233 | 0.490964 | 0.003905 | 0.008574 | 2.599e-05 | PASS |
| equity.ko_reset_snowball.pde | near_pre_ko | gamma | -0.034448 | 0.0126 | -0.0501124 | -0.01566 | 0.04083 | 9.198e-05 | PASS |
| equity.ko_reset_snowball.pde | near_ki | pv | 79.0154 | 0.00618 | 79.0253 | 0.009866 | 0.02222 | 0.0008447 | PASS |
| equity.ko_reset_snowball.pde | near_ki | delta | 1.06603 | 0.00536 | 1.05899 | -0.007042 | 0.01775 | 0.0001377 | PASS |
| equity.ko_reset_snowball.pde | near_ki | gamma | -0.0382894 | 0.0268 | -0.0373246 | 0.0009649 | 0.05461 | 0.0002199 | PASS |
| equity.ko_reset_snowball.pde | below_ki | pv | 74.0373 | 0.0119 | 74.0367 | -0.0006474 | 0.02455 | 0.001612 | PASS |
| equity.ko_reset_snowball.pde | below_ki | delta | 1.10845 | 0.00477 | 1.10633 | -0.002115 | 0.01165 | 6.057e-05 | PASS |
| equity.ko_reset_snowball.pde | below_ki | gamma | -0.0131948 | 0.0123 | 0.0057901 | 0.01898 | 0.04362 | 0.0005099 | PASS |
| equity.ko_reset_snowball.pde | low_vol | pv | 100.165 | 0.0116 | 100.162 | -0.00313 | 0.02635 | 0.0003593 | PASS |
| equity.ko_reset_snowball.pde | low_vol | delta | 0.359471 | 0.00292 | 0.369457 | 0.009986 | 0.01583 | 0.0001197 | PASS |
| equity.ko_reset_snowball.pde | low_vol | gamma | -0.0863362 | 0.0118 | -0.0940396 | -0.007703 | 0.03132 | 0.001939 | PASS |
| equity.ko_reset_snowball.pde | near_expiry | pv | 99.5678 | 0.00505 | 99.5694 | 0.001597 | 0.01171 | 0.000203 | PASS |
| equity.ko_reset_snowball.pde | near_expiry | delta | 0.284584 | 0.00117 | 0.28562 | 0.001035 | 0.003371 | 9.317e-05 | PASS |
| equity.ko_reset_snowball.pde | near_expiry | gamma | -0.0472864 | 0.00329 | -0.0434366 | 0.00385 | 0.01043 | 0.0012 | PASS |
| equity.ko_reset_snowball.pde | discrete_ki | pv | 96.7295 | 0.00999 | 96.7307 | 0.001171 | 0.02116 | 8.904e-06 | PASS |
| equity.ko_reset_snowball.pde | discrete_ki | delta | 0.612278 | 0.00409 | 0.606895 | -0.005383 | 0.01356 | 0.0001264 | PASS |
| equity.ko_reset_snowball.pde | discrete_ki | gamma | -0.0366268 | 0.00883 | -0.046956 | -0.01033 | 0.028 | 0.0004929 | PASS |
| equity.ko_reset_snowball.pde | european_ki | pv | 97.6357 | 0.00975 | 97.6496 | 0.01383 | 0.03333 | 7.667e-05 | PASS |
| equity.ko_reset_snowball.pde | european_ki | delta | 0.503157 | 0.00303 | 0.497946 | -0.005211 | 0.01127 | 0.000115 | PASS |
| equity.ko_reset_snowball.pde | european_ki | gamma | -0.040584 | 0.0201 | -0.0432854 | -0.002701 | 0.04281 | 0.0004585 | PASS |
| equity.ko_reset_snowball.pde | stepdown | pv | 98.2196 | 0.0175 | 98.2099 | -0.00971 | 0.04471 | 0.0009007 | PASS |
| equity.ko_reset_snowball.pde | stepdown | delta | 0.44371 | 0.00639 | 0.440624 | -0.003086 | 0.01587 | 0.0002065 | PASS |
| equity.ko_reset_snowball.pde | stepdown | gamma | -0.0722007 | 0.0153 | -0.0438368 | 0.02836 | 0.05889 | 0.0003409 | PASS |
| equity.ko_reset_snowball.pde | stepdown_near_last_pre_ko | pv | 96.7042 | 0.0104 | 96.6924 | -0.01173 | 0.03244 | 0.0003817 | PASS |
| equity.ko_reset_snowball.pde | stepdown_near_last_pre_ko | delta | 0.574327 | 0.00784 | 0.570455 | -0.003873 | 0.01955 | 0.0002105 | PASS |
| equity.ko_reset_snowball.pde | stepdown_near_last_pre_ko | gamma | -0.058302 | 0.00291 | -0.042443 | 0.01586 | 0.02169 | 0.000376 | PASS |
| equity.ko_reset_snowball.pde | parachute | pv | 97.4197 | 0.00947 | 97.4329 | 0.01316 | 0.03211 | 8.473e-05 | PASS |
| equity.ko_reset_snowball.pde | parachute | delta | 0.550792 | 0.0047 | 0.54317 | -0.007622 | 0.01703 | 0.0001018 | PASS |
| equity.ko_reset_snowball.pde | parachute | gamma | -0.043298 | 0.0274 | -0.0505013 | -0.007203 | 0.06205 | 0.0005397 | PASS |
| equity.ko_reset_snowball.pde | parachute_near_ki | pv | 79.0793 | 0.00666 | 79.0904 | 0.01108 | 0.0244 | 0.0008673 | PASS |
| equity.ko_reset_snowball.pde | parachute_near_ki | delta | 1.17078 | 0.00552 | 1.16418 | -0.006603 | 0.01765 | 0.0001021 | PASS |
| equity.ko_reset_snowball.pde | parachute_near_ki | gamma | 0.0247501 | 0.0271 | 0.0230707 | -0.001679 | 0.05593 | 0.0002386 | PASS |
| equity.ko_reset_snowball.pde | ki_stepdown | pv | 97.7019 | 0.0132 | 97.7119 | 0.009944 | 0.03627 | 0.002712 | PASS |
| equity.ko_reset_snowball.pde | ki_stepdown | delta | 0.505667 | 0.00362 | 0.505559 | -0.0001087 | 0.007344 | 8.088e-05 | PASS |
| equity.ko_reset_snowball.pde | ki_stepdown | gamma | -0.0474391 | 0.0264 | -0.047807 | -0.0003679 | 0.05317 | 0.0005039 | PASS |
| equity.ko_reset_snowball.pde | disable_ko_after_ki | pv | 95.3788 | 0.0101 | 95.3751 | -0.00371 | 0.02391 | 0.0005459 | PASS |
| equity.ko_reset_snowball.pde | disable_ko_after_ki | delta | 0.786006 | 0.00814 | 0.7813 | -0.004705 | 0.02098 | 9.975e-05 | PASS |
| equity.ko_reset_snowball.pde | disable_ko_after_ki | gamma | -0.0704925 | 0.0233 | -0.0573464 | 0.01315 | 0.05971 | 0.0006006 | PASS |
| equity.ko_reset_snowball.quad | ordinary | pv | 96.6613 | 0.011 | 96.6714 | 0.01011 | 0.03213 | 0.0001705 | PASS |
| equity.ko_reset_snowball.quad | ordinary | delta | 0.621389 | 0.00868 | 0.612468 | -0.008921 | 0.02628 | 7.704e-06 | PASS |
| equity.ko_reset_snowball.quad | ordinary | gamma | -0.0416238 | 0.0297 | -0.0465097 | -0.004886 | 0.06428 | 3.054e-06 | PASS |
| equity.ko_reset_snowball.quad | near_pre_ko | pv | 98.0475 | 0.0132 | 98.0532 | 0.005677 | 0.03212 | 0.000143 | PASS |
| equity.ko_reset_snowball.quad | near_pre_ko | delta | 0.487059 | 0.00233 | 0.490971 | 0.003913 | 0.008582 | 1.339e-05 | PASS |
| equity.ko_reset_snowball.quad | near_pre_ko | gamma | -0.034448 | 0.0126 | -0.0500775 | -0.01563 | 0.04079 | 1.435e-06 | PASS |
| equity.ko_reset_snowball.quad | near_ki | pv | 79.0154 | 0.00618 | 79.0255 | 0.01007 | 0.02242 | 0.0002282 | PASS |
| equity.ko_reset_snowball.quad | near_ki | delta | 1.06603 | 0.00536 | 1.059 | -0.007035 | 0.01775 | 6.315e-05 | PASS |
| equity.ko_reset_snowball.quad | near_ki | gamma | -0.0382894 | 0.0268 | -0.0373685 | 0.0009209 | 0.05456 | 2.081e-05 | PASS |
| equity.ko_reset_snowball.quad | below_ki | pv | 74.0373 | 0.0119 | 74.0369 | -0.0003739 | 0.02427 | 9.851e-05 | PASS |
| equity.ko_reset_snowball.quad | below_ki | delta | 1.10845 | 0.00477 | 1.10634 | -0.002108 | 0.01164 | 1.562e-05 | PASS |
| equity.ko_reset_snowball.quad | below_ki | gamma | -0.0131948 | 0.0123 | 0.0054455 | 0.01864 | 0.04328 | 3.639e-06 | PASS |
| equity.ko_reset_snowball.quad | low_vol | pv | 100.165 | 0.0116 | 100.163 | -0.002063 | 0.02529 | 1.448e-05 | PASS |
| equity.ko_reset_snowball.quad | low_vol | delta | 0.359471 | 0.00292 | 0.36917 | 0.009699 | 0.01555 | 2.202e-05 | PASS |
| equity.ko_reset_snowball.quad | low_vol | gamma | -0.0863362 | 0.0118 | -0.0951011 | -0.008765 | 0.03238 | 6.153e-06 | PASS |
| equity.ko_reset_snowball.quad | near_expiry | pv | 99.5678 | 0.00505 | 99.5698 | 0.002051 | 0.01216 | 0.0004504 | PASS |
| equity.ko_reset_snowball.quad | near_expiry | delta | 0.284584 | 0.00117 | 0.285781 | 0.001197 | 0.003533 | 0.0001605 | PASS |
| equity.ko_reset_snowball.quad | near_expiry | gamma | -0.0472864 | 0.00329 | -0.0448161 | 0.00247 | 0.009051 | 0.000654 | PASS |
| equity.ko_reset_snowball.quad | discrete_ki | pv | 96.7295 | 0.00999 | 96.7303 | 0.0008031 | 0.02079 | 0 | PASS |
| equity.ko_reset_snowball.quad | discrete_ki | delta | 0.612278 | 0.00409 | 0.60686 | -0.005419 | 0.01359 | 0 | PASS |
| equity.ko_reset_snowball.quad | discrete_ki | gamma | -0.0366268 | 0.00883 | -0.0467372 | -0.01011 | 0.02778 | 0 | PASS |
| equity.ko_reset_snowball.quad | european_ki | pv | 97.6357 | 0.00975 | 97.6498 | 0.014 | 0.03351 | 0.0001692 | PASS |
| equity.ko_reset_snowball.quad | european_ki | delta | 0.503157 | 0.00303 | 0.497936 | -0.005222 | 0.01128 | 9.084e-06 | PASS |
| equity.ko_reset_snowball.quad | european_ki | gamma | -0.040584 | 0.0201 | -0.0430797 | -0.002496 | 0.04261 | 2.599e-06 | PASS |
| equity.ko_reset_snowball.quad | stepdown | pv | 98.2196 | 0.0175 | 98.21 | -0.009574 | 0.04457 | 5.184e-06 | PASS |
| equity.ko_reset_snowball.quad | stepdown | delta | 0.44371 | 0.00639 | 0.440593 | -0.003116 | 0.0159 | 5.614e-06 | PASS |
| equity.ko_reset_snowball.quad | stepdown | gamma | -0.0722007 | 0.0153 | -0.0435008 | 0.0287 | 0.05923 | 0.000173 | PASS |
| equity.ko_reset_snowball.quad | stepdown_near_last_pre_ko | pv | 96.7042 | 0.0104 | 96.6927 | -0.0115 | 0.0322 | 3.452e-05 | PASS |
| equity.ko_reset_snowball.quad | stepdown_near_last_pre_ko | delta | 0.574327 | 0.00784 | 0.570371 | -0.003957 | 0.01963 | 1.861e-05 | PASS |
| equity.ko_reset_snowball.quad | stepdown_near_last_pre_ko | gamma | -0.058302 | 0.00291 | -0.0425298 | 0.01577 | 0.0216 | 3.894e-05 | PASS |
| equity.ko_reset_snowball.quad | parachute | pv | 97.4197 | 0.00947 | 97.4327 | 0.01302 | 0.03196 | 0.0003901 | PASS |
| equity.ko_reset_snowball.quad | parachute | delta | 0.550792 | 0.0047 | 0.543183 | -0.00761 | 0.01702 | 4.366e-05 | PASS |
| equity.ko_reset_snowball.quad | parachute | gamma | -0.043298 | 0.0274 | -0.0502574 | -0.006959 | 0.06181 | 1.188e-07 | PASS |
| equity.ko_reset_snowball.quad | parachute_near_ki | pv | 79.0793 | 0.00666 | 79.0906 | 0.01131 | 0.02464 | 0.0005076 | PASS |
| equity.ko_reset_snowball.quad | parachute_near_ki | delta | 1.17078 | 0.00552 | 1.16425 | -0.006539 | 0.01759 | 0.0005145 | PASS |
| equity.ko_reset_snowball.quad | parachute_near_ki | gamma | 0.0247501 | 0.0271 | 0.0230742 | -0.001676 | 0.05592 | 0.0002801 | PASS |
| equity.ko_reset_snowball.quad | ki_stepdown | pv | 97.7019 | 0.0132 | 97.7123 | 0.01034 | 0.03667 | 0.0001085 | PASS |
| equity.ko_reset_snowball.quad | ki_stepdown | delta | 0.505667 | 0.00362 | 0.505496 | -0.0001714 | 0.007407 | 3.361e-06 | PASS |
| equity.ko_reset_snowball.quad | ki_stepdown | gamma | -0.0474391 | 0.0264 | -0.047918 | -0.0004789 | 0.05328 | 2.292e-06 | PASS |
| equity.ko_reset_snowball.quad | disable_ko_after_ki | pv | 95.3788 | 0.0101 | 95.3753 | -0.003523 | 0.02372 | 0.0002357 | PASS |
| equity.ko_reset_snowball.quad | disable_ko_after_ki | delta | 0.786006 | 0.00814 | 0.781282 | -0.004724 | 0.02099 | 5.422e-05 | PASS |
| equity.ko_reset_snowball.quad | disable_ko_after_ki | gamma | -0.0704925 | 0.0233 | -0.057084 | 0.01341 | 0.05997 | 8.9e-06 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | ordinary | pv | 96.6613 | 0.011 | 96.6714 | 0.01011 | 0.03213 | 0.0001705 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | ordinary | delta | 0.621389 | 0.00868 | 0.612468 | -0.008921 | 0.02628 | 7.704e-06 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | ordinary | gamma | -0.0416238 | 0.0297 | -0.0465097 | -0.004886 | 0.06428 | 3.054e-06 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_pre_ko | pv | 98.0475 | 0.0132 | 98.0532 | 0.005677 | 0.03212 | 0.000143 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_pre_ko | delta | 0.487059 | 0.00233 | 0.490971 | 0.003913 | 0.008582 | 1.339e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_pre_ko | gamma | -0.034448 | 0.0126 | -0.0500775 | -0.01563 | 0.04079 | 1.435e-06 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_ki | pv | 79.0154 | 0.00618 | 79.0255 | 0.01007 | 0.02242 | 0.0002282 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_ki | delta | 1.06603 | 0.00536 | 1.059 | -0.007035 | 0.01775 | 6.315e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_ki | gamma | -0.0382894 | 0.0268 | -0.0373685 | 0.0009209 | 0.05456 | 2.081e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | below_ki | pv | 74.0373 | 0.0119 | 74.0369 | -0.0003739 | 0.02427 | 9.851e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | below_ki | delta | 1.10845 | 0.00477 | 1.10634 | -0.002108 | 0.01164 | 1.562e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | below_ki | gamma | -0.0131948 | 0.0123 | 0.0054455 | 0.01864 | 0.04328 | 3.639e-06 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | low_vol | pv | 100.165 | 0.0116 | 100.163 | -0.002032 | 0.02525 | 0.002056 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | low_vol | delta | 0.359471 | 0.00292 | 0.369163 | 0.009692 | 0.01554 | 0.0004043 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | low_vol | gamma | -0.0863362 | 0.0118 | -0.0951004 | -0.008764 | 0.03238 | 3.158e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_expiry | pv | 99.5678 | 0.00505 | 99.5702 | 0.002432 | 0.01254 | 7.265e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_expiry | delta | 0.284584 | 0.00117 | 0.285726 | 0.001142 | 0.003477 | 0.0001057 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_expiry | gamma | -0.0472864 | 0.00329 | -0.0457437 | 0.001543 | 0.008123 | 0.001582 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | discrete_ki | pv | 96.7295 | 0.00999 | 96.7303 | 0.0007819 | 0.02077 | 0 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | discrete_ki | delta | 0.612278 | 0.00409 | 0.606862 | -0.005417 | 0.01359 | 0 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | discrete_ki | gamma | -0.0366268 | 0.00883 | -0.0467371 | -0.01011 | 0.02778 | 0 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | european_ki | pv | 97.6357 | 0.00975 | 97.6498 | 0.014 | 0.03351 | 0.0001692 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | european_ki | delta | 0.503157 | 0.00303 | 0.497936 | -0.005222 | 0.01128 | 9.084e-06 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | european_ki | gamma | -0.040584 | 0.0201 | -0.0430797 | -0.002496 | 0.04261 | 2.599e-06 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | stepdown | pv | 98.2196 | 0.0175 | 98.21 | -0.009574 | 0.04457 | 4.533e-06 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | stepdown | delta | 0.44371 | 0.00639 | 0.440593 | -0.003116 | 0.0159 | 5.568e-06 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | stepdown | gamma | -0.0722007 | 0.0153 | -0.0435008 | 0.0287 | 0.05923 | 0.0001723 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | stepdown_near_last_pre_ko | pv | 96.7042 | 0.0104 | 96.6927 | -0.0115 | 0.0322 | 3.503e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | stepdown_near_last_pre_ko | delta | 0.574327 | 0.00784 | 0.57037 | -0.003957 | 0.01963 | 1.861e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | stepdown_near_last_pre_ko | gamma | -0.058302 | 0.00291 | -0.0425298 | 0.01577 | 0.0216 | 3.878e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | parachute | pv | 97.4197 | 0.00947 | 97.4327 | 0.01302 | 0.03196 | 0.0003901 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | parachute | delta | 0.550792 | 0.0047 | 0.543183 | -0.00761 | 0.01702 | 4.366e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | parachute | gamma | -0.043298 | 0.0274 | -0.0502574 | -0.006959 | 0.06181 | 1.188e-07 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | parachute_near_ki | pv | 79.0793 | 0.00666 | 79.0906 | 0.01131 | 0.02464 | 0.0005076 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | parachute_near_ki | delta | 1.17078 | 0.00552 | 1.16425 | -0.006539 | 0.01759 | 0.0005145 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | parachute_near_ki | gamma | 0.0247501 | 0.0271 | 0.0230742 | -0.001676 | 0.05592 | 0.0002801 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | ki_stepdown | pv | 97.7019 | 0.0132 | 97.7123 | 0.01034 | 0.03667 | 9.871e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | ki_stepdown | delta | 0.505667 | 0.00362 | 0.505496 | -0.0001714 | 0.007407 | 1.956e-06 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | ki_stepdown | gamma | -0.0474391 | 0.0264 | -0.0479181 | -0.0004789 | 0.05328 | 2.403e-06 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | disable_ko_after_ki | pv | 95.3788 | 0.0101 | 95.3753 | -0.003523 | 0.02372 | 0.0002357 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | disable_ko_after_ki | delta | 0.786006 | 0.00814 | 0.781282 | -0.004724 | 0.02099 | 5.422e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | disable_ko_after_ki | gamma | -0.0704925 | 0.0233 | -0.057084 | 0.01341 | 0.05997 | 8.9e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic | ordinary | pv | 96.6613 | 0.011 | 96.6714 | 0.01011 | 0.03213 | 0.0001705 | PASS |
| equity.ko_reset_snowball.quad.cubic | ordinary | delta | 0.621389 | 0.00868 | 0.612468 | -0.008921 | 0.02628 | 7.704e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic | ordinary | gamma | -0.0416238 | 0.0297 | -0.0465097 | -0.004886 | 0.06428 | 3.054e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic | near_pre_ko | pv | 98.0475 | 0.0132 | 98.0532 | 0.005677 | 0.03212 | 0.000143 | PASS |
| equity.ko_reset_snowball.quad.cubic | near_pre_ko | delta | 0.487059 | 0.00233 | 0.490971 | 0.003913 | 0.008582 | 1.339e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic | near_pre_ko | gamma | -0.034448 | 0.0126 | -0.0500775 | -0.01563 | 0.04079 | 1.435e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic | near_ki | pv | 79.0154 | 0.00618 | 79.0255 | 0.01007 | 0.02242 | 0.0002282 | PASS |
| equity.ko_reset_snowball.quad.cubic | near_ki | delta | 1.06603 | 0.00536 | 1.059 | -0.007035 | 0.01775 | 6.315e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic | near_ki | gamma | -0.0382894 | 0.0268 | -0.0373685 | 0.0009209 | 0.05456 | 2.081e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic | below_ki | pv | 74.0373 | 0.0119 | 74.0369 | -0.0003739 | 0.02427 | 9.851e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic | below_ki | delta | 1.10845 | 0.00477 | 1.10634 | -0.002108 | 0.01164 | 1.562e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic | below_ki | gamma | -0.0131948 | 0.0123 | 0.0054455 | 0.01864 | 0.04328 | 3.639e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic | low_vol | pv | 100.165 | 0.0116 | 100.163 | -0.002063 | 0.02529 | 1.448e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic | low_vol | delta | 0.359471 | 0.00292 | 0.36917 | 0.009699 | 0.01555 | 2.202e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic | low_vol | gamma | -0.0863362 | 0.0118 | -0.0951011 | -0.008765 | 0.03238 | 6.153e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic | near_expiry | pv | 99.5678 | 0.00505 | 99.5703 | 0.002499 | 0.01261 | 2.381e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic | near_expiry | delta | 0.284584 | 0.00117 | 0.28562 | 0.001036 | 0.003372 | 3.221e-07 | PASS |
| equity.ko_reset_snowball.quad.cubic | near_expiry | gamma | -0.0472864 | 0.00329 | -0.0441619 | 0.003125 | 0.009705 | 2.093e-07 | PASS |
| equity.ko_reset_snowball.quad.cubic | discrete_ki | pv | 96.7295 | 0.00999 | 96.7303 | 0.0008031 | 0.02079 | 0 | PASS |
| equity.ko_reset_snowball.quad.cubic | discrete_ki | delta | 0.612278 | 0.00409 | 0.60686 | -0.005419 | 0.01359 | 0 | PASS |
| equity.ko_reset_snowball.quad.cubic | discrete_ki | gamma | -0.0366268 | 0.00883 | -0.0467372 | -0.01011 | 0.02778 | 0 | PASS |
| equity.ko_reset_snowball.quad.cubic | european_ki | pv | 97.6357 | 0.00975 | 97.6498 | 0.014 | 0.03351 | 0.0001692 | PASS |
| equity.ko_reset_snowball.quad.cubic | european_ki | delta | 0.503157 | 0.00303 | 0.497936 | -0.005222 | 0.01128 | 9.084e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic | european_ki | gamma | -0.040584 | 0.0201 | -0.0430797 | -0.002496 | 0.04261 | 2.599e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic | stepdown | pv | 98.2196 | 0.0175 | 98.21 | -0.009574 | 0.04457 | 5.184e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic | stepdown | delta | 0.44371 | 0.00639 | 0.440593 | -0.003116 | 0.0159 | 5.614e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic | stepdown | gamma | -0.0722007 | 0.0153 | -0.0435008 | 0.0287 | 0.05923 | 0.000173 | PASS |
| equity.ko_reset_snowball.quad.cubic | stepdown_near_last_pre_ko | pv | 96.7042 | 0.0104 | 96.6927 | -0.0115 | 0.0322 | 3.452e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic | stepdown_near_last_pre_ko | delta | 0.574327 | 0.00784 | 0.570371 | -0.003957 | 0.01963 | 1.861e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic | stepdown_near_last_pre_ko | gamma | -0.058302 | 0.00291 | -0.0425298 | 0.01577 | 0.0216 | 3.894e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic | parachute | pv | 97.4197 | 0.00947 | 97.4327 | 0.01302 | 0.03196 | 0.0003901 | PASS |
| equity.ko_reset_snowball.quad.cubic | parachute | delta | 0.550792 | 0.0047 | 0.543183 | -0.00761 | 0.01702 | 4.366e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic | parachute | gamma | -0.043298 | 0.0274 | -0.0502574 | -0.006959 | 0.06181 | 1.188e-07 | PASS |
| equity.ko_reset_snowball.quad.cubic | parachute_near_ki | pv | 79.0793 | 0.00666 | 79.0906 | 0.01131 | 0.02464 | 0.0005076 | PASS |
| equity.ko_reset_snowball.quad.cubic | parachute_near_ki | delta | 1.17078 | 0.00552 | 1.16425 | -0.006539 | 0.01759 | 0.0005145 | PASS |
| equity.ko_reset_snowball.quad.cubic | parachute_near_ki | gamma | 0.0247501 | 0.0271 | 0.0230742 | -0.001676 | 0.05592 | 0.0002801 | PASS |
| equity.ko_reset_snowball.quad.cubic | ki_stepdown | pv | 97.7019 | 0.0132 | 97.7123 | 0.01034 | 0.03667 | 0.0001085 | PASS |
| equity.ko_reset_snowball.quad.cubic | ki_stepdown | delta | 0.505667 | 0.00362 | 0.505496 | -0.0001714 | 0.007407 | 3.361e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic | ki_stepdown | gamma | -0.0474391 | 0.0264 | -0.047918 | -0.0004789 | 0.05328 | 2.292e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic | disable_ko_after_ki | pv | 95.3788 | 0.0101 | 95.3753 | -0.003523 | 0.02372 | 0.0002357 | PASS |
| equity.ko_reset_snowball.quad.cubic | disable_ko_after_ki | delta | 0.786006 | 0.00814 | 0.781282 | -0.004724 | 0.02099 | 5.422e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic | disable_ko_after_ki | gamma | -0.0704925 | 0.0233 | -0.057084 | 0.01341 | 0.05997 | 8.9e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | ordinary | pv | 96.6613 | 0.011 | 96.6714 | 0.01011 | 0.03213 | 0.0001705 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | ordinary | delta | 0.621389 | 0.00868 | 0.612468 | -0.008921 | 0.02628 | 7.704e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | ordinary | gamma | -0.0416238 | 0.0297 | -0.0465097 | -0.004886 | 0.06428 | 3.054e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | near_pre_ko | pv | 98.0475 | 0.0132 | 98.0532 | 0.005677 | 0.03212 | 0.000143 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | near_pre_ko | delta | 0.487059 | 0.00233 | 0.490971 | 0.003913 | 0.008582 | 1.339e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | near_pre_ko | gamma | -0.034448 | 0.0126 | -0.0500775 | -0.01563 | 0.04079 | 1.435e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | near_ki | pv | 79.0154 | 0.00618 | 79.0255 | 0.01007 | 0.02242 | 0.0002282 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | near_ki | delta | 1.06603 | 0.00536 | 1.059 | -0.007035 | 0.01775 | 6.315e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | near_ki | gamma | -0.0382894 | 0.0268 | -0.0373685 | 0.0009209 | 0.05456 | 2.081e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | below_ki | pv | 74.0373 | 0.0119 | 74.0369 | -0.0003739 | 0.02427 | 9.851e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | below_ki | delta | 1.10845 | 0.00477 | 1.10634 | -0.002108 | 0.01164 | 1.562e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | below_ki | gamma | -0.0131948 | 0.0123 | 0.0054455 | 0.01864 | 0.04328 | 3.639e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | low_vol | pv | 100.165 | 0.0116 | 100.163 | -0.002032 | 0.02525 | 0.002056 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | low_vol | delta | 0.359471 | 0.00292 | 0.369163 | 0.009692 | 0.01554 | 0.0004043 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | low_vol | gamma | -0.0863362 | 0.0118 | -0.0951004 | -0.008764 | 0.03238 | 3.158e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | near_expiry | pv | 99.5678 | 0.00505 | 99.5703 | 0.002499 | 0.01261 | 6.264e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | near_expiry | delta | 0.284584 | 0.00117 | 0.28562 | 0.001036 | 0.003372 | 6.317e-07 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | near_expiry | gamma | -0.0472864 | 0.00329 | -0.0441618 | 0.003125 | 0.009705 | 1.018e-07 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | discrete_ki | pv | 96.7295 | 0.00999 | 96.7303 | 0.0007819 | 0.02077 | 0 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | discrete_ki | delta | 0.612278 | 0.00409 | 0.606862 | -0.005417 | 0.01359 | 0 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | discrete_ki | gamma | -0.0366268 | 0.00883 | -0.0467371 | -0.01011 | 0.02778 | 0 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | european_ki | pv | 97.6357 | 0.00975 | 97.6498 | 0.014 | 0.03351 | 0.0001692 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | european_ki | delta | 0.503157 | 0.00303 | 0.497936 | -0.005222 | 0.01128 | 9.084e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | european_ki | gamma | -0.040584 | 0.0201 | -0.0430797 | -0.002496 | 0.04261 | 2.599e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | stepdown | pv | 98.2196 | 0.0175 | 98.21 | -0.009574 | 0.04457 | 4.533e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | stepdown | delta | 0.44371 | 0.00639 | 0.440593 | -0.003116 | 0.0159 | 5.568e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | stepdown | gamma | -0.0722007 | 0.0153 | -0.0435008 | 0.0287 | 0.05923 | 0.0001723 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | stepdown_near_last_pre_ko | pv | 96.7042 | 0.0104 | 96.6927 | -0.0115 | 0.0322 | 3.503e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | stepdown_near_last_pre_ko | delta | 0.574327 | 0.00784 | 0.57037 | -0.003957 | 0.01963 | 1.861e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | stepdown_near_last_pre_ko | gamma | -0.058302 | 0.00291 | -0.0425298 | 0.01577 | 0.0216 | 3.878e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | parachute | pv | 97.4197 | 0.00947 | 97.4327 | 0.01302 | 0.03196 | 0.0003901 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | parachute | delta | 0.550792 | 0.0047 | 0.543183 | -0.00761 | 0.01702 | 4.366e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | parachute | gamma | -0.043298 | 0.0274 | -0.0502574 | -0.006959 | 0.06181 | 1.188e-07 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | parachute_near_ki | pv | 79.0793 | 0.00666 | 79.0906 | 0.01131 | 0.02464 | 0.0005076 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | parachute_near_ki | delta | 1.17078 | 0.00552 | 1.16425 | -0.006539 | 0.01759 | 0.0005145 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | parachute_near_ki | gamma | 0.0247501 | 0.0271 | 0.0230742 | -0.001676 | 0.05592 | 0.0002801 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | ki_stepdown | pv | 97.7019 | 0.0132 | 97.7123 | 0.01034 | 0.03667 | 9.871e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | ki_stepdown | delta | 0.505667 | 0.00362 | 0.505496 | -0.0001714 | 0.007407 | 1.956e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | ki_stepdown | gamma | -0.0474391 | 0.0264 | -0.0479181 | -0.0004789 | 0.05328 | 2.403e-06 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | disable_ko_after_ki | pv | 95.3788 | 0.0101 | 95.3753 | -0.003523 | 0.02372 | 0.0002357 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | disable_ko_after_ki | delta | 0.786006 | 0.00814 | 0.781282 | -0.004724 | 0.02099 | 5.422e-05 | PASS |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | disable_ko_after_ki | gamma | -0.0704925 | 0.0233 | -0.057084 | 0.01341 | 0.05997 | 8.9e-06 | PASS |

## Aggregate bias

| candidate | quantity | cells | mean bias (c) | SE (c) | passed |
|---|---|---|---|---|---|
| equity.ko_reset_snowball.pde | pv | 14 | 0.003377 | 0.00291 | yes |
| equity.ko_reset_snowball.pde | delta | 14 | -0.002838 | 0.00143 | yes |
| equity.ko_reset_snowball.pde | gamma | 14 | 0.002173 | 0.0053 | yes |
| equity.ko_reset_snowball.quad | pv | 14 | 0.003597 | 0.00291 | yes |
| equity.ko_reset_snowball.quad | delta | 14 | -0.002858 | 0.00143 | yes |
| equity.ko_reset_snowball.quad | gamma | 14 | 0.002065 | 0.0053 | yes |
| equity.ko_reset_snowball.quad.stretch_0.02 | pv | 14 | 0.003625 | 0.00291 | yes |
| equity.ko_reset_snowball.quad.stretch_0.02 | delta | 14 | -0.002862 | 0.00143 | yes |
| equity.ko_reset_snowball.quad.stretch_0.02 | gamma | 14 | 0.001999 | 0.0053 | yes |
| equity.ko_reset_snowball.quad.cubic | pv | 14 | 0.003629 | 0.00291 | yes |
| equity.ko_reset_snowball.quad.cubic | delta | 14 | -0.00287 | 0.00143 | yes |
| equity.ko_reset_snowball.quad.cubic | gamma | 14 | 0.002112 | 0.0053 | yes |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | pv | 14 | 0.003629 | 0.00291 | yes |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | delta | 14 | -0.00287 | 0.00143 | yes |
| equity.ko_reset_snowball.quad.cubic.stretch_0.02 | gamma | 14 | 0.002112 | 0.0053 | yes |
