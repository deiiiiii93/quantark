# Certification report: ko-reset-flat-bsm

Evidence digest: `e71650ef5614d562f0e8f5e048eb06debd7d802fe09b89cb72d31d25b47b45d0`

Machine: `arm64` / macOS-27.2.1-arm64-arm-64bit - Python 3.11.8, NumPy 2.4.6, quantark `7b5df1c138b2a2887d63e1baf1c12e2e1baac992`

## Amendment

| field | value |
|---|---|
| parent | docs/modelvalidation/certificates/ko-reset-flat-bsm/2026-12-09/certificate.json |
| parent digest | `e85092faa712f78397f6768ea6371b05332592f7fc313866f7fe813d458ff82c` |
| reason | The PDE candidate's delta and gamma are the risk module's central-difference bump (GreeksCalculator BUMP: S(1 +- spot_bump) on the frozen base layout, spot_bump = sampling.bump = 0.01), the stencil the MC benchmark and the QUAD candidates certify; the parent reported the solver's local readout, which differs by about (h^2/6) V''' at the same price (owner decision 2026-12-09, item 2). PV is unchanged; the MC benchmark is carried. |
| re-priced | 42 cell(s) |
| carried forward | 84 cell(s) |

## Decisions

| candidate | decision |
|---|---|
| equity.ko_reset_snowball.pde | ADMITTED |
| equity.ko_reset_snowball.quad | ADMITTED |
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
| equity.ko_reset_snowball.quad | ordinary | pv | 96.6613 | 0.011 | 96.6726 | 0.01129 | 0.03332 | 0.001992 | PASS |
| equity.ko_reset_snowball.quad | ordinary | delta | 0.621389 | 0.00868 | 0.612284 | -0.009105 | 0.02646 | 0.0004686 | PASS |
| equity.ko_reset_snowball.quad | ordinary | gamma | -0.0416238 | 0.0297 | -0.0464988 | -0.004875 | 0.06427 | 5.531e-05 | PASS |
| equity.ko_reset_snowball.quad | near_pre_ko | pv | 98.0475 | 0.0132 | 98.0539 | 0.006445 | 0.03289 | 0.001001 | PASS |
| equity.ko_reset_snowball.quad | near_pre_ko | delta | 0.487059 | 0.00233 | 0.490823 | 0.003764 | 0.008433 | 0.0003217 | PASS |
| equity.ko_reset_snowball.quad | near_pre_ko | gamma | -0.034448 | 0.0126 | -0.0500608 | -0.01561 | 0.04077 | 5.971e-05 | PASS |
| equity.ko_reset_snowball.quad | near_ki | pv | 79.0154 | 0.00618 | 79.0234 | 0.007949 | 0.0203 | 0.003969 | PASS |
| equity.ko_reset_snowball.quad | near_ki | delta | 1.06603 | 0.00536 | 1.05865 | -0.007386 | 0.0181 | 0.0001438 | PASS |
| equity.ko_reset_snowball.quad | near_ki | gamma | -0.0382894 | 0.0268 | -0.0375098 | 0.0007796 | 0.05442 | 0.0002688 | PASS |
| equity.ko_reset_snowball.quad | below_ki | pv | 74.0373 | 0.0119 | 74.0354 | -0.001872 | 0.02577 | 0.002905 | PASS |
| equity.ko_reset_snowball.quad | below_ki | delta | 1.10845 | 0.00477 | 1.10624 | -0.002208 | 0.01174 | 0.0002526 | PASS |
| equity.ko_reset_snowball.quad | below_ki | gamma | -0.0131948 | 0.0123 | 0.00544244 | 0.01864 | 0.04328 | 1.96e-05 | PASS |
| equity.ko_reset_snowball.quad | low_vol | pv | 100.165 | 0.0116 | 100.162 | -0.003072 | 0.02629 | 0.00646 | PASS |
| equity.ko_reset_snowball.quad | low_vol | delta | 0.359471 | 0.00292 | 0.369191 | 0.009719 | 0.01557 | 0.000559 | PASS |
| equity.ko_reset_snowball.quad | low_vol | gamma | -0.0863362 | 0.0118 | -0.095049 | -0.008713 | 0.03232 | 0.0001694 | PASS |
| equity.ko_reset_snowball.quad | near_expiry | pv | 99.5678 | 0.00505 | 99.5696 | 0.001831 | 0.01194 | 0.00213 | PASS |
| equity.ko_reset_snowball.quad | near_expiry | delta | 0.284584 | 0.00117 | 0.285802 | 0.001218 | 0.003554 | 0.000376 | PASS |
| equity.ko_reset_snowball.quad | near_expiry | gamma | -0.0472864 | 0.00329 | -0.0448181 | 0.002468 | 0.009049 | 0.0006648 | PASS |
| equity.ko_reset_snowball.quad | discrete_ki | pv | 96.7295 | 0.00999 | 96.7308 | 0.001291 | 0.02128 | 0 | PASS |
| equity.ko_reset_snowball.quad | discrete_ki | delta | 0.612278 | 0.00409 | 0.60671 | -0.005568 | 0.01374 | 0 | PASS |
| equity.ko_reset_snowball.quad | discrete_ki | gamma | -0.0366268 | 0.00883 | -0.0467454 | -0.01012 | 0.02779 | 0 | PASS |
| equity.ko_reset_snowball.quad | european_ki | pv | 97.6357 | 0.00975 | 97.6501 | 0.01434 | 0.03385 | 0.0005739 | PASS |
| equity.ko_reset_snowball.quad | european_ki | delta | 0.503157 | 0.00303 | 0.497852 | -0.005306 | 0.01137 | 0.0001553 | PASS |
| equity.ko_reset_snowball.quad | european_ki | gamma | -0.040584 | 0.0201 | -0.0430705 | -0.002487 | 0.0426 | 4.695e-05 | PASS |
| equity.ko_reset_snowball.quad | stepdown | pv | 98.2196 | 0.0175 | 98.2082 | -0.01134 | 0.04634 | 0.005247 | PASS |
| equity.ko_reset_snowball.quad | stepdown | delta | 0.44371 | 0.00639 | 0.440734 | -0.002975 | 0.01576 | 0.0003277 | PASS |
| equity.ko_reset_snowball.quad | stepdown | gamma | -0.0722007 | 0.0153 | -0.0434546 | 0.02875 | 0.05927 | 0.001073 | PASS |
| equity.ko_reset_snowball.quad | stepdown_near_last_pre_ko | pv | 96.7042 | 0.0104 | 96.6911 | -0.01307 | 0.03378 | 0.007567 | PASS |
| equity.ko_reset_snowball.quad | stepdown_near_last_pre_ko | delta | 0.574327 | 0.00784 | 0.570205 | -0.004123 | 0.0198 | 0.0008923 | PASS |
| equity.ko_reset_snowball.quad | stepdown_near_last_pre_ko | gamma | -0.058302 | 0.00291 | -0.0429138 | 0.01539 | 0.02122 | 0.001518 | PASS |
| equity.ko_reset_snowball.quad | parachute | pv | 97.4197 | 0.00947 | 97.4331 | 0.01336 | 0.03231 | 0.003584 | PASS |
| equity.ko_reset_snowball.quad | parachute | delta | 0.550792 | 0.0047 | 0.543081 | -0.007711 | 0.01712 | 6.439e-05 | PASS |
| equity.ko_reset_snowball.quad | parachute | gamma | -0.043298 | 0.0274 | -0.0502425 | -0.006945 | 0.06179 | 7.992e-05 | PASS |
| equity.ko_reset_snowball.quad | parachute_near_ki | pv | 79.0793 | 0.00666 | 79.0885 | 0.009219 | 0.02255 | 0.004397 | PASS |
| equity.ko_reset_snowball.quad | parachute_near_ki | delta | 1.17078 | 0.00552 | 1.16394 | -0.006843 | 0.01789 | 0.0005494 | PASS |
| equity.ko_reset_snowball.quad | parachute_near_ki | gamma | 0.0247501 | 0.0271 | 0.0229607 | -0.001789 | 0.05604 | 0.0001302 | PASS |
| equity.ko_reset_snowball.quad | ki_stepdown | pv | 97.7019 | 0.0132 | 97.7123 | 0.01042 | 0.03674 | 0.0008935 | PASS |
| equity.ko_reset_snowball.quad | ki_stepdown | delta | 0.505667 | 0.00362 | 0.505432 | -0.0002353 | 0.007471 | 0.0001659 | PASS |
| equity.ko_reset_snowball.quad | ki_stepdown | gamma | -0.0474391 | 0.0264 | -0.0479056 | -0.0004664 | 0.05327 | 6.42e-05 | PASS |
| equity.ko_reset_snowball.quad | disable_ko_after_ki | pv | 95.3788 | 0.0101 | 95.3759 | -0.002881 | 0.02308 | 0.002128 | PASS |
| equity.ko_reset_snowball.quad | disable_ko_after_ki | delta | 0.786006 | 0.00814 | 0.781163 | -0.004842 | 0.02111 | 1.681e-05 | PASS |
| equity.ko_reset_snowball.quad | disable_ko_after_ki | gamma | -0.0704925 | 0.0233 | -0.0570776 | 0.01341 | 0.05998 | 3.37e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | ordinary | pv | 96.6613 | 0.011 | 96.6726 | 0.01129 | 0.03332 | 0.001992 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | ordinary | delta | 0.621389 | 0.00868 | 0.612284 | -0.009105 | 0.02646 | 0.0004686 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | ordinary | gamma | -0.0416238 | 0.0297 | -0.0464988 | -0.004875 | 0.06427 | 5.531e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_pre_ko | pv | 98.0475 | 0.0132 | 98.0539 | 0.006445 | 0.03289 | 0.001001 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_pre_ko | delta | 0.487059 | 0.00233 | 0.490823 | 0.003764 | 0.008433 | 0.0003217 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_pre_ko | gamma | -0.034448 | 0.0126 | -0.0500608 | -0.01561 | 0.04077 | 5.971e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_ki | pv | 79.0154 | 0.00618 | 79.0234 | 0.007949 | 0.0203 | 0.003969 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_ki | delta | 1.06603 | 0.00536 | 1.05865 | -0.007386 | 0.0181 | 0.0001438 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_ki | gamma | -0.0382894 | 0.0268 | -0.0375098 | 0.0007796 | 0.05442 | 0.0002688 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | below_ki | pv | 74.0373 | 0.0119 | 74.0354 | -0.001872 | 0.02577 | 0.002905 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | below_ki | delta | 1.10845 | 0.00477 | 1.10624 | -0.002208 | 0.01174 | 0.0002526 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | below_ki | gamma | -0.0131948 | 0.0123 | 0.00544244 | 0.01864 | 0.04328 | 1.96e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | low_vol | pv | 100.165 | 0.0116 | 100.162 | -0.003454 | 0.02668 | 0.006736 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | low_vol | delta | 0.359471 | 0.00292 | 0.369256 | 0.009785 | 0.01563 | 0.0005986 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | low_vol | gamma | -0.0863362 | 0.0118 | -0.0950491 | -0.008713 | 0.03233 | 0.0001732 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_expiry | pv | 99.5678 | 0.00505 | 99.5697 | 0.001903 | 0.01201 | 0.001264 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_expiry | delta | 0.284584 | 0.00117 | 0.285789 | 0.001205 | 0.00354 | 0.0001228 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | near_expiry | gamma | -0.0472864 | 0.00329 | -0.0457481 | 0.001538 | 0.008119 | 0.001561 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | discrete_ki | pv | 96.7295 | 0.00999 | 96.7293 | -0.0001348 | 0.02012 | 0 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | discrete_ki | delta | 0.612278 | 0.00409 | 0.606844 | -0.005435 | 0.01361 | 0 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | discrete_ki | gamma | -0.0366268 | 0.00883 | -0.0467403 | -0.01011 | 0.02778 | 0 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | european_ki | pv | 97.6357 | 0.00975 | 97.6501 | 0.01434 | 0.03385 | 0.0005739 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | european_ki | delta | 0.503157 | 0.00303 | 0.497852 | -0.005306 | 0.01137 | 0.0001553 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | european_ki | gamma | -0.040584 | 0.0201 | -0.0430705 | -0.002487 | 0.0426 | 4.695e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | stepdown | pv | 98.2196 | 0.0175 | 98.2083 | -0.01133 | 0.04632 | 0.005256 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | stepdown | delta | 0.44371 | 0.00639 | 0.440731 | -0.002978 | 0.01576 | 0.000327 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | stepdown | gamma | -0.0722007 | 0.0153 | -0.0434662 | 0.02873 | 0.05926 | 0.00111 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | stepdown_near_last_pre_ko | pv | 96.7042 | 0.0104 | 96.6911 | -0.01308 | 0.03378 | 0.007577 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | stepdown_near_last_pre_ko | delta | 0.574327 | 0.00784 | 0.570205 | -0.004122 | 0.0198 | 0.0009087 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | stepdown_near_last_pre_ko | gamma | -0.058302 | 0.00291 | -0.0429138 | 0.01539 | 0.02122 | 0.001548 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | parachute | pv | 97.4197 | 0.00947 | 97.4331 | 0.01336 | 0.03231 | 0.003584 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | parachute | delta | 0.550792 | 0.0047 | 0.543081 | -0.007711 | 0.01712 | 6.439e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | parachute | gamma | -0.043298 | 0.0274 | -0.0502425 | -0.006945 | 0.06179 | 7.992e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | parachute_near_ki | pv | 79.0793 | 0.00666 | 79.0885 | 0.009219 | 0.02255 | 0.004397 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | parachute_near_ki | delta | 1.17078 | 0.00552 | 1.16394 | -0.006843 | 0.01789 | 0.0005494 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | parachute_near_ki | gamma | 0.0247501 | 0.0271 | 0.0229607 | -0.001789 | 0.05604 | 0.0001302 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | ki_stepdown | pv | 97.7019 | 0.0132 | 97.7121 | 0.01014 | 0.03647 | 0.0004653 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | ki_stepdown | delta | 0.505667 | 0.00362 | 0.50546 | -0.0002073 | 0.007443 | 0.0002159 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | ki_stepdown | gamma | -0.0474391 | 0.0264 | -0.0479054 | -0.0004662 | 0.05327 | 6.57e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | disable_ko_after_ki | pv | 95.3788 | 0.0101 | 95.3759 | -0.002881 | 0.02308 | 0.002128 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | disable_ko_after_ki | delta | 0.786006 | 0.00814 | 0.781163 | -0.004842 | 0.02111 | 1.681e-05 | PASS |
| equity.ko_reset_snowball.quad.stretch_0.02 | disable_ko_after_ki | gamma | -0.0704925 | 0.0233 | -0.0570776 | 0.01341 | 0.05998 | 3.37e-05 | PASS |

## Aggregate bias

| candidate | quantity | cells | mean bias (c) | SE (c) | passed |
|---|---|---|---|---|---|
| equity.ko_reset_snowball.pde | pv | 14 | 0.003377 | 0.00291 | yes |
| equity.ko_reset_snowball.pde | delta | 14 | -0.002838 | 0.00143 | yes |
| equity.ko_reset_snowball.pde | gamma | 14 | 0.002173 | 0.0053 | yes |
| equity.ko_reset_snowball.quad | pv | 14 | 0.003137 | 0.00291 | yes |
| equity.ko_reset_snowball.quad | delta | 14 | -0.002972 | 0.00143 | yes |
| equity.ko_reset_snowball.quad | gamma | 14 | 0.002031 | 0.0053 | yes |
| equity.ko_reset_snowball.quad.stretch_0.02 | pv | 14 | 0.002994 | 0.00291 | yes |
| equity.ko_reset_snowball.quad.stretch_0.02 | delta | 14 | -0.002957 | 0.00143 | yes |
| equity.ko_reset_snowball.quad.stretch_0.02 | gamma | 14 | 0.001964 | 0.0053 | yes |
