# Long-dated autocallable QUAD benchmark

The 3- and 5-year daily knock-in cases exceeded 5× on both QUAD engines.
Monthly and continuous knock-in cases improved by 1.60× to 2.71× and remain below that target.

## Daily knock-in

These are median milliseconds for a new engine and one public `price` call, compared with
`2d0e38ab` on the same Apple M4 Pro. Each build ran one untimed warmup per case and seven
timed calls. The memory-coupon rows used three timed calls. Product and market construction
are outside the timer. Every timed call rebuilds the lattice or prepared context.

| Product | Years | Version | Before (ms) | After (ms) | Speedup | Absolute PV change |
|---|---:|---|---:|---:|---:|---:|
| Snowball | 3 | V1 | 140.821 | 24.282 | 5.80× | 2.02e-12 |
| Snowball | 3 | V2 | 464.865 | 78.746 | 5.90× | 1.25e-11 |
| Phoenix | 3 | V1 | 197.342 | 31.234 | 6.32× | 2.61e-12 |
| Phoenix | 3 | V2 | 503.867 | 84.325 | 5.98× | 1.17e-11 |
| Snowball | 5 | V1 | 446.265 | 46.139 | 9.67× | 1.07e-11 |
| Snowball | 5 | V2 | 902.984 | 126.699 | 7.13× | 1.02e-11 |
| Phoenix | 5 | V1 | 461.927 | 58.107 | 7.95× | 1.01e-11 |
| Phoenix | 5 | V2 | 986.487 | 136.802 | 7.21× | 9.18e-12 |
| Memory Phoenix | 3 | V1 | 2569.188 | 386.864 | 6.64× | 2.67e-12 |
| Memory Phoenix | 3 | V2 | 17359.540 | 2604.568 | 6.67× | 1.14e-11 |

The benchmark uses flat volatility 22%, rate 2.5%, dividend yield 3.5%, spot and strike 100,
KI 75, KO 103 monthly from month 3, and 252 KI observations per year. Snowball pays a
12% KO coupon or rebate. Phoenix uses a 1% immediate coupon with barrier 80. The default
engine controls, monitoring dates and grid sizing are identical across builds. Five years
would require 58 coupons, above V1's existing 50-observation memory limit.

## Other monitoring schedules

The same notes have only 34 or 58 KO dates. When KI is monthly on those dates or
continuous between them, the engine needs far fewer transitions. Schedule resolution,
event projection and first-step readout then account for more of the cost.

| Product | Years | Version | Monthly before → after (ms) | Continuous before → after (ms) |
|---|---:|---|---:|---:|
| Snowball | 3 | V1 | 6.980 → 4.197 | 19.766 → 9.776 |
| Snowball | 3 | V2 | 35.909 → 14.460 | 36.066 → 15.815 |
| Phoenix | 3 | V1 | 8.753 → 5.474 | 22.212 → 10.765 |
| Phoenix | 3 | V2 | 53.047 → 20.596 | 54.054 → 24.726 |
| Snowball | 5 | V1 | 9.909 → 4.758 | 21.607 → 8.509 |
| Snowball | 5 | V2 | 59.766 → 22.434 | 58.750 → 25.249 |
| Phoenix | 5 | V1 | 13.342 → 7.807 | 25.833 → 10.400 |
| Phoenix | 5 | V2 | 88.746 → 32.739 | 90.962 → 37.940 |

## Numerical checks

V1 forms the filtered response on the original FFT period. It uses a short convolution
only when the discarded absolute mass is at most 64 machine epsilons times the full
absolute mass. Endpoint weights and the Gaussian tails stay in the operator and its
transpose. The continuous bridge can use a small matrix when the states agree on the
breached side.

V2 retains exact interval keys. It uses the full cell kernel or a lower-rank matrix
when the maximum absolute row sum of the reconstruction error is at most 64 machine
epsilons. It integrates the cut cell at a KI barrier separately. Forced FFT and direct
backends remain available. These per-operator checks allow roundoff changes and do
not bound the total pricing error.

Additional fresh 3-year valuations used volatility 28%, rate 3%, dividend yield 1.2%,
and spots 75.2 and 102.7. Repricing at each spot and one spot unit up and down gave
maximum absolute changes across the four engines of 3.50e-12 in PV, 1.40e-12 in central
delta and 5.55e-12 in central gamma. These checks measure agreement with the previous
implementation. They do not establish an independent fair value.

## Reproduce

Run from the checkout root with the same Python environment for both builds. The
measurements used Python 3.11.8, NumPy 2.4.6 with Accelerate and SciPy 1.17.1. Check
the printed import paths, especially when using an editable install.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
baseline=$(mktemp -d)
git archive 2d0e38ab quantark | tar -x -C "$baseline"
script=example/asset/equity/engines/benchmark_quad_autocall.py
for monitoring in daily monthly continuous; do
    for build in "$baseline" "$PWD"; do
        PYTHONPATH="$build" python "$script" --monitoring "$monitoring" --repeats 7
    done
done
for build in "$baseline" "$PWD"; do
    PYTHONPATH="$build" python "$script" --memory --years 3 --repeats 3
done
PYTHONPATH="$PWD" python -m pytest -n0 -q test/test_asset/equity/engine_quad/test_quad_tiles.py
```
