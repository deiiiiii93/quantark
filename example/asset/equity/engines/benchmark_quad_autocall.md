# Long-dated autocallable QUAD benchmark

The 3- and 5-year daily knock-in cases exceed 5x on both QUAD engines.
Monthly knock-in improves 1.65x to 2.69x, continuous knock-in 1.31x to 2.71x.

## Daily knock-in

These are median milliseconds for a new engine and one public `price` call, compared with
`4526c495` (main with the exact V1 barrier events, 5283dc77) on the same Apple M4 Pro. Each
build ran one untimed warmup per case and seven timed calls. The memory-coupon rows used three
timed calls. Product and market construction are outside the timer. Every timed call rebuilds
the lattice or prepared context.

| Product | Years | Version | Before (ms) | After (ms) | Speedup | Absolute PV change |
|---|---:|---|---:|---:|---:|---:|
| Snowball | 3 | V1 | 130.410 | 22.361 | 5.83x | 2.00e-12 |
| Snowball | 3 | V2 | 446.968 | 69.443 | 6.44x | 1.25e-11 |
| Phoenix | 3 | V1 | 226.803 | 27.033 | 8.39x | 2.67e-12 |
| Phoenix | 3 | V2 | 470.714 | 79.889 | 5.89x | 1.17e-11 |
| Snowball | 5 | V1 | 459.957 | 42.754 | 10.76x | 1.07e-11 |
| Snowball | 5 | V2 | 829.457 | 131.479 | 6.31x | 1.02e-11 |
| Phoenix | 5 | V1 | 468.082 | 61.151 | 7.65x | 1.01e-11 |
| Phoenix | 5 | V2 | 895.448 | 144.213 | 6.21x | 9.18e-12 |
| Memory Phoenix | 3 | V1 | 1880.783 | 227.242 | 8.28x | 2.66e-12 |
| Memory Phoenix | 3 | V2 | 13986.056 | 1809.400 | 7.73x | 1.14e-11 |

The benchmark uses flat volatility 22%, rate 2.5%, dividend yield 3.5%, spot and strike 100,
KI 75, KO 103 monthly from month 3, and 252 KI observations per year. Snowball pays a
12% KO coupon or rebate. Phoenix uses a 1% immediate coupon with barrier 80. The default
engine controls, monitoring dates and grid sizing are identical across builds. Five years
would require 58 coupons, above V1's existing 50-observation memory limit.

## Other monitoring schedules

The same notes have only 34 or 58 KO dates. When KI is monthly on those dates or
continuous between them, the engine needs far fewer transitions. Schedule resolution,
event projection and first-step readout then account for more of the cost.

| Product | Years | Version | Monthly before -> after (ms) | Continuous before -> after (ms) |
|---|---:|---|---:|---:|
| Snowball | 3 | V1 | 5.835 -> 3.335 | 18.829 -> 14.327 |
| Snowball | 3 | V2 | 32.777 -> 12.584 | 31.828 -> 14.243 |
| Phoenix | 3 | V1 | 7.694 -> 4.659 | 21.165 -> 15.718 |
| Phoenix | 3 | V2 | 49.981 -> 19.226 | 48.727 -> 21.121 |
| Snowball | 5 | V1 | 9.163 -> 5.032 | 22.955 -> 14.119 |
| Snowball | 5 | V2 | 54.717 -> 21.158 | 52.874 -> 22.059 |
| Phoenix | 5 | V1 | 12.320 -> 6.445 | 24.846 -> 15.748 |
| Phoenix | 5 | V2 | 80.095 -> 29.769 | 84.474 -> 31.193 |

## Numerical checks

V1 forms the filtered response on the original FFT period. It uses a short convolution
only when the discarded absolute mass is at most 64 machine epsilons times the full
absolute mass. Endpoint weights and the Gaussian tails stay in the operator and its
transpose. The continuous bridge can use a small matrix when the states agree on the
breached side. That matrix is read from the engine's bridge kernel stack, so it carries the
exact endpoint correction at the barrier; it is used only when the region holds every corrected
entry. Discrete knock-in events use the engine's exact jump projection unchanged.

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
git archive 4526c495 quantark | tar -x -C "$baseline"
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
