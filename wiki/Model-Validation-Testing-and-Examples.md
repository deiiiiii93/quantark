# Model Validation, Testing & Examples

How to run the tests, find a demo, and prove that an engine is accurate.

## Tests

```bash
python -m pytest                              # everything, in parallel
python -m pytest test/execution/              # one folder
python -m pytest -k "snowball and pde"        # by keyword
python -m pytest -n0 -s test/path/to/test.py  # one process, for pdb and prints
```

The folders mirror the package; the [test guide](../test/README.md) explains the names. The full suite takes close to an hour on a laptop, so run the folder you changed first.

CI runs on x86 and may round the last digit differently from an Apple machine. Never compare a price with a recorded number using `==`.

## Demos and case studies

- [example/](../example/README.md) has short scripts for each package. Start with `example/asset/equity/options/european_option_demo.py`.
- [example/case_studies/](../example/case_studies/README.md) has full studies, each answering one question. To calibrate vol models to a new market, copy `mo_volmodels`.

## Certifying an engine

A certificate shows that a PDE or quadrature engine agrees with an independent benchmark, within limits set before the run.

```bash
python -m quantark.modelvalidation run test/golden/modelvalidation/snowball_flat_bsm.yaml
python -m quantark.modelvalidation list
```

1. A YAML study names the product, the market cases, the engines and the limits.
2. The run compares each engine with the benchmark on price, delta and gamma.
3. The verdict is admitted, rejected or inconclusive.
4. An admitted result is stored in [certificates](../docs/modelvalidation/certificates/), and CI checks that the engine still gives those numbers.

A certificate covers only the cases in its study. A new product feature or market region needs its own. The steps for a release are in the [release procedure](../docs/modelvalidation/RELEASE_PROCEDURE.md).

The statistics behind the verdicts, such as sequential stopping and equivalence tests, are in `quantark.validation`.
