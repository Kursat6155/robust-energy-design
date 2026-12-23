# robust-energy-design

Uncertainty analysis, robust optimisation and measurement checking for energy system design, in one tested Python package.

[![CI](https://github.com/Kursat6155/robust-energy-design/actions/workflows/ci.yml/badge.svg)](https://github.com/Kursat6155/robust-energy-design/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

![Extra test cost of six design choices over the best design per site, mean and tail](docs/img/extra_cost.png)

## The question and the main result

The cheapest energy system on paper is optimised for one set of assumptions. Is it still a good choice when costs, weather and measurements are uncertain, and what does a more robust design cost?

Sizing the plant on a smoothed average year is the largest error among the choices tested here: on held-out real weather it costs 0.04 to 0.49 EUR/kg more than the typical-year design. Once a real weather year is used, optimising for expected cost changes the average cost by less than 0.01 EUR/kg and the worst-10 % cost by at most 0.03 EUR/kg (the CVaR-90 design raises the mean by up to 0.04 EUR/kg), while a single real year chosen badly costs 0.02 to 0.07 EUR/kg on average. Most of the cost spread comes from finance and equipment cost, which sizing cannot remove.

All costs are **illustrative assumptions**, not a forecast. Test values are over 10,000 held-out scenarios per site (weather years 2017-2019) across the three sites.

<!-- table:main_results -->
| Site | Nominal mean | Expected-cost mean | Mean reduction | Nominal CVaR-90 | Expected-cost CVaR-90 | Price of robustness |
|---|---|---|---|---|---|---|
| Puglia, Italy | 6.834 | 6.830 | 0.004 | 8.059 | 8.050 | 0.005 |
| Inner Mongolia, China | 5.536 | 5.537 | -0.001 | 6.825 | 6.795 | 0.033 |
| West Texas, USA | 4.668 | 4.665 | 0.002 | 5.795 | 5.788 | 0.008 |

All table values are in EUR/kg. Differences are computed before rounding. Price of robustness is the extra cost under nominal assumptions; a negative mean reduction means the expected-cost design is slightly more expensive on average. For Inner Mongolia the expected-cost design raises the mean test cost slightly, while lowering the tail.

<!-- table:supplementary_results -->
| Site | Averaged-year mean | Bought at penalty (%), nominal / expected |
|---|---|---|
| Puglia, Italy | 6.875 | 19.60 / 19.70 |
| Inner Mongolia, China | 5.808 | 5.86 / 7.13 |
| West Texas, USA | 5.157 | 4.79 / 5.20 |

The averaged-year mean is the test mean of a plant sized on the hour-by-hour average of 2010-2016 weather. “Bought at penalty” is the share of hydrogen demand not produced and instead bought at the illustrative 12 EUR/kg penalty price; the plant has no electricity grid connection and cannot import electricity.

📄 **Project poster:** [PDF](docs/poster/poster.pdf) · [PNG](docs/poster/poster.png), a one-page summary of motivation, method, results and limitations.

## Reading path

- `docs/00_basics.md` — beginner: uncertainty in plain words with a worked example by hand.
- `docs/01_sampling_and_sensitivity.md` — intermediate: samplers, Sobol indices, Morris screening, surrogates, analytic validation.
- `docs/02_robust_design.md` — advanced: plant dispatch, scenario splitting, typical and averaged years, robust criteria.
- `docs/03_measurements.md` — intermediate to advanced: reconciliation, PCA monitoring and the measurement link.
- `docs/04_case_study.md` — advanced: three-site case results, seed spreads, tail-convergence table, single-year luck, penalty sensitivity and limitations.
- `docs/results.md` — compact reference of all generated numbers and files.

Prerequisites: basic probability and Python; NumPy for the examples.

## Install

```bash
pip install git+https://github.com/Kursat6155/robust-energy-design
```

From a source checkout, install in editable mode and optionally enable the Numba dispatch accelerator:

```bash
pip install -e ".[dev]"
pip install -e ".[fast]"
```

## Quickstart

```python
from robustdesign import triangular, sample_marginals
from robustdesign.plant import evaluate_designs
from robustdesign.scenarios import central_scenario

# Two illustrative uncertain inputs: capex multiplier and demand level.
u = sample_marginals(
    200,
    [triangular(0.8, 1.0, 1.3), triangular(0.85, 1.0, 1.15)],
    sampler="lhs",
    seed=1,
)
print(u.shape)  # (200, 2)

# Evaluate one illustrative design at Puglia on the real typical year.
plant = central_scenario("puglia")
design = [[70.0, 0.0, 0.0, 28.0, 4000.0]]
result = evaluate_designs(design, plant)
print(round(float(result["lcoh"][0, 0]), 3))
```

Validate a sensitivity estimator against the closed-form Ishigami reference:

```python
from robustdesign import ishigami, ishigami_analytical, sobol_indices
import numpy as np

pi = np.pi
res = sobol_indices(ishigami, dim=3, n_base=4096, seed=1, bounds=(-pi, pi))
print(res["S1"].round(3), ishigami_analytical()["S1"])
```

## Features

- **Sampling:** Monte Carlo, Latin hypercube and scrambled Sobol samplers; uniform, triangular, truncated normal and lognormal marginals; Gaussian-copula rank correlation.
- **Sensitivity:** first-order and total Sobol indices with bootstrap intervals (Saltelli/Jansen estimators), Morris elementary-effects screening.
- **Surrogates:** Legendre polynomial chaos with Sobol indices from coefficients, quadratic response surface and a small own Gaussian process; held-out error reported.
- **Plant model:** hourly rule-based dispatch with energy and mass balance residuals, three real ERA5 weather sites with documented PV and wind models, optional Numba accelerator with an identical NumPy fallback.
- **Robust design:** nominal typical-year, averaged-year sensitivity, expected-cost, CVaR-90 and min-max regret designs; validation-selected budget, bounded Nelder-Mead polishing, automatic upper-bound widening, 1,050 optimisation scenarios, 10,000 test scenarios, single-year luck range and validation tail-convergence table.
- **Measurements:** linear and nonlinear weighted least-squares reconciliation, chi-square and z tests, serial elimination; PCA T2/SPE limits, contributions, a 3-sigma specific-consumption baseline and fault delays on clearly labelled simulated data.
- **Measurement link:** quantifies how biased hydrogen or power meters change design and true cost, and where reconciliation cannot detect an error.

## Assumptions and limitations

- All costs, penalty price, lifetimes and uncertainty ranges are illustrative assumptions.
- Battery replacement within the project lifetime is not modelled; battery and tank start empty; there is no minimum electrolyser load, no tank leakage and no grid electricity import.
- PV uses horizontal irradiance without tilt or transposition. Wind is the ERA5 grid-cell wind at 100 m; the mean Puglia wind capacity factor is about 0.10, below real wind farms on good sites.
- Water consumption, water treatment and grid connection costs are not included.
- The dispatch is a fixed rule-based heuristic, not an economic dispatch or model predictive controller.
- The nominal design is optimised on one real typical year per site (2010-2016 only); single-year luck is reported separately. The test uses 2017-2019 historical weather only, and climate change is not represented.
- Monitoring data are simulated synthetic data, not measurements from a real electrolyser. Reconciliation cannot find errors where there is no redundancy.
- Sobol indices assume independent inputs; the case-study inputs are independent by construction.

## Project structure

```text
src/robustdesign/
  sampling.py        samplers, marginals, Gaussian copula
  sensitivity.py     Sobol estimators, Morris, analytic test functions
  surrogate.py       PCE, quadratic response surface, Gaussian process
  weather.py         capacity factors, typical-year selection, weather tables
  scenarios.py       illustrative uncertainty ranges and scenario sampling
  plant.py           hourly dispatch and annualised cost model
  accelerators.py    optional Numba kernels (pure NumPy fallback included)
  optimize.py        batched differential evolution and polishing
  reconcile.py       linear/nonlinear reconciliation and gross-error tests
  monitoring.py      PCA T2/SPE monitoring and simulated plant data
  data/              compact processed ERA5 capacity-factor arrays and metadata
examples/            scripts that regenerate results/ and docs/img/
tools/               weather fetch script and README number checker
tests/               pytest suite with analytic reference checks
docs/                tutorial pages, case study, results reference and figures
results/             JSON/CSV/NPZ outputs with full-precision values
```

## Reproduce

Run `python examples/example_design.py --from-results` to re-score the stored designs without optimising, add validation scores and redraw the case-study figures. See `docs/04_case_study.md` for the full command list.

## Contributing

See `CONTRIBUTING.md`. Run `ruff check .`, `pytest -q` and the example scripts before opening a pull request.

## Citation

If you use this software, please cite it using `CITATION.cff`:

```bibtex
@software{deniz_robust_energy_design_2026,
  author = {Deniz, Kürşat},
  title = {robust-energy-design},
  version = {0.1.0},
  year = {2026},
  url = {https://github.com/Kursat6155/robust-energy-design}
}
```

Weather data: Open-Meteo Historical Weather API (ERA5 reanalysis), CC BY 4.0; see `src/robustdesign/data/weather_metadata.json` for the source citation and processing details.

## Author

Kürşat Deniz — [GitHub](https://github.com/Kursat6155) · [kursatdeniz.me](https://kursatdeniz.me)
