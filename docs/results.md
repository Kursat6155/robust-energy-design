# Results reference

All numbers on this page are generated from fixed-seed example scripts and stored
with full precision in the JSON files under `results/`. Cost numbers are
illustrative assumptions. Re-run the three examples to regenerate them; do not
edit the JSON files by hand.

## Files

| File | Produced by | Contents |
|---|---|---|
| `results/sampling.json` | `examples/example_methods.py` | marginal moments, copula rank correlation, sampler convergence |
| `results/sampling_convergence.csv` | `examples/example_methods.py` | convergence values in tabular form |
| `results/sensitivity.json` | `examples/example_methods.py` | Ishigami and Sobol g Sobol indices, bootstrap intervals, Morris statistics |
| `results/surrogate.json` | `examples/example_methods.py` | held-out surrogate errors, PCE Sobol indices vs sampling/analytic |
| `results/design_results.json` | `examples/example_design.py` | case-study optimiser, validation and test, rule, single-year, tail-convergence, penalty and Sobol results |
| `results/test_lcoh_samples.npz` | `examples/example_design.py` | 10,000 test LCOH values per site and design (float32) |
| `results/reconcile.json` | `examples/example_measurements.py` | linear/nonlinear reconciliation and false-alarm checks |
| `results/monitoring.json` | `examples/example_measurements.py` | simulated PCA, 3-sigma and specific-consumption monitoring results, including chance levels |
| `results/measurement_link.json` | `examples/example_measurements.py` | biased meter design link |

## Part A: method validation

### Sampling

- Analytic marginal mean/variance checks pass for uniform, triangular, truncated
  normal and lognormal distributions.
- Gaussian copula: sample Spearman rank correlation 0.6818 vs analytic 0.6829 for
  normal-score correlation 0.7.
- Mean-estimate convergence on the Sobol g-function with repeated seeds:
  fitted log-log RMSE slopes are -0.543 (Monte Carlo), -0.503 (Latin hypercube)
  and -1.601 (scrambled Sobol). Scrambled Sobol is substantially more accurate at
  the largest sample size; see `docs/img/methods.png`.

### Sensitivity

- Ishigami function ($a=7$, $b=0.1$): analytic $S_1=0.3139$, $S_2=0.4424$,
  $S_3=0$; estimated $S_1=0.3136$, $S_2=0.4421$, $S_3=0.0001$. Analytic
  $S_{T1}=0.5576$, $S_{T2}=0.4424$, $S_{T3}=0.2437$; estimated $S_{T1}=0.5575$,
  $S_{T2}=0.4423$, $S_{T3}=0.2436$. Bootstrap confidence intervals are in
  `results/sensitivity.json`.
- Sobol g-function with $a=(0,0.5,3,9,99)$: estimated $S_1=(0.5878,0.2620,\dots)$
  vs analytic $(0.5868,0.2608,\dots)$; all indices are stored in the JSON.

### Surrogates

Held-out Ishigami test error with a common training set of 200 Latin-hypercube
points and 400 test points:

| Surrogate | RMSE | R² |
|---|---|---|
| Quadratic response surface | 3.1779 | 0.1758 |
| Polynomial chaos (degree 7) | 1.3745 | 0.8458 |
| Gaussian process (own implementation) | 0.3852 | 0.9879 |

With 2,048 training points and degree 9, PCE on Ishigami has test RMSE 0.0481 and
R² 0.99983; its coefficient-based Sobol indices are $S_1=(0.3140,0.4423,0.0000)$,
compared with the sampling estimator $(0.3144,0.4426,0.0005)$ and analytic
$(0.3139,0.4424,0.0000)$. On the three-input Sobol g-function, degree-10 PCE has
test RMSE 0.0362 and R² 0.9977.

## Part B: robust design case

The detailed tables are in `docs/04_case_study.md`; the key numbers are:

- **Typical years:** Puglia 2011, Inner Mongolia 2016, West Texas 2013.
- **Scenarios:** 1,050 optimisation scenarios (seed 101, 2010-2016), 1,050
  validation scenarios (seed 303, 2010-2016), 70 min-max regret scenarios
  (seed 404, 2010-2016), and 10,000 test scenarios (seed 2129, 2017-2019).
- **Validation-selected budget:** population 20, 60 generations, three seeds,
  bounded Nelder-Mead polish with 120-evaluation limit; validation pilot mean LCOH
  6.902722 EUR/kg vs 6.902723 for 24 x 75 (relative difference below 0.0001 %).
  Maximum relative seed cost spread 0.071 %, below the 0.3 % tolerance; backend:
  Numba (`dispatch_backend_used: numba`), with the NumPy fallback tested to agree.
- **Test-set mean LCOH (EUR/kg):** nominal 6.8343, 5.5359, 4.6678; averaged-year
  optimum 6.8752, 5.8082, 5.1568; expected-cost optimum 6.8300, 5.5374, 4.6654;
  CVaR-90 optimum 6.8440, 5.5795, 4.6709.
- **Expected-cost benefit (EUR/kg):** test 0.0043, -0.0015, 0.0024; validation
  0.0017, 0.0211, 0.0033. Full validation and test changes against nominal for
  expected-cost, CVaR-90 and min-max regret are in `docs/04_case_study.md`.
  **CVaR-90 benefit:** 0.0085, 0.0300, 0.0069. **Price of robustness:** 0.0048,
  0.0328, 0.0084 EUR/kg.
- **Averaging artefact:** averaged-year optimum costs 0.0409, 0.2723 and 0.4890
  EUR/kg more than typical-year nominal on test weather. Apparent benefit under
  averaged assumptions minus actual test benefit: 0.0736, 0.4852, 0.6682 EUR/kg.
- **Single-year luck (test mean range, EUR/kg):** Puglia 6.8339-6.8529, Inner
  Mongolia 5.5359-5.6077, West Texas 4.6660-4.7249.
- **Tail convergence (validation CVaR-90 at n = 70, 140, 350, 1,050):** Puglia
  8.0889, 8.0937, 8.0788, 8.0786; Inner Mongolia 7.0397, 7.0281, 7.0260, 7.0242;
  West Texas 5.8286, 5.8418, 5.8262, 5.8232. Seed standard errors are at most
  0.00008 EUR/kg.
- **Rule baseline:** tuned common factor 1.00 at all sites (grid 0.80-2.00);
  fixed 1.10 validation LCOH 6.9483, 5.8876, 4.8102 vs tuned 6.9039, 5.7750, 4.6940
  EUR/kg.
- **Min-max regret reference check:** minimum regret over all designs/scenarios
  +0.0003 EUR/kg (no negative regret).
- **Seed spread:** maximum relative cost spread 0.071 % (West Texas min-max
  regret); no upper bounds active; battery capacity zero at all sites.
- **Dominant Sobol inputs (total order):** discount rate 0.31-0.34, renewable
  capex 0.22-0.25, electrolyser SEC 0.12-0.13, lifetime 0.10-0.11; weather year
  0.005-0.051.
- **Penalty sensitivity:** at 4 EUR/kg Puglia and Inner Mongolia choose zero
  capacity; higher penalties raise served fraction and LCOH; full table in
  `docs/04_case_study.md` and `results/design_results.json`.

Figures: `docs/img/extra_cost.png` (key), `docs/img/lcoh_distributions.png`
(secondary cumulative curves for nominal, averaged-year and expected-cost),
`docs/img/sensitivity_bars.png`, `docs/img/robustness_tradeoff.png`.

## Part C: measurements

- **Linear reconciliation hand example:** reconciled
  $[10.32, 4.04, 6.28, 4.04]$, $\chi^2=0.036$, dof 2, $p=0.9822$; analytic
  covariance matches.
- **Gross error and serial elimination:** 5-flow network bias is detected and the
  biased feed measurement is eliminated; remaining flows recover the true values.
- **False-alarm rate:** 0.056 over 3,000 simulations at nominal 0.05 (binomial
  standard error 0.0040).
- **Nonlinear reconciliation:** consistent constraints residual
  $8.9\times10^{-16}$, $\chi^2=2.20$, dof 3, $p=0.532$.
- **PCA vs 3-sigma and 3-sigma with specific consumption at equal measured
  false-alarm rate (12 repeated fault-free runs of 10,000 samples):** PCA test FAR
  0.00839 ± 0.00031, 6-sensor 3-sigma 0.00813 ± 0.00032, 7-variable with specific
  consumption 0.00822 ± 0.00026; PCA minus 6-sensor +0.00027 ± 0.00048 and
  with-SEC minus 6-sensor +0.00009 ± 0.00026, both not distinguishable from zero.
- **Chance level on 50 fault-free runs (same seeds, onset 100, 100-sample window,
  censored at 200 samples):** detection within 100 samples is 0.56 ± 0.07 for PCA,
  0.62 ± 0.07 for 6-sensor 3-sigma and 0.64 ± 0.07 for 3-sigma + SEC; mean censored
  delays are 99.3 ± 10.4, 95.6 ± 10.5 and 90.9 ± 10.1 samples.
- **Simulated faults (50 replicates; mean censored delay in samples at 200-sample
  end):** sensor bias PCA 0.0, 6-sensor 3-sigma 72.0 ± 9.7, 3-sigma + SEC 0.0;
  sensor drift PCA 2.6 ± 0.1, 6-sensor 16.3 ± 1.0, 3-sigma + SEC 16.9 ± 0.9;
  efficiency loss PCA 7.0 ± 0.3, 6-sensor 36.2 ± 2.7, 3-sigma + SEC 7.2 ± 0.3.
  The 6-sensor 3-sigma detection rate for sensor bias within 100 samples is
  0.72 ± 0.06 against its chance level 0.62 ± 0.07 (paired difference 0.10 ± 0.04).
- **Measurement link:** +8 % hydrogen-flow bias gives apparent 46.30 kWh/kg;
  water-balance reconciliation gives 49.89 kWh/kg (hydrogen flow 200.44 kg/h,
  $\chi^2=62.25$, dof 1), recovering the true design cost to +0.003 % (true
  6.4833 vs optimum 6.4831 EUR/kg). A -8 % power-meter bias cannot be detected by
  the water/hydrogen balance ($\chi^2=0$, $p=1$) because the power meter has no
  redundancy; its biased design has true LCOH 6.4910 vs predicted 6.1411 EUR/kg.
  Full numbers in `results/measurement_link.json`.

Figure: `docs/img/fault_detection.png`.
