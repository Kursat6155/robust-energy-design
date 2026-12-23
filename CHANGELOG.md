# Changelog

## 0.1.0 - 2026-12-23

- Initial release.
- Sampling: Monte Carlo, Latin hypercube and scrambled Sobol samplers with marginals and Gaussian copula rank correlation.
- Sensitivity: Sobol first-order and total indices with bootstrap intervals, Morris screening, analytic test functions.
- Surrogates: polynomial chaos expansion, quadratic response surface and a small Gaussian process.
- Robust design: real typical-year nominal baseline, separate averaged-year sensitivity, hourly rule-based dispatch with optional Numba accelerator and identical NumPy fallback, 1,050 optimisation scenarios, 1,050 validation scenarios, 70-scenario min-max regret set, 10,000-scenario held-out test set, validation-selected optimiser budget, bounded Nelder-Mead polishing, tightened bounds with automatic widening, repeated-seed spreads, expected-cost, CVaR-90 and min-max regret criteria, single-year luck range, validation tail-convergence table, penalty sensitivity and Sobol indices of LCOH.
- Measurement checking: linear and nonlinear data reconciliation, PCA monitoring with repeated equal-false-alarm validation runs, chance-level comparison, 6-sensor and specific-consumption 3-sigma baselines, and an energy-design link.
- `examples/example_design.py --from-results` re-scores the stored designs and redraws the figures without optimising.
- Examples, figures, project poster, documentation and tests.
