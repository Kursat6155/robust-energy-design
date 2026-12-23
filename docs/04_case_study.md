# Case study: robust design at three sites on held-out scenarios

## Prerequisites and reading path

Read `00_basics.md`, `01_sampling_and_sensitivity.md` and `02_robust_design.md`
first. This page applies the methods to the hydrogen plant at Puglia (Italy),
Xilinhot in Inner Mongolia (China) and West Texas (USA). All cost numbers are
**illustrative assumptions**, not a forecast. The weather is historical ERA5
reanalysis from Open-Meteo (CC BY 4.0). The plant has no electricity grid
connection and cannot import electricity; unmet hydrogen demand can be bought at
the illustrative penalty price of 12 EUR/kg.

## What was run

- **Sites and typical years:** the real calendar year in 2010-2016 closest to the
  multi-year monthly mean PV and wind capacity factors was selected for each site.
  The selected typical years are **Puglia 2011, Inner Mongolia 2016 and West Texas
  2013**. The nominal design is optimised on that real year with central inputs.
- **Averaged-year design:** a separate design is optimised on the hour-by-hour
  mean of 2010-2016 capacity factors. It is not used as the baseline. It shows how
  much an apparent benefit of robust optimisation can come only from using a
  smoothed synthetic year.
- **Scenarios:** 1,050 optimisation scenarios per site (150 per weather year,
  2010-2016, seed 101), 1,050 validation scenarios (seed 303, 2010-2016), a
  70-scenario min-max regret set (10 per year, seed 404) and 10,000 held-out test
  scenarios per site (years 2017-2019, seed 2129). Weather years 2017-2019 are
  used only in the reported test set. An earlier version with 140 optimisation
  scenarios had already been scored on 2017-2019 weather (another scenario seed),
  so those weather years were not completely unseen during development; the
  reason for the change to 1,050 scenarios was a check on 2010-2016 scenarios,
  and no design or setting was fitted to 2017-2019 data.
- **Optimiser budget:** differential evolution (`current-to-best/1/bin`) followed
  by bounded Nelder-Mead polishing in normalised coordinates, with the same
  polishing limit (120 model evaluations) for every criterion. The budget was
  selected on the validation set: population 20 x 60 generations gave validation
  mean LCOH 6.902722 EUR/kg for Puglia expected-cost, and population 24 x 75 gave
  6.902723 EUR/kg (relative difference below 0.0001 %, far inside the 0.5 %
  tolerance), so the smaller budget 20 x 60 was selected. Three seeds (11, 29, 47)
  were run for every criterion; no upper bound was active, and the largest seed
  cost spread was 0.071 % (West Texas min-max regret), below the 0.3 % tolerance.
  Equal budgets mean equal population, generations, seed count, initial sampling
  and polishing limit; annual dispatch evaluations differ with the scenario-set
  size (1 for nominal and averaged-year, 1,050 for expected-cost and CVaR-90, 70
  for min-max regret).
- **Reference optima:** min-max regret uses 70 scenario optima per site, each
  optimised with the same budget, polishing limit and three seeds. The smallest
  regret across all reported designs and scenarios is +0.0003 EUR/kg, so all
  regrets are non-negative as required.
- **Backend:** the design optimisation runs and stored test results in this
  release were produced with the Numba dispatch backend; the pure NumPy fallback
  is tested to agree with it and reproduces the stored test values in the
  `--from-results` re-scoring check.

## Results

### Test-set distributions (EUR/kg)

The table gives the mean, P10/P50/P90 and CVaR-90 of LCOH over the 10,000 test
scenarios per site, the mean served fraction, the price of robustness and the
paired mean difference from the nominal design with its standard error. Negative
benefit means the design is worse than nominal.

| Site | Design | Mean | P10 | P50 | P90 | CVaR-90 | Served | Price | Benefit mean | Benefit CVaR | Mean diff SE | Distinguishable? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Puglia | Nominal (typical year) | 6.8343 | 6.0128 | 6.7952 | 7.7028 | 8.0589 | 0.804 | 0.0000 | 0.0000 | 0.0000 | - | - |
| Puglia | Averaged-year optimum | 6.8752 | 6.0481 | 6.8395 | 7.7522 | 8.1127 | 0.808 | 0.0354 | -0.0409 | -0.0538 | 0.0003 | yes |
| Puglia | Expected-cost optimum | 6.8300 | 6.0124 | 6.7922 | 7.6949 | 8.0503 | 0.803 | 0.0048 | 0.0043 | 0.0085 | 0.0001 | yes |
| Puglia | CVaR-90 optimum | 6.8440 | 6.0466 | 6.8075 | 7.6842 | 8.0222 | 0.777 | 0.0274 | -0.0097 | 0.0367 | 0.0006 | yes |
| Puglia | Min-max regret | 6.8228 | 5.9605 | 6.7832 | 7.7381 | 8.1123 | 0.828 | 0.0359 | 0.0115 | -0.0535 | 0.0006 | yes |
| Puglia | Worst single year | 6.8529 | 6.0141 | 6.8150 | 7.7462 | 8.1145 | 0.820 | 0.0123 | -0.0186 | -0.0556 | 0.0005 | yes |
| Inner Mongolia | Nominal (typical year) | 5.5359 | 4.6707 | 5.5007 | 6.4368 | 6.8252 | 0.941 | 0.0000 | 0.0000 | 0.0000 | - | - |
| Inner Mongolia | Averaged-year optimum | 5.8082 | 4.9061 | 5.7745 | 6.7417 | 7.1343 | 0.909 | 0.3294 | -0.2723 | -0.3090 | 0.0012 | yes |
| Inner Mongolia | Expected-cost optimum | 5.5374 | 4.6902 | 5.5061 | 6.4241 | 6.7953 | 0.929 | 0.0328 | -0.0015 | 0.0300 | 0.0005 | yes |
| Inner Mongolia | CVaR-90 optimum | 5.5795 | 4.7462 | 5.5485 | 6.4498 | 6.8113 | 0.912 | 0.0917 | -0.0436 | 0.0139 | 0.0009 | yes |
| Inner Mongolia | Min-max regret | 5.5685 | 4.7271 | 5.5401 | 6.4514 | 6.8377 | 0.939 | 0.0825 | -0.0326 | -0.0125 | 0.0007 | yes |
| Inner Mongolia | Worst single year | 5.6077 | 4.7725 | 5.5773 | 6.4821 | 6.8433 | 0.914 | 0.1175 | -0.0718 | -0.0181 | 0.0009 | yes |
| West Texas | Nominal (typical year) | 4.6678 | 3.9164 | 4.6333 | 5.4654 | 5.7948 | 0.952 | 0.0000 | 0.0000 | 0.0000 | - | - |
| West Texas | Averaged-year optimum | 5.1568 | 4.3292 | 5.1310 | 6.0161 | 6.3509 | 0.872 | 0.5229 | -0.4890 | -0.5561 | 0.0026 | yes |
| West Texas | Expected-cost optimum | 4.6654 | 3.9150 | 4.6291 | 5.4620 | 5.7879 | 0.948 | 0.0084 | 0.0024 | 0.0069 | 0.0002 | yes |
| West Texas | CVaR-90 optimum | 4.6709 | 3.9205 | 4.6347 | 5.4618 | 5.7890 | 0.944 | 0.0169 | -0.0031 | 0.0058 | 0.0004 | yes |
| West Texas | Min-max regret | 4.7191 | 3.9646 | 4.6854 | 5.5247 | 5.8539 | 0.955 | 0.0729 | -0.0514 | -0.0590 | 0.0007 | yes |
| West Texas | Worst single year | 4.7249 | 3.9645 | 4.6899 | 5.5288 | 5.8715 | 0.961 | 0.0530 | -0.0571 | -0.0766 | 0.0005 | yes |

“Distinguishable?” compares the paired mean difference with two standard errors.
All listed differences exceed two standard errors, but the magnitudes are what
matter: the expected-cost design changes the mean by at most 0.0043 EUR/kg in
magnitude, and the CVaR-90 differences have paired bootstrap standard errors of
0.0003, 0.0015 and 0.0007 EUR/kg for the expected-cost design at Puglia, Inner
Mongolia and West Texas.

About 5-20 % of the hydrogen is bought at the 12 EUR/kg penalty price rather than
produced: the nominal design's served fraction is 0.804, 0.941 and 0.952 at the
three sites, and the expected-cost design's is 0.803, 0.929 and 0.948. Mean unmet
demand (nominal / expected-cost design) is 345,870 / 347,513 kg/year in Puglia,
105,073 / 127,326 kg/year in Inner Mongolia and 85,860 / 93,208 kg/year in West
Texas.

### Validation and test changes against nominal (EUR/kg)

Each entry is the design's value minus the nominal design's value, so a negative
number means a lower cost than nominal. Validation uses the 1,050 scenarios for
2010-2016; test uses the 10,000 scenarios for 2017-2019.

| Site | Design | Validation Δmean | Validation ΔCVaR-90 | Test Δmean | Test ΔCVaR-90 |
|---|---|---|---|---|---|
| Puglia | Expected-cost | -0.0017 | -0.0057 | -0.0043 | -0.0085 |
| Puglia | CVaR-90 | +0.0207 | -0.0377 | +0.0097 | -0.0367 |
| Puglia | Min-max regret | +0.0496 | +0.1086 | -0.0115 | +0.0535 |
| Inner Mongolia | Expected-cost | -0.0211 | -0.0690 | +0.0015 | -0.0300 |
| Inner Mongolia | CVaR-90 | -0.0013 | -0.0894 | +0.0436 | -0.0139 |
| Inner Mongolia | Min-max regret | +0.0086 | -0.0122 | +0.0326 | +0.0125 |
| West Texas | Expected-cost | -0.0033 | -0.0089 | -0.0024 | -0.0069 |
| West Texas | CVaR-90 | +0.0007 | -0.0105 | +0.0031 | -0.0058 |
| West Texas | Min-max regret | +0.0528 | +0.0540 | +0.0514 | +0.0590 |

For Inner Mongolia the expected-cost design lowers the validation mean by
0.0211 EUR/kg on 2010-2016, but its test mean change on 2017-2019 is +0.0015
EUR/kg, so the mean gain did not carry over to later years. Its validation
CVaR-90 change of -0.0690 EUR/kg also becomes -0.0300 EUR/kg on test. These are
observations; no cause is inferred. The min-max regret design's Puglia mean
change also changes sign between validation (+0.0496) and test (-0.0115).

### Main finding: averaging the weather dominates; uncertainty optimisation is small

The largest design error in this case is sizing on the smoothed average year. On
held-out real weather its mean LCOH is 0.0409, 0.2723 and 0.4890 EUR/kg **higher**
than the typical-year nominal design (Puglia, Inner Mongolia, West Texas), and its
CVaR-90 is 0.0538, 0.3090 and 0.5561 EUR/kg higher.

Using a real typical year as the nominal baseline, the expected-cost design
reduces mean test LCOH by 0.0043 and 0.0024 EUR/kg in Puglia and West Texas, and
increases it by 0.0015 EUR/kg in Inner Mongolia; its CVaR-90 reductions are 0.0085,
0.0300 and 0.0069 EUR/kg. The price of robustness under nominal assumptions is
0.0048, 0.0328 and 0.0084 EUR/kg (0.07 %, 0.62 % and 0.19 % of the nominal cost).
In plain terms, **once a real weather year is used, optimising for uncertain costs
and weather buys a few tenths of a cent per kg of mean cost and at most three
cents per kg of tail cost in this illustrative case**.

At 1,050 training scenarios the CVaR-90 design lowers its own tail objective
relative to nominal at all three sites (CVaR-90 benefit +0.0367, +0.0139 and
+0.0058 EUR/kg). It pays for that with a higher mean test cost at all sites
(mean benefit -0.0097, -0.0436 and -0.0031 EUR/kg) and a price of robustness of
0.0274, 0.0917 and 0.0169 EUR/kg.
The expected-cost design has a lower test CVaR-90 than the CVaR-90 design in Inner
Mongolia and West Texas (by 0.0160 and 0.0011 EUR/kg) and a higher one in Puglia
(by 0.0281 EUR/kg). Min-max regret reduces mean cost only in Puglia (+0.0115 EUR/kg) while
raising it in Inner Mongolia and West Texas, worsens CVaR-90 at all three sites,
and has a price of robustness of 0.0359, 0.0825 and 0.0729 EUR/kg.

### Averaged-year baseline: how much apparent benefit came from smoothing

| Site | Nominal LCOH under averaged-year assumptions | Averaged-year optimum under averaged-year assumptions | Apparent benefit under averaged assumptions | Actual test mean benefit of averaged-year optimum | Apparent minus actual |
|---|---|---|---|---|---|
| Puglia | 6.2966 | 6.2639 | 0.0327 | -0.0409 | 0.0736 |
| Inner Mongolia | 4.9853 | 4.7725 | 0.2128 | -0.2723 | 0.4852 |
| West Texas | 3.9404 | 3.7612 | 0.1792 | -0.4890 | 0.6682 |

Averaging hourly weather removes calm and cloudy spells. The averaged-year optimum
looks cheaper under the averaged assumptions (positive apparent benefit in the
table), but on the real held-out test weather years it costs 0.0409, 0.2723 and
0.4890 EUR/kg **more** than the typical-year nominal design. Using it as the
nominal baseline would have overstated the expected-cost design's mean benefit by
the same 0.04-0.49 EUR/kg. The apparent-minus-actual column (0.0736, 0.4852 and
0.6682 EUR/kg) shows how much of the averaged-year optimum's apparent gain came
only from smoothing the weather.

### Single-year luck

Optimising the nominal design separately on each calendar year 2010-2016 with
central inputs, then evaluating all seven designs on the 10,000 test scenarios:

| Site | Single-year test mean range (EUR/kg) | Worst year by mean | Expected-cost mean (EUR/kg) | Single-year test CVaR-90 range (EUR/kg) |
|---|---|---|---|---|
| Puglia | 6.8339-6.8529 | 2016 | 6.8300 | 8.0415-8.2022 |
| Inner Mongolia | 5.5359-5.6077 | 2011 | 5.5374 | 6.8207-6.8980 |
| West Texas | 4.6660-4.7249 | 2010 | 4.6654 | 5.7877-5.8715 |

Choosing a single calendar year changes the held-out test mean by 0.019, 0.072 and
0.059 EUR/kg (range width) across the three sites. The expected-cost test mean lies
below the single-year range in Puglia and West Texas and 0.0015 EUR/kg above its
minimum in Inner Mongolia. This is the largest year-choice penalty after the
averaged-year mistake, but it is still much smaller than the averaged-year cost
increase. The “worst single year” in the table is identified from the test
results, so its test cost is an upper end of the single-year range; it is a
reporting label, not a design rule.

### How many scenarios does a tail criterion need?

The CVaR-90 design was optimised on the first n balanced scenarios of the
optimisation set (fresh Latin-hypercube draws with seed 101) and evaluated on the
separate 1,050-scenario validation set; values are mean validation CVaR-90 over
three seeds (seed standard errors are at most 0.00008 EUR/kg):

| Optimisation scenarios n | Puglia | Inner Mongolia | West Texas |
|---|---|---|---|
| 70 | 8.0889 | 7.0397 | 5.8286 |
| 140 | 8.0937 | 7.0281 | 5.8418 |
| 350 | 8.0788 | 7.0260 | 5.8262 |
| 1,050 | 8.0786 | 7.0242 | 5.8232 |

Too few scenarios leave the out-of-sample tail estimate off by up to 0.015 EUR/kg
(n=70 versus n=1,050 at Inner Mongolia; 0.010 at Puglia and 0.005 at West Texas),
and the change from 140 to 1,050 is up to 0.019 EUR/kg (West Texas). Seed spread does not
reveal this error: the three seeds agree closely at every n because they converge
to the same (possibly wrong) finite-sample tail optimum. A tail criterion needs
several hundred scenarios or more, and validation on a separate scenario set.

### Design capacities

| Site | Design | PV (MW) | Wind (MW) | Battery (MWh) | Electrolyser (MW) | Tank (kg) |
|---|---|---|---|---|---|---|
| Puglia | Nominal (typical year) | 77.59 | 0.00 | 0.00 | 28.97 | 4,227 |
| Puglia | Averaged-year optimum | 81.37 | 0.00 | 0.00 | 28.18 | 2,747 |
| Puglia | Expected-cost optimum | 77.03 | 0.00 | 0.00 | 29.29 | 3,913 |
| Puglia | CVaR-90 optimum | 70.61 | 0.00 | 0.00 | 28.65 | 3,478 |
| Puglia | Min-max regret | 75.95 | 4.39 | 0.00 | 29.22 | 3,707 |
| Puglia | Worst single year (2016) | 82.42 | 0.00 | 0.00 | 29.58 | 3,679 |
| Inner Mongolia | Nominal (typical year) | 48.46 | 20.89 | 0.00 | 24.16 | 8,811 |
| Inner Mongolia | Averaged-year optimum | 33.77 | 30.06 | 0.00 | 19.57 | 7,186 |
| Inner Mongolia | Expected-cost optimum | 52.32 | 16.89 | 0.00 | 25.57 | 6,386 |
| Inner Mongolia | CVaR-90 optimum | 55.21 | 13.36 | 0.00 | 26.46 | 4,702 |
| Inner Mongolia | Min-max regret | 51.47 | 18.95 | 0.00 | 26.74 | 5,622 |
| Inner Mongolia | Worst single year (2011) | 58.40 | 12.75 | 0.00 | 26.00 | 4,057 |
| West Texas | Nominal (typical year) | 35.68 | 20.00 | 0.00 | 20.56 | 8,895 |
| West Texas | Averaged-year optimum | 21.06 | 26.14 | 0.00 | 14.76 | 4,014 |
| West Texas | Expected-cost optimum | 35.42 | 19.58 | 0.00 | 20.80 | 8,026 |
| West Texas | CVaR-90 optimum | 35.71 | 18.94 | 0.00 | 21.11 | 7,063 |
| West Texas | Min-max regret | 34.68 | 22.01 | 0.00 | 21.49 | 5,769 |
| West Texas | Worst single year (2010) | 35.35 | 20.51 | 0.00 | 20.54 | 14,756 |

### Repeated-seed spread

The largest relative cost spread across the three seeds is 0.071 % (West Texas
min-max regret), and the largest design range relative to its best value is small;
every criterion is far below the 0.3 % seed-spread tolerance. Battery capacity is
at its lower bound of zero at all sites; wind is zero in Puglia; no selected design
is near an upper bound. The reported design for each site and criterion is the
best polished seed.

### Engineering rule baseline

Scaling the nominal design by one common factor was tuned on the validation set
over the grid 0.80-2.00 in steps of 0.05. The best factor is 1.00 at all three
sites (validation mean LCOH 6.9039, 5.7750 and 4.6940 EUR/kg); the fixed 1.10
oversizing rule gives 6.9483, 5.8876 and 4.8102 EUR/kg, worse at every site. Thus
the simple engineering rule chooses no oversizing on validation and reduces to the
nominal design; the optimised designs remain the stronger baseline.

### Penalty-price sensitivity (nominal design optimised again)

LCOH (EUR/kg) and served fraction for the nominal design re-optimised at each
penalty price on the central typical year:

| Site | 4 EUR/kg | 8 EUR/kg | 12 EUR/kg | 20 EUR/kg | 32 EUR/kg |
|---|---|---|---|---|---|
| Puglia | 4.000 / 0.000 | 5.566 / 0.729 | 6.483 / 0.810 | 7.623 / 0.910 | 8.244 / 0.974 |
| Inner Mongolia | 4.000 / 0.000 | 4.936 / 0.876 | 5.266 / 0.939 | 5.590 / 0.975 | 5.867 / 0.979 |
| West Texas | 3.535 / 0.716 | 4.125 / 0.927 | 4.352 / 0.958 | 4.627 / 0.977 | 4.856 / 0.982 |

At 4 EUR/kg the design chooses zero capacity in Puglia and Inner Mongolia (buy all
unmet demand at the penalty price); West Texas keeps a partial plant with served
fraction 0.716. Higher penalty prices raise served fraction and LCOH. The central
12 EUR/kg result depends materially on this illustrative penalty assumption.

### Which uncertainty matters most for the chosen design?

Sobol indices of LCOH for the expected-cost design per site (Saltelli/Jansen
estimator, `S1` first-order and `ST` total-order, `n_base=1024`, 14,336 model
evaluations per site, weather year discrete uniform over 2017-2019):

| Site | Dominant inputs (total-order ST) |
|---|---|
| Puglia | Discount rate 0.330, renewable capex 0.217, electrolyser SEC 0.120, lifetime 0.107, electrolyser capex 0.097, PV bias 0.066, weather year 0.040 |
| Inner Mongolia | Discount rate 0.339, renewable capex 0.251, electrolyser SEC 0.128, lifetime 0.111, electrolyser capex 0.070, wind bias 0.040, PV bias 0.030 |
| West Texas | Discount rate 0.311, renewable capex 0.231, electrolyser SEC 0.121, lifetime 0.103, wind bias 0.070, electrolyser capex 0.057, weather year 0.051 |

Financing (discount rate and lifetime) and equipment cost (renewable and
electrolyser capex) dominate the cost spread. Most of that spread comes from
assumptions that sizing cannot remove; weather year is much smaller (ST 0.005-0.051).
Electrolyser specific consumption is the next largest input (ST 0.12-0.13).

### Measurement link

The separate link study in `results/measurement_link.json` uses the central
nominal scenario at Puglia with its own fixed optimisation settings:

- A hydrogen flow meter reading **+8 % high** gives an apparent specific
  consumption of 46.30 kWh/kg instead of 50 kWh/kg. The biased design has PV
  77.26 MW, electrolyser 27.82 MW and tank 4,493 kg versus true design PV 77.57
  MW, electrolyser 28.96 MW, tank 4,229 kg. Its predicted LCOH is 6.1670 EUR/kg
  against a true LCOH of 6.4903 EUR/kg: the predicted cost is about 4.9 % too low,
  but the true cost is 0.0072 EUR/kg (0.11 %) above the true optimum of 6.4831
  EUR/kg because the design still accepts unmet demand at the penalty price.
- The stoichiometric water balance $W = 8.94 H$ detects the mismatch: $\chi^2 =
  62.25$ on 1 degree of freedom, $p \approx 0$. Weighted least squares recovers
  hydrogen flow 200.44 kg/h and specific consumption 49.89 kWh/kg. Re-optimising
  with that value gives PV 77.42 MW, electrolyser 28.92 MW, tank 4,230 kg and
  true LCOH 6.4833 EUR/kg, 0.003 % above the true optimum.
- A power meter reading **-8 % low** gives apparent 46.0 kWh/kg, predicted LCOH
  6.1411 EUR/kg and true LCOH 6.4910 EUR/kg (0.0079 EUR/kg, 0.12 %, above the true
  optimum). The water/hydrogen balance does not involve the power meter:
  $\chi^2 = 0$, $p = 1$, and with no redundant power measurement reconciliation
  cannot detect or correct it. With one balance the z-test also cannot attribute
  the hydrogen-meter error between hydrogen and water meters (standardised
  residuals have equal magnitude ±7.89); weighted least squares still recovers
  hydrogen because the assumed variances differ, and serial elimination removes
  the water measurement first.

## Limitations and threats to validity

- Costs, penalty, lifetimes and uncertainty ranges are illustrative. The result
  that robust optimisation brings little benefit is conditional on those numbers
  and on the rule-based dispatch, not a general statement about energy systems.
- Battery replacement within the asset life is not modelled; battery and tank
  start empty; there is no minimum electrolyser load; PV uses horizontal
  irradiance without tilt; water and grid connection costs are absent.
- Wind is the ERA5 grid-cell wind at 100 m. The mean Puglia wind capacity factor
  is about 0.10, below a good real wind site; this affects the site comparison.
- The nominal design on one real typical year is still a single-year choice; the
  test set covers 2017-2019 only, and climate change is not represented.
- The min-max regret finite set has 70 scenarios; a different finite set would
  change the design.
- The link optimisation in Part C used a different budget (pop 20, gen 40) from
  the main design study (pop 20, gen 60, with Nelder-Mead polishing); both use
  fixed seeds and are reported separately.
- The test set is used once for all final reported comparisons, and no design or
  setting was fitted to 2017-2019 data. As disclosed in “What was run”, an earlier
  version with 140 optimisation scenarios had been scored on 2017-2019 weather
  with another scenario seed before the scenario count was changed.

## Reproduce

```
python examples/example_methods.py
python examples/example_design.py
python examples/example_design.py --from-results
python examples/example_measurements.py
python tools/check_readme.py
```

The first command writes the method validation results, the second writes
`results/design_results.json` and the figures (the key figure is
`docs/img/extra_cost.png`; the cumulative curves are `docs/img/lcoh_distributions.png`),
and the third re-scores the stored designs on validation and test sets, checks
the stored test values, adds validation scores to the JSON and redraws the four
design figures without optimising. The fourth writes `results/reconcile.json`,
`results/monitoring.json`, `results/measurement_link.json` and the fault-detection
figure.
