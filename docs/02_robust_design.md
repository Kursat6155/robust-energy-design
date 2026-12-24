# Robust design of an off-grid hydrogen plant

## Prerequisites and reading path

Read `00_basics.md` and `01_sampling_and_sensitivity.md` first. You need the ideas
of uncertain inputs, scenario sampling and variance-based sensitivity. This page
builds the robust design case: a model of an off-grid green hydrogen plant, the
uncertain inputs, the five design criteria and the way designs are compared on
held-out scenarios.

**All cost numbers in this case are ILLUSTRATIVE assumptions.** They are chosen to
demonstrate the method, not to forecast a real project.

## The plant in plain words

A plant must supply a constant hydrogen demand of 200 kg/h (1,752 t/year) using:

- solar PV and wind turbines;
- an electrolyser that converts electricity to hydrogen;
- a battery for short-term electricity storage;
- a pressurised hydrogen tank for hydrogen storage.

The plant has no electricity grid connection and cannot import electricity. When
renewable power is short, the battery discharges to the electrolyser and then the
tank supplies hydrogen. Any remaining hydrogen demand is bought at a penalty price
(illustrative central value 12 EUR/kg); this purchase is the only external supply.
The five design variables are:

| Variable | Unit | Search bounds |
|---|---|---|
| PV capacity | MW | 0 to 150 |
| Wind capacity | MW | 0 to 100 |
| Battery energy capacity | MWh | 0 to 300 |
| Electrolyser rating | MW | 0 to 60 |
| Hydrogen tank capacity | kg | 0 to 60,000 |

The lower bounds of zero are physical non-negativity constraints. The upper bounds
are 2-9 times the typical optima found here. After optimisation, any design within
2 % of an upper bound triggers an automatic doubling of that variable's upper bound
and a re-run with the widened box; no reported design sits close to an upper bound.

## Weather data

Hourly weather for 2010-2019 was downloaded from the Open-Meteo Historical Weather
API, which serves ERA5 reanalysis data under CC BY 4.0. The three sites are:

- Puglia (southern Italy): 41.46 N, 15.55 E;
- Xilinhot (Inner Mongolia, China): 43.93 N, 116.08 E;
- West Texas (USA): 31.85 N, 102.37 W.

The API documentation states that `shortwave_radiation` is the mean of the preceding
hour, while temperature and wind speed are instantaneous at the timestamp. The
processing script `tools/fetch_weather.py` shifts radiation by one timestamp so that
the radiation value used for the hour beginning at timestamp $h$ is the value
labelled $h+1$. Temperature and wind speed are used at timestamp $h$. Leap day
(29 February in 2012 and 2016) is removed so each year has 8,760 hours. The rules
of the terms page were checked before committing the compact processed capacity-factor
arrays in `src/robustdesign/data/`.

### PV model

For horizontal global irradiance $G$ (W/m²) and ambient temperature $T_a$ (°C):

$$
T_{\text{cell}} = T_a + \frac{45 - 20}{800} G,
\qquad
CF_{\text{PV}} = \mathrm{clip}\left(\frac{G}{1000}\left[1 - 0.004(T_{\text{cell}} - 25)\right](1 - 0.14),\thinspace 0,\thinspace 1\right).
$$

The 14 % loss factor represents wiring, inverter, soiling and availability losses
(performance ratio 0.86). Tilt and transposition are not modelled, so fixed-tilt
systems would produce somewhat more energy than this horizontal-plane model.

### Wind model

Wind speed at 100 m is taken directly from the ERA5 `wind_speed_100m` variable, so
the hub height is 100 m with no vertical shear extrapolation. The capacity factor
uses a cubic power curve between cut-in 3 m/s and rated 12 m/s, rated operation from
12 to 25 m/s, and zero outside 3-25 m/s:

$$
CF_{\text{wind}}(v) =
\begin{cases}
0, & v \le 3 \text{ or } v > 25,\\
\dfrac{v^3 - 3^3}{12^3 - 3^3}, & 3 < v < 12,\\
1, & 12 \le v \le 25.
\end{cases}
$$

The annual mean capacity factors are shown in `results/design_results.json` and in
`src/robustdesign/data/weather_metadata.json`. They differ substantially by site and climate.

## Hourly rule-based dispatch

At each hour, with generation $G$ (MW), demand $D$ (kg/h), effective electrolyser
specific consumption $s$ (MWh/kg), electrolyser rating $E$ (MW), battery energy
$E_{\text{bat}}$ (MWh), battery capacity $B$ (MWh) and tank inventory $H$ (kg):

1. **Direct electrolysis.** The power used for current demand is
   $P_{\text{direct}} = \min(G,\thinspace \min(Ds,\thinspace E))$. The remaining power deficit is
   $P_{\text{gap}} = \min(Ds,E) - P_{\text{direct}}$; remaining surplus is
   $G - P_{\text{direct}}$.
2. **Battery.** Surplus charges the battery up to its power limit $0.5B$ MW (a
   2-hour battery) and energy headroom, with one-way efficiency
   $\eta = \sqrt{\eta_{\text{rt}}}$, so stored energy rises by $\eta P_{\text{charge}}$.
   A deficit gap is met by battery discharge up to $0.5B$ MW and available stored
   energy; delivering $P_{\text{dis}}$ removes $P_{\text{dis}}/\eta$ from storage.
3. **Extra hydrogen.** Surplus remaining after battery charging produces extra
   hydrogen up to spare electrolyser rating $E - P_{\text{direct}}$ and tank
   headroom. The remainder is curtailed.
4. **Hydrogen service.** Electrolysis supplies $(P_{\text{direct}}+P_{\text{dis}})/s$
   kg/h. A remaining deficit is discharged from the tank. Any remaining deficit is
   unmet demand and is bought at the penalty price $\pi_{\text{pen}}$ (central
   assumption 12 EUR/kg). The tank has no leakage and no minimum electrolyser load.
5. Both battery and tank start empty each year. The annual served fraction is
   1 minus unmet demand divided by annual demand.

The model conserves energy and mass. The production code tracks the residuals of
the electricity balance, electrolysis power, hydrogen mass, tank balance and
battery balance; unit tests require all residuals to be below 1e-6. It also tests
the full-system balance

$$
\text{generation} = \text{electrolyser energy} + \text{battery losses} + \text{curtailment} + \Delta(\text{stored battery energy}),
$$

which catches errors that the simpler balance cannot see. The dispatch is a
rule-based heuristic, not a least-cost linear programme or model predictive
controller, so another operating rule could give a different cost.

The pure NumPy dispatch and an optional Numba dispatch kernel (`pip install -e ".[fast]"`)
implement the same rules; tests compare the two paths. The backend used for the
reported results is recorded in `results/design_results.json`.

## Annualised cost and LCOH

For each component $j$, capital cost is $C_j$ and annual fixed O&M is a fraction
$f_j$ of $C_j$. The capital recovery factor for discount rate $r$ and project
lifetime $L$ is

$$
\text{CRF}(r,L) = \frac{r(1+r)^L}{(1+r)^L - 1}.
$$

Annual cost and levelised cost of hydrogen are

$$
C_{\text{annual}} = \text{CRF}\sum_j C_j + \sum_j f_j C_j + \pi_{\text{pen}} M_{\text{unmet}},
\qquad
\text{LCOH} = \frac{C_{\text{annual}}}{D \cdot 8760}.
$$

The lifetime-average electrolyser specific consumption accounts for degradation:

$$
s_{\text{eff}} = s_0 \left(1 + d \frac{L-1}{2}\right).
$$

Illustrative central values are PV 650 EUR/kW, wind 1,200 EUR/kW, battery
250 EUR/kWh, electrolyser 600 EUR/kW, tank 400 EUR/kg, fixed O&M fractions 1.5 %,
2.0 %, 1.5 %, 3.0 %, 1.0 % of capex per year, discount rate 6 %, lifetime 20 years,
specific consumption 50 kWh/kg and degradation 0.4 %/yr.

## Uncertain inputs

There are 12 uncertain inputs. All ranges are illustrative assumptions; the JSON
metadata records the marginal type, parameters and reason for each.

| Input | Distribution | Central | Unit | Reason |
|---|---|---|---|---|
| Renewable capex multiplier | triangular(0.8, 1.0, 1.3) | 1.0 | - | illustrative capex range |
| Battery capex | triangular(180, 250, 350) | 250 | EUR/kWh | illustrative |
| Electrolyser capex | triangular(400, 600, 900) | 600 | EUR/kW | illustrative |
| Discount rate | triangular(0.04, 0.06, 0.10) | 0.06 | 1/yr | illustrative financing range |
| Project lifetime | triangular(15, 20, 30) | 20 | yr | illustrative |
| Electrolyser SEC | triangular(45, 50, 58) | 50 | kWh/kg | illustrative |
| Degradation | triangular(0.002, 0.004, 0.008) | 0.004 | 1/yr | illustrative |
| Battery round-trip efficiency | triangular(0.85, 0.90, 0.95) | 0.90 | - | illustrative |
| PV model bias | truncated normal(1.0, 0.06, 0.85, 1.15) | 1.0 | - | model/soiling bias |
| Wind model bias | truncated normal(1.0, 0.10, 0.75, 1.25) | 1.0 | - | model/hub-height bias |
| Demand level | triangular(0.85, 1.0, 1.15) | 1.0 | - | illustrative |
| Weather year | discrete uniform over the relevant year set | - | yr | ERA5 historical years |

## Scenario splitting

Scenarios are split before any design is evaluated on them:

- **Optimisation set:** 1,050 Latin-hypercube scenarios per site with weather years
  2010-2016, balanced 150 per year, seed 101. Used to optimise expected-cost and
  CVaR-90 designs. Scenario-optimal reference costs for min-max regret use a
  separate finite set of 70 scenarios (10 per year, seed 404, years 2010-2016) and
  are obtained by separate differential-evolution runs for each scenario and site.
  The min-max regret design itself is optimised over that 70-scenario set.
- **Validation set:** 1,050 scenarios per site (seed 303, years 2010-2016). Used to
  choose the optimiser budget and to tune the engineering oversizing rule, and for
  the out-of-sample tail-convergence table (CVaR-90 design trained on 70, 140, 350
  or 1,050 scenarios and scored on the validation set). It is not used in the
  reported test numbers. The budget check trains on 140 validation scenarios and
  scores on all 1,050 validation scenarios, comparing population 20 x 60 generations
  with 24 x 75 and selecting the smaller budget whose validation mean LCOH is within
  0.5 % relative of the best candidate. In the reported run both candidates scored
  6.90272 EUR/kg and 20 x 60 was selected.
- **Test set:** 10,000 scenarios per site (seed 2129, years 2017-2019). Used once
  for the final reported distributions, paired comparisons, price of robustness and
  benefit; no design or setting was fitted to these scenarios. As disclosed in
  `04_case_study.md`, an earlier version with 140 optimisation scenarios had been
  scored on 2017-2019 weather with another scenario seed before the change to
  1,050 scenarios was made on 2010-2016 evidence.

### Nominal typical year and averaged-year sensitivity

The main nominal baseline is not a synthetic averaged year. For each site, the
calendar year in 2010-2016 whose 12 monthly mean PV and 12 monthly mean wind
capacity factors have the smallest root-mean-square standardised distance to the
2010-2016 monthly means is selected as the site's real typical year. The selected
years and distances are stored in `src/robustdesign/data/weather_metadata.json`. The nominal
design is optimised for central inputs on that real typical year.

A separate **averaged-year optimum** is optimised on the hour-by-hour mean of
2010-2016 capacity factors. Averaging removes calm and cloudy spells, so it can
make a design look better than any real calendar year. This design is kept and
reported alongside the main designs, not used as the baseline. The JSON records
the LCOH under averaged-year assumptions and under the real typical year, and the
difference between apparent benefit under averaged assumptions and actual test
benefit, so readers can see how much came only from averaging. The price of
robustness is always measured at central inputs with the real typical year.

## Criteria

Let $\ell(x,s)$ be the LCOH of design $x$ in scenario $s$.

- **Nominal:** minimise $\ell(x, s_{\text{central}})$ on the real typical calendar
  year selected for the site.
- **Averaged-year optimum:** minimise $\ell(x, s_{\text{central}})$ on the hourly
  mean of 2010-2016 capacity factors; reported separately to isolate the effect of
  smoothing weather.
- **Expected-cost:** minimise the sample mean of $\ell(x,s)$ over the 1,050
  optimisation scenarios.
- **CVaR-90:** minimise the upper-tail conditional value at risk at level 0.90,
  defined as the mean of the worst 10 % of outcomes and estimated here by the mean
  of the worst $\lceil 0.1 S\rceil$ scenarios (105 of the 1,050 optimisation
  scenarios). The convex representation and linear-programming form of CVaR are
  from Rockafellar and Uryasev (2000); this package optimises the finite-sample
  estimator directly by differential evolution.
- **Min-max regret:** over a finite set $\mathcal{S}$ of 70 scenarios,
  minimise $\max_{s\in\mathcal{S}}[\ell(x,s) - \ell^{\mathrm{best}}(s)]$, where $\ell^{\mathrm{best}}(s)$ is
  the best cost found for scenario $s$ by separate multi-seed optimiser runs. The
  reference optima are checked so that the regret of every reported design is
  never negative.

The **baseline engineering rule** is the nominal design scaled by a single common
oversizing factor on all five capacities. The factor is tuned on the validation
set over the grid 0.80 to 2.00 in steps of 0.05; the grid is widened automatically
if the best factor lies at an edge. The fixed "nominal + 10 %" factor is included
in the reported grid, and its validation cost is reported alongside the optimum.

## Global optimisation

Differential evolution with the current-to-best/1/bin strategy is used for all
five design criteria (nominal, averaged-year, expected-cost, CVaR-90,
min-max regret). The population and number of generations are chosen by the
validation convergence check described above; in the reported run the selected
values and the validation check values are recorded in `results/design_results.json`.
Each criterion is run from three independent seeds (11, 29, 47). After differential
evolution, the best point of every seed and criterion is polished with a bounded
Nelder-Mead simplex in normalised coordinates using the same evaluation limit
(120 model evaluations) for every criterion. The best polished design is kept and
the spread in objective and design variables across the three seeds is reported.
If the three seeds disagree by more than 0.3 % in objective, the budget is raised
for all criteria and the optimisation is repeated; the final JSON records the seed
spread.

Equal candidate-evaluation budgets are used for all criteria (same population,
generations, seeds, initial sampling and Nelder-Mead limit); annual dispatch
evaluations differ by scenario-set size: 1 scenario for nominal and averaged-year,
1,050 for expected-cost and CVaR-90, and 70 for min-max regret. Designs are
optimised in normalised coordinates on the tight box given above. For min-max
regret, all 70 regret scenarios are evaluated for every candidate, and the
scenario-specific reference optima use the same budget, polishing limit and three
seeds. Penalty price sensitivity re-optimises the nominal design for penalty
prices 4, 8, 20 and 32 EUR/kg with the same budget, polishing limit and three seeds
(with the central 12 EUR/kg result from the main run). Intermediate results are
saved per site and criterion so a long run can resume.

## Comparing designs

All designs are evaluated on the same test scenarios (common random numbers), so
differences are paired. For each design and site we report:

- mean, P10, P50, P90 and CVaR-90 of LCOH;
- mean unmet demand and mean served fraction;
- paired mean difference from the nominal design with its standard error and 95 %
  confidence interval; if the absolute difference is below two standard errors the
  designs are described as not distinguishable;
- paired CVaR-90 difference with a 500-resample paired bootstrap standard error and
  95 % interval;
- **price of robustness:** LCOH of the design under nominal assumptions (central
  values, real typical year) minus the nominal design's LCOH under the same
  assumptions;
- **benefit:** nominal test mean LCOH minus the design's test mean LCOH, and the
  analogous CVaR-90 reduction.

If a robust design brings little benefit, the results say so plainly rather than
forcing a recommendation.

## Assumptions and limitations

- All costs, penalty and uncertainty ranges are illustrative assumptions, not a
  forecast or a vendor quote.
- Battery replacement within the project life is not modelled. All components are
  annualised over the project lifetime with one discount rate.
- Battery and hydrogen tank start each year empty. There is no minimum
  electrolyser load, no tank leakage and no grid electricity import.
- PV uses horizontal global irradiance without tilt or transposition.
- Wind speed is the ERA5 grid-cell value at 100 m. The Puglia mean wind capacity
  factor is only about 0.10, below what real wind farms on good sites would
  achieve, so site comparisons should not be read as a wind resource assessment.
- Water consumption, water treatment costs and grid connection costs are not
  included.
- The dispatch is a fixed rule-based heuristic, not an economic dispatch or model
  predictive controller.
- The weather is historical 2010-2019 reanalysis; it does not represent future
  climate change, and 2017-2019 is used only for the held-out test set.
- The surrogate and sensitivity methods assume independent inputs for the Sobol
  decomposition; the case-study inputs are independent by construction.

## Reference

- Rockafellar, R. T., & Uryasev, S. (2000). Optimization of conditional
  value-at-risk. *The Journal of Risk*, 2(3), 21-41.
  https://doi.org/10.21314/JOR.2000.038

## Exercises

1. A design has LCOH values 5, 7, 8, 9 and 11 EUR/kg in five equally weighted
   scenarios. Compute its mean, median and CVaR-90 (using the worst
   $\lceil 0.1\cdot 5\rceil$ scenarios).
2. The nominal design costs 6.0 EUR/kg under nominal assumptions. A robust design
   costs 6.5 EUR/kg under nominal assumptions. On the test set the nominal mean is
   9.0 EUR/kg and the robust mean is 8.2 EUR/kg. Compute the price of robustness,
   its percentage of the nominal cost, and the mean benefit.
3. In one hour, demand is 100 kg/h. Direct electrolysis serves 80 kg/h and the tank
   discharges 15 kg/h. What is the unmet demand and the hourly served fraction?

<details>
<summary>Short answers</summary>

1. Mean = 8 EUR/kg, median = 8 EUR/kg, CVaR-90 = 11 EUR/kg (worst one of five).
2. Price = 0.5 EUR/kg, or 8.33 % of 6.0 EUR/kg; mean benefit = 0.8 EUR/kg.
3. Unmet = 5 kg/h; served fraction = $1 - 5/100 = 0.95$.

</details>
