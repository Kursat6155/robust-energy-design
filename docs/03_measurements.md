# Can we trust the measurements?

## Prerequisites and reading path

Read `00_basics.md` first; `02_robust_design.md` explains where the measured
inputs are used. This page covers:

1. **Data reconciliation:** weighted least-squares adjustment of measurements that
   must satisfy steady-state balances, with a global chi-square test, a measurement
   z-test and serial elimination.
2. **Process monitoring:** PCA with Hotelling $T^2$ and SPE ($Q$) limits,
   contribution plots, and a comparison with a univariate 3-sigma chart and a
   3-sigma-type chart that also includes specific consumption, all at equal
   measured false-alarm rate on **simulated** plant data.
3. **Link to the design case:** how a biased hydrogen or power meter changes the
   inferred specific consumption and the resulting design and true cost, and when
   reconciliation cannot find the error.

## Data reconciliation

### Linear balances

Let $y \in \mathbb{R}^m$ be measured variables with covariance matrix $V$ and
let the steady-state balances be $A x = b$. The weighted least-squares estimate
minimises $(x-y)^\top V^{-1}(x-y)$ subject to $Ax=b$:

$$
\hat{x} = y - VA^\top (AVA^\top)^{-1}(Ay-b),
\qquad
\mathrm{Cov}(\hat{x}) = V - VA^\top (AVA^\top)^{-1}AV.
$$

If some variables are unmeasured, the constraints are projected onto the measured
variables before applying these formulas.

The **global chi-square test** checks whether the measurements are consistent with
the balances:

$$
\chi^2 = (Ay-b)^\top (AVA^\top)^{-1}(Ay-b),
\qquad
\text{dof} = \mathrm{rank}(A),
\qquad
p = 1 - F_{\chi^2_{\text{dof}}}(\chi^2).
$$

A small $p$-value rejects the null hypothesis of no gross error at the chosen
significance level $\alpha$. The **measurement z-test** checks each measurement:

$$
z_i = \frac{y_i - \hat{x}_i}{\sqrt{(V - \mathrm{Cov}(\hat{x}))_{ii}}}.
$$

Large $|z_i|$ marks a suspect measurement. When a gross error is found, **serial
elimination** removes the measurement with the largest $|z_i|$, treats it as
unmeasured, re-reconciles and repeats until the global test passes or no redundancy
remains.

### Worked hand example

Consider four measured flows in a steady network: feed, branch A, branch B and
product. The balances are $\text{feed} = \text{branch A} + \text{branch B}$ and
$\text{branch A} = \text{product}$, so

$$
A = \begin{bmatrix}1 & -1 & -1 & 0\\ 0 & 1 & 0 & -1\end{bmatrix},
\qquad
y = [10.4,\thickspace 3.9,\thickspace 6.2,\thickspace 4.1]^\top,
\qquad V = I_4.
$$

The estimate is

$$
\hat{x} = [10.32,\thickspace 4.04,\thickspace 6.28,\thickspace 4.04]^\top,
\qquad
\chi^2 = 0.036,\quad \text{dof}=2,\quad p = 0.982.
$$

This is implemented and tested in `tests/test_reconcile.py`. Simulation of the
same network with noise confirms that the global test rejects at about the nominal
5 % rate; `examples/example_measurements.py` estimates this false-alarm rate with
3,000 trials and stores it in `results/reconcile.json`.

### Nonlinear balances

For nonlinear balances $h(x)=0$ the package linearises around the current estimate
and applies the same projection step. At iteration $k$ with Jacobian $J_k$,

$$
x_{k+1} = y - V J_k^\top (J_k V J_k^\top)^\dagger
\left[h(x_k) + J_k(y-x_k)\right],
$$

where $\dagger$ denotes a pseudoinverse. The final covariance uses the Jacobian at
the solution, $V - VJ^\top(JVJ^\top)^\dagger JV$, and the global statistic is the
weighted residual quadratic form. The tests compare the nonlinear solution with an
independent constrained optimiser on a parallel-pipe network, and check that
already consistent measurements are unchanged.

### What reconciliation cannot do

Reconciliation can only detect or correct what is over-determined by balances or
redundant measurements:

- **No redundancy** (zero degrees of freedom): for example, one power meter and one
  hydrogen flow meter with no constraint between them. The specific consumption
  $P/H$ is simply whatever the two meters imply; a bias in either meter cannot be
  detected and the chi-square test has zero degrees of freedom.
- **One balance and two suspects:** with one constraint involving two meters, the
  global test detects an error, but the standardised residuals of both meters have
  the same magnitude, so the z-test cannot identify which meter is biased. Weighted
  least squares still produces a reconciled value using the assumed variances, but
  that value is only as good as the variance assumption.

## PCA monitoring

### Method

Standardise each variable using the mean and standard deviation of fault-free
training data. Fit a PCA model with $k$ components and let $t_a$ be the score of
component $a$ with eigenvalue $\lambda_a$, and $e_j$ the standardised residual of
variable $j$. The two statistics are

$$
T^2 = \sum_{a=1}^k \frac{t_a^2}{\lambda_a},
\qquad
Q = \sum_{j=1}^d e_j^2.
$$

$T^2$ measures variation inside the normal subspace; $Q$ (also called SPE) measures
the residual outside it. Limits are set on fault-free calibration data. In the
example, $T^2$ and $Q$ limits are chosen as matching empirical quantiles so that
their union alarm rate equals the measured false-alarm rate of the univariate
3-sigma chart on the same calibration data. Both methods are then evaluated on a
separate fault-free test run and on faulty runs.

Squared contributions are reported that sum to the statistic:

$$
\text{contrib}_{T^2,j} = \sum_{a=1}^k \frac{t_a^2}{\lambda_a} L_{ja}^2,
\qquad
\text{contrib}_{Q,j} = e_j^2,
$$

where $L_{ja}$ is the loading of variable $j$ on component $a$.

### Simulated plant data

**All monitoring data in this package are SIMULATED synthetic data**, not
measurements from a real electrolyser. Two latent normal factors (a load factor and
an ambient factor) generate six correlated sensors: power, hydrogen flow, stack
temperature, cooling flow, pressure and ambient temperature, with independent
measurement noise. The fault-free training set has 2,000 samples.

For the false-alarm comparison, 12 independent repeated runs are used. In each
run a separate fault-free validation sample of 10,000 samples sets the measured
false-alarm rate of the univariate 3-sigma chart on the six sensors. The PCA
union limit on $T^2$ and $Q$ and the threshold of a second 3-sigma-type chart on the seven
variables (the six sensors plus specific consumption $1000\thinspace P/H$ in kWh/kg) are
calibrated on that same validation sample to match that measured rate. All three
charts are then evaluated on a separate fault-free test sample of 10,000 samples.
The result is reported as a mean with a standard error across the 12 runs, not from
a single sample. This gives an equal false-alarm comparison on held-out fault-free
data.

Three faults are introduced after sample 100 in independent 300-sample runs, with
50 replicates per fault:

- **Sensor bias:** hydrogen flow meter reads 12 kg/h (6 % of 200 kg/h) high.
- **Sensor drift:** pressure sensor drifts by 0.06 bar per sample.
- **Real efficiency loss:** electrolyser efficiency decreases by 0.2 % per sample,
  reducing hydrogen flow and raising stack temperature for the same power.

The results in `results/monitoring.json` report the measured test false-alarm rates
with standard errors across repeated runs, detection rate within 100 samples, median
delay when detected and mean delay censored at 200 samples. The figure
`docs/img/fault_detection.png` shows a sensor-bias run, the contribution plot and
the delay comparison.

### Chance level on fault-free runs

A false-alarm rate of about 0.8 % per sample means that chance alone triggers an
alarm within a 100-sample window in about $1-(1-0.0082)^{100} \approx 56\text{ percent}$ of
runs. To place the fault delays in context, the same three charts were run on 50
fault-free runs with the same seeds, onset sample 100, 100-sample window and
censoring at 200 samples. The measured chance levels are in
`results/monitoring.json`:

| Chart | Chance detection within 100 samples | Chance mean censored delay (samples) |
|---|---|---|
| PCA $T^2$ + $Q$ | 0.56 ± 0.07 | 99.3 ± 10.4 |
| 3-sigma, 6 sensors | 0.62 ± 0.07 | 95.6 ± 10.5 |
| 3-sigma, 6 sensors + specific consumption | 0.64 ± 0.07 | 90.9 ± 10.1 |

The 3-sigma detection rate for the hydrogen-flow bias of 72 % is therefore only
10 percentage points above its own 62 % chance level (paired difference 0.10 ± 0.04);
the censored mean delay is 72 samples against 96 by chance (paired difference
-23.6 ± 7.6). It is a modest signal, much weaker than the PCA and specific-consumption
charts, which detect the same step at the first sample.

### Equal-false-alarm results

| Metric | PCA $T^2$ + $Q$ | 3-sigma, 6 sensors | 3-sigma + SEC |
|---|---|---|---|
| Test false-alarm rate (12 runs) | 0.00839 ± 0.00031 | 0.00813 ± 0.00032 | 0.00822 ± 0.00026 |
| Sensor bias: detection rate in 100 samples | 1.00 | 0.72 ± 0.06 | 1.00 |
| Sensor bias: mean censored delay | 0.0 ± 0.0 | 72.0 ± 9.7 | 0.0 ± 0.0 |
| Sensor drift: detection rate in 100 samples | 1.00 | 1.00 | 1.00 |
| Sensor drift: mean censored delay | 2.6 ± 0.1 | 16.3 ± 1.0 | 16.9 ± 0.9 |
| Efficiency loss: detection rate in 100 samples | 1.00 | 1.00 | 1.00 |
| Efficiency loss: mean censored delay | 7.0 ± 0.3 | 36.2 ± 2.7 | 7.2 ± 0.3 |

The PCA/6-sensor and 3-sigma+SEC/6-sensor false-alarm differences on the held-out
test runs are +0.00027 ± 0.00048 and +0.00009 ± 0.00026; both are not distinguishable
from zero at two standard errors.

The stronger single-ratio baseline changes the conclusion from "PCA clearly beats
univariate charts on every fault":

- **Hydrogen-flow bias:** the 3-sigma chart on specific consumption detects the
  6 % step at the first sample, matching PCA exactly; the six-sensor chart does not.
- **Efficiency loss:** the specific-consumption chart detects in about 7 samples,
  essentially the same as PCA (7.2 versus 7.0 samples); both beat the six-sensor
  chart at 36 samples.
- **Pressure drift:** the specific-consumption chart does not help (16.9 versus
  16.3 samples for the six-sensor chart), while PCA detects in 2.6 samples. Adding
  the ratio raises the calibrated univariate threshold from 3.00 to about 3.12, so
  it can even be slightly worse than the six-sensor chart for faults it does not
  measure.

The practical lesson is conditional: a control chart on a physically meaningful
ratio such as power divided by hydrogen flow is a strong, cheap baseline when a
fault changes that ratio. PCA gives an advantage when the fault changes the
correlation structure among several sensors without appearing in a single obvious
ratio, as with the pressure drift here, and its contribution plot points to the
affected sensors. A contribution is not by itself proof of which physical fault
occurred, and all numbers here come from the simulated plant in this package.

## Link to the robust design case

A biased hydrogen or power meter gives a wrong specific consumption
$\widehat{s} = P_{\text{meas}}/H_{\text{meas}}$, which changes the design. The
script `examples/example_measurements.py` studies the central nominal scenario at
Puglia (real typical weather year 2011):

1. **Hydrogen flow meter biased +8 %** (power and stoichiometric water flow
   accurate). The apparent specific consumption falls to
   $50/1.08 \approx 46.30$ kWh/kg. A plant designed with this value is undersized
   for the true 50 kWh/kg: its biased design has PV 77.26 MW, electrolyser
   27.82 MW and tank 4,493 kg versus the true design PV 77.57 MW, electrolyser
   28.96 MW and tank 4,229 kg. Its predicted LCOH is 6.1670 EUR/kg while its true
   LCOH is 6.4903 EUR/kg against a true optimum of 6.4831 EUR/kg, so the true cost
   is 0.0072 EUR/kg (0.11 %) above the true optimum even though the predicted cost
   was about 4.9 % too low.
2. **Power meter biased -8 %** (hydrogen and water accurate). The apparent
   specific consumption falls to $50 \times 0.92 = 46.0$ kWh/kg, with the same
   direction of error. Its biased design has PV 76.86 MW, electrolyser 27.64 MW
   and tank 4,494 kg; predicted LCOH is 6.1411 EUR/kg and true LCOH is 6.4910
   EUR/kg (0.0079 EUR/kg, 0.12 %, above the true optimum).
3. **Reconciliation using the water balance.** Water consumption is stoichiometric,
   $W = 8.94 H$ kg/h. With measured $H$ 8 % high and accurate $W$ and $P$, the
   balance detects an inconsistency ($\chi^2 = 62.25$ on 1 degree of freedom,
   $p \approx 0$) and the weighted least-squares estimate adjusts $H$ back to
   200.44 kg/h, giving a reconciled specific consumption of 49.89 kWh/kg.
   Re-optimising with that value gives PV 77.42 MW, electrolyser 28.92 MW and
   tank 4,230 kg, with predicted LCOH 6.4741 EUR/kg and true LCOH 6.4833 EUR/kg,
   0.003 % above the true optimum.
4. **No redundancy for the power meter.** The water/hydrogen balance does not
   involve the power meter. With no redundant power measurement or energy balance,
   reconciliation cannot detect or correct a power-meter bias: the statistic is
   zero and the reconciled specific consumption stays at the apparent 46.0 kWh/kg.
   This is not a numerical failure of the method; it is the missing information in
   the measurements. Even with one balance the z-test cannot attribute the
   hydrogen meter versus the water meter (both standardised residuals have
   magnitude 7.89); weighted least squares still recovers hydrogen because the
   assumed variances differ, and serial elimination removes the less trusted
   water measurement first.

The exact bias numbers, reconciled estimates, optimised capacities and true costs
are stored in `results/measurement_link.json`. Cost assumptions remain illustrative.

## References checked for this page

- Crowe, C. M., Garcia Campos, Y. A., & Hrymak, A. (1983). Reconciliation of process
  flow rates by matrix projection. Part I: Linear case. *AIChE Journal*, 29(6),
  881-888. https://doi.org/10.1002/aic.690290602
- Wise, B. M., & Gallagher, N. B. (1996). The process chemometrics approach to
  process monitoring and fault detection. *Journal of Process Control*, 6(6),
  329-348. https://doi.org/10.1016/0959-1524(96)00009-1

## Exercises

1. For the four-flow hand example above, verify the reconciled values
   $[10.32, 4.04, 6.28, 4.04]$, the statistic $\chi^2=0.036$ and the degrees of
   freedom. What is the $p$-value?
2. A global chi-square test is run 1,000 times on independent fault-free data sets
   at significance level 0.05. What is the expected number of false alarms and its
   binomial standard deviation?
3. Six independent sensors are each monitored by a two-sided 3-sigma chart. What
   is the probability that at least one sensor exceeds its limit on a single
   sample, assuming independent standard normal variables?

<details>
<summary>Short answers</summary>

1. $\hat{x}=[10.32, 4.04, 6.28, 4.04]$, $\chi^2=0.036$, dof = 2,
   $p = 1 - F_{\chi^2_2}(0.036) = 0.9822$.
2. Expected false alarms = $1000 \times 0.05 = 50$; standard deviation =
   $\sqrt{1000 \times 0.05 \times 0.95} = 6.892$.
3. Per sensor two-sided probability $= 2(1-\Phi(3)) = 0.002700$; union probability
   $= 1 - (1-0.002700)^6 = 0.01609$.

</details>
