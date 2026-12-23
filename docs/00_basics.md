# Basics: uncertainty in numbers you design with

## Who this page is for

This page assumes basic probability (mean, variance, quantile) and basic Python.
After reading it you should be able to explain what an uncertain input does to a
calculated result and how a small Monte Carlo calculation answers that question.
The next pages are:

1. `00_basics.md` (this page): plain idea and a hand calculation.
2. `01_sampling_and_sensitivity.md`: sampling, sensitivity indices and surrogate models.
3. `02_robust_design.md`: robust design of an energy plant.
4. `03_measurements.md`: checking measurements with balances and PCA.
5. `04_case_study.md` and `results.md`: the three-site case with real weather data.

## The idea in plain words

Every design calculation uses numbers that are not known exactly: costs, efficiencies,
weather and future demand. A single central estimate gives one answer, for example
"the levelised cost is 6 EUR/kg". It does not show how much that answer could move.

Uncertainty analysis pushes uncertain inputs through the calculation many times and
looks at the distribution of the output. If the output moves a lot, the design or the
decision should account for that spread. If the output barely moves, the extra detail
in the input is not worth much effort.

There are two different questions:

- **Uncertainty propagation:** what is the distribution of the output?
- **Sensitivity:** which uncertain inputs cause most of the output spread?

The first question is answered by sampling. The second question is answered by
perturbing inputs systematically, by variance-based Sobol indices or by screening.

## A worked example by hand

Suppose an illustrative annual cost model has two independent uncertain inputs:

- $X \sim \text{Uniform}(0, 2)$ with mean $\mathbb{E}[X] = 1$ and variance
  $\operatorname{Var}(X) = (2-0)^2/12 = 1/3$.
- $Y \sim \text{Triangular}(0, 1, 2)$ with mean $\mathbb{E}[Y] = (0+1+2)/3 = 1$
  and variance
  $\operatorname{Var}(Y) = (0^2 + 1^2 + 2^2 - 0\cdot1 - 0\cdot2 - 1\cdot2)/18 = 1/6$.

Let the output be $Z = 3X + 2Y$. Because $X$ and $Y$ are independent,

$$
\mathbb{E}[Z] = 3(1) + 2(1) = 5,
\qquad
\operatorname{Var}(Z) = 9\left(\frac13\right) + 4\left(\frac16\right) = \frac{11}{3}.
$$

The standard deviation is $\sqrt{11/3} \approx 1.915$. A Monte Carlo estimate with
$n = 10{,}000$ independent samples has a standard error of approximately
$\sqrt{(11/3)/10{,}000} \approx 0.019$ for the mean. That is the uncertainty of the
estimate itself, not the uncertainty of $Z$.

If you want the mean estimate to be within about 0.02 with one standard error, you
need $n \ge \operatorname{Var}(Z)/0.02^2 = 9167$ samples. The standard error shrinks
like $1/\sqrt{n}$: reducing it by a factor of 10 needs 100 times more samples.

The same calculation can be run with the package:

```python
import numpy as np
from robustdesign import uniform, triangular, sample_marginals

marginals = [uniform(0, 2), triangular(0, 1, 2)]
x = sample_marginals(10_000, marginals, sampler="lhs", seed=7)
z = 3 * x[:, 0] + 2 * x[:, 1]
print(z.mean(), z.std(ddof=1))
```

## Distributions used in this package

Each input is described by a marginal distribution `Marginal` with a CDF and an
inverse CDF (quantile function, `ppf`):

| Name | Parameters | Typical use |
|---|---|---|
| `uniform(low, high)` | bounds | bounded range with no preferred value |
| `triangular(low, mode, high)` | minimum, mode, maximum | bounded expert range with a central estimate |
| `normal_truncated(mean, sd, low, high)` | mean, standard deviation, truncation bounds | symmetric model bias with physical limits |
| `lognormal(mu_log, sigma_log)` | normal parameters of $\log X$ | positive quantities spanning orders of magnitude |

Samples on the unit interval $u \in (0,1)$ are mapped to physical values with
$x = F^{-1}(u)$. This inverse-CDF mapping is used for every sampler and for the
surrogate models later.

When inputs are correlated, the package uses a Gaussian copula. Draw independent
uniforms $u_j$, map them to normal scores $z_j = \Phi^{-1}(u_j)$, correlate the scores
with a Cholesky factor $L$ of the target correlation matrix $R$, and map back:
$u_j^{\text{corr}} = \Phi((Lz)_j)$. The resulting Spearman rank correlation is
approximately

$$
\rho_S = \frac{6}{\pi}\arcsin\left(\frac{\rho}{2}\right),
$$

where $\rho$ is the correlation of the normal scores. For $\rho = 0.5$ this gives
$\rho_S \approx 0.483$.

## How this connects to the rest of the package

- **Part A (pages 01 and `examples/example_methods.py`):** samplers, Sobol indices,
  Morris screening, polynomial chaos, a quadratic response surface and a small
  Gaussian process. Each method is checked against analytic test functions before
  being used.
- **Part B (page 02 and `examples/example_design.py`):** the uncertain inputs feed an
  hourly dispatch model of an off-grid hydrogen plant. The plant is designed for
  nominal, expected-cost, CVaR-90 and min-max regret objectives and tested on
  held-out scenarios.
- **Part C (page 03 and `examples/example_measurements.py`):** balances and PCA check
  measurements that otherwise bias the design inputs.

## Assumptions and limitations

- Independent inputs are the default; the Gaussian copula assumes a Gaussian
  dependence structure in normal-score space and does not capture tail dependence.
- The convergence rates of samplers depend on the function. Smooth functions benefit
  most from Latin hypercube and scrambled Sobol sampling; discontinuous functions
  benefit less.
- A standard error from independent sampling assumes the samples are independent.
  Latin hypercube and Sobol samples are not independent, so the usual formula is a
  guide, not an exact confidence interval; repeated seeds are used to measure error.

## Exercises

1. Let $X \sim \text{Uniform}(-1, 1)$ and $Y \sim \text{Triangular}(-1, 0, 1)$ be
   independent. Compute the mean and variance of $W = 2X - 3Y$.
2. Using the variance from exercise 1, how many independent Monte Carlo samples are
   needed for the standard error of the mean of $W$ to be at most 0.02?
3. A Gaussian copula uses normal-score correlation $\rho = 0.5$. What is the
   approximate Spearman rank correlation?

<details>
<summary>Short answers</summary>

1. $\mathbb{E}[W] = 0$ and $\operatorname{Var}(W) = 4(1/3) + 9(1/6) = 17/6 \approx 2.833$.
2. $n \ge (17/6) / 0.02^2 \approx 7083.3$, so 7084 samples.
3. $(6/\pi)\arcsin(0.5/2) \approx 0.4826$.

</details>
