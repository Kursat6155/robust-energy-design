# Sampling, sensitivity and surrogates

## Prerequisites and reading path

Read `00_basics.md` first. You should know what a random variable, variance and
quantile are, and be able to run the quickstart code in the README.
This page moves from sampling to variance-based sensitivity, screening and surrogate
models. Every numerical method here is validated against an analytic test function
before it is used in the energy case.

## Samplers

Three samplers fill the unit hypercube:

- **Monte Carlo:** independent uniform draws. The mean estimate error decreases as
  $n^{-1/2}$.
- **Latin hypercube (LHS):** each of the $n$ intervals in each margin is used once.
  It stratifies the marginals and usually reduces error for smooth functions.
- **Scrambled Sobol:** a low-discrepancy sequence with Owen scrambling, which randomises
  the sequence while keeping its coverage. For smooth functions the error often falls
  faster than $n^{-1/2}$, close to $n^{-1}$ or faster for the mean.

Independent unit samples $u$ are transformed to physical inputs through the inverse
CDF of each marginal. Rank correlation is added with the Gaussian copula described in
`00_basics.md`. The package exposes `sample_marginals(n, marginals, sampler=..., corr=..., seed=...)`.

**Validation in `results/sampling.json`:** the marginal means and variances are
compared with their analytic values; the Gaussian copula rank correlation is compared
with $(6/\pi)\arcsin(\rho/2)$; and the mean of the Sobol g-function is estimated with
repeated seeds at $n=16,64,256,1024,4096$. The measured log-log slopes of RMSE versus
$n$ are reported in the JSON and shown in the left panel of `docs/img/methods.png`.
On this test function Sobol is clearly the most accurate; LHS is better than Monte
Carlo but does not show a steep low-discrepancy slope because the absolute value in
the g-function is non-smooth.

## Variance-based sensitivity: Sobol indices

Let $f(x_1,\dots,x_d)$ be the model with independent inputs on the unit cube.
The ANOVA decomposition writes

$$
f(x) = f_0 + \sum_i f_i(x_i) + \sum_{i \lt j} f_{ij}(x_i,x_j) + \cdots,
$$

so that the total variance is $V = \sum_i V_i + \sum_{i \lt j} V_{ij} + \cdots$. The
first-order and total-order Sobol indices are

$$
S_i = \frac{\mathrm{Var}_{x_i}(\mathbb{E}_{x_{-i}}[f \mid x_i])}{V},
\qquad
S_{T_i} = \frac{\mathbb{E}_{x_{-i}}[\mathrm{Var}_{x_i}(f \mid x_{-i})]}{V}.
$$

$S_i$ is the share of variance explained by input $i$ alone. $S_{T_i}$ includes all
interactions that involve input $i$. If $S_{T_i}$ is much larger than $S_i$, screening
input $i$ alone is not enough: its effect depends on other inputs.

### Estimators

The implementation uses the Saltelli design: two independent QMC matrices $A$ and
$B$ of size $n_{\text{base}} \times d$, and mixed matrices $A_B^{(i)}$ obtained from
$A$ by replacing column $i$ with column $i$ of $B$. The estimators are

$$
\hat{S}_i = \frac{\frac{1}{n}\sum_{k=1}^n f(B_k)\left(f(A_{B,k}^{(i)}) - f(A_k)\right)}{\hat{V}},
\qquad
\hat{S}_{T_i} = \frac{\frac{1}{2n}\sum_{k=1}^n \left(f(A_k)-f(A_{B,k}^{(i)})\right)^2}{\hat{V}},
$$

with $\hat{V}$ the sample variance of $f(A)$. The first-order estimator is the
Saltelli et al. (2010) estimator; the total-index estimator is the Jansen (1999)
estimator. The total number of model evaluations is $n(d+2)$.

Confidence intervals are percentile bootstrap intervals: the $n$ rows of the design
are resampled, the same resampled rows are used in all estimators, and the indices
are recomputed. This keeps the pairing between $A$, $B$ and the mixed evaluations.

### Analytic validation

**Ishigami function** on $[-\pi,\pi]^3$:

$$
f(x) = \sin x_1 + a\sin^2 x_2 + b x_3^4 \sin x_1, \quad a=7,\thickspace b=0.1.
$$

Its closed-form variance is

$$
V = \frac12 + \frac{a^2}{8} + \frac{b\pi^4}{5} + \frac{b^2\pi^8}{18} \approx 13.8446.
$$

The package computes the exact indices in `ishigami_analytical()`. For $n_{\text{base}}=8192$,
the estimated first-order indices recover $S_1 \approx 0.314$, $S_2 \approx 0.442$,
$S_3 \approx 0$, and the total indices recover $S_{T1}\approx 0.558$,
$S_{T2}\approx 0.442$, $S_{T3}\approx 0.244$. The complete estimate, analytic values
and bootstrap intervals are stored in `results/sensitivity.json`; they are also
tested in `tests/test_sensitivity.py`.

**Sobol g-function** on $[0,1]^d$ with parameters $a_i$:

$$
f(x) = \prod_{i=1}^d \frac{|4x_i - 2| + a_i}{1+a_i}.
$$

The factors have mean 1 and variance $v_i = 1/[3(1+a_i)^2]$, so
$V = \prod_i (1+v_i) - 1$, $S_i = v_i/V$ and
$S_{T_i} = v_i \prod_{j\ne i}(1+v_j)/V$. For
$a=(0,0.5,3,9,99)$, the variance is $0.5680$; the estimates agree with these
closed forms within the QMC error.

## Morris screening

Morris screening is cheaper than full Sobol analysis and is useful when the input
list is long. Each trajectory starts at a point on a grid with $p$ levels, changes
one input at a time by $\Delta = p/[2(p-1)]$, and gives an elementary effect for
each input:

$$
EE_i(\mathbf{x}) = \frac{f(\mathbf{x} + \Delta \mathbf{e}_i) - f(\mathbf{x})}{\Delta}.
$$

For each input, the package reports $\mu$ (mean), $\mu^\star$ (mean absolute value)
and $\sigma$ (standard deviation) across trajectories. Large $\mu^\star$ marks an
influential input; large $\sigma$ relative to $\mu^\star$ suggests interactions or
nonlinearity. `morris_screening` is validated in the tests on a linear function,
where $\mu$ recovers the coefficients exactly and $\sigma=0$.

## Surrogate models

A surrogate replaces an expensive model with a fast approximation fitted on a
limited number of model runs. All surrogates report error on a **held-out test set**
that was not used for fitting.

### Polynomial chaos expansion (PCE)

For independent inputs, map each physical input through its marginal CDF to
$u_j = F_j(x_j) \in [0,1]$, then to $t_j = 2u_j - 1 \in [-1,1]$. Expand the output in
orthonormal Legendre polynomials:

$$
\hat{y}(x) = \sum_{|\alpha| \le p} c_\alpha \prod_{j=1}^d \sqrt{2\alpha_j + 1}\thinspace P_{\alpha_j}(t_j),
$$

where $|\alpha| = \sum_j \alpha_j \le p$ and $P_k$ is the Legendre polynomial of degree
$k$. The coefficients are fitted by linear least squares. Because the basis is
orthonormal with respect to the uniform measure, the variance contribution of each
term is $c_\alpha^2$, and Sobol indices follow directly:

$$
S_i = \frac{\sum_{\alpha:\thinspace \text{support}(\alpha)=\lbrace i\rbrace } c_\alpha^2}{\sum_{\alpha\ne 0} c_\alpha^2},
\qquad
S_{T_i} = \frac{\sum_{\alpha:\thinspace \alpha_i>0} c_\alpha^2}{\sum_{\alpha\ne 0} c_\alpha^2}.
$$

On the Ishigami function with a degree-9 expansion fitted on 2048 Sobol samples, the
PCE recovers the Sobol indices and has a held-out RMSE of about 0.048. The comparison
with the sampling estimator and the analytic values is stored in
`results/surrogate.json`. On non-smooth functions such as the g-function, the error
depends on the truncation degree; the JSON reports the exact degree and error.

### Quadratic response surface

The quadratic response surface fits

$$
\hat{y}(x) = \beta_0 + \sum_i \beta_i x_i + \sum_i \beta_{ii} x_i^2 + \sum_{i \lt j} \beta_{ij} x_i x_j
$$

by linear least squares. It is exact for quadratic functions and is used as a simple
reference surrogate. On the Ishigami function, which contains $\sin$ and $x_3^4$
terms, its held-out error is much larger than PCE and the Gaussian process.

### Gaussian process (own implementation)

The Gaussian process uses an isotropic squared-exponential kernel

$$
k(x,x') = \sigma_f^2 \exp\left(-\frac{\|x-x'\|^2}{2\ell^2}\right)
$$

and a noise term $\sigma_n^2 I$. Inputs and outputs are standardised. The three
hyperparameters are fitted by maximising the log marginal likelihood with L-BFGS-B
from two deterministic starting points. Prediction uses the Cholesky factorisation:

$$
\mu(x_{\ast}) = k_{\ast}^\top (K + \sigma_n^2 I)^{-1} y,
\qquad
\sigma^2(x_{\ast}) = \sigma_f^2 - k_{\ast}^\top (K + \sigma_n^2 I)^{-1} k_{\ast}.
$$

The implementation is small and uses only NumPy and SciPy. It is accurate on smooth
functions and less accurate on functions with kinks, as the held-out Ishigami test
shows.

## Validation table

`examples/example_methods.py` writes all of this to `results/sampling.json`,
`results/sensitivity.json`, `results/surrogate.json` and `results/sampling_convergence.csv`,
and draws `docs/img/methods.png`. Run it with a fixed seed; every number in the
figures and JSON is generated by the script.

## Assumptions and limitations

- Sobol indices assume independent inputs. Correlated inputs need a different
  decomposition or a conditional approach; the copula in `sampling.py` is for
  propagation, not for standard Sobol indices.
- The Saltelli estimators are Monte Carlo estimators. With non-power-of-two sample
  sizes the scrambled Sobol points lose some balance, so power-of-two base sizes are
  used in the validation.
- PCE error grows with input dimension and with the number of non-smooth features.
  A low held-out error on one test function does not guarantee the same error on a
  different model; always report the held-out error for the actual model.
- The Gaussian process is $O(n^3)$ in the number of training points and is intended
  for small data sets (tens to a few hundred points), not for thousands of points.

## References checked for this page

- Saltelli, A., Annoni, P., Azzini, I., Campolongo, F., Ratto, M., & Tarantola, S.
  (2010). Variance based sensitivity analysis of model output. Design and estimator
  for the total sensitivity index. *Computer Physics Communications*, 181(2),
  259-270. https://doi.org/10.1016/j.cpc.2009.09.018
- Jansen, M. J. W. (1999). Analysis of variance designs for model output.
  *Computer Physics Communications*, 117(1-2), 35-43.
  https://doi.org/10.1016/S0010-4655(98)00154-4
- Sobol, I. M. (2001). Global sensitivity indices for nonlinear mathematical models
  and their Monte Carlo estimates. *Mathematics and Computers in Simulation*,
  55(1-3), 271-280. https://doi.org/10.1016/S0378-4754(00)00270-6
- Morris, M. D. (1991). Factorial sampling plans for preliminary computational
  experiments. *Technometrics*, 33(2), 161-174.
  https://doi.org/10.1080/00401706.1991.10484804
- Ishigami, T., & Homma, T. (1990). An importance quantification technique in
  uncertainty analysis for computer models. *Proceedings of the First International
  Symposium on Uncertainty Modeling and Analysis*, 398-403.
  https://doi.org/10.1109/ISUMA.1990.151285
- McKay, M. D., Beckman, R. J., & Conover, W. J. (1979). Comparison of three methods
  for selecting values of input variables in the analysis of output from a computer
  code. *Technometrics*, 21(2), 239-245.
  https://doi.org/10.1080/00401706.1979.10489755

## Exercises

1. For the Ishigami function with $a=7$, $b=0.1$, use the closed form to compute
   $S_2$ and $S_{T1}$ to four decimal places.
2. For the Sobol g-function with $a=(0,0.5,3,9,99)$, compute the variance, $S_1$ and
   $S_{T1}$.
3. For Morris screening with $p=4$ levels and $d=3$ inputs, what is the step $\Delta$
   and how many model evaluations are needed for 20 trajectories?

<details>
<summary>Short answers</summary>

1. $S_2 = 0.4424$, $S_{T1} = 0.5576$.
2. $V = 0.5680$, $S_1 = 0.5868$, $S_{T1} = 0.6901$.
3. $\Delta = 4/[2(4-1)] = 2/3$; each trajectory has $d+1=4$ evaluations, so 20
   trajectories need 80 evaluations.

</details>
