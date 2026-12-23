import numpy as np
import pytest
from scipy.stats import norm, spearmanr

from robustdesign.sampling import (
    convergence_study,
    gaussian_copula,
    lognormal,
    normal_truncated,
    sample_marginals,
    triangular,
    uniform,
)


def test_marginal_moments_and_roundtrip():
    marginals = [
        uniform(-2.0, 4.0),
        triangular(1.0, 2.0, 5.0),
        normal_truncated(10.0, 2.0, 6.0, 14.0),
        lognormal(0.0, 0.5),
    ]
    for m in marginals:
        u = np.linspace(0.01, 0.99, 21)
        x = m.ppf(u)
        assert np.allclose(m.cdf(x), u, atol=1e-10)
    assert np.isclose(uniform(0.0, 2.0).mean, 1.0)
    assert np.isclose(uniform(0.0, 2.0).variance, 1.0 / 3.0)
    assert np.isclose(triangular(0.0, 1.0, 2.0).mean, 1.0)
    assert np.isclose(triangular(0.0, 1.0, 2.0).variance, (0 + 1 + 4 - 0 - 0 - 2) / 18)
    # Truncated normal symmetry: mean equals 10, variance reduced relative to 4.
    tn = normal_truncated(10.0, 2.0, 6.0, 14.0)
    a, b = (6.0 - 10.0) / 2.0, (14.0 - 10.0) / 2.0
    assert np.isclose(tn.mean, 10.0)
    expected_var = 4.0 * (1 + (a * norm.pdf(a) - b * norm.pdf(b)) / (norm.cdf(b) - norm.cdf(a))
                          - ((norm.pdf(a) - norm.pdf(b)) / (norm.cdf(b) - norm.cdf(a))) ** 2)
    assert np.isclose(tn.variance, expected_var, rtol=1e-7)
    ln = lognormal(0.0, 0.5)
    assert np.isclose(ln.mean, np.exp(0.125))
    assert np.isclose(ln.variance, (np.exp(0.25) - 1) * np.exp(0.25))


def test_samplers_shapes_reproducible_and_marginals():
    marginals = [uniform(0, 1), triangular(-1, 0, 1), normal_truncated(0, 1, -2, 2)]
    for sampler in ("monte_carlo", "lhs", "sobol"):
        a = sample_marginals(64, marginals, sampler=sampler, seed=7)
        b = sample_marginals(64, marginals, sampler=sampler, seed=7)
        assert a.shape == (64, 3)
        assert np.array_equal(a, b)
        assert np.all(a[:, 1] >= -1) and np.all(a[:, 1] <= 1)
        assert np.all(a[:, 2] >= -2) and np.all(a[:, 2] <= 2)
        # LHS and Sobol are stratified: each dimension covers intervals.
        probs = np.array([m.cdf(a[:, j]) for j, m in enumerate(marginals)]).T
        assert np.all(probs >= 0) and np.all(probs <= 1)
        if sampler in ("lhs", "sobol"):
            for j in range(3):
                counts = np.histogram(probs[:, j], bins=8, range=(0, 1))[0]
                assert np.all(counts >= 4)


def test_gaussian_copula_rank_correlation():
    corr = np.array([[1.0, 0.7], [0.7, 1.0]])
    u = np.random.default_rng(3).random((8000, 2))
    x = gaussian_copula(u, corr)
    rho = spearmanr(x[:, 0], x[:, 1]).statistic
    expected = (6.0 / np.pi) * np.arcsin(0.7 / 2.0)
    assert abs(rho - expected) < 0.025
    y = sample_marginals(2000, [uniform(0, 1), uniform(0, 1)], sampler="lhs", corr=corr, seed=4)
    rho_lhs = spearmanr(y[:, 0], y[:, 1]).statistic
    assert abs(rho_lhs - expected) < 0.05
    with pytest.raises(ValueError):
        gaussian_copula(u, np.array([[1.0, 2.0], [2.0, 1.0]]))


def test_convergence_study_mean_estimation():
    # f(x) = 4*x1 - 2 has mean 0 on the unit square.
    def func(x):
        return 4.0 * x[:, 0] - 2.0

    sizes = [16, 64, 256]
    out = convergence_study(func, 0.0, 2, sizes, repeats=12, seed=11)
    assert set(out) == {"monte_carlo", "lhs", "sobol"}
    for sampler in out:
        assert len(out[sampler]["rmse"]) == 3
        assert out[sampler]["rmse"][-1] < out[sampler]["rmse"][0]
    # Quasi-random methods are substantially more accurate at the largest size.
    assert out["sobol"]["rmse"][-1] < out["monte_carlo"]["rmse"][-1]
    assert out["lhs"]["rmse"][-1] < out["monte_carlo"]["rmse"][-1]
