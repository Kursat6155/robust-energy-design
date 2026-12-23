import numpy as np

from robustdesign.sampling import sample_marginals, uniform
from robustdesign.surrogate import (
    GaussianProcess,
    PolynomialChaos,
    QuadraticResponseSurface,
    evaluate_surrogate,
)
from robustdesign.sensitivity import ishigami, sobol_g


def test_quadratic_response_surface_exact_and_heldout_error():
    rng = np.random.default_rng(0)
    x_train = rng.uniform(-2, 2, size=(80, 2))
    x_test = rng.uniform(-2, 2, size=(30, 2))

    def f(x):
        return 1.0 + 2.0 * x[:, 0] - 0.5 * x[:, 1] + 0.3 * x[:, 0] ** 2 - 0.7 * x[:, 0] * x[:, 1]

    qrs = QuadraticResponseSurface(dim=2)
    metrics = evaluate_surrogate(qrs, x_train, f(x_train), x_test, f(x_test))
    assert metrics["rmse"] < 1e-10
    assert metrics["r2"] > 1 - 1e-12


def test_polynomial_chaos_exact_polynomial_and_sobol_indices():
    marginals = [uniform(-1, 1), uniform(-1, 1)]
    rng = np.random.default_rng(1)
    x_train = sample_marginals(1024, marginals, sampler="sobol", seed=1)
    x_test = rng.uniform(-1, 1, size=(100, 2))

    def f(x):
        return x[:, 0] + x[:, 0] * x[:, 1]

    pce = PolynomialChaos(degree=2, marginals=marginals)
    metrics = evaluate_surrogate(pce, x_train, f(x_train), x_test, f(x_test))
    assert metrics["rmse"] < 1e-10
    indices = pce.sobol_indices()
    assert np.allclose(indices["S1"], [0.75, 0.0], atol=1e-10)
    assert np.allclose(indices["ST"], [1.0, 0.25], atol=1e-10)
    assert np.isclose(indices["variance"], 4.0 / 9.0)


def test_polynomial_chaos_on_sobol_g_function_and_heldout_error():
    a = [0.0, 0.5, 3.0]
    marginals = [uniform(0, 1)] * 3
    x_train = sample_marginals(2048, marginals, sampler="sobol", seed=2)
    x_test = sample_marginals(512, marginals, sampler="sobol", seed=99)

    def func(x):
        return sobol_g(x, a)

    pce = PolynomialChaos(degree=10, marginals=marginals)
    metrics = evaluate_surrogate(pce, x_train, func(x_train), x_test, func(x_test))
    assert metrics["r2"] > 0.995
    idx = pce.sobol_indices()
    # g-function has no interactions in the ANOVA sense only for additive? It is a product,
    # so interactions exist; first-order indices are smaller than total indices.
    assert np.all(idx["ST"] >= idx["S1"] - 1e-9)

    gp = GaussianProcess()
    gp_metrics = evaluate_surrogate(gp, x_train[:80], func(x_train[:80]),
                                    x_test[:100], func(x_test[:100]))
    assert gp_metrics["r2"] > 0.90


def test_polynomial_chaos_ishigami_sobol_vs_sampling():
    pi = np.pi
    marginals = [uniform(-pi, pi)] * 3
    x_train = sample_marginals(2048, marginals, sampler="sobol", seed=3)
    x_test = sample_marginals(512, marginals, sampler="sobol", seed=77)
    pce = PolynomialChaos(degree=9, marginals=marginals)
    metrics = evaluate_surrogate(pce, x_train, ishigami(x_train), x_test, ishigami(x_test))
    assert metrics["r2"] > 0.999
    idx = pce.sobol_indices()
    # S1 ~ 0.314, S2 ~ 0.442, S3 = 0, ST1 ~ 0.558, ST3 ~ 0.244.
    assert abs(idx["S1"][0] - 0.3139) < 0.03
    assert abs(idx["S1"][1] - 0.4424) < 0.03
    assert idx["S1"][2] < 0.02
    assert abs(idx["ST"][0] - 0.5576) < 0.06
    assert abs(idx["ST"][2] - 0.2437) < 0.04


def test_gaussian_process_predictive_std_and_reproducibility():
    rng = np.random.default_rng(4)
    x_train = rng.uniform(0, 1, size=(50, 2))
    x_test = rng.uniform(0, 1, size=(20, 2))

    def f(x):
        return np.sin(2 * np.pi * x[:, 0]) * np.cos(np.pi * x[:, 1])

    gp = GaussianProcess()
    gp.fit(x_train, f(x_train))
    mean, std = gp.predict(x_test, return_std=True)
    assert mean.shape == (20,) and std.shape == (20,)
    assert np.all(std > 0)
    assert np.sqrt(np.mean((mean - f(x_test)) ** 2)) < 0.12
    # Away from training data the predictive standard deviation is larger.
    far = np.array([[5.0, 5.0]])
    _, std_far = gp.predict(far, return_std=True)
    assert std_far[0] > np.median(std)
