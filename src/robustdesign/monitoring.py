"""PCA monitoring with T2 and SPE limits, contributions and a simulated plant.

The simulated plant data in this module are SYNTHETIC and are labelled as
such. They are not measurements from a real electrolyser.
"""

from __future__ import annotations

import numpy as np

SENSOR_NAMES = (
    "power_mw",
    "h2_flow_kg_h",
    "stack_temp_c",
    "cooling_flow_m3_h",
    "pressure_bar",
    "ambient_temp_c",
)
SENSOR_LABELS = {
    "power_mw": "Power",
    "h2_flow_kg_h": "Hydrogen flow",
    "stack_temp_c": "Stack temperature",
    "cooling_flow_m3_h": "Cooling flow",
    "pressure_bar": "Pressure",
    "ambient_temp_c": "Ambient temperature",
}
SPECIFIC_CONSUMPTION_LABEL = "Specific consumption (power / H2 flow)"


class PCAMonitor:
    """Principal component analysis monitoring with Hotelling T2 and SPE (Q)."""

    def __init__(self, n_components: int | None = None, variance_threshold: float = 0.90):
        self.n_components = n_components
        self.variance_threshold = variance_threshold
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.loadings_: np.ndarray | None = None
        self.eigenvalues_: np.ndarray | None = None
        self.t2_limit: float | None = None
        self.q_limit: float | None = None

    def fit(self, x: np.ndarray) -> "PCAMonitor":
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim != 2:
            raise ValueError("x must be 2-D")
        self.mean_ = x_arr.mean(axis=0)
        std = x_arr.std(axis=0, ddof=1)
        self.std_ = np.where(std > 0, std, 1.0)
        xs = (x_arr - self.mean_) / self.std_
        _, singular, vt = np.linalg.svd(xs, full_matrices=False)
        eigenvalues = singular**2 / (x_arr.shape[0] - 1)
        explained = np.cumsum(eigenvalues) / np.sum(eigenvalues)
        if self.n_components is None:
            k = int(np.searchsorted(explained, self.variance_threshold) + 1)
            k = min(max(k, 1), x_arr.shape[1])
        else:
            k = int(self.n_components)
            if not 1 <= k <= x_arr.shape[1]:
                raise ValueError("n_components out of range")
        self.n_components = k
        self.loadings_ = vt[:k].T
        self.eigenvalues_ = eigenvalues[:k]
        return self

    def _check(self) -> None:
        if self.mean_ is None or self.loadings_ is None:
            raise RuntimeError("model is not fitted")

    def score(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return Hotelling T2 and SPE (Q) statistics for each row of x."""
        self._check()
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        xs = (x_arr - self.mean_) / self.std_
        scores = xs @ self.loadings_
        reconstructed = scores @ self.loadings_.T
        residual = xs - reconstructed
        t2 = np.sum(scores**2 / self.eigenvalues_, axis=1)
        q = np.sum(residual**2, axis=1)
        return t2, q

    def contributions(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """Squared variable contributions that sum to T2 and Q.

        T2 contribution of variable j is
        ``sum_a (score_a^2 / eigenvalue_a) * loading_{j,a}^2`` and Q
        contribution is the squared standardised residual. Both are
        non-negative and their row sums equal the corresponding statistic.
        """
        self._check()
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        xs = (x_arr - self.mean_) / self.std_
        scores = xs @ self.loadings_
        reconstruct = scores @ self.loadings_.T
        residual = xs - reconstruct
        score_energy = scores**2 / self.eigenvalues_
        t2_contrib = score_energy @ (self.loadings_**2).T
        q_contrib = residual**2
        return {"t2": t2_contrib, "q": q_contrib}

    def alarm(self, x: np.ndarray) -> np.ndarray:
        """Boolean alarm for each row: T2 above its limit or Q above its limit."""
        if self.t2_limit is None or self.q_limit is None:
            raise RuntimeError("limits are not set")
        t2, q = self.score(x)
        return (t2 > self.t2_limit) | (q > self.q_limit)


def calibrate_joint_limits(
    monitor: PCAMonitor, x_cal: np.ndarray, target_far: float
) -> dict[str, float]:
    """Choose T2 and Q limits on fault-free data to match a target alarm rate.

    Both limits are the same empirical quantile ``q_level`` of their
    calibration distributions. ``q_level`` is found by bisection so that the
    union false-alarm rate on ``x_cal`` equals ``target_far``.
    """
    if not 0.0 <= target_far < 1.0:
        raise ValueError("target_far must be in [0, 1)")
    t2, q = monitor.score(x_cal)
    if target_far == 0.0:
        monitor.t2_limit = float(np.max(t2) * (1 + 1e-9) + 1e-12)
        monitor.q_limit = float(np.max(q) * (1 + 1e-9) + 1e-12)
        return {"t2_limit": monitor.t2_limit, "q_limit": monitor.q_limit,
                "q_level": 1.0, "far_cal": 0.0}
    low, high = 0.0, 1.0
    best_q = 1.0
    for _ in range(60):
        mid = 0.5 * (low + high)
        t2_lim = float(np.quantile(t2, mid))
        q_lim = float(np.quantile(q, mid))
        far = float(np.mean((t2 > t2_lim) | (q > q_lim)))
        if far <= target_far:
            high = mid
            best_q = mid
        else:
            low = mid
    monitor.t2_limit = float(np.quantile(t2, best_q))
    monitor.q_limit = float(np.quantile(q, best_q))
    far_cal = float(np.mean((t2 > monitor.t2_limit) | (q > monitor.q_limit)))
    return {
        "t2_limit": monitor.t2_limit,
        "q_limit": monitor.q_limit,
        "q_level": best_q,
        "far_cal": far_cal,
    }


class UnivariateChart:
    """Univariate 3-sigma control chart on all standardised variables."""

    def __init__(self, k_sigma: float = 3.0):
        self.k_sigma = float(k_sigma)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "UnivariateChart":
        x_arr = np.asarray(x, dtype=float)
        self.mean_ = x_arr.mean(axis=0)
        std = x_arr.std(axis=0, ddof=1)
        self.std_ = np.where(std > 0, std, 1.0)
        return self

    def zscores(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("chart is not fitted")
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        return (x_arr - self.mean_) / self.std_

    def alarm(self, x: np.ndarray) -> np.ndarray:
        return np.any(np.abs(self.zscores(x)) > self.k_sigma, axis=1)

    def max_abs_z(self, x: np.ndarray) -> np.ndarray:
        return np.max(np.abs(self.zscores(x)), axis=1)


def augment_with_specific_consumption(x: np.ndarray) -> np.ndarray:
    """Return the six sensors plus power / hydrogen flow (kWh per kg)."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] < 2:
        raise ValueError("power and hydrogen flow columns are required")
    power_mw = arr[:, 0]
    h2_kg_h = arr[:, 1]
    ratio = np.where(h2_kg_h > 0.0, 1000.0 * power_mw / h2_kg_h, np.nan)
    return np.column_stack([arr, ratio])


def calibrate_univariate_limit(
    chart: UnivariateChart, x_cal: np.ndarray, target_far: float
) -> dict[str, float]:
    """Set the univariate chart threshold to a target false-alarm rate."""
    if not 0.0 <= target_far < 1.0:
        raise ValueError("target_far must be in [0, 1)")
    max_z = chart.max_abs_z(x_cal)
    if target_far == 0.0:
        threshold = float(np.max(max_z) * (1.0 + 1e-9) + 1e-12)
    else:
        low = float(np.min(max_z))
        high = float(np.max(max_z)) * (1.0 + 1e-12) + 1e-12
        for _ in range(60):
            mid = 0.5 * (low + high)
            far = float(np.mean(max_z > mid))
            if far > target_far:
                low = mid
            else:
                high = mid
        threshold = 0.5 * (low + high)
    chart.k_sigma = float(threshold)
    achieved = float(np.mean(max_z > chart.k_sigma))
    return {
        "k_sigma": chart.k_sigma,
        "far_cal": achieved,
        "target_far": float(target_far),
    }


def simulate_plant(
    n: int,
    seed: int = 0,
    fault: str = "none",
    onset: int | None = None,
    bias_size: float = 3.0,
    drift_rate: float = 0.06,
    loss_rate: float = 0.002,
) -> np.ndarray:
    """Simulate a 6-sensor electrolyser monitoring data set (SYNTHETIC).

    Two latent normal factors drive a load and an ambient-temperature mode.
    Faults after ``onset``:

    - ``"bias"``: constant sensor bias added to the hydrogen flow meter;
    - ``"drift"``: linear sensor drift on the pressure sensor;
    - ``"efficiency"``: real efficiency loss, reducing hydrogen flow and
      raising stack temperature for the same power.
    """
    if fault not in ("none", "bias", "drift", "efficiency"):
        raise ValueError(f"unknown fault: {fault}")
    rng = np.random.default_rng(seed)
    z_load = rng.normal(size=n)
    z_ambient = rng.normal(size=n)
    power = 10.0 + 1.4 * z_load + 0.03 * z_ambient + rng.normal(0.0, 0.06, n)
    h2_base = 200.0 + 27.9 * z_load + 0.5 * z_ambient
    temp_base = 60.0 + 3.0 * z_load + 0.8 * z_ambient
    cooling = 12.0 + 1.6 * z_load + 0.5 * z_ambient + rng.normal(0.0, 0.12, n)
    pressure = 30.0 + 0.6 * z_load - 0.2 * z_ambient + rng.normal(0.0, 0.06, n)
    ambient = 25.0 + 4.0 * z_ambient + rng.normal(0.0, 0.2, n)
    h2_noise = rng.normal(0.0, 0.45, n)
    temp_noise = rng.normal(0.0, 0.25, n)
    eta = np.ones(n)
    h2 = h2_base + h2_noise
    stack_temp = temp_base + temp_noise
    if fault != "none":
        if onset is None:
            onset = n // 3
        if onset < 0 or onset >= n:
            raise ValueError("onset must be within the data length")
        post = np.arange(n) >= onset
        steps = np.where(post, np.arange(n) - onset + 1, 0).astype(float)
        if fault == "bias":
            h2 = h2 + bias_size * post
        elif fault == "drift":
            pressure = pressure + drift_rate * steps
        elif fault == "efficiency":
            eta = np.clip(1.0 - loss_rate * steps, 0.0, 1.0)
            h2 = h2_base * eta + h2_noise
            stack_temp = temp_base + 40.0 * (1.0 - eta) + temp_noise
    return np.column_stack([power, h2, stack_temp, cooling, pressure, ambient])


def detection_delay(alarms: np.ndarray, onset: int) -> int | None:
    """First alarm index at or after onset, minus onset; None if not detected."""
    idx = np.where(alarms[onset:])[0]
    if len(idx) == 0:
        return None
    return int(idx[0])
