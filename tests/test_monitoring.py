import numpy as np

from robustdesign.monitoring import (
    PCAMonitor,
    SENSOR_LABELS,
    SENSOR_NAMES,
    UnivariateChart,
    augment_with_specific_consumption,
    calibrate_joint_limits,
    calibrate_univariate_limit,
    detection_delay,
    simulate_plant,
)


def test_simulated_data_is_clearly_parameterised_and_reproducible():
    a = simulate_plant(200, seed=5, fault="none")
    b = simulate_plant(200, seed=5, fault="none")
    assert a.shape == (200, 6)
    assert np.array_equal(a, b)
    biased = simulate_plant(200, seed=5, fault="bias", onset=100, bias_size=3.0)
    assert np.allclose(biased[:100], a[:100])
    assert np.isclose((biased[100:, 1] - a[100:, 1]).mean(), 3.0)
    drift = simulate_plant(200, seed=5, fault="drift", onset=100, drift_rate=0.06)
    assert np.allclose(drift[:100], a[:100])
    assert np.isclose(drift[100, 4] - a[100, 4], 0.06)
    eff = simulate_plant(200, seed=5, fault="efficiency", onset=100, loss_rate=0.002)
    assert np.allclose(eff[:100], a[:100])
    assert eff[100:, 1].mean() < a[100:, 1].mean()
    assert eff[100:, 2].mean() > a[100:, 2].mean()


def test_pca_fit_scores_contributions_and_limits():
    train = simulate_plant(1500, seed=1)
    monitor = PCAMonitor(n_components=2).fit(train)
    t2, q = monitor.score(train)
    assert t2.shape == (1500,)
    assert np.all(t2 >= 0) and np.all(q >= 0)
    contrib = monitor.contributions(train)
    assert contrib["q"].shape == (1500, 6)
    assert np.allclose(contrib["q"].sum(axis=1), q, rtol=1e-10)
    assert np.allclose(contrib["t2"].sum(axis=1), t2, rtol=1e-10)
    cal = simulate_plant(4000, seed=2)
    info = calibrate_joint_limits(monitor, cal, 0.01)
    assert 0.005 <= info["far_cal"] <= 0.015
    alarms = monitor.alarm(cal)
    assert alarms.dtype == bool
    assert abs(alarms.mean() - 0.01) < 0.005


def test_equal_false_alarm_rate_and_earlier_detection_than_univariate():
    train = simulate_plant(2000, seed=10)
    calibration = simulate_plant(8000, seed=11)
    test_fault_free = simulate_plant(8000, seed=12)

    monitor = PCAMonitor(n_components=2).fit(train)
    chart = UnivariateChart(k_sigma=3.0).fit(train)
    target_far = float(chart.alarm(calibration).mean())
    calibrate_joint_limits(monitor, calibration, target_far)
    pca_far = float(monitor.alarm(test_fault_free).mean())
    uni_far = float(chart.alarm(test_fault_free).mean())
    assert abs(pca_far - uni_far) < 0.006
    assert abs(pca_far - target_far) < 0.006

    delays_pca = []
    delays_uni = []
    for seed in range(10):
        onset = 80
        faulty = simulate_plant(180, seed=100 + seed, fault="bias", onset=onset, bias_size=12.0)
        pca_alarm = monitor.alarm(faulty)
        uni_alarm = chart.alarm(faulty)
        delays_pca.append(detection_delay(pca_alarm, onset))
        delays_uni.append(detection_delay(uni_alarm, onset))
    assert len(delays_pca) == 10 and all(d is not None for d in delays_pca)
    assert max(delays_pca) <= 2
    # A 12 kg/h (6 %) bias is far below the univariate 3-sigma limit, so most
    # univariate 'detections' are random false alarms; use censored delay.
    uni_censored = [d if d is not None else 999 for d in delays_uni]
    assert float(np.median(uni_censored)) > 20.0


def test_specific_consumption_augmentation_and_limit_calibration():
    train = simulate_plant(4000, seed=30)
    aug = augment_with_specific_consumption(train)
    assert aug.shape == (4000, 7)
    assert np.allclose(aug[:, 6], 1000.0 * train[:, 0] / train[:, 1])
    assert len(set(SENSOR_LABELS[name] for name in SENSOR_NAMES)) == 6
    chart = UnivariateChart(k_sigma=3.0).fit(aug)
    cal = simulate_plant(4000, seed=31)
    info = calibrate_univariate_limit(chart, augment_with_specific_consumption(cal), 0.01)
    assert abs(info["far_cal"] - 0.01) <= 0.002
    assert abs(float(chart.alarm(augment_with_specific_consumption(cal)).mean()) - 0.01) <= 0.002
    # A hydrogen-flow bias changes the power/flow ratio and is detected at once.
    faulty = simulate_plant(200, seed=32, fault="bias", onset=80, bias_size=12.0)
    alarms = chart.alarm(augment_with_specific_consumption(faulty))
    delay = detection_delay(alarms, 80)
    assert delay is not None and delay <= 2


def test_efficiency_loss_detection_and_contribution_localises_hydrogen_sensor():
    train = simulate_plant(2000, seed=20)
    calibration = simulate_plant(6000, seed=21)
    monitor = PCAMonitor(n_components=2).fit(train)
    calibrate_joint_limits(monitor, calibration, 0.01)
    onset = 100
    faulty = simulate_plant(300, seed=22, fault="efficiency", onset=onset, loss_rate=0.002)
    alarms = monitor.alarm(faulty)
    delay = detection_delay(alarms, onset)
    assert delay is not None
    assert delay < 60
    # Contribution at a detected sample should be largest on a variable affected
    # by the efficiency fault (hydrogen flow or stack temperature).
    first = onset + delay
    contrib = monitor.contributions(faulty[first:first + 1])
    top = int(np.argmax(contrib["q"][0]))
    assert top in (1, 2)
    biased = simulate_plant(200, seed=23, fault="bias", onset=100, bias_size=12.0)
    delay_bias = detection_delay(monitor.alarm(biased), 100)
    assert delay_bias is not None and delay_bias <= 2
