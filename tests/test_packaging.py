from importlib import resources

import numpy as np

import robustdesign
from robustdesign.weather import (
    OPTIMISATION_YEARS,
    SITE_NAMES,
    load_metadata,
    load_site,
    select_typical_year,
    typical_year,
)


def test_package_version_and_api():
    assert robustdesign.__version__ == "0.1.0"
    for name in ["sample_marginals", "sobol_indices", "PolynomialChaos", "GaussianProcess"]:
        assert hasattr(robustdesign, name)


def test_package_data_is_available_through_importlib_resources():
    data_dir = resources.files("robustdesign").joinpath("data")
    assert data_dir.joinpath("weather_metadata.json").is_file()
    metadata = load_metadata()
    assert metadata["licence"] == "CC BY 4.0"
    for site in SITE_NAMES:
        assert data_dir.joinpath(f"{site}.npz").is_file()
        pv, wind = load_site(site)
        assert pv.shape == (10, 8760)
        assert wind.shape == (10, 8760)
        assert np.isfinite(pv).all() and np.isfinite(wind).all()


def test_metadata_stores_typical_year_rule_and_selected_year():
    metadata = load_metadata()
    assert "monthly" in metadata["sites"]["puglia"]["typical_year_rule"]
    for site in SITE_NAMES:
        info = metadata["sites"][site]
        chosen = typical_year(site)
        assert chosen == info["typical_year"]
        assert chosen in OPTIMISATION_YEARS
        assert str(chosen) in info["typical_year_distances"]
        pv, wind = load_site(site)
        recomputed, distances = select_typical_year(pv, wind)
        assert recomputed == chosen
        assert len(distances) == len(OPTIMISATION_YEARS)
