import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "pyproject.toml").exists() or not (ROOT / "docs").exists():
    pytest.skip(
        "repository files (README, docs, examples) are not shipped inside the wheel",
        allow_module_level=True,
    )


def test_required_repository_files_exist():
    required = [
        "pyproject.toml",
        "LICENSE",
        "CITATION.cff",
        "README.md",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        ".gitignore",
        ".github/workflows/ci.yml",
        ".github/ISSUE_TEMPLATE/bug_report.md",
        ".github/ISSUE_TEMPLATE/feature_request.md",
        "docs/00_basics.md",
        "docs/01_sampling_and_sensitivity.md",
        "docs/02_robust_design.md",
        "docs/03_measurements.md",
        "docs/04_case_study.md",
        "docs/results.md",
        "tools/check_readme.py",
        "tools/fetch_weather.py",
    ]
    for rel in required:
        assert (ROOT / rel).exists(), rel


def test_license_and_citation_metadata():
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Copyright (c) 2026 Kürşat Deniz" in license_text
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    for token in [
        "cff-version: 1.2.0",
        "family-names: Deniz",
        "given-names: Kürşat",
        "version: 0.1.0",
        "date-released: 2026-12-23",
        "repository-code: https://github.com/Kursat6155/robust-energy-design",
    ]:
        assert token in citation


def test_docs_have_three_exercises_and_answers():
    for name in [
        "docs/00_basics.md",
        "docs/01_sampling_and_sensitivity.md",
        "docs/02_robust_design.md",
        "docs/03_measurements.md",
    ]:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "## Exercises" in text
        assert "<summary>Short answers</summary>" in text
        exercise_section = text.split("## Exercises", 1)[1]
        numbered = re.findall(r"^\d\. ", exercise_section, flags=re.MULTILINE)
        assert len(numbered) >= 3, name


def test_no_email_addresses_or_local_user_paths_in_public_files():
    skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
    # Root-level markdown notes outside the public allowlist are not shipped
    # project files and are skipped without naming them.
    public_root_md = {"README.md", "CHANGELOG.md", "CONTRIBUTING.md"}
    extensions = {".md", ".py", ".toml", ".yml", ".yaml", ".cff", ".txt"}
    email_pattern = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    local_path_pattern = re.compile(r"/Users/[A-Za-z0-9_.-]+")
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in extensions:
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        if (
            path.parent == ROOT
            and path.suffix == ".md"
            and path.name not in public_root_md
        ):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert not email_pattern.search(text), f"email address in {path}"
        assert not local_path_pattern.search(text), f"local user path in {path}"


def test_results_json_store_exact_values_and_required_checks():
    results = ROOT / "results"
    for name in [
        "sampling.json",
        "sensitivity.json",
        "surrogate.json",
        "design_results.json",
        "reconcile.json",
        "monitoring.json",
        "measurement_link.json",
    ]:
        data = json.loads((results / name).read_text(encoding="utf-8"))
        assert isinstance(data, dict) and data, name

    design = json.loads((results / "design_results.json").read_text(encoding="utf-8"))
    assert design["meta"]["dispatch_backend_used"] in ("numba", "numpy")
    assert design["meta"]["min_regret_over_designs"] >= -1e-7
    scenario_design = design["meta"]["scenario_design"]
    assert scenario_design["optimisation_set"]["n"] == 1050
    assert scenario_design["validation_set"]["n"] == 1050
    assert scenario_design["test_set"]["n"] == 10000
    assert scenario_design["test_set"]["years"] == "2017-2019"
    assert scenario_design["regret_set"]["n"] == 70
    optimizer = design["meta"]["optimizer"]
    assert optimizer["nelder_mead_maxfev"] > 0
    assert optimizer["seed_spread_max_relative"] <= 0.003
    tail = design["meta"]["tail_convergence"]["sites"]
    assert len(tail) == 3
    for site_tail in tail.values():
        rows = site_tail["rows"]
        assert [row["n_optimisation_scenarios"] for row in rows] == [70, 140, 350, 1050]
    assert design["sites"]["puglia"]["typical_year"] == 2011
    assert design["sites"]["inner_mongolia"]["typical_year"] == 2016
    assert design["sites"]["west_texas"]["typical_year"] == 2013
    for site, site_data in design["sites"].items():
        assert site_data["regret_check"]["non_negative"] is True
        assert site_data["regret_check"]["n_scenarios"] == 70
        for method, summary in site_data["optimizer"].items():
            assert not summary["active_upper_bounds"], (site, method)
            spread = summary["spread"]
            assert spread["seed_costs"] and len(spread["seed_designs"]) == 3
            assert spread["relative_cost_spread"] <= 0.003 + 1e-12, (site, method)
            assert "design_range_fraction_of_bounds" in spread
        average = site_data["test"]["averaging_effect"]
        assert average["averaged_year_optimum_test_mean_minus_nominal"] > 0.0
        assert "expected" in average["robust_benefit_if_baseline_were_averaged_year"]
        validation = site_data["validation"]
        for method in (
            "nominal",
            "averaged_year",
            "expected",
            "cvar90",
            "minmax_regret",
            "rule_tuned",
            "worst_single_year",
        ):
            assert method in validation
            assert "mean" in validation[method]["lcoh"]
            assert "cvar90" in validation[method]["lcoh"]
            assert "paired_vs_nominal" in validation[method]
        assert len(site_data["sobol"]["ST"]) == 12
        single = site_data["single_year_luck"]
        assert len(single["test"]["per_year"]) == 7
        assert single["test"]["mean_min"] <= single["test"]["mean_max"]
        for penalty in ("4.0", "8.0", "12.0", "20.0", "32.0"):
            assert penalty in site_data["penalty_sensitivity"]
    npz_path = results / "test_lcoh_samples.npz"
    assert npz_path.stat().st_size < 1_000_000
    with np.load(npz_path) as samples:
        assert len(samples.files) == 21
        assert samples[samples.files[0]].dtype == np.float32
        assert samples[samples.files[0]].shape == (10000,)

    monitoring = json.loads((results / "monitoring.json").read_text(encoding="utf-8"))
    assert "SIMULATED" in monitoring["simulated_data_notice"]
    repeated = monitoring["repeated_false_alarm_runs"]
    assert repeated["n_runs"] >= 5
    assert repeated["pca_fault_free_test_far"]["standard_error"] > 0.0
    assert repeated["univariate_with_sec_fault_free_test_far"]["standard_error"] > 0.0
    assert "univariate_3sigma_with_sec" in monitoring
    chance = monitoring["chance_detection_fault_free"]
    for key in ("pca", "univariate_3sigma", "univariate_3sigma_with_sec"):
        assert 0.0 <= chance[key]["detection_rate_within_window"] <= 1.0
    for fault in monitoring["faults"].values():
        assert fault["pca"]["mean_delay_censored_standard_error"] >= 0.0
        assert "detection_rate_standard_error" in fault["univariate_3sigma"]
        assert "univariate_3sigma_with_sec" in fault
        assert "paired_vs_chance" in fault["univariate_3sigma"]


def test_check_readme_script_passes():
    subprocess.run(
        [sys.executable, str(ROOT / "tools" / "check_readme.py")],
        cwd=ROOT,
        check=True,
    )
