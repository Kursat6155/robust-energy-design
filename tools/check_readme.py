#!/usr/bin/env python3
"""Verify README result tables and headline numbers against results/*.json.

Run from the repository root (CI runs it after installing the package). The
README contains two marked result tables and the headline text; every displayed
value is checked against the rounded value computed from the JSON results.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
RESULTS = ROOT / "results"

MAIN_MARKER = "<!-- table:main_results -->"
SUPPLEMENT_MARKER = "<!-- table:supplementary_results -->"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def expected_main_table(data: dict) -> list[list[str]]:
    headers = [
        "Site",
        "Nominal mean",
        "Expected-cost mean",
        "Mean reduction",
        "Nominal CVaR-90",
        "Expected-cost CVaR-90",
        "Price of robustness",
    ]
    rows = [headers]
    for site in ("puglia", "inner_mongolia", "west_texas"):
        site_data = data["sites"][site]
        test = site_data["test"]
        nominal = test["nominal"]["lcoh"]
        expected = test["expected"]["lcoh"]
        rows.append(
            [
                site_data["label"],
                f"{nominal['mean']:.3f}",
                f"{expected['mean']:.3f}",
                f"{nominal['mean'] - expected['mean']:.3f}",
                f"{nominal['cvar90']:.3f}",
                f"{expected['cvar90']:.3f}",
                f"{test['expected']['price_of_robustness_eur_per_kg']:.3f}",
            ]
        )
    return rows


def expected_supplement_table(data: dict) -> list[list[str]]:
    headers = [
        "Site",
        "Averaged-year mean",
        "Bought at penalty (%), nominal / expected",
    ]
    rows = [headers]
    for site in ("puglia", "inner_mongolia", "west_texas"):
        site_data = data["sites"][site]
        test = site_data["test"]
        averaged = test["averaged_year"]["lcoh"]
        nominal = test["nominal"]
        expected = test["expected"]
        nominal_bought = (1.0 - nominal["mean_served_fraction"]) * 100.0
        expected_bought = (1.0 - expected["mean_served_fraction"]) * 100.0
        rows.append(
            [
                site_data["label"],
                f"{averaged['mean']:.3f}",
                f"{nominal_bought:.2f} / {expected_bought:.2f}",
            ]
        )
    return rows


def parse_marked_table(text: str, marker: str) -> list[list[str]]:
    if marker not in text:
        raise AssertionError(f"README must contain marker {marker}")
    after = text.split(marker, 1)[1]
    lines = after.splitlines()
    table_lines = []
    started = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|"):
            table_lines.append(stripped)
            started = True
        elif started:
            break
    if len(table_lines) < 3:
        raise AssertionError(f"README table after {marker} is missing or too short")
    rows = []
    for line in table_lines:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue
        rows.append(cells)
    return rows


def check_tables(text: str, data: dict) -> None:
    separator_rows = [
        line
        for line in text.splitlines()
        if re.fullmatch(r"\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*", line)
    ]
    if len(separator_rows) != 2:
        raise AssertionError(
            f"README should contain exactly two verified tables, found {len(separator_rows)}"
        )
    checks = [
        (MAIN_MARKER, expected_main_table(data)),
        (SUPPLEMENT_MARKER, expected_supplement_table(data)),
    ]
    for marker, expected in checks:
        actual = parse_marked_table(text, marker)
        if actual != expected:
            for i, (row_a, row_e) in enumerate(zip(actual, expected)):
                if row_a != row_e:
                    raise AssertionError(
                        f"README table {marker} row {i} differs:\n"
                        f"  README: {row_a}\n  JSON:   {row_e}"
                    )
            raise AssertionError(
                f"README table {marker} shape {len(actual)}x{len(actual[0])} differs "
                f"from expected {len(expected)}x{len(expected[0])}"
            )


def check_headline(text: str, data: dict) -> None:
    sites = [data["sites"][s] for s in ("puglia", "inner_mongolia", "west_texas")]
    averaged_increases = [
        s["test"]["averaged_year"]["lcoh"]["mean"] - s["test"]["nominal"]["lcoh"]["mean"]
        for s in sites
    ]
    low_avg = f"{min(averaged_increases):.2f}"
    high_avg = f"{max(averaged_increases):.2f}"
    expected_mean_changes = [
        abs(s["test"]["expected"]["lcoh"]["mean"] - s["test"]["nominal"]["lcoh"]["mean"])
        for s in sites
    ]

    pattern_avg = (
        r"costs ([0-9]+\.[0-9]{2}) to ([0-9]+\.[0-9]{2}) EUR/kg more"
    )
    match = re.search(pattern_avg, text)
    if not match:
        raise AssertionError("headline sentence with averaged-year cost range not found")
    if match.groups() != (low_avg, high_avg):
        raise AssertionError(
            f"headline averaged-year range mismatch: README {match.groups()} vs "
            f"JSON {(low_avg, high_avg)}"
        )
    pattern_mean = (
        r"changes the average cost by less than ([0-9]+\.[0-9]{2}) EUR/kg"
    )
    match = re.search(pattern_mean, text)
    if not match:
        raise AssertionError("headline sentence with expected-cost average change not found")
    if not max(expected_mean_changes) < float(match.group(1)):
        raise AssertionError(
            f"headline mean change bound {match.group(1)} is not above "
            f"JSON maximum {max(expected_mean_changes):.6f}"
        )
    expected_cvar_changes = [
        abs(
            s["test"]["expected"]["lcoh"]["cvar90"]
            - s["test"]["nominal"]["lcoh"]["cvar90"]
        )
        for s in sites
    ]
    max_cvar = f"{max(expected_cvar_changes):.2f}"
    pattern_cvar = (
        r"worst-10 % cost by at most ([0-9]+\.[0-9]{2}) EUR/kg"
    )
    match = re.search(pattern_cvar, text)
    if not match:
        raise AssertionError("headline sentence with expected-cost tail change not found")
    if match.group(1) != max_cvar:
        raise AssertionError(
            f"headline tail change mismatch: README {match.group(1)} vs JSON {max_cvar}"
        )
    meta = data["meta"]["scenario_design"]
    test_meta = meta["test_set"]
    expected_scenarios = f"{test_meta['n']:,}"
    if expected_scenarios not in text:
        raise AssertionError(
            f"README does not state the test scenario count {expected_scenarios}"
        )
    years_text = test_meta["years"]
    if years_text not in text:
        raise AssertionError(f"README does not state the test weather years {years_text}")
    if len(data["sites"]) != 3 or "three sites" not in text:
        raise AssertionError("README must state the three-site design and match JSON sites")


def main() -> None:
    text = README.read_text(encoding="utf-8")
    data = load("design_results.json")
    check_tables(text, data)
    check_headline(text, data)
    for name in (
        "sampling.json",
        "sensitivity.json",
        "surrogate.json",
        "reconcile.json",
        "monitoring.json",
        "measurement_link.json",
    ):
        load(name)
    for image in (
        "docs/img/methods.png",
        "docs/img/extra_cost.png",
        "docs/img/lcoh_distributions.png",
        "docs/img/sensitivity_bars.png",
        "docs/img/robustness_tradeoff.png",
        "docs/img/fault_detection.png",
    ):
        if not (ROOT / image).is_file():
            raise AssertionError(f"missing figure: {image}")
    print("README tables and headline numbers match results JSON; all figures exist.")


if __name__ == "__main__":
    main()
