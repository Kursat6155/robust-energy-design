"""Helpers to reconstruct and re-score stored case-study designs."""

from __future__ import annotations

import numpy as np

from .optimize import cvar_lcoh
from .plant import DESIGN_NAMES, CostModel, ScenarioSet, evaluate_designs

EVAL_METHODS = (
    "nominal",
    "averaged_year",
    "expected",
    "cvar90",
    "minmax_regret",
    "rule_tuned",
    "worst_single_year",
)


def design_from_dict(design: dict[str, float]) -> np.ndarray:
    """Convert a stored design dictionary into a vector in DESIGN_NAMES order."""
    return np.array([float(design[name]) for name in DESIGN_NAMES], dtype=float)


def designs_from_json(site_payload: dict) -> np.ndarray:
    """Reconstruct the seven evaluated designs from a stored site payload."""
    rows = [
        design_from_dict(site_payload["optimizer"][method]["design"])
        for method in (
            "nominal",
            "averaged_year",
            "expected",
            "cvar90",
            "minmax_regret",
        )
    ]
    rows.append(design_from_dict(site_payload["rule"]["tuned_design"]))
    rows.append(
        design_from_dict(site_payload["single_year_luck"]["test"]["worst_year_design"])
    )
    return np.vstack(rows)


def score_designs(
    designs: np.ndarray,
    scenarios: ScenarioSet,
    cost_model: CostModel | None = None,
    backend: str = "auto",
) -> dict[str, np.ndarray]:
    """Score design rows on scenarios and return LCOH and summary vectors."""
    result = evaluate_designs(
        designs,
        scenarios,
        cost_model=cost_model,
        backend=backend,
    )
    lcoh = result["lcoh"]
    return {
        "lcoh": lcoh,
        "mean": np.mean(lcoh, axis=1),
        "cvar90": cvar_lcoh(lcoh, alpha=0.9),
        "mean_served_fraction": np.mean(result["served_fraction"], axis=1),
        "mean_unmet_kg_per_year": np.mean(result["unmet_kg"], axis=1),
    }


def change_vs_nominal(scores: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Signed change of each design relative to the first (nominal) row."""
    return {
        "mean": scores["mean"] - scores["mean"][0],
        "cvar90": scores["cvar90"] - scores["cvar90"][0],
    }
