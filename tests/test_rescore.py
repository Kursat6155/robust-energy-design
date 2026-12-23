import numpy as np

from robustdesign.optimize import cvar_lcoh
from robustdesign.plant import DESIGN_NAMES, evaluate_designs
from robustdesign.rescore import (
    change_vs_nominal,
    design_from_dict,
    designs_from_json,
    score_designs,
)
from robustdesign.scenarios import central_scenario


def test_rescore_helper_reproduces_direct_evaluation_and_changes():
    scenarios = central_scenario("puglia")
    designs = np.array(
        [
            [77.0, 0.0, 0.0, 29.0, 4000.0],
            [81.0, 0.0, 0.0, 28.0, 3000.0],
        ]
    )
    scores = score_designs(designs, scenarios, backend="numpy")
    reference = evaluate_designs(designs, scenarios, backend="numpy")
    assert np.allclose(scores["lcoh"], reference["lcoh"])
    assert np.allclose(scores["mean"], reference["lcoh"].mean(axis=1))
    assert np.allclose(
        scores["cvar90"], cvar_lcoh(reference["lcoh"], alpha=0.9)
    )
    assert np.allclose(
        scores["mean_served_fraction"],
        reference["served_fraction"].mean(axis=1),
    )
    changes = change_vs_nominal(scores)
    assert np.isclose(changes["mean"][0], 0.0)
    assert np.isclose(changes["mean"][1], scores["mean"][1] - scores["mean"][0])
    assert np.isclose(
        changes["cvar90"][1], scores["cvar90"][1] - scores["cvar90"][0]
    )


def test_designs_from_json_reconstructs_all_seven_designs():
    def design(value):
        return {name: float(value + i) for i, name in enumerate(DESIGN_NAMES)}

    payload = {
        "optimizer": {
            method: {"design": design(index)}
            for index, method in enumerate(
                ("nominal", "averaged_year", "expected", "cvar90", "minmax_regret")
            )
        },
        "rule": {"tuned_design": design(5)},
        "single_year_luck": {"test": {"worst_year_design": design(6)}},
    }
    matrix = designs_from_json(payload)
    assert matrix.shape == (7, len(DESIGN_NAMES))
    assert np.allclose(matrix[0], design_from_dict(design(0)))
    assert np.allclose(matrix[5], design_from_dict(design(5)))
    assert np.allclose(matrix[6], design_from_dict(design(6)))
