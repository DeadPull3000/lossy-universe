from pathlib import Path

import numpy as np


def test_utility_floor_stops_a_reproducible_gain(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from evaluate_prospective_utility import evaluate

    ids = [f"q{i:02d}" for i in range(15)]
    labels = np.array([0, 0, 1, 1] + [2] * 11)
    scores = {seed: {key: {"msp": 30.0 - i, "knn": float(i), "shape_knn": float(i)}
                     for i, key in enumerate(ids)} for seed in (17, 43, 101)}
    design = {"primary_detector": "msp", "comparators": ["shape_knn", "knn"], "review_budget": 5,
              "bootstrap_draws": 32, "bootstrap_seed": 45018, "one_sided_alpha": 0.05,
              "minimum_hits_per_queue": 5, "minimum_passing_seeds": 2}
    result, _, _ = evaluate(ids, labels, scores, design)
    assert result["utility_gate"]["one_sided_lower_hit_gain_vs_shape"] > 0
    assert result["utility_gate"]["seeds_reaching_floor"] == 0
    assert not result["utility_gate"]["pass"]
    assert result["r7"] == "closed under preregistered stop"
    design["minimum_hits_per_queue"] = 4
    result, _, _ = evaluate(ids, labels, scores, design)
    assert result["utility_gate"]["pass"]
