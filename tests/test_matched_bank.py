from pathlib import Path

import numpy as np


def test_matching_changes_the_queue_while_calibration_changes_alarms(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from analyze_matched_bank import MATCHED, REFERENCE, UNMATCHED, evaluate_pool

    classes = {"a": 2, "b": 0, "c": 1, "d": 3}
    scores = {17: {
        REFERENCE: np.array([0.2, 0.9, 0.3, 0.1]),
        UNMATCHED: np.array([0.8, 0.7, 0.1, 0.2]),
        MATCHED: np.array([0.1, 0.7, 0.3, 0.2]),
    }}
    historical = {
        (17, REFERENCE): {"hits": 1, "counts": (4, 2), "top": ["b"], "fpr": 0.0},
        (17, UNMATCHED): {"hits": 0, "counts": (4, 2), "top": ["a"], "fpr": 0.5},
    }
    calibration = {17: (0.5, {"original_bank": {"threshold": 0.8}, "jpeg_bank": {"threshold": 0.3}})}
    design = {"review_budget": 1, "bootstrap_draws": 32, "bootstrap_seed": 42}
    result, raw = evaluate_pool("fixture", classes, scores, historical, calibration, design)

    assert result["mean_recall"] == {REFERENCE: 0.5, UNMATCHED: 0.0, MATCHED: 0.5}
    assert result["matching_gain"]["estimate"] == 0.5
    assert result["remaining_loss"] == {"estimate": 0.0, "interval_95": [0.0, 0.0]}
    seed = result["by_seed"][0]
    assert seed["jpeg_queue_overlap"] == 0
    assert seed["alarms"]["original_bank"]["original_threshold"]["familiar_alarms"] == 1
    assert seed["alarms"]["original_bank"]["jpeg_validation_threshold"]["familiar_alarms"] == 0
    assert seed["alarms"]["jpeg_bank"]["jpeg_validation_threshold"]["withheld_alarms"] == 1
    assert [row["object_id"] for row in raw] == list(classes)
