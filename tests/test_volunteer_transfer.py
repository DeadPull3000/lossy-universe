from pathlib import Path
from types import SimpleNamespace

import pytest

from lossy_universe.artifacts import Store, digest, read_json, save_json, write_table


def test_external_evaluation_reports_candidate_gain_and_jpeg_loss(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from evaluate_volunteer_transfer import evaluate

    ids = [f"id-{i:03}" for i in range(100)]
    labels = [0] * 3 + [1] * 3 + [2] * 94
    inference = [{"object_id": key} for key in ids]
    custody_path = tmp_path / "custody.parquet"
    write_table(custody_path, [row | {"class_id": label} for row, label in zip(inference, labels, strict=True)],
                ("object_id",))
    protocol = {"study_id": "external", "custody_sha256": digest(custody_path), "withheld": 6, "review_budget": 10}
    design = {"review_budget": 10, "bootstrap_draws": 128, "bootstrap_seed": 8}
    run = SimpleNamespace(study_id="baseline", thresholds={17: {"knn": {"threshold": 2}}})
    store = Store(tmp_path / "analysis", "external synthetic evaluation")

    scores = []
    for i, key in enumerate(ids):
        for condition in ("original", "jpeg_strong"):
            base = 3 if i == 0 or 6 <= i < 16 else 0
            candidate = 4 if i < (6 if condition == "original" else 4) else 2 if i >= 6 else 0
            scores.append({"object_id": key, "condition": condition, "knn": base, "class_normalized_knn": candidate})
    scored = store.run("score", {}, lambda out: write_table(out / "scores.parquet", scores, ("object_id", "condition")))
    fitted = store.run("calibrate", {}, lambda out: save_json(out / "calibration.json", {"threshold": {"threshold": 2}}))
    payloads = store.run("pixels", {}, lambda out: write_table(out / "payloads.parquet", [
        {"object_id": key, "png_bytes": 10, "jpeg_bytes": 2} for key in ids
    ], ("object_id",)))

    out = evaluate(run, store, design, tmp_path / "external_protocol.json", protocol, inference, payloads,
                   {17: fitted}, {17: scored}, {})
    result = read_json(out / "external_transfer.json")
    assert result["candidate_original_recall_gain"]["estimate"] == pytest.approx(5 / 6)
    assert result["jpeg_recall_loss"]["class_normalized_knn"]["estimate"] == pytest.approx(2 / 6)
    assert result["candidate_clears_gain_gate"]
    assert result["png_pixel_controls_passed"] == 100
    assert result["jpeg_savings_vs_png"] == pytest.approx(0.8)
