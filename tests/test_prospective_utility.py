from pathlib import Path
import json
import sqlite3

import numpy as np
import pytest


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


def test_amended_acquisition_imports_only_verified_cached_images(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from acquire_prospective_utility import reuse_qualification
    from lossy_universe.artifacts import digest

    old = tmp_path / "old"
    cache = old / "cache"
    cache.mkdir(parents=True)
    source = cache / "example.jpg"
    source.write_bytes(b"original inspected cutout")
    db = old / "progress.sqlite"
    decision = {"status": "qualified", "source_file": "cache/example.jpg", "source_sha256": digest(source)}
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE images (id TEXT, result TEXT)")
        connection.execute("INSERT INTO images VALUES (?,?)", ("object", json.dumps(decision)))
    connection.close()
    target = tmp_path / "new_cache"
    target.mkdir()
    provenance = {"qualification_db_sha256": digest(db), "attempted": 1}
    assert reuse_qualification(db, target, provenance, {"object"}) == {"object": decision}
    assert (target / source.name).read_bytes() == source.read_bytes()
    source.write_bytes(b"changed inspected cutout")
    with pytest.raises(ValueError, match="changed"):
        reuse_qualification(db, target, provenance, {"object"})
