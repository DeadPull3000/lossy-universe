from pathlib import Path

import numpy as np

from lossy_universe.data import FAMILIAR


def test_proxy_class_stays_out_of_model_and_reference_fits(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from score_proxy_utility import select_roles

    rows = [{"object_id": f"{label}/{role}/{i}", "class_id": label, "role": role}
            for label in FAMILIAR for role in ("train", "validation") for i in range(6)]
    design = {"proxy_class": 7, "sampling_seed": 44101, "training_cap_per_class": 3, "early_stop_cap_per_class": 2}
    result = select_roles(rows, 311, design)
    assert len(result["train"]) == 21 and len(result["early_stop"]) == 14
    assert all(row["class_id"] != 7 for role in ("train", "early_stop") for row in result[role])
    assert sum(row["class_id"] == 7 for row in result["query"]) == 6
    ids = [row["object_id"] for role in result.values() for row in role]
    assert len(ids) == len(set(ids))


def test_display_features_reject_no_flux_and_detect_rotation_residual(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from score_proxy_utility import display_features

    rgb = np.full((64, 64, 3), 5, dtype=np.uint8)
    assert display_features(rgb) is None
    rgb[24:40, 24:40] = 200
    symmetric = display_features(rgb)
    assert symmetric["asymmetry"] == 0 and symmetric["concentration"] > 0
    rgb[20:24, 20:24] = 200
    shifted = display_features(rgb)
    assert shifted["asymmetry"] > 0 and shifted["log_area"] > symmetric["log_area"]
    assert display_features(rgb[::-1, ::-1]) == shifted


def test_low_prevalence_pool_preserves_all_familiar_queries(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from analyze_proxy_utility import proxy_pools

    labels = {f"known-{i}": 2 for i in range(190)} | {f"withheld-{i}": 7 for i in range(40)}
    design = {"proxy_class": 7, "sampling_seed": 44101, "rare_prevalence": 0.05, "budgets": [25, 50, 100]}
    first = proxy_pools(labels, design)
    again = proxy_pools(dict(reversed(list(labels.items()))), design)
    assert first == again
    assert len(first["development"]) == 230 and len(first["proxy_p05"]) == 200
    assert sum(labels[key] == 7 for key in first["proxy_p05"]) == 10
    assert {key for key in labels if labels[key] == 2} <= set(first["proxy_p05"])
