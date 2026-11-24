from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from lossy_universe.artifacts import StagePaused, Store, read_json, read_table, verify
from lossy_universe.config import load
from lossy_universe.data import PixelStore, allocate_strata, audit_release, build_pools, resolve_groups, write_fixture
from lossy_universe import models
from lossy_universe.pipeline import FrozenRun, Study, smoke


CONFIG = Path(__file__).parents[1] / "configs" / "smoke.yaml"


def test_fixture_duplicate_conflict_and_wrong_digest(tmp_path):
    config = load(CONFIG)
    source = tmp_path / "conflict.h5"
    write_fixture(source, config.size, conflict=True)
    results = tmp_path / "results"
    results.mkdir()
    with pytest.raises(ValueError, match="MD5 mismatch"):
        audit_release(source, replace(config, profile="core", size=256, release_md5="0" * 32), results)
    audit_release(source, config, results)
    assert read_json(results / "data_manifest.json")["counts"] == {"canonical": 135, "conflicting_labels": 2}
    assert allocate_strata(16) == [11, 3, 2]


def test_native_cache_preserves_chunked_image_bytes(tmp_path):
    config = load(CONFIG)
    fixture = tmp_path / "fixture.h5"
    chunked = tmp_path / "chunked.h5"
    write_fixture(fixture, config.size)
    with h5py.File(fixture, "r") as original, h5py.File(chunked, "w") as changed:
        changed.create_dataset("images", data=original["images"][:], compression="gzip", chunks=(16, 16, 16, 1))
        changed.create_dataset("ans", data=original["ans"][:])
    audited = tmp_path / "audit"
    audited.mkdir()
    audit_release(chunked, config, audited)
    cache = read_json(audited / "data_manifest.json")["pixel_cache"]
    assert cache["path"] == "pixels.npy"
    with PixelStore(audited / cache["path"]) as cached, PixelStore(fixture) as original:
        for row in (136, 3, 81, 0):
            np.testing.assert_array_equal(cached.read_rgb(row), original.read_rgb(row))


def test_nearby_sky_pairs_wrap_and_remain_in_custody():
    rows = [
        {"sample_id": "z", "source_row": 0, "pixel_sha256": "a", "class_id": 2, "ra": 359.99995, "dec": 0},
        {"sample_id": "a", "source_row": 1, "pixel_sha256": "b", "class_id": 2, "ra": 0, "dec": 0},
    ]
    assert resolve_groups(rows)[0]["disposition"] == "review"
    assert all(row["exclusion_reason"] == "unresolved_identity" for row in rows)
    resolve_groups(rows, [{"first_id": "z", "second_id": "a", "disposition": "merge", "reason": "same source"}])
    assert rows[0]["object_id"] == "a" and rows[0]["is_canonical"] and not rows[1]["is_canonical"]


def test_nested_pool_rounding_and_secondary_shortfall():
    config = replace(load(CONFIG), percentage=(1, 5, 10), primary_percentage=5,
                     budgets=(25, 50, 100), primary_budget=50)
    familiar = [{"object_id": f"familiar-{index}", "class_id": index % 8 + 2, "role": "test"}
                for index in range(2000)]
    hidden = [{"object_id": f"hidden-{label}-{index}", "class_id": label, "role": "withheld"}
              for label in (0, 1) for index in range(112)]
    pools, unavailable = build_pools(familiar + hidden, config)
    assert unavailable == {}
    assert [len(pools[key]) for key in ("p01", "p05", "p10")] == [2020, 2105, 2222]
    p01, p05, p10 = ({row["object_id"] for row in pools[key]} for key in ("p01", "p05", "p10"))
    assert p01 < p05 < p10
    assert sum(row["class_id"] == 0 for row in pools["p05"]) == 52
    assert sum(row["class_id"] == 1 for row in pools["p05"]) == 53
    available, unavailable = build_pools(familiar + hidden[:52] + hidden[112:165], config)
    assert set(available) == {"p01", "p05"} and set(unavailable) == {"p10"}


def test_interrupted_commit_recovery_and_tampering(tmp_path):
    store = Store(tmp_path, "synthetic")

    def interrupted(path):
        (path / "half.txt").write_text("incomplete", encoding="utf-8")
        raise InterruptedError("simulated write interruption")

    with pytest.raises(InterruptedError):
        store.run("sample", {"a": 1}, interrupted)
    assert len(list(tmp_path.rglob("*.failed.json"))) == 1
    assert not list(tmp_path.rglob("run_manifest.json"))
    result = store.run("sample", {"a": 1}, lambda path: (path / "value").write_bytes(b"actual"))
    assert store.run("sample", {"a": 1}, interrupted) == result
    (result / "value").write_bytes(b"changed")
    with pytest.raises(ValueError, match="modified"):
        verify(result)


def test_training_resumes_with_identical_weights_after_epoch(tmp_path, monkeypatch):
    config = replace(load(CONFIG), epochs=3)
    fixture = tmp_path / "fixture.h5"
    write_fixture(fixture, config.size)
    study = Study(tmp_path / "study", "synthetic")
    study.audit(config, fixture)
    study.split(config)
    source, rows, _ = study._familiar()
    expected = tmp_path / "uninterrupted"
    expected.mkdir()
    models.fit_model(source, rows, config, 17, expected)

    save_epoch = models.save_epoch

    def interrupt_after_save(path, state):
        save_epoch(path, state)
        raise InterruptedError("simulated shutdown after epoch 1")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(models, "save_epoch", interrupt_after_save)
        with pytest.raises(InterruptedError):
            study.train(config, 17)
    with pytest.raises(ValueError, match="Missing upstream"):
        study.path("train-17")

    with pytest.raises(StagePaused) as paused:
        study.train(config, 17, through_epoch=2)
    pause_receipt = read_json(paused.value.receipt)
    assert pause_receipt["status"] == "paused"
    assert pause_receipt["progress"]["completed_epoch"]["epoch"] == 2
    with pytest.raises(ValueError, match="Missing upstream"):
        study.path("train-17")

    resumed = study.train(config, 17)
    for file in ("model.json", "training.parquet"):
        assert (resumed / file).exists()
    expected_weights, actual_weights = (
        torch.load(directory / "checkpoint.pt", weights_only=True) for directory in (expected, resumed)
    )
    assert all(torch.equal(weights, actual_weights[key]) for key, weights in expected_weights.items())
    np.testing.assert_array_equal(np.load(resumed / "bank.npy"), np.load(expected / "bank.npy"))
    fields = ("epoch", "validation_macro_f1", "training_loss")
    for directory in (expected, resumed):
        epochs = read_table(directory / "training.parquet", ("epoch",))
        assert len(epochs) == 3
        if directory == expected:
            expected_metrics = [[epoch[field] for field in fields] for epoch in epochs]
        else:
            assert [[epoch[field] for field in fields] for epoch in epochs] == expected_metrics


def test_smoke_and_independent_lossless_control(tmp_path):
    config = replace(load(CONFIG), memory_format="channels_last")
    report = smoke(config, tmp_path)
    assert smoke(config, tmp_path) == report
    summary = read_json(report / "summary.json")
    assert summary["provenance"] == "synthetic"
    assert summary["pool_results"]["p20"]["n"] == 20
    assert summary["pool_results"]["p20"]["hidden"] == 4
    protocol = next((tmp_path / "freeze").glob("*/protocol.json"))
    run = FrozenRun(protocol)
    assert len(run.union) == 20 and all("class_id" not in row and "pool" not in row for row in run.union)
    checked = run.evaluate(check_only=True)
    assert checked["score_partitions"] == 5 and checked["embedding_checks"] == 4
    embedding_checks = read_table(run.path(run._index("evaluate")) / "embedding_checks.parquet", ("seed", "condition"))
    assert all(row["checked_count"] == 20 for row in embedding_checks)
    _, strong = run._encoding("jpeg_strong")
    assert any(row["mse"] > 0 for row in strong.values())
    assert np.isfinite([row["ssim"] for row in strong.values()]).all()
    _, png = run._encoding("png")
    assert all(row["exact_match"] and row["psnr_db"] is None for row in png.values())
    assert (report / "index.html").exists()
    assert (report / "recall_vs_bytes.png").exists()
    assert len(read_json(report / "case_index.json")) > 0
    reproduced = run.verify_case(0)
    replay = read_json(reproduced / "reproduction.json")
    assert replay["status"] == "verified"
    assert replay["primary_contrast"]["hidden"] == 4
    assert replay["primary_contrast"]["loss"] == summary["pool_results"]["p20"]["contrasts"][replay["condition"]]["loss"]

    scores = run.path(run._index("score", "jpeg_mild", 17))
    rows = read_table(scores / "scores.parquet", ("object_id",))
    assert len(rows) == 20 and not any("class_id" in row for row in rows)
    (scores / "scores.parquet").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="modified"):
        run.evaluate()
