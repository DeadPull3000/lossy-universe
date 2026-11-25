from pathlib import Path

import numpy as np

from lossy_universe.detection import rank


def test_rank_50_tie_and_changed_withheld_membership(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_saved_queues import queue_rows

    ids = [f"{number:02d}" for number in range(53)]
    labels = np.full(len(ids), 2)
    labels[0], labels[52] = 0, 1
    original = np.arange(len(ids))[::-1].astype(float)
    compressed = original.copy()
    compressed[0], compressed[52] = -1, 53
    compressed[49] = compressed[50]
    initial, encoded = rank(original, ids), rank(compressed, ids)
    row, members = queue_rows({}, ids, labels, compressed, encoded, initial, 50)
    assert encoded[49:51].tolist() == [49, 50]
    assert row["cutoff_gap"] == 0
    assert row["hits"] == 1 and row["withheld_retained"] == 0
    assert {r["object_id"]: r["disposition"] for r in members if r["class_id"] < 2} == {
        "00": "lost", "52": "gained",
    }
    familiar_scores = np.where(labels < 2, -100, original)
    familiar_first = rank(familiar_scores, ids)
    zero, _ = queue_rows({}, ids, labels, familiar_scores, familiar_first, initial, 50)
    assert zero["hits"] == 0 and zero["familiar_slots"] == 50


def test_identical_scores_have_zero_paired_bootstrap_loss(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_saved_queues import bootstrap_queue
    from replay_queue import resample_counts

    labels = np.array([0, 0, 1, 2, 2, 2, 2])
    scores = np.array([0.8, 0.7, 0.4, 0.3, 0.9, 0.7, 0.4])
    ids = list("abcdefg")
    counts = resample_counts(labels, 64, 8401)
    left, repeated, _ = bootstrap_queue(rank(scores, ids), counts, labels < 2, 4)
    right, _, _ = bootstrap_queue(rank(scores.copy(), ids), counts, labels < 2, 4)
    np.testing.assert_array_equal(left - right, np.zeros(64))
    assert repeated.max() > 1
