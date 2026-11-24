from types import SimpleNamespace

import numpy as np
import pytest

from lossy_universe.benchmark import model_link
from lossy_universe.detection import alarm_threshold, neighbours, normalise, rank
from lossy_universe.evaluation import (
    check_embedding_bound, occurrence_hits, paired_intervals, queue_counts, random_reference, replay_primary_contrast,
)


def test_known_queue_answers():
    ids = ["43", "31", "66", "04", "11", "29"]
    labels = np.array([1, 0, 2, 2, 3, 4])
    original = np.array([.90, .80, .75, .70, .55, .40])
    changed = original.copy()
    changed[2] = .95
    base_order, changed_order = rank(original, ids), rank(changed, ids)
    hits, total = queue_counts(base_order, labels, 2)
    changed_hits, _ = queue_counts(changed_order, labels, 2)
    assert (hits.sum() / total.sum(), changed_hits.sum() / total.sum()) == (1, .5)
    assert (hits.sum() / 2, changed_hits.sum() / 2) == (1, .5)
    assert len(set(base_order[:2]) & set(changed_order[:2])) == 1
    assert ((original > .79) & (labels >= 2)).sum() == 0
    assert ((changed > .79) & (labels >= 2)).sum() == 1
    assert ((original + .10 > .79) & (labels >= 2)).sum() == 2
    assert np.array_equal(rank(original + .10, ids), base_order)
    assert random_reference(6, 2, 2)["expected_hits"] == 2 / 3
    assert random_reference(6, 2, 2)["recall_ceiling"] == 1
    assert rank([1, 1, 0], ["b", "a", "c"]).tolist() == [1, 0, 2]
    with pytest.raises(ValueError, match="Invalid review"):
        queue_counts(base_order, labels, 7)
    with pytest.raises(ValueError, match="finite"):
        rank([1, np.nan], ["a", "b"])


def test_threshold_ties_and_reference_exactness():
    assert alarm_threshold([0] * 20 + [1]) == {"threshold": 0.0, "count": 21, "alarms": 1}
    assert alarm_threshold([1] * 20 + [1])["alarms"] == 0
    query = [[0, 0], [1, 0]]
    bank = np.array([[0, 1], [1, 0], [-1, 0], [2, 1], [1, 0]])
    ids = ["z", "b", "a", "d", "0"]
    distances, selected = neighbours(query, bank, ids, 3, query_chunk=1, bank_chunk=2)
    brute = np.linalg.norm(np.asarray(query)[:, None, :] - bank, axis=-1)
    for i in range(len(query)):
        order = sorted(range(len(bank)), key=lambda index: (brute[i, index], ids[index]))[:3]
        assert selected[i].tolist() == order
        np.testing.assert_allclose(distances[i], brute[i, order])
    with pytest.raises(ValueError, match="Invalid reference"):
        neighbours(query, bank, ["a"] * len(bank), 3)


def test_kth_distance_shift_is_bounded_by_embedding_movement():
    original = np.array([[1., 0.], [0., 1.]])
    reconstructed = np.array([[2., 0.], [-.25, 1.]])
    bank = normalise([[0., 1.], [1., 0.], [-1., 0.]])
    bank_ids = ["a", "b", "c"]
    first = neighbours(normalise(original), bank, bank_ids, 2)[0][:, -1]
    second = neighbours(normalise(reconstructed), bank, bank_ids, 2)[0][:, -1]
    check = check_embedding_bound(original, reconstructed, first, second, ["query-1", "query-2"])
    assert check["checked_count"] == 2
    assert check["max_bound_excess"] == 0.
    assert check["max_embedding_movement"] > 0
    second[0] += .1
    with pytest.raises(ValueError, match="embedding movement for query-1"):
        check_embedding_bound(original, reconstructed, first, second, ["query-1", "query-2"])


def test_replay_recounts_signed_primary_contrast_across_seeds():
    ids = ("a", "b", "c", "d")
    members = [{"object_id": key, "class_id": label} for label, key in enumerate(ids)]
    config = SimpleNamespace(primary_percentage=5, primary_budget=2, seeds=(17, 43))
    scores = {}
    primary = []
    for seed, variant, order, expected_hits in (
        (17, "original", "abcd", 2), (17, "jpeg_strong", "acbd", 1),
        (43, "original", "bdca", 1), (43, "jpeg_strong", "dbac", 1),
    ):
        scores[seed, variant] = {key: {"knn": 4 - index} for index, key in enumerate(order)}
        primary.append({"seed": seed, "condition": variant, "pool": "p05", "k": 2, "method": "knn",
                        "hidden": 2, "hidden_hits": expected_hits, "recall": expected_hits / 2})
    report = {"primary": primary, "pool_results": {"p05": {"contrasts": {"jpeg_strong": {"loss": .25}}}}}

    replay = replay_primary_contrast(members, scores, report, config, "jpeg_strong")
    assert replay["loss"] == .25
    assert replay["counts"] == [
        {"seed": 17, "original_hits": 2, "encoded_hits": 1},
        {"seed": 43, "original_hits": 1, "encoded_hits": 1},
    ]
    report["pool_results"]["p05"]["contrasts"]["jpeg_strong"]["loss"] *= -1
    with pytest.raises(ValueError, match="Primary recall loss differs"):
        replay_primary_contrast(members, scores, report, config, "jpeg_strong")


def test_bootstrap_occurrences_and_zero_loss():
    labels = np.array([0, 1, *range(2, 10)])
    counts = np.array([1, 2, 0, 3, 0, 0, 0, 0, 2, 2])
    order = np.array([1, 0, *range(2, 10)])
    explicitly_repeated = np.repeat(order, counts[order])
    for k in range(1, len(labels) + 1):
        assert occurrence_hits(order, counts, labels < 2, k) == (labels[explicitly_repeated[:k]] < 2).sum()
    predictions = np.maximum(labels, 2)
    keys = [(17, "original"), (17, "jpeg")]
    intervals = paired_intervals(labels, {key: order for key in keys}, {key: predictions for key in keys},
                                 ["jpeg"], 3, 128, 8401)
    assert intervals["jpeg"] == {"loss_ci": [0., 0.], "h2_ci": [0., 0.]}
    assert model_link(4_000_000, 0, 20) == pytest.approx(model_link(0, 10_000, 20))
