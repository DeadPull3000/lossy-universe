from pathlib import Path

import numpy as np


def test_lossless_refetch_never_uses_candidates_outside_preview_cutoff(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from analyze_volunteer_previews import bootstrap_refetch, refetch_order

    original = np.array([0, 3, 2, 1])
    preview = np.array([1, 2, 3, 0])
    assert refetch_order(original, preview, shortlist=2, k=1).tolist() == [2]
    assert refetch_order(original, preview, shortlist=4, k=2).tolist() == [0, 3]
    counts = np.array([[1, 2, 1, 0], [2, 1, 1, 0]])
    hidden = np.array([True, False, True, False])
    np.testing.assert_array_equal(bootstrap_refetch(original, preview, counts, hidden, 2, 1), [0, 1])


def test_random_fetch_prefix_respects_the_exact_byte_budget(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from analyze_volunteer_previews import budget_prefixes

    sizes = np.array([4, 1, 8, 2])
    permutation = np.array([[3, 0, 1, 2], [2, 1, 0, 3]])
    cumulative = np.cumsum(sizes[permutation], axis=1)
    selected = budget_prefixes(permutation, cumulative, 7)
    np.testing.assert_array_equal(selected, [[True, True, False, True], [False, False, False, False]])
