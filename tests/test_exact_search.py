import numpy as np
import pytest

from lossy_universe.detection import neighbours
from scripts.exact_search import ExactSearch


@pytest.mark.parametrize("k", [1, 3, 8])
def test_partial_search_preserves_id_ties_across_bank_chunks(k):
    bank = np.array([[1, 0], [0, 1], [1, 0], [-1, 0], [0, -1], [1, 0], [0, 1], [1, 0]])
    ids = list("gbfdaceh")
    query = np.array([[1, 0], [0, 0], [0, 1], [-2, 1], [2, 2]])
    expected = neighbours(query, bank, ids, k, query_chunk=2, bank_chunk=4)
    actual = ExactSearch(bank, ids, query_chunk=2, bank_chunk=4).query(query, k)
    for measured, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(measured, reference)


def test_partial_search_matches_full_sort_on_random_uneven_tiles():
    rng = np.random.default_rng(203)
    bank = rng.normal(size=(213, 16))
    query = rng.normal(size=(37, 16))
    ids = [str(i) for i in rng.permutation(len(bank))]
    reference = neighbours(query, bank, ids, 10, query_chunk=8, bank_chunk=46)
    measured = ExactSearch(bank, ids, query_chunk=8, bank_chunk=46).query(query, 10)
    for actual, expected in zip(measured, reference, strict=True):
        np.testing.assert_array_equal(actual, expected)
