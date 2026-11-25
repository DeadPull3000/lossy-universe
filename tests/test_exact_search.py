from math import dist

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


def global_oracle(query, bank, ids, k):
    ranking = [sorted((dist(row, value), key, i) for i, (value, key) in enumerate(zip(bank, ids, strict=True)))[:k]
               for row in query]
    return (np.array([[point[0] for point in row] for row in ranking]),
            np.array([[point[2] for point in row] for row in ranking]))


@pytest.mark.parametrize("rows,chunk", [(10, 3), (23, 3), (23, 9), (23, 11)])
def test_tenth_neighbour_matches_independent_global_sort(rows, chunk):
    bank = np.ones((rows, 2), dtype=np.float64)
    bank[::3] *= -1
    bank[:4] = [[0, 0], [0, 0], [1 + 1e-8, 1], [-1, -1 - 2e-8]]
    ids = [f"object-{i:02d}" for i in range(rows, 0, -1)]
    query = np.array([[0, 0], [0.2, -0.2], [0.5, 0.5]])
    expected = global_oracle(query, bank, ids, 10)
    for actual in (ExactSearch(bank, ids, query_chunk=2, bank_chunk=chunk).query(query, 10),
                   neighbours(query, bank, ids, 10, query_chunk=2, bank_chunk=chunk)):
        np.testing.assert_allclose(actual[0], expected[0], rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(actual[1], expected[1])


def test_prepared_bank_owns_a_snapshot_of_row_order_and_contents():
    bank = np.array([[0.0], [1.0], [2.0]])
    ids = ["c", "a", "b"]
    query = np.array([[0.0]])
    search = ExactSearch(bank, ids, bank_chunk=2)
    before = global_oracle(query, bank, ids, 2)
    bank[0] = [4.0]
    ids[:] = ["b", "c", "a"]
    after = global_oracle(query, bank, ids, 2)
    for actual, expected in ((search.query(query, 2), before), (ExactSearch(bank, ids).query(query, 2), after)):
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])
