"""Experimental exact kNN with a reusable bank and bounded partial selection."""

import numpy as np


class ExactSearch:
    def __init__(self, bank, ids, *, query_chunk=128, bank_chunk=2048):
        bank = np.asarray(bank, dtype=np.float64)
        if bank.ndim != 2 or len(bank) != len(ids) or len(ids) != len(set(ids)) or not len(bank):
            raise ValueError("Invalid reference bank or IDs")
        if not np.isfinite(bank).all() or min(query_chunk, bank_chunk) < 1:
            raise ValueError("Invalid reference values or chunk size")
        self.order = np.argsort(ids)
        self.bank = bank[self.order]
        self.norms = np.einsum("ij,ij->i", self.bank, self.bank)
        self.query_chunk = query_chunk
        self.bank_chunk = bank_chunk

    def query(self, query, k):
        query = np.asarray(query, dtype=np.float64)
        if query.ndim != 2 or query.shape[1] != self.bank.shape[1] or not np.isfinite(query).all():
            raise ValueError("Invalid query vectors")
        if not 0 < k <= len(self.bank):
            raise ValueError("Invalid neighbour count")
        distances = np.empty((len(query), k), dtype=np.float64)
        result_ids = np.empty((len(query), k), dtype=np.int64)
        for start in range(0, len(query), self.query_chunk):
            tile = query[start:start + self.query_chunk]
            norms = np.einsum("ij,ij->i", tile, tile)[:, None]
            best = np.empty((len(tile), 0), dtype=np.float64)
            ids = np.empty((len(tile), 0), dtype=np.int64)
            for offset in range(0, len(self.bank), self.bank_chunk):
                reference = self.bank[offset:offset + self.bank_chunk]
                squared = norms + self.norms[offset:offset + len(reference)] - 2 * (tile @ reference.T)
                np.maximum(squared, 0, out=squared)
                if squared.shape[1] > k:
                    selected = np.argpartition(squared, k - 1, axis=1)[:, :k]
                    boundary = np.take_along_axis(squared, selected, axis=1).max(axis=1)
                    at_boundary = squared == boundary[:, None]
                    selected_at_boundary = np.take_along_axis(at_boundary, selected, axis=1)
                    # A tie can straddle the partition boundary. Bank columns are in ID order.
                    for row in np.flatnonzero(at_boundary.sum(axis=1) > selected_at_boundary.sum(axis=1)):
                        closer = np.flatnonzero(squared[row] < boundary[row])
                        ties = np.flatnonzero(at_boundary[row])[:k - len(closer)]
                        selected[row] = np.concatenate((closer, ties))
                    values = np.take_along_axis(squared, selected, axis=1)
                else:
                    selected = np.broadcast_to(np.arange(len(reference)), squared.shape)
                    values = squared
                candidates = np.concatenate((best, values), axis=1)
                candidate_ids = np.concatenate((ids, offset + selected), axis=1)
                order = np.lexsort((candidate_ids, candidates), axis=1)[:, :k]
                best = np.take_along_axis(candidates, order, axis=1)
                ids = np.take_along_axis(candidate_ids, order, axis=1)
            distances[start:start + len(tile)] = np.sqrt(best)
            result_ids[start:start + len(tile)] = self.order[ids]
        return distances, result_ids
