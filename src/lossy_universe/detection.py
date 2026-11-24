import numpy as np


def normalise(features):
    features = np.asarray(features, dtype=np.float64)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite embedding")
    return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)


def neighbours(query, bank, ids, k, query_chunk=128, bank_chunk=2048):
    query, bank = np.asarray(query, dtype=np.float64), np.asarray(bank, dtype=np.float64)
    if not 0 < k <= len(bank) or len(bank) != len(ids) or len(ids) != len(set(ids)):
        raise ValueError("Invalid reference bank or neighbour count")
    if not np.isfinite(query).all() or not np.isfinite(bank).all():
        raise ValueError("Nonfinite neighbour inputs")
    # By sorting the bank by ID first, equal distances can use integer indices as tie keys.
    by_id = np.argsort(ids)
    bank = bank[by_id]
    bank_norm = np.einsum("ij,ij->i", bank, bank)
    results = np.empty((len(query), k), dtype=np.float64)
    result_ids = np.empty((len(query), k), dtype=np.int64)
    for start in range(0, len(query), query_chunk):
        tile = query[start:start + query_chunk]
        norms = np.einsum("ij,ij->i", tile, tile)[:, None]
        best_values = np.empty((len(tile), 0))
        best_ids = np.empty((len(tile), 0), dtype=np.int64)
        for offset in range(0, len(bank), bank_chunk):
            reference = bank[offset:offset + bank_chunk]
            squared = norms + bank_norm[offset:offset + len(reference)] - 2 * (tile @ reference.T)
            np.maximum(squared, 0, out=squared)
            values = np.concatenate((best_values, squared), axis=1)
            indices = np.concatenate((best_ids, np.broadcast_to(
                np.arange(offset, offset + len(reference)), squared.shape)), axis=1)
            top = np.lexsort((indices, values), axis=1)[:, :k]
            best_values = np.take_along_axis(values, top, axis=1)
            best_ids = np.take_along_axis(indices, top, axis=1)
        results[start:start + len(tile)] = np.sqrt(best_values)
        result_ids[start:start + len(tile)] = by_id[best_ids]
    return results, result_ids


def softmax_score(logits):
    logits = np.asarray(logits, dtype=np.float64)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return 1 - (weights / weights.sum(axis=1, keepdims=True)).max(axis=1)


def alarm_threshold(values):
    values = np.sort(np.asarray(values, dtype=np.float64))
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Calibration requires nonempty finite validation scores")
    size = len(values)
    cutoff = values[size - size // 20 - 1]
    return {"threshold": float(cutoff), "count": size, "alarms": int((values > cutoff).sum())}


def rank(scores, ids):
    if len(scores) != len(ids) or len(ids) != len(set(ids)) or not np.isfinite(scores).all():
        raise ValueError("Ranking requires finite scores and unique object IDs")
    return np.lexsort((ids, -np.asarray(scores)))
