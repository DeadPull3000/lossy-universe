"""Recheck frozen rankings and compare exact search on identical cached embeddings."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import tracemalloc

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from benchmark_exact_search import run_timing, verify_partitions
from exact_search import ExactSearch
from lossy_universe.artifacts import Store, digest, fingerprint, read_json, read_table, save_json
from lossy_universe.detection import neighbours, normalise, rank
from lossy_universe.models import batches
from lossy_universe.pipeline import FrozenRun

from evaluate_volunteer_transfer import hash_script


def timed_search(query, ids, size, search):
    started = perf_counter_ns()
    distances = np.concatenate([search(normalise(chunk))[0][:, -1] for chunk in batches(query, size)])
    ranks = rank(distances, ids)
    return perf_counter_ns() - started, distances, ranks


def peak_bytes(operation):
    tracemalloc.start()
    try:
        operation()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def measure_embeddings(run, repeats):
    seed = run.config.seeds[0]
    model = run._model(seed)
    partition = run.path(run._index("score", "original", seed))
    saved = read_table(partition / "scores.parquet", ("object_id",))
    sample = run._verified_table("benchmark_samples.parquet", "benchmark_sha256", ("object_id",))
    ids = [row["object_id"] for row in sample]
    by_id = {row["object_id"]: row["embedding_row"] for row in saved}
    features = np.load(partition / "embeddings.npy", mmap_mode="r", allow_pickle=False)
    query = features[[by_id[key] for key in ids]]
    original = np.array([saved[by_id[key]]["knn"] for key in ids])
    model_ids = read_json(model / "bank_ids.json")
    bank = np.load(model / "bank.npy", allow_pickle=False)
    k = run.config.neighbours
    identity = {"bank": digest(model / "bank.npy"), "ids_in_row_order": digest(model / "bank_ids.json"),
                "query_preprocessing": run.protocol["source_sha256"], "distance_dtype": "float64",
                "query_chunk": 128, "bank_chunk": 2048}
    started = perf_counter_ns()
    prepared = ExactSearch(bank, model_ids)
    preparation_ns = perf_counter_ns() - started
    prepare_peak = peak_bytes(lambda: ExactSearch(bank, model_ids))
    methods = {"full_sort": lambda q: neighbours(q, bank, model_ids, k),
               "cached_partial": lambda q: prepared.query(q, k)}
    comparisons = {}
    for batch in (1, run.config.batch_size):
        measurements = {name: [] for name in methods}
        for i in range(repeats + 1):
            order = tuple(methods) if i % 2 == 0 else tuple(reversed(methods))
            for name in order:
                elapsed, values, queue = timed_search(query, ids, batch, methods[name])
                if (not np.allclose(values, original, atol=1e-12, rtol=1e-12)
                    or not np.array_equal(queue, rank(original, ids))):
                    raise ValueError(f"{name} changed the frozen distances or ranks at batch {batch}")
                if i:
                    measurements[name].append(elapsed)
        comparisons[str(batch)] = {
            name: {"repeats_ns": timings, "median_ns": median(timings),
                   "traced_peak_bytes": peak_bytes(lambda: timed_search(query, ids, batch, methods[name]))}
            for name, timings in measurements.items()
        }
    return {"bank_identity": identity, "bank_identity_sha256": fingerprint(identity),
            "embeddings_sha256": digest(partition / "embeddings.npy"), "sample_ids": ids,
            "preparation_ns": preparation_ns, "preparation_traced_peak_bytes": prepare_peak,
            "prepared_array_bytes": prepared.bank.nbytes + prepared.norms.nbytes + prepared.order.nbytes,
            "memory_scope": "Peak Python and registered NumPy allocations above preloaded input; native BLAS workspace excluded",
            "timed_scope": "normalize saved embeddings, compute tenth-neighbour distances, rank",
            "batch_results": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("Use at least three paired repeats")
    run = FrozenRun(args.baseline)
    sources = {"baseline": digest(args.baseline), "repeats": args.repeats,
               "scripts": {name: hash_script(name) for name in (
                   Path(__file__).name, "benchmark_exact_search.py", "exact_search.py",
               )}}

    def build(out):
        with threadpool_limits(limits=run.config.threads):
            partitions = verify_partitions(run)
            embedding_only = measure_embeddings(run, args.repeats)
            whole = run_timing(run, args.repeats)
            blas = threadpool_info()
        save_json(out / "exact_search_assessment.json", {
            "study_id": run.study_id, "status": "verified", "partitions": partitions,
            "embedding_only": embedding_only, "whole_pipeline": whole, "thread_pools": blas,
        })

    out = Store(args.output, "exact search correctness and matched timing").run("exact-search-assessment", sources, build)
    print(out / "exact_search_assessment.json")


if __name__ == "__main__":
    main()
