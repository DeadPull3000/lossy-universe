"""Check exact search on every frozen partition and measure its pipeline cost."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from exact_search import ExactSearch
from lossy_universe.artifacts import digest, read_json, read_table, save_json
from lossy_universe.data import PixelStore
from lossy_universe.detection import neighbours, normalise, rank
from lossy_universe.models import batches
from lossy_universe.pipeline import FrozenRun, Scorer


def verify_partitions(run):
    checked = []
    for seed in run.config.seeds:
        model = run._model(seed)
        reference_ids = np.array(read_json(model / "bank_ids.json"))
        search = ExactSearch(np.load(model / "bank.npy", allow_pickle=False), reference_ids,
                             query_chunk=128, bank_chunk=2048)
        for condition in run.recipes:
            partition = run.path(run._index("score", condition, seed))
            rows = read_table(partition / "scores.parquet", ("object_id",))
            features = np.load(partition / "embeddings.npy", allow_pickle=False)
            if [row["object_id"] for row in rows] != run.ids or any(
                row["embedding_row"] != index or row["seed"] != seed or row["condition"] != condition
                or row["status"] != "complete" for index, row in enumerate(rows)
            ) or len(features) != len(rows):
                raise ValueError(f"Frozen embeddings and scores are misaligned for {seed}/{condition}")
            reference_distances = np.asarray([row["neighbour_distances"] for row in rows])
            reference_neighbours = np.asarray([row["neighbour_ids"] for row in rows])
            distances, indices = zip(*(search.query(normalise(chunk), run.config.neighbours)
                                      for chunk in batches(features, run.config.batch_size)), strict=True)
            distances, indices = np.concatenate(distances), np.concatenate(indices)
            if not np.array_equal(reference_ids[indices], reference_neighbours):
                raise ValueError(f"Neighbour ID mismatch for {seed}/{condition}")
            if not np.allclose(distances, reference_distances, rtol=1e-12, atol=1e-12):
                raise ValueError(f"Neighbour distance mismatch for {seed}/{condition}")
            baseline_scores = np.asarray([row["knn"] for row in rows])
            new_scores = distances[:, -1]
            threshold = run.thresholds[seed]["knn"]["threshold"]
            if not np.array_equal(rank(new_scores, run.ids), rank(baseline_scores, run.ids)) or not np.array_equal(
                new_scores > threshold, baseline_scores > threshold
            ):
                raise ValueError(f"Rank or alarm mismatch for {seed}/{condition}")
            checked.append({
                "seed": seed, "condition": condition, "objects": len(rows),
                "distance_values_exact": bool(np.array_equal(distances, reference_distances)),
                "max_absolute_distance_error": float(np.max(abs(distances - reference_distances))),
                "neighbour_ids_ranks_alarms_exact": True,
            })
        print(f"Verified all frozen encodings for seed {seed}", flush=True)
    return checked


def timed_pass(scorer, pixels, sample, batch_size):
    elapsed = dict.fromkeys(("read", "preprocess", "device_transfer", "forward", "output_transfer",
                             "exact_search_and_msp", "rank"), 0)

    def time(stage, operation):
        started = perf_counter_ns()
        result = operation()
        elapsed[stage] += perf_counter_ns() - started
        return result

    started = perf_counter_ns()
    scores = []
    for batch in batches(sample, batch_size):
        images = time("read", lambda: [pixels.read_rgb(row["source_row"]) for row in batch])
        scores.extend(scorer.timed_scores(images, time))
    ordering = time("rank", lambda: rank(scores, [row["object_id"] for row in sample]))
    elapsed["whole"] = perf_counter_ns() - started
    return elapsed, scores, ordering


def run_timing(run, repeats):
    seed = run.config.seeds[0]
    scorer = Scorer(run._model(seed), run.config)
    sample = run._verified_table("benchmark_samples.parquet", "benchmark_sha256", ("object_id",))
    start = perf_counter_ns()
    reused = ExactSearch(scorer.bank, scorer.ids)
    bank_prep_ns = perf_counter_ns() - start

    def partial(query, bank, ids, k):
        if bank is not scorer.bank or ids is not scorer.ids:
            raise ValueError("The timing pass used a different reference bank")
        return reused.query(query, k)

    methods = {"full_sort": neighbours, "cached_partial": partial}
    timing = {}
    with PixelStore(run.release) as pixels:
        for size in (1, run.config.batch_size):
            samples = {name: [] for name in methods}
            print(f"Measuring {len(sample)} native RGB cutouts at batch {size}", flush=True)
            for repeat in range(repeats + 1):
                order = tuple(methods) if repeat % 2 == 0 else tuple(reversed(methods))
                results = {}
                for name in order:
                    with patch("lossy_universe.pipeline.neighbours", methods[name]):
                        elapsed, scores, ordering = timed_pass(scorer, pixels, sample, size)
                    if repeat:
                        samples[name].append(elapsed)
                    results[name] = scores, ordering
                first, second = (results[name] for name in methods)
                if not np.array_equal(first[0], second[0]) or not np.array_equal(first[1], second[1]):
                    raise ValueError(f"Exact timed scores or rankings differed at batch {size}")
            timing[str(size)] = {
                "passes_ns": samples,
                "median_ns": {name: {key: median(row[key] for row in rows) for key in rows[0]}
                              for name, rows in samples.items()},
            }
    return {
        "model_seed": seed, "sample_ids": [row["object_id"] for row in sample], "bank_size": len(scorer.bank),
        "bank_preparation_ns": bank_prep_ns, "scoring_device": run.config.device,
        "accelerator": scorer.backend.get_device_name(scorer.device) if scorer.backend is not None else None,
        "warmup_passes": 1, "measured_repeats": repeats, "paired_scores_exact": True,
        "workload": "cached native RGB read through synchronized CNN, exact kNN and queue construction",
        "batch_timings": timing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Positive repeat count required")
    run = FrozenRun(args.protocol)
    with threadpool_limits(limits=run.config.threads):
        checked = verify_partitions(run)
        timing = run_timing(run, args.repeats)
        pools = threadpool_info()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, {
        "designation": "exact-search systems pilot", "study_id": run.study_id,
        "implementation_sha256": digest(Path(__file__).with_name("exact_search.py")),
        "benchmark_sha256": digest(__file__),
        "partitions": checked, "blas_pools": pools, "timing": timing,
    })
    print(args.output.resolve())


if __name__ == "__main__":
    main()
