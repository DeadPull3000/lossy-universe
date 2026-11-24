"""Regenerate a complete frozen original/JPEG pair in a separate artifact tree."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from lossy_universe.artifacts import digest, read_json, read_table, save_json
from lossy_universe.detection import rank
from lossy_universe.pipeline import FrozenRun, Study


class ReproductionRun(FrozenRun):
    def __init__(self, protocol, output):
        super().__init__(protocol)
        if output.resolve().is_relative_to(self.root):
            raise ValueError("Use an output root outside the frozen study")
        self.reproduction = Study(output, "full paired inference reproduction")

    def _produce(self, stage, build, *parts, inputs=None):
        return self.reproduction._run(
            stage, {"study_id": self.study_id, "parts": parts, "frozen_dependencies": inputs},
            build, index=self._index(stage, *parts),
        )


def compare(run, condition, seed, original, regenerated, primary_members, report):
    original_score_path, new_score_path = (folder / "scores.parquet" for folder in (original, regenerated))
    first, second = (read_table(path, ("object_id",)) for path in (original_score_path, new_score_path))
    stable = ("object_id", "sample_id", "condition", "seed", "status", "embedding_row", "prediction", "neighbour_ids")
    if [row["object_id"] for row in first] != run.ids or len(first) != len(second) or any(
        old[key] != new[key] for old, new in zip(first, second, strict=True) for key in stable
    ):
        raise ValueError(f"Replayed row bindings, predictions or neighbour IDs changed for {condition}")

    embedding_paths = [folder / "embeddings.npy" for folder in (original, regenerated)]
    metrics = {}
    arrays = {key: [np.asarray([row[key] for row in rows]) for rows in (first, second)]
              for key in ("logits", "knn", "msp", "neighbour_distances")}
    arrays["embeddings"] = [np.load(path, allow_pickle=False) for path in embedding_paths]
    for key, (old, new) in arrays.items():
        if old.shape != new.shape or not np.allclose(old, new, atol=1e-6, rtol=1e-5):
            raise ValueError(f"Replayed {key} exceeded numeric tolerance for {condition}")
        metrics[key] = {"exact": bool(np.array_equal(old, new)), "max_absolute_error": float(np.max(abs(old - new)))}

    k = run.config.primary_budget
    withheld = {row["object_id"] for row in primary_members if row["class_id"] < 2}
    members = {row["object_id"] for row in primary_members}
    queues = {}
    for method in ("knn", "msp"):
        old, new = arrays[method]
        original_order, new_order = (rank(scores, run.ids) for scores in (old, new))
        threshold = run.thresholds[seed][method]["threshold"]
        if not np.array_equal(original_order, new_order) or not np.array_equal(old > threshold, new > threshold):
            raise ValueError(f"Replayed {method} ranks or alarms changed for {condition}")
        primary_queue = [run.ids[i] for i in new_order if run.ids[i] in members][:k]
        queues[method] = {"top_k_ids": primary_queue, "withheld_hits": len(set(primary_queue) & withheld)}

    certified = next(row for row in report["primary"] if row["seed"] == seed and row["condition"] == condition)
    if (len(members), len(withheld), queues["knn"]["withheld_hits"]) != (
        certified["n"], certified["hidden"], certified["hidden_hits"]
    ):
        raise ValueError(f"Replayed primary hits differ for {condition}")
    return {
        "objects": len(first), "numeric": metrics, "primary_top_k": queues,
        "union_ranks_and_alarms_exact": True,
        "score_parquet_byte_identical": digest(original_score_path) == digest(new_score_path),
        "embeddings_npy_byte_identical": digest(embedding_paths[0]) == digest(embedding_paths[1]),
        "reproduction_partition": run.reproduction.reference(regenerated),
        "original_partition": run.reference(original),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    run = ReproductionRun(args.protocol, args.output)
    if args.seed not in run.config.seeds:
        parser.error("Select a frozen model seed")

    conditions = "original", "jpeg_strong"
    partitions = {}
    for condition in conditions:
        print(f"Regenerating {condition} for seed {args.seed} on {run.config.device}", flush=True)
        start = perf_counter()
        partitions[condition] = run.score_partition(condition, args.seed)
        print(f"Verified output receipt after {perf_counter() - start:.1f} seconds", flush=True)

    pool = f"p{run.config.primary_percentage:02d}"
    members = [row for row in run._verified_table("pool.parquet", "custody_sha256", ("pool", "object_id"))
               if row["pool"] == pool]
    report = read_json(run.path(run._index("report")) / "summary.json")
    comparisons = {
        condition: compare(run, condition, args.seed, run.path(run._index("score", condition, args.seed)),
                           partitions[condition], members, report)
        for condition in conditions
    }
    path = run.reproduction.root / "full_pair_verification.json"
    save_json(path, {
        "status": "verified", "study_id": run.study_id, "seed": args.seed, "pool": pool,
        "k": run.config.primary_budget, "tolerance": {"atol": 1e-6, "rtol": 1e-5},
        "operator": "local automated reproduction of frozen inference",
        "input_encoding": "verified committed payloads and source arrays",
        "partitions": comparisons,
    })
    print(path)


if __name__ == "__main__":
    main()
