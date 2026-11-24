"""Replay four score assignments on the published candidate pool."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from lossy_universe.artifacts import digest, fingerprint, read_json, save_json, unique_keys
from lossy_universe.detection import rank
from lossy_universe.evaluation import occurrence_hits


def score_assignments(original, compressed, withheld):
    return {
        "R00": original,
        "R10": np.where(withheld, original, compressed),
        "R01": np.where(withheld, compressed, original),
        "R11": compressed,
    }


def recall_effects(recall):
    original, familiar, withheld, both = (recall[key] for key in ("R00", "R10", "R01", "R11"))
    return {
        "familiar": familiar - original,
        "withheld": withheld - original,
        "interaction": both - familiar - withheld + original,
        "total": both - original,
    }


def resample_counts(labels, draws, seed):
    rng = np.random.default_rng(seed)
    counts = np.empty((draws, len(labels)), dtype=np.int32)
    for label in np.unique(labels):
        positions = np.flatnonzero(labels == label)
        weights = np.full(len(positions), 1 / len(positions))
        counts[:, positions] = rng.multinomial(len(positions), weights, size=draws)
    return counts


def replay(ranks_path, summary, config):
    pool, method, condition, k = (config[key] for key in ("pool", "method", "condition", "budget"))
    if summary["study_id"] != config["study_id"] or not condition.startswith("jpeg") or method != "knn":
        raise ValueError("Expected the configured frozen JPEG kNN comparison")
    expected = {(row["seed"], row["condition"]): row for row in summary["primary"]
                if (row["pool"], row["method"], row["k"]) == (pool, method, k)
                and row["condition"] in ("original", condition)}
    if not expected or k < 1 or config["bootstrap_draws"] < 1:
        raise ValueError("No matching primary comparison or invalid review budget or draw count")
    table = pq.read_table(ranks_path, filters=[
        ("pool", "=", pool), ("method", "=", method), ("condition", "in", ["original", condition]),
    ]).to_pylist()
    unique_keys(table, ("seed", "condition", "object_id"))
    groups = {key: sorted((r for r in table if (r["seed"], r["condition"]) == key),
                          key=lambda r: r["object_id"]) for key in expected}
    if {(r["seed"], r["condition"]) for r in table} != set(expected):
        raise ValueError("Rank table partitions differ from the published comparison")
    seeds = sorted({seed for seed, _ in expected})
    ids = [row["object_id"] for row in groups[seeds[0], "original"]]
    labels = np.array([row["class_id"] for row in groups[seeds[0], "original"]])
    hidden = labels < 2
    m = int(hidden.sum())
    if not 0 < m < len(ids) or k > len(ids) or not np.isin(labels, np.arange(10)).all():
        raise ValueError("Invalid candidate labels or pool size")
    counts = resample_counts(labels, config["bootstrap_draws"], config["bootstrap_seed"])
    per_seed, members, bootstrap = [], [], []

    for seed in seeds:
        original, compressed = (groups[seed, variant] for variant in ("original", condition))
        for rows in (original, compressed):
            if [row["object_id"] for row in rows] != ids or not np.array_equal(
                [row["class_id"] for row in rows], labels
            ):
                raise ValueError(f"Candidate IDs or labels differ in seed {seed}")
        original_scores = np.array([row["score"] for row in original])
        if not np.array_equal(original_scores, [row["original_score"] for row in compressed]):
            raise ValueError(f"Original scores differ in seed {seed}")
        scores = score_assignments(original_scores, np.array([row["score"] for row in compressed]), hidden)
        orders = {name: rank(values, ids) for name, values in scores.items()}
        for name, rows, variant in (("R00", original, "original"), ("R11", compressed, condition)):
            reported = expected[seed, variant]
            order = orders[name]
            if (not np.array_equal([rows[i]["rank"] for i in order], np.arange(1, len(ids) + 1))
                or (len(ids), m, int(hidden[order[:k]].sum())) != (
                    reported["n"], reported["hidden"], reported["hidden_hits"]
                )):
                raise ValueError(f"Replayed endpoint differs from the frozen {variant} result for seed {seed}")

        baseline = set(orders["R00"][:k])
        queues = {}
        for name, order in orders.items():
            top = set(order[:k])
            added, removed = top - baseline, baseline - top
            queues[name] = {
                "withheld_hits": int(hidden[order[:k]].sum()), "overlap": len(top & baseline),
                "familiar_promoted": sum(not hidden[i] for i in added),
                "withheld_gained": sum(bool(hidden[i]) for i in added),
                "withheld_lost": sum(bool(hidden[i]) for i in removed),
            }
            for position, index in enumerate(order[:k], 1):
                members.append({"seed": seed, "assignment": name, "rank": position,
                                "object_id": ids[index], "class_id": int(labels[index]),
                                "withheld": bool(hidden[index]), "score": float(scores[name][index])})
        effects = recall_effects({name: q["withheld_hits"] / m for name, q in queues.items()})
        per_seed.append({"seed": seed, "queues": queues, "recall_effects": effects})
        bootstrap.append(recall_effects({
            name: occurrence_hits(order, counts, hidden, k) / m for name, order in orders.items()
        }))

    mean_effects = {}
    for term in bootstrap[0]:
        values = np.mean([draws[term] for draws in bootstrap], axis=0)
        mean_effects[term] = {
            "estimate": float(np.mean([row["recall_effects"][term] for row in per_seed])),
            "interval_95": np.quantile(values, (0.025, 0.975), method="linear").tolist(),
        }
    published = summary["pool_results"][pool]["contrasts"][condition]
    total = mean_effects["total"]
    if not (np.isclose(total["estimate"], -published["loss"], rtol=0, atol=1e-12) and
            np.allclose(total["interval_95"], -np.asarray(published["loss_ci"][::-1]), rtol=0, atol=1e-12)):
        raise ValueError("Total recall change or interval differs from the published contrast")
    return {"candidates": len(ids), "withheld": m, "per_seed": per_seed, "mean_recall_effects": mean_effects}, members


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/extensions/queue-replay.yaml"))
    parser.add_argument("--ranks", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    # Git can export the same script with different platform line endings.
    script_sha256 = sha256(Path(__file__).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    inputs = {"config": config, "ranks_sha256": digest(args.ranks), "summary_sha256": digest(args.summary),
              "script_sha256": script_sha256, "numpy_version": np.__version__}
    result, members = replay(args.ranks, read_json(args.summary), config)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "queue_membership.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=members[0].keys())
        writer.writeheader()
        writer.writerows(members)
    save_json(args.output / "queue_replay.json", {
        "run_id": fingerprint(inputs), "designation": "exploratory four-way score replay",
        "inputs": inputs, "membership_sha256": digest(args.output / "queue_membership.csv"),
        "positive_effect_means": "recall gain", **result,
    })
    print(args.output.resolve() / "queue_replay.json")


if __name__ == "__main__":
    main()
