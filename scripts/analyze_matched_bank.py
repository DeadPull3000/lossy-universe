"""Compare JPEG 15 ranking recovery and alarm calibration on the frozen pools."""

import argparse
from pathlib import Path

import numpy as np

from lossy_universe.artifacts import Store, digest, fingerprint, read_json, read_table, save_json, verify, write_table
from lossy_universe.detection import rank
from lossy_universe.evaluation import occurrence_hits, random_reference

from evaluate_volunteer_transfer import hash_script
from package_course_handoff import stage_files
from replay_queue import resample_counts
from score_matched_bank import BANKS
from score_volunteer_rates import find_stage, upstream


REFERENCE = "rgb_original_bank"
UNMATCHED = "jpeg_original_bank"
MATCHED = "jpeg_matched_bank"


def load_frozen(path, labels_name, keys):
    protocol = read_json(path)
    receipt = verify(path.parent)
    labels_path = path.with_name(labels_name)
    if (receipt["outputs"].get(path.name) != digest(path)
        or fingerprint({key: value for key, value in protocol.items() if key != "study_id"}) != protocol["study_id"]
        or digest(labels_path) != protocol["custody_sha256"]):
        raise ValueError(f"Invalid frozen protocol or label table at {path}")
    return protocol, read_table(labels_path, keys)


def score_columns(ids, original, compressed, matched):
    historical = {row["object_id"]: row["knn"] for row in original}
    frozen_jpeg = {row["object_id"]: row["knn"] for row in compressed}
    current = {row["object_id"]: row for row in matched}
    if historical.keys() != current.keys() or frozen_jpeg.keys() != current.keys() or not set(ids) <= current.keys():
        raise ValueError("Original and JPEG score partitions must cover the same objects")
    if any(row["original_bank"] != frozen_jpeg[key] for key, row in current.items()):
        raise ValueError("JPEG scores from the original bank differ from the frozen partition")
    return {
        REFERENCE: np.array([historical[key] for key in ids]),
        UNMATCHED: np.array([current[key]["original_bank"] for key in ids]),
        MATCHED: np.array([current[key]["jpeg_bank"] for key in ids]),
    }


def alarms(scores, hidden, threshold):
    flagged = scores > threshold
    return {"threshold": threshold, "familiar_alarms": int(flagged[~hidden].sum()),
            "withheld_alarms": int(flagged[hidden].sum()), "familiar_rate": float(flagged[~hidden].mean()),
            "withheld_rate": float(flagged[hidden].mean())}


def comparison(points, boot, seeds, first, second):
    draws = np.mean([boot[seed, first] - boot[seed, second] for seed in seeds], axis=0)
    estimate = np.mean([points[seed, first] - points[seed, second] for seed in seeds])
    return {"estimate": float(estimate), "interval_95": np.quantile(draws, (0.025, 0.975)).tolist()}


def evaluate_pool(pool, classes, by_seed, historical, calibration, design):
    ids = sorted(classes)
    labels = np.array([classes[key] for key in ids])
    hidden = labels < 2
    n, m, k = len(ids), int(hidden.sum()), design["review_budget"]
    if not 0 < m < n or not np.isin(labels, np.arange(10)).all():
        raise ValueError(f"Invalid class labels or denominators for {pool}")
    chance = random_reference(n, m, k)
    draws = resample_counts(labels, design["bootstrap_draws"], design["bootstrap_seed"])
    points, boot, reports, score_rows = {}, {}, [], []

    for seed, columns in by_seed.items():
        queues, alarm_matrix = {}, {}
        old, fitted = calibration[seed]
        orders = {name: rank(scores, ids) for name, scores in columns.items()}
        for name, order in orders.items():
            top = order[:k]
            hits = int(hidden[top].sum())
            queues[name] = {"withheld_hits": hits, "recall": hits / m, "above_chance": hits > chance["upper_hits"],
                            "disturbed_hits": int((labels[top] == 0).sum()), "merging_hits": int((labels[top] == 1).sum())}
            if name != MATCHED:
                previous = historical[seed, name]
                if (hits != previous["hits"] or (n, m) != previous["counts"]
                    or (previous["top"] is not None and [ids[i] for i in top] != previous["top"])):
                    raise ValueError(f"Historical queue replay differs for {pool}, seed {seed}, {name}")
            points[seed, name] = hits / m
            boot[seed, name] = occurrence_hits(order, draws, hidden, k) / m
        for bank, name in zip(BANKS, (UNMATCHED, MATCHED), strict=True):
            alarm_matrix[bank] = {"original_threshold": alarms(columns[name], hidden, old),
                                  "jpeg_validation_threshold": alarms(columns[name], hidden, fitted[bank]["threshold"])}
        if alarm_matrix["original_bank"]["original_threshold"]["familiar_rate"] != historical[seed, UNMATCHED]["fpr"]:
            raise ValueError(f"Historical JPEG familiar alarm rate changed for {pool}, seed {seed}")
        overlap = len(set(orders[UNMATCHED][:k]) & set(orders[MATCHED][:k]))
        reports.append({"seed": seed, "queues": queues, "jpeg_queue_overlap": overlap, "alarms": alarm_matrix})
        for index, key in enumerate(ids):
            score_rows.append({"pool": pool, "seed": seed, "object_id": key, "class_id": int(labels[index]),
                               **{name: float(values[index]) for name, values in columns.items()}})

    return {"objects": n, "withheld": m, "budget": k, "chance": chance, "by_seed": reports,
            "mean_recall": {name: float(np.mean([points[seed, name] for seed in by_seed]))
                            for name in (REFERENCE, UNMATCHED, MATCHED)},
            "matching_gain": comparison(points, boot, by_seed, MATCHED, UNMATCHED),
            "remaining_loss": comparison(points, boot, by_seed, REFERENCE, MATCHED)}, score_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "external", "external-results", "matched", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    baseline, core_labels = load_frozen(args.baseline, "pool.parquet", ("pool", "object_id"))
    external, external_labels = load_frozen(args.external, "custody.parquet", ("object_id",))
    transfer, prior, pixels, _, _ = upstream(args.external_results)
    index = read_json(args.matched)
    index_receipt = verify(args.matched.parent)
    design = index["design"]
    seeds = baseline["config"]["seeds"]
    study_id = baseline["study_id"]
    external_id = external["study_id"]
    k = design["review_budget"]
    if (index_receipt["inputs"] != index or index_receipt["outputs"].get(args.matched.name) != digest(args.matched)
        or index["external_results"] != digest(args.external_results)
        or (design["baseline_study_id"], external["baseline_study_id"], transfer["baseline_study_id"]) != (study_id,) * 3
        or (design["external_study_id"], transfer["study_id"]) != (external_id,) * 2
        or set(index["banks"]) != set(index["scores"])
        or {int(seed) for seed in index["scores"]} != set(seeds) or set(prior) != set(seeds)
        or k != baseline["config"]["primary_budget"] or k != external["review_budget"]
        or design["condition"] != "jpeg_strong" or baseline["recipes"]["jpeg_strong"]["quality"] != design["quality"]
        or design["bootstrap_draws"] < 1):
        raise ValueError("Matched evidence differs from the frozen studies or declared comparison")

    root = args.baseline.resolve().parents[2]
    matched_root = args.matched.resolve().parents[2]
    primary = f"p{baseline['config']['primary_percentage']:02d}"
    labels = {"galaxy10": {row["object_id"]: row["class_id"] for row in core_labels if row["pool"] == primary},
              "external": {row["object_id"]: row["class_id"] for row in external_labels}}
    sources = {pool: {} for pool in labels}
    configs, validation_calibration = {}, {}
    core_summary = stage_files(root, f"report-{study_id}", ("summary.json",))["summary.json"]
    dependencies = {"baseline": digest(args.baseline), "external_protocol": digest(args.external),
                    "external_results": digest(args.external_results), "core_summary": digest(core_summary),
                    "matched_index": digest(args.matched),
                    "scripts": {name: hash_script(name) for name in (Path(__file__).name, "replay_queue.py")},
                    "core_original_scores": {}}
    historical = {"galaxy10": {}, "external": {}}
    for row in read_json(core_summary)["primary"]:
        if (row["pool"], row["method"], row["k"]) == (primary, "knn", k) and row["condition"] in ("original", "jpeg_strong"):
            name = REFERENCE if row["condition"] == "original" else UNMATCHED
            historical["galaxy10"][row["seed"], name] = {
                "hits": row["hidden_hits"], "counts": (row["n"], row["hidden"]), "top": None,
                "fpr": row["familiar_false_positive_rate"],
            }
    for row in transfer["rows"]:
        if row["method"] == "knn":
            name = REFERENCE if row["condition"] == "original" else UNMATCHED
            historical["external"][row["seed"], name] = {
                "hits": row["withheld_hits"], "counts": (transfer["n"], transfer["withheld"]),
                "top": row["top_k_ids"], "fpr": row["familiar_alarm_rate"],
            }

    for seed in seeds:
        key = str(seed)
        bank, bank_receipt = find_stage(matched_root, "bank", index["banks"][key])
        scores, score_receipt = find_stage(matched_root, "score", index["scores"][key])
        core_jpeg = stage_files(root, f"score-{study_id}-jpeg_strong-{seed}", ("scores.parquet",))["scores.parquet"]
        shared = {"design": design, "external_results": index["external_results"], "source": index["source"],
                  "seed": seed, "original_model": baseline["models"][key]}
        score_inputs = shared | {"bank": index["banks"][key], "external_pixels": digest(pixels / "run_manifest.json"),
                                 "external_scores": digest(prior[seed][0] / "run_manifest.json"),
                                 "internal_scores": digest(core_jpeg.parent / "run_manifest.json")}
        if bank_receipt["inputs"] != shared or score_receipt["inputs"] != score_inputs:
            raise ValueError(f"Unlinked bank or score receipt for seed {seed}")
        calibration = read_json(bank / "calibration.json")
        if any(calibration["thresholds"][name]["count"] != calibration["validation_objects"] for name in BANKS):
            raise ValueError(f"Unexpected calibration sample count for seed {seed}")
        configs[seed] = baseline["thresholds"][key]["knn"]["threshold"], calibration["thresholds"]
        validation_calibration[key] = calibration
        core_original = stage_files(root, f"score-{study_id}-original-{seed}", ("scores.parquet",))["scores.parquet"]
        dependencies["core_original_scores"][key] = digest(core_original)
        external_scores = read_table(prior[seed][0] / "scores.parquet", ("object_id", "condition"))
        original = {
            "galaxy10": read_table(core_original, ("object_id",)),
            "external": [row for row in external_scores if row["condition"] == "original"],
        }
        compressed = {
            "galaxy10": read_table(core_jpeg, ("object_id",)),
            "external": [row for row in external_scores if row["condition"] == "jpeg_strong"],
        }
        paired = read_table(scores / "scores.parquet", ("pool_source", "object_id"))
        for pool in labels:
            sources[pool][seed] = score_columns(
                sorted(labels[pool]), original[pool], compressed[pool],
                [row for row in paired if row["pool_source"] == pool])

    def build(out):
        results, rows = {}, []
        for pool in labels:
            results[pool], paired = evaluate_pool(pool, labels[pool], sources[pool], historical[pool], configs, design)
            rows.extend(paired)
        write_table(out / "paired_scores.parquet", rows, ("pool", "seed", "object_id"))
        save_json(out / "matched_bank_assessment.json", {"baseline_study_id": study_id, "external_study_id": external_id,
                  "status": "exploratory", "design": design, "seeds": seeds, "validation_calibration": validation_calibration,
                  "pools": results})

    out = Store(args.output, "exploratory JPEG matched bank assessment").run("assessment", dependencies, build)
    print(out / "matched_bank_assessment.json")


if __name__ == "__main__":
    main()
