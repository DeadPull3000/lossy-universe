"""Recount the complete bank-by-validation matrix on both fixed JPEG 15 pools."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from lossy_universe.artifacts import Store, digest, fingerprint, read_json, read_table, save_json, verify, write_table
from lossy_universe.detection import rank

from analyze_matched_bank import MATCHED, UNMATCHED, alarms
from evaluate_volunteer_transfer import hash_script
from fit_bank_calibration import BANKS, ENCODINGS, fit_thresholds, load_bank_index
from score_volunteer_rates import find_stage


SHARED = "shared_original_bank_cutoff"
SCORE_COLUMNS = dict(zip(BANKS, (UNMATCHED, MATCHED), strict=True))


def load_fits(path, baseline_path, baseline, matched_path, matched, previous):
    index = read_json(path)
    receipt = verify(path.parent)
    common = {key: value for key, value in index.items() if key != "fits"}
    if (receipt["inputs"] != index or receipt["outputs"].get(path.name) != digest(path)
        or index["baseline"] != digest(baseline_path) or index["baseline_study_id"] != baseline["study_id"]
        or index["matched_index"] != digest(matched_path) or index["split"] != baseline["split"]
        or index["external_study_id"] != previous["external_study_id"]
        or set(index["fits"]) != set(matched["banks"])):
        raise ValueError("Validation fits are not from the same frozen protocol and banks")

    by_seed, all_rows, validation_ids = {}, [], None
    for seed in baseline["config"]["seeds"]:
        key = str(seed)
        out, fit_receipt = find_stage(path.resolve().parents[2], "validation-fit", index["fits"][key])
        if fit_receipt["inputs"] != common | {
            "seed": seed, "original_model": baseline["models"][key], "matched_bank": matched["banks"][key],
        }:
            raise ValueError(f"Unlinked validation fit for seed {seed}")
        rows = read_table(out / "validation_scores.parquet", ("validation_encoding", "object_id"))
        fitted = fit_thresholds(rows)
        ids = [row["object_id"] for row in rows if row["validation_encoding"] == ENCODINGS[0]]
        if validation_ids is None:
            validation_ids = ids
        old = previous["validation_calibration"][key]
        if (fitted != read_json(out / "thresholds.json") or ids != validation_ids
            or fingerprint(ids) != index["validation_ids_sha256"] or len(ids) != old["validation_objects"]
            or fitted["original_bank"]["original"] != baseline["thresholds"][key]["knn"]
            or {bank: fitted[bank][ENCODINGS[1]] for bank in BANKS} != old["thresholds"]):
            raise ValueError(f"Validation rows do not reproduce the archived fits for seed {seed}")
        by_seed[seed] = fitted
        all_rows.extend({"seed": seed, **row} for row in rows)
    return by_seed, all_rows, set(validation_ids)


def outcome(scores, hidden, fit):
    if not np.isfinite(scores).all() or not np.isfinite(fit["threshold"]) or not 0 < hidden.sum() < len(hidden):
        raise ValueError("An alarm cell requires finite scores and both groups")
    result = alarms(scores, hidden, fit["threshold"])
    total = result["familiar_alarms"] + result["withheld_alarms"]
    return result | {
        "familiar_count": int((~hidden).sum()), "withheld_count": int(hidden.sum()), "alert_count": total,
        "alert_precision": result["withheld_alarms"] / total if total else None,
        "validation_count": fit["count"], "validation_alarms": fit["alarms"],
        "validation_rate": fit["alarms"] / fit["count"],
    }


def pool_matrix(pool, rows, history, thresholds):
    ids = [row["object_id"] for row in rows]
    labels = np.array([row["class_id"] for row in rows])
    hidden = labels < 2
    k = history["budget"]
    if (not np.isin(labels, np.arange(10)).all() or not 0 < k <= len(ids)
        or len(ids) != history["objects"] or int(hidden.sum()) != history["withheld"]):
        raise ValueError(f"Pool denominators changed for {pool}")

    seed_history = next(row for row in history["by_seed"] if row["seed"] == rows[0]["seed"])
    shared_cutoff = thresholds["original_bank"]["original"]
    fields = {"pool": pool, "seed": seed_history["seed"]}
    cells = []
    for bank in BANKS:
        column = SCORE_COLUMNS[bank]
        scores = np.array([row[column] for row in rows])
        order = rank(scores, ids)
        hits = int(hidden[order[:k]].sum())
        if hits != seed_history["queues"][column]["withheld_hits"]:
            raise ValueError(f"Published top-{k} hit count changed for {bank}, {fields}")
        ranking = fingerprint([ids[i] for i in order])
        for encoding, fit in thresholds[bank].items():
            result = outcome(scores, hidden, fit)
            legacy = None
            if encoding == "jpeg_strong":
                legacy = "jpeg_validation_threshold"
            elif bank == "original_bank":
                legacy = "original_threshold"
            if legacy and any(result[key] != value for key, value in seed_history["alarms"][bank][legacy].items()):
                raise ValueError(f"Archived alarms mismatch for {bank}, {encoding}, {fields}")
            cells.append(fields | {"bank": bank, "validation_encoding": encoding, "threshold_fit_bank": bank,
                                   "ranking_sha256": ranking, "queue_budget": k, "queue_withheld_hits": hits, **result})
        if bank == "jpeg_bank":
            diagnostic = outcome(scores, hidden, shared_cutoff)
            archived = seed_history["alarms"][bank]["original_threshold"]
            if any(diagnostic[key] != value for key, value in archived.items()):
                raise ValueError(f"Archived shared-cutoff diagnostic differs for {fields}")
            cells.append(fields | {"bank": bank, "validation_encoding": SHARED, "threshold_fit_bank": "original_bank",
                                   "ranking_sha256": ranking, "queue_budget": k, "queue_withheld_hits": hits,
                                   **diagnostic})
    return cells


def aggregate(cells):
    groups = defaultdict(list)
    for row in cells:
        groups[row["pool"], row["bank"], row["validation_encoding"]].append(row)
    result = []
    for (pool, bank, encoding), rows in sorted(groups.items()):
        numeric = ("familiar_alarms", "withheld_alarms", "alert_count", "familiar_rate", "withheld_rate")
        precisions = [row["alert_precision"] for row in rows if row["alert_precision"] is not None]
        result.append({"pool": pool, "bank": bank, "validation_encoding": encoding, "seeds": len(rows),
                       **{f"mean_{key}": mean(row[key] for row in rows) for key in numeric},
                       "mean_alert_precision": mean(precisions) if precisions else None,
                       "seeds_with_alerts": len(precisions)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "matched", "fits", "assessment", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    baseline = read_json(args.baseline)
    matched = load_bank_index(args.matched, baseline)
    previous = read_json(args.assessment)
    receipt = verify(args.assessment.parent)
    if (fingerprint({k: v for k, v in baseline.items() if k != "study_id"}) != baseline["study_id"]
        or receipt["outputs"].get(args.assessment.name) != digest(args.assessment)
        or receipt["inputs"]["baseline"] != digest(args.baseline)
        or receipt["inputs"]["matched_index"] != digest(args.matched)
        or receipt["inputs"]["external_results"] != matched["external_results"]
        or previous["baseline_study_id"] != baseline["study_id"]
        or previous["external_study_id"] != matched["design"]["external_study_id"]
        or previous["seeds"] != baseline["config"]["seeds"]):
        raise ValueError("Archived assessment is not linked to the calibration inputs")

    fit, validation_rows, validation_ids = load_fits(args.fits, args.baseline, baseline, args.matched, matched, previous)
    paired = args.assessment.with_name("paired_scores.parquet")
    groups = defaultdict(list)
    for row in read_table(paired, ("pool", "seed", "object_id")):
        groups[row["pool"], row["seed"]].append(row)
    if groups.keys() != {(pool, seed) for pool in previous["pools"] for seed in fit}:
        raise ValueError("Missing or unexpected pool and seed combinations")
    identities, cells = {}, []
    for (pool, seed), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda row: row["object_id"])
        identity = [(row["object_id"], row["class_id"]) for row in rows]
        if identities.setdefault(pool, identity) != identity or any(key in validation_ids for key, _ in identity):
            raise ValueError(f"Identity or label coverage changed or overlaps fitting for {pool}")
        cells.extend(pool_matrix(pool, rows, previous["pools"][pool], fit[seed]))

    inputs = {"baseline": digest(args.baseline), "matched_index": digest(args.matched),
              "fit_index": digest(args.fits), "matched_assessment": digest(args.assessment),
              "paired_queries": digest(paired),
              "scripts": {name: hash_script(name) for name in (
                  Path(__file__).name, "analyze_matched_bank.py", "fit_bank_calibration.py",
              )}}

    def build(out):
        write_table(out / "validation_scores.parquet", validation_rows, ("seed", "validation_encoding", "object_id"))
        write_table(out / "alarm_matrix.parquet", cells, ("pool", "seed", "bank", "validation_encoding"))
        save_json(out / "bank_calibration_audit.json", {
            "baseline_study_id": baseline["study_id"], "external_study_id": previous["external_study_id"],
            "status": "exploratory", "query_encoding": ENCODINGS[1], "validation_ids_sha256": fingerprint([
                row["object_id"] for row in validation_rows if row["seed"] == previous["seeds"][0]
                and row["validation_encoding"] == ENCODINGS[0]
            ]),
            "validation_rule": "strictly above the observed cutoff allowing at most floor(n/20) alarms",
            "historical_cells_verified": len(groups) * 4, "fixed_rank_queues_verified": len(groups) * len(BANKS),
            "thresholds": {str(seed): values for seed, values in fit.items()}, "seed_mean_outcomes": aggregate(cells),
        })

    out = Store(args.output, "full bank calibration audit of previously evaluated JPEG 15 pools").run(
        "bank-calibration-audit", inputs, build)
    print(out / "bank_calibration_audit.json")


if __name__ == "__main__":
    main()
