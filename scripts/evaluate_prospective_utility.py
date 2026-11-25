"""Open the frozen GZD-5 labels and apply the preregistered original-image gate."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.stats import hypergeom

from lossy_universe.artifacts import Store, digest, fingerprint, read_json, read_table, save_json, verify, write_table
from lossy_universe.data import WITHHELD
from lossy_universe.detection import rank
from lossy_universe.evaluation import occurrence_hits, random_reference

from evaluate_volunteer_transfer import hash_script
from replay_queue import resample_counts
from score_volunteer_rates import find_stage


def qualification_history(protocol_path, protocol, plan_path, custody):
    acquisition = protocol_path.resolve().parents[2] / "progress.sqlite"
    original_digest = digest(acquisition)
    core_fields = ("baseline_study_id", "plan_id", "plan_sha256", "previous_cohort", "image_rules",
                   "image_rules_sha256", "scripts")
    run_key = fingerprint({key: protocol[key] for key in core_fields})
    with closing(sqlite3.connect(acquisition.as_uri() + "?mode=ro", uri=True)) as database:
        if database.execute("SELECT id FROM run").fetchall() != [(run_key,)]:
            raise ValueError("Qualification database is from a different locked acquisition")
        decisions = {key: json.loads(result) for key, result in database.execute("SELECT id,result FROM images")}
    if digest(acquisition) != original_digest:
        raise ValueError("Qualification database changed while the verdict was being assembled")
    table = read_table(plan_path.with_name("acquisition_order.parquet"), ("catalog_id",))
    orders = {row["catalog_id"]: row for row in table}
    kept = {row["catalog_id"]: row for row in custody}
    if not kept.keys() <= decisions.keys() <= orders.keys():
        raise ValueError("The frozen membership differs from the recorded candidate inspection")
    inference = {row["object_id"]: row for row in
                 read_table(protocol_path.with_name("inference.parquet"), ("object_id",))}
    history = []
    for key, decision in sorted(decisions.items()):
        selected = key in kept
        entry = orders[key]
        if selected:
            saved = inference[kept[key]["object_id"]]
            if (decision["status"] != "qualified" or kept[key]["class_id"] != entry["class_id"]
                or any(decision[field] != saved[field] for field in ("source_sha256", "pixel_sha256"))):
                raise ValueError(f"Selected object does not match acquisition history for {key}")
        history.append({"catalog_id": key, "class_id": entry["class_id"], "order_within_class": entry["order_within_class"],
                        "selected": selected, "status": decision["status"], "reason": decision.get("reason"),
                        "source_sha256": decision.get("source_sha256"), "pixel_sha256": decision.get("pixel_sha256"),
                        "historical_size_pass": decision.get("historical_size_pass")})
    return history, original_digest


def evaluate(ids, labels, scores, design):
    hidden = np.isin(labels, WITHHELD)
    k = design["review_budget"]
    primary = design["primary_detector"]
    methods = (primary, *design["comparators"])
    n, m = len(ids), int(hidden.sum())
    if not 0 < m < n or not 0 < k <= n:
        raise ValueError("Unexpected prospective review denominators")
    chance = random_reference(n, m, k)
    draws = resample_counts(labels, design["bootstrap_draws"], design["bootstrap_seed"])
    metrics, members, paired_gains = [], [], []
    for seed, partition in scores.items():
        seed_orders = {}
        for method in methods:
            values = np.array([partition[key][method] for key in ids])
            ordered = rank(values, ids)
            seed_orders[method] = ordered
            hits = int(hidden[ordered[:k]].sum())
            metrics.append({"seed": seed, "method": method, "hits": hits, "precision": hits / k, "recall": hits / m,
                            "disturbed_hits": int((labels[ordered[:k]] == 0).sum()),
                            "merging_hits": int((labels[ordered[:k]] == 1).sum()),
                            "uniform_upper_tail": float(hypergeom.sf(hits - 1, n, m, k)),
                            "over_central_random_range": hits > chance["upper_hits"]})
            members.extend({"seed": seed, "method": method, "rank": i, "object_id": ids[j], "score": float(values[j]),
                            "class_id": int(labels[j]), "in_review_queue": i <= k}
                           for i, j in enumerate(ordered, start=1))
        paired_gains.append(occurrence_hits(seed_orders[primary], draws, hidden, k)
                            - occurrence_hits(seed_orders["shape_knn"], draws, hidden, k))
    mean_gains = np.mean(paired_gains, axis=0)
    lower = float(np.quantile(mean_gains, design["one_sided_alpha"]))
    by_seed = [row for row in metrics if row["method"] == primary]
    passing = sum(row["hits"] >= design["minimum_hits_per_queue"] for row in by_seed)
    gate = passing >= design["minimum_passing_seeds"] and lower > 0
    result = {"objects": n, "withheld": m, "review_budget": k, "uniform_review": chance, "queue_metrics": metrics,
              "utility_gate": {"pass": gate, "seeds_reaching_floor": passing,
                               "one_sided_lower_hit_gain_vs_shape": lower,
                               "mean_gain_hits_vs_shape": float(np.mean([row["hits"] for row in by_seed])
                                   - np.mean([r["hits"] for r in metrics if r["method"] == "shape_knn"])),
                               "floor_hits": design["minimum_hits_per_queue"],
                               "required_seeds": design["minimum_passing_seeds"]},
              "r7": "eligible under preregistered original gate" if gate else "closed under preregistered stop"}
    return result, members, mean_gains


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "cohort", "scores", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    plan, cohort, index = [read_json(path) for path in (args.plan, args.cohort, args.scores)]
    if any(verify(path.parent)["outputs"].get(path.name) != digest(path) for path in (args.plan, args.cohort, args.scores)):
        raise ValueError("Uncommitted prospective input")
    if (index["plan"] != digest(args.plan) or index["external"] != digest(args.cohort)
        or index["external_study_id"] != cohort["study_id"] or index["baseline"] != plan["inputs"]["baseline"]
        or index["baseline_study_id"] != cohort["baseline_study_id"] or cohort["plan_id"] != plan["plan_id"]
        or set(index["scores"]) != {"17", "43", "101"}):
        raise ValueError("Prospective outcomes do not share the same locked plan and checkpoints")
    root = args.scores.resolve().parents[2]
    common = {key: value for key, value in index.items() if key != "scores"}
    score_by_seed, raw = {}, []
    for seed, reference in sorted(index["scores"].items(), key=lambda pair: int(pair[0])):
        part, receipt = find_stage(root, "prospective-score", reference)
        if (receipt["inputs"]["seed"] != int(seed)
            or any(receipt["inputs"][key] != value for key, value in common.items())):
            raise ValueError("Unlinked prospective score receipt")
        rows = read_table(part / "scores.parquet", ("object_id",))
        score_by_seed[int(seed)] = {row["object_id"]: row for row in rows}
        raw.extend({"seed": int(seed), **row} for row in rows)
    # Custody is opened only after all label-free score partitions have verified.
    custody = args.cohort.with_name("custody.parquet")
    if digest(custody) != cohort["custody_sha256"]:
        raise ValueError("Frozen cohort custody changed")
    rows = sorted(read_table(custody, ("object_id",)), key=lambda row: row["object_id"])
    ids = [row["object_id"] for row in rows]
    labels = np.array([row["class_id"] for row in rows])
    if (Counter(str(label) for label in labels) != cohort["class_counts"]
        or any(part.keys() != set(ids) for part in score_by_seed.values())
        or any(len({part[key]["shape_knn"] for part in score_by_seed.values()}) != 1 for key in ids)):
        raise ValueError("Prospective identities, denominators or shared shape scores changed")
    pixels, _ = find_stage(root, "prospective-pixels", index["pixels"])
    controls = read_table(pixels / "controls.parquet", ("object_id",))
    if sorted(row["object_id"] for row in controls) != ids:
        raise ValueError("Prospective PNG control coverage changed")
    shape, _ = find_stage(root, "prospective-shape", index["shape"])
    design = plan["inputs"]["design"]
    result, members, draws = evaluate(ids, labels, score_by_seed, design)
    acquisition, acquisition_digest = qualification_history(args.cohort, cohort, args.plan, rows)
    sources = {"baseline": index["baseline"], "plan": digest(args.plan), "cohort": digest(args.cohort),
               "scores": digest(args.scores), "qualification_db": acquisition_digest,
               "script": hash_script(Path(__file__).name),
               "resampling_helper": hash_script("replay_queue.py")}

    def build(out):
        write_table(out / "review_ranks.parquet", members, ("seed", "method", "rank"))
        write_table(out / "query_scores.parquet", raw, ("seed", "object_id"))
        write_table(out / "png_controls.parquet", controls, ("object_id",))
        write_table(out / "qualification_decisions.parquet", acquisition, ("catalog_id",))
        write_table(out / "paired_gains.parquet", [{"draw": i, "mean_gain_hits": float(value)}
                                                  for i, value in enumerate(draws)], ("draw",))
        save_json(out / "prospective_utility.json", result | {
            "study_id": cohort["study_id"], "baseline_study_id": cohort["baseline_study_id"],
            "design": design, "label_catalogue": plan["inputs"]["catalog"],
            "locked_mixture": cohort["class_counts"], "png_verified": len(controls),
            "image_qualification": {"recorded_terminal_decisions": len(acquisition),
                                    "status_counts": dict(Counter(row["status"] for row in acquisition)),
                                    "rejection_reasons": dict(Counter(row["reason"] for row in acquisition if row["reason"]))},
            "shape_training": read_json(shape / "fit_counts.json"),
            "shape_queries_without_measurable_flux": index["shape_invalid_query_count"],
            "score_index_sha256": fingerprint(index),
        })

    out = Store(args.output, "prospective original-image utility verdict").run("prospective-verdict", sources, build)
    print(out / "prospective_utility.json")
    print(f'Original-image utility gate: {"PASS" if result["utility_gate"]["pass"] else "MISS"}', flush=True)


if __name__ == "__main__":
    main()
