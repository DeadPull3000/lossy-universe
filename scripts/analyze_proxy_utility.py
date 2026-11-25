"""Compare four unfamiliarity scores on fixed high- and low-prevalence proxy queues."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

from lossy_universe.artifacts import Store, digest, fingerprint, read_json, read_table, save_json, verify, write_table
from lossy_universe.data import CLASS_NAMES, FAMILIAR
from lossy_universe.detection import rank
from lossy_universe.evaluation import occurrence_hits, random_reference

from evaluate_volunteer_transfer import hash_script
from replay_queue import resample_counts
from score_volunteer_rates import find_stage


METHODS = ("knn", "msp", "shape_knn", "size_knn")
BOOTSTRAP_DRAWS = 2000


def proxy_pools(labels, design):
    holdout = design["proxy_class"]
    withheld = [key for key, label in labels.items() if label == holdout]
    familiar = [key for key, label in labels.items() if label != holdout]
    prevalence = design["rare_prevalence"]
    count = round(len(familiar) * prevalence / (1 - prevalence))
    if not 0 < count < len(withheld) or min(len(labels), len(familiar) + count) < max(design["budgets"]):
        raise ValueError("Cannot construct the declared full and low-prevalence proxy queues")
    rng = np.random.default_rng(np.random.SeedSequence([design["sampling_seed"], holdout, 2]))
    sampled = rng.choice(sorted(withheld), count, replace=False).tolist()
    return {"development": sorted(labels), "proxy_p05": sorted([*familiar, *sampled])}


def analyze_pool(name, ids, labels, scored, design):
    seeds = design["seeds"]
    y = np.array([labels[key] for key in ids])
    hidden = y == design["proxy_class"]
    n, m = len(ids), int(hidden.sum())
    metrics, members = [], []
    order = {}
    for seed in seeds:
        scores = scored[seed]
        for method in METHODS:
            values = np.array([scores[key][method] for key in ids])
            ranked = rank(values, ids)
            order[seed, method] = ranked
            for k in design["budgets"]:
                top = ranked[:k]
                hits = int(hidden[top].sum())
                chance = random_reference(n, m, k)
                metrics.append({"pool": name, "seed": seed, "method": method, "budget": k,
                                "n": n, "withheld": m, "hits": hits, "recall": hits / m,
                                "precision": hits / k, "familiar_slots": k - hits,
                                "hit_lift": hits - chance["expected_hits"],
                                "exceeds_central_random_range": hits > chance["upper_hits"],
                                "one_sided_random_tail": float(hypergeom.sf(hits - 1, n, m, k)), **chance})
            for position, i in enumerate(ranked[:max(design["budgets"])], 1):
                members.append({"pool": name, "seed": seed, "method": method, "rank": position,
                                "object_id": ids[i], "class_id": int(y[i]), "withheld": bool(hidden[i]),
                                "score": float(values[i])})

    k = 50
    lookup = {(row["seed"], row["method"]): row for row in metrics if row["budget"] == k}
    draws = resample_counts(y, BOOTSTRAP_DRAWS, design["sampling_seed"])
    reference = [occurrence_hits(order[seed, "shape_knn"], draws, hidden, k) for seed in seeds]
    summaries = {}
    for method in METHODS:
        points = [lookup[seed, method] for seed in seeds]
        replay = [occurrence_hits(order[seed, method], draws, hidden, k) for seed in seeds]
        delta = np.mean([actual - shape for actual, shape in zip(replay, reference, strict=True)], axis=0)
        summaries[method] = {"hits_by_seed": [row["hits"] for row in points],
                             "mean_hits": float(np.mean([row["hits"] for row in points])),
                             "mean_hit_gain_vs_shape": float(np.mean([
                                 row["hits"] - lookup[seed, "shape_knn"]["hits"] for row, seed in zip(points, seeds)
                             ])),
                             "gain_vs_shape_interval_95": np.quantile(delta, (0.025, 0.975)).tolist(),
                             "seeds_exceeding_central_random_range": sum(row["exceeds_central_random_range"] for row in points)}
    return metrics, members, {"objects": n, "withheld": m, "prevalence": m / n, "class_counts": dict(Counter(y.tolist())),
                               "budget": k, "chance": random_reference(n, m, k), "methods": summaries}


def remaining_candidates(cohort, baseline_id):
    receipt = verify(cohort)
    provenance = read_json(cohort / "cohort_provenance.json")
    if (provenance["baseline_study_id"] != baseline_id
        or provenance["cohort_ledger_sha256"] != receipt["outputs"]["cohort_ledger.parquet"]):
        raise ValueError("Candidate inventory does not use the corresponding GZD-8 audit")
    rows = read_table(cohort / "cohort_ledger.parquet", ("catalog_id",))
    prior = Counter(row["class_id"] for row in rows if row["frozen"])
    unattempted = Counter(row["class_id"] for row in rows
                          if not (row["pilot_excluded"] or row["decision_recorded"] or row["frozen"]))
    return {"external_study_id": provenance["external_study_id"],
            "scope": "eligible metadata without a pilot exclusion, a recorded terminal image decision or frozen membership",
            "upper_bound_before_new_image_checks": sum(unattempted.values()),
            "by_class": [{"class_id": label, "name": name, "remaining": unattempted[label], "prior_frozen": prior[label]}
                         for label, name in enumerate(CLASS_NAMES)],
            "empty_familiar_strata": [CLASS_NAMES[label] for label in FAMILIAR if not unattempted[label]],
            "can_repeat_prior_class_counts": all(unattempted[label] >= count for label, count in prior.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "scores", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, help="Verified GZD-8 ledger for a separate fresh-capacity check")
    args = parser.parse_args()
    baseline, index = read_json(args.baseline), read_json(args.scores)
    design = index["design"]
    inputs = {key: value for key, value in index.items() if key != "scores"}
    if (fingerprint({key: value for key, value in baseline.items() if key != "study_id"}) != baseline["study_id"]
        or index["baseline"] != digest(args.baseline) or design["baseline_study_id"] != baseline["study_id"]
        or index["split"] != baseline["split"] or verify(args.scores.parent)["inputs"] != index
        or set(index["scores"]) != {str(seed) for seed in design["seeds"]}):
        raise ValueError("Proxy scores are not linked to the declared development split and design")
    directory = args.scores.resolve().parents[2]
    prepared, receipt = find_stage(directory, "proxy-inputs", index["prepared"])
    if any(inputs[key] != value for key, value in receipt["inputs"].items()):
        raise ValueError("Proxy inputs are not from this score index")
    labels = {row["object_id"]: row["class_id"] for row in read_table(prepared / "query_labels.parquet", ("object_id",))}
    queries = read_table(prepared / "queries.parquet", ("object_id",))
    fit = read_table(prepared / "fit.parquet", ("object_id",))
    checks = read_json(prepared / "input_checks.json")
    if (set(labels) != {row["object_id"] for row in queries} or checks["png_pixel_controls"] != len(labels)
        or set(labels.values()) != set(FAMILIAR) or any(row["class_id"] == design["proxy_class"] for row in fit)
        or set(labels) & {row["object_id"] for row in fit}):
        raise ValueError("Proxy query labels or lossless controls do not match the declared candidates")

    scores, raw, models = {}, [], {}
    for seed in design["seeds"]:
        part, receipt = find_stage(directory, "proxy-score", index["scores"][str(seed)])
        if receipt["inputs"] != inputs | {"seed": seed}:
            raise ValueError(f"Unlinked proxy scoring partition for seed {seed}")
        rows = read_table(part / "proxy_scores.parquet", ("object_id",))
        scores[seed] = {row["object_id"]: row for row in rows}
        if scores[seed].keys() != labels.keys() or any(set(row) != {"object_id", *METHODS} for row in rows):
            raise ValueError(f"Missing proxy scores or unexpected fields for seed {seed}")
        model = read_json(part / "model.json")
        if model["seed"] != seed or set(model["labels"]) != set(FAMILIAR) - {design["proxy_class"]}:
            raise ValueError("Proxy model saw the withheld morphology or has the wrong seed")
        models[str(seed)] = {key: model[key] for key in ("best_epoch", "validation_macro_f1", "majority_macro_f1",
                                                        "train", "validation", "training_seconds")}
        raw.extend({"seed": seed, **row} for row in rows)
    first = scores[design["seeds"][0]]
    if any(row[method] != first[key][method] for group in scores.values() for key, row in group.items()
           for method in ("shape_knn", "size_knn")):
        raise ValueError("Seed-independent baselines changed between model seeds")
    pools = proxy_pools(labels, design)
    sources = {"baseline": digest(args.baseline), "score_index": digest(args.scores),
               "scripts": {name: hash_script(name) for name in (Path(__file__).name, "replay_queue.py")}}
    capacity = None
    if args.cohort:
        capacity = remaining_candidates(args.cohort, baseline["study_id"])
        sources["cohort_manifest"] = digest(args.cohort / "run_manifest.json")
    store = Store(args.output, "familiar-only development utility audit")

    def build(out):
        rows, members, summaries, assignments = [], [], {}, []
        for pool, ids in pools.items():
            metrics, top, summaries[pool] = analyze_pool(pool, ids, labels, scores, design)
            rows.extend(metrics)
            members.extend(top)
            assignments.extend({"pool": pool, "object_id": key, "class_id": labels[key]} for key in ids)
        write_table(out / "proxy_pool_membership.parquet", assignments, ("pool", "object_id"))
        write_table(out / "proxy_query_scores.parquet", raw, ("seed", "object_id"))
        write_table(out / "proxy_queue_metrics.parquet", rows, ("pool", "seed", "method", "budget"))
        write_table(out / "proxy_review_members.parquet", members, ("pool", "seed", "method", "rank"))
        save_json(out / "proxy_utility.json", {"baseline_study_id": baseline["study_id"], "designation": "development proxy",
                  "design": design, "model_fits": models, "input_checks": checks, "pools": summaries,
                  "paired_draws": BOOTSTRAP_DRAWS,
                  "interval_scope": "class-stratified paired object draws at fixed composition and checkpoints",
                  "size_control": "display foreground area from the same aperture and training IDs",
                  "fresh_gzd8_capacity": capacity})

    out = store.run("proxy-utility-assessment", sources, build)
    print(out / "proxy_utility.json")


if __name__ == "__main__":
    main()
