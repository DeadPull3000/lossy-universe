"""Rebuild historical queues, paired contrasts, and sensitivities from saved scores."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import hypergeom, spearmanr

from lossy_universe.artifacts import Store, digest, fingerprint, read_json, read_table, save_json, verify, write_table
from lossy_universe.config import CONDITIONS
from lossy_universe.detection import rank
from lossy_universe.evaluation import _macro_f1, random_reference

from package_course_handoff import stage_files
from replay_queue import resample_counts
from score_volunteer_rates import upstream


@dataclass
class Partition:
    rows: dict
    score_sha256: str
    methods: tuple
    cutoffs: dict


def partition(path, methods, cutoffs, condition=None):
    keys = ("object_id",) if condition is None else ("object_id", "condition")
    rows = read_table(path, keys)
    return Partition({r["object_id"]: r for r in rows if condition is None or r["condition"] == condition},
                     digest(path), methods, cutoffs)


def verify_core_order(rows, ids, labels, values, order, flags):
    if len(rows) != len(ids) or set(rows) != set(ids):
        raise ValueError("Archived rank partition has missing or duplicate identities")
    sorted_rows = [rows[ids[i]] for i in order]
    if (not np.array_equal([r["rank"] for r in sorted_rows], np.arange(1, len(ids) + 1))
        or not np.array_equal([r["score"] for r in sorted_rows], values[order])
        or not np.array_equal([r["class_id"] for r in sorted_rows], labels[order])
        or not np.array_equal([r["alarm"] for r in sorted_rows], flags[order])):
        raise ValueError("Raw scores do not reproduce the archived full queue and flags")


def queue_rows(context, ids, labels, scores, order, original, k):
    hidden = labels < 2
    current, baseline = set(order[:k]), set(original[:k])
    shared, lost, gained = current & baseline, baseline - current, current - baseline
    n, m = len(ids), int(hidden.sum())
    hits = int(hidden[order[:k]].sum())
    chance = random_reference(n, m, k)
    metric = context | {
        "k": k, "n": n, "withheld": m, "hits": hits, "recall": hits / m, "precision": hits / k,
        "familiar_slots": k - hits, "disturbed_hits": int((labels[order[:k]] == 0).sum()),
        "merging_hits": int((labels[order[:k]] == 1).sum()), "disturbed_count": int((labels == 0).sum()),
        "merging_count": int((labels == 1).sum()), **chance,
        "hit_lift": hits - chance["expected_hits"], "upper_tail_at_least_hits": float(hypergeom.sf(hits - 1, n, m, k)),
        "exceeds_frozen_random_range": hits > chance["upper_hits"], "top_k_overlap": len(shared),
        "top_k_jaccard": len(shared) / len(current | baseline),
        "withheld_retained": sum(int(hidden[i]) for i in shared), "withheld_lost": sum(int(hidden[i]) for i in lost),
        "withheld_gained": sum(int(hidden[i]) for i in gained),
        "cutoff_gap": float(scores[order[k - 1]] - scores[order[k]]) if k < n else None,
    }
    ordered = list(order[:k]) + [i for i in original[:k] if i in lost]
    ranks = {i: j for j, i in enumerate(order, 1)}
    prior_ranks = {i: j for j, i in enumerate(original, 1)}
    members = [context | {"k": k, "object_id": ids[i], "class_id": int(labels[i]), "rank": ranks[i],
                          "original_rank": prior_ranks[i],
                          "disposition": "retained" if i in shared else "lost" if i in lost else "gained"}
               for i in ordered]
    return metric, members


def deletion_rows(context, ids, labels, before, after, k):
    hidden = labels < 2
    total = int(hidden.sum())
    candidates = sorted(set(before[max(0, k - 3):k + 2]) | set(after[max(0, k - 3):k + 2]))
    for index in candidates:
        hits = [int(hidden[[i for i in order[:k + 1] if i != index][:k]].sum()) for order in (before, after)]
        yield context | {"k": k, "removed_id": ids[index], "removed_class": int(labels[index]),
                         "withheld_after_removal": total - int(hidden[index]),
                         "original_hits": hits[0], "encoded_hits": hits[1],
                         "loss_hits": hits[0] - hits[1],
                         "loss_recall": (hits[0] - hits[1]) / (total - int(hidden[index]))}


def bootstrap_queue(order, counts, hidden, k):
    ordered_counts = counts[:, order]
    before = np.cumsum(ordered_counts, axis=1, dtype=np.int32) - ordered_counts
    taken = np.minimum(ordered_counts, np.maximum(k - before, 0))
    return taken @ hidden[order].astype(np.int64), taken.max(axis=1), (taken > 1).sum(axis=1)


def macro_f1_draws(labels, predictions, counts):
    known = labels >= 2
    if not np.isin(predictions, np.arange(2, 10)).all():
        raise ValueError("Prediction outside the familiar class map")
    bins = (labels[known] - 2) * 8 + predictions[known] - 2
    base = np.bincount(bins, minlength=64).reshape(8, 8)
    sampled = np.zeros((len(counts), 64), dtype=np.int32)
    weights = counts[:, known]
    for code in np.unique(bins):
        sampled[:, code] = weights[:, bins == code].sum(axis=1)
    return float(_macro_f1(base)), _macro_f1(sampled.reshape(-1, 8, 8))


def interval(values):
    return np.quantile(values, (0.025, 0.975), method="linear").tolist()


def contrasts(context, queues, boot, f1, f1_boot, seeds, conditions, methods, k, n_draws):
    rows, draw_rows = [], []
    average = lambda values: float(np.mean(values))
    for method in methods:
        original = [queues[seed, "original", method, k] for seed in seeds]
        m = original[0]["withheld"]
        for condition in conditions:
            if condition in ("original", "png"):
                continue
            encoded = [queues[seed, condition, method, k] for seed in seeds]
            before, after = ([boot[seed, name, method] for seed in seeds] for name in ("original", condition))
            losses = np.mean([a[0] - b[0] for a, b in zip(before, after, strict=True)], axis=0)
            seed_deltas = [a["hits"] - b["hits"] for a, b in zip(original, encoded, strict=True)]
            original_f1, encoded_f1, f1_loss, h2, h2_ci = (None,) * 5
            h2_draws = [None] * n_draws
            if f1:
                original_f1 = average([f1[seed, "original"] for seed in seeds])
                encoded_f1 = average([f1[seed, condition] for seed in seeds])
                f1_loss = original_f1 - encoded_f1
                changes = np.mean([f1_boot[seed, "original"] - f1_boot[seed, condition] for seed in seeds], axis=0)
                h2 = abs(average(seed_deltas) / m) - abs(f1_loss)
                h2_draws = np.abs(losses / m) - np.abs(changes)
                h2_ci = interval(h2_draws)
            fields = context | {"method": method, "condition": condition, "k": k}
            rows.append(fields | {
                "original_recall": average([row["recall"] for row in original]),
                "encoded_recall": average([row["recall"] for row in encoded]),
                "mean_loss_hits": average(seed_deltas), "loss_recall": average(seed_deltas) / m,
                "loss_recall_ci": interval(losses / m), "original_macro_f1": original_f1,
                "encoded_macro_f1": encoded_f1, "loss_macro_f1": f1_loss, "h2": h2, "h2_ci": h2_ci,
                "per_seed_loss_hits": seed_deltas,
                "leave_one_seed_out": [{"omitted_seed": seed, "loss_recall": average(
                    [loss for j, loss in enumerate(seed_deltas) if i != j]) / m} for i, seed in enumerate(seeds)],
            })
            max_repeat = np.maximum.reduce([record[1] for record in before + after])
            repeated = np.maximum.reduce([record[2] for record in before + after])
            draw_rows.extend(fields | {"draw": i, "loss_hits": float(losses[i]),
                                       "max_same_object_occurrences": int(max_repeat[i]),
                                       "max_repeated_objects_in_a_queue": int(repeated[i]),
                                       "h2": None if h2_ci is None else float(h2_draws[i])} for i in range(n_draws))
    return rows, draw_rows


def subgroup_rows(context, labels, values, before, after, original_values, k, strata, mse):
    prior_ranks, ranks = np.argsort(before) + 1, np.argsort(after) + 1
    shifts, score_shifts = ranks - prior_ranks, values - original_values
    groups = {"morphology": np.where(labels == 0, "disturbed", np.where(labels == 1, "merging", "familiar")), **strata}
    for variable, groups_for_ids in groups.items():
        for group in sorted(set(groups_for_ids)):
            mask = groups_for_ids == group
            rho_score, rho_rank = None, None
            if mse is not None and mask.sum() >= 3 and np.ptp(mse[mask]):
                if np.ptp(np.abs(score_shifts[mask])):
                    rho_score = float(spearmanr(mse[mask], np.abs(score_shifts[mask])).statistic)
                if np.ptp(np.abs(shifts[mask])):
                    rho_rank = float(spearmanr(mse[mask], np.abs(shifts[mask])).statistic)
            yield context | {"k": k, "stratification": variable, "group": group, "objects": int(mask.sum()),
                             "withheld": int((mask & (labels < 2)).sum()),
                             "original_slots": int((mask & (prior_ranks <= k)).sum()),
                             "encoded_slots": int((mask & (ranks <= k)).sum()),
                             "original_withheld_hits": int((mask & (prior_ranks <= k) & (labels < 2)).sum()),
                             "encoded_withheld_hits": int((mask & (ranks <= k) & (labels < 2)).sum()),
                             "median_rank_change": float(np.median(shifts[mask])),
                             "median_score_change": float(np.median(score_shifts[mask])),
                             "mse_vs_absolute_score_change_spearman": rho_score,
                             "mse_vs_absolute_rank_change_spearman": rho_rank}


def analyze_pool(context, labels_by_id, partitions, payload, distortion, subgroups, config, archive=None):
    ids = sorted(labels_by_id)
    labels = np.array([labels_by_id[key] for key in ids])
    if not np.isin(labels, np.arange(10)).all() or not 1 < (labels < 2).sum() < len(labels):
        raise ValueError("Invalid evaluation labels")
    seeds, conditions = config["seeds"], config["conditions"]
    methods = partitions[seeds[0], "original"].methods
    k = config["primary_budget"]
    do_bootstrap = config["bootstrap_draws"] > 0
    counts = resample_counts(labels, config["bootstrap_draws"], config["bootstrap_seed"]) if do_bootstrap else None
    orders, values_by_key, flags_by_key, queues = {}, {}, {}, {}
    f1, f1_boot, boot = {}, {}, {}
    result = defaultdict(list)
    for seed in seeds:
        for condition in conditions:
            part = partitions[seed, condition]
            if not set(ids) <= part.rows.keys() or part.methods != methods:
                raise ValueError(f"Score coverage differs in seed {seed}, {condition}")
            rows = [part.rows[key] for key in ids]
            if do_bootstrap and "prediction" in rows[0]:
                f1[seed, condition], f1_boot[seed, condition] = macro_f1_draws(
                    labels, np.array([row["prediction"] for row in rows]), counts)
            for method in methods:
                key = seed, condition, method
                values = np.array([row[method] for row in rows])
                order = rank(values, ids)
                flags = values > part.cutoffs[method]
                if archive is not None:
                    verify_core_order(archive[key], ids, labels, values, order, flags)
                orders[key], values_by_key[key], flags_by_key[key] = order, values, flags
                original = orders[seed, "original", method]
                if condition == "png" and (not np.array_equal(values, values_by_key[seed, "original", method])
                                           or not np.array_equal(order, original)
                                           or not np.array_equal(flags, flags_by_key[seed, "original", method])):
                    raise ValueError("PNG full rank and alarm parity failed")
                fields = context | {"seed": seed, "condition": condition, "method": method}
                for budget in config["budgets"]:
                    metric, members = queue_rows(fields, ids, labels, values, order, original, budget)
                    metric |= {"mean_payload_bytes": sum(payload[condition][key] for key in ids) / len(ids),
                               "source_scores_sha256": part.score_sha256}
                    queues[*key, budget] = metric
                    result["queues"].append(metric)
                    result["members"].extend(members)
                if condition.startswith("jpeg"):
                    result["deletions"].extend(deletion_rows(fields, ids, labels, original, order, k))
                    mse = np.array([distortion[condition][key] for key in ids]) if condition in distortion else None
                    result["subgroups"].extend(subgroup_rows(
                        fields, labels, values, original, order, values_by_key[seed, "original", method], k,
                        subgroups, mse,
                    ))
                if do_bootstrap and condition != "png":
                    boot[key] = bootstrap_queue(order, counts, labels < 2, k)
    if do_bootstrap:
        result["contrasts"], result["bootstrap"] = contrasts(
            context, queues, boot, f1, f1_boot, seeds, conditions, methods, k, len(counts))
    return result, orders


def check_core(result, summary, metrics, primary):
    published = {(r["pool"], r["seed"], r["condition"], r["method"], r["k"]): r for r in metrics}
    if len(result["queues"]) != len(published):
        raise ValueError("Historical queue metric partition coverage changed")
    for row in result["queues"]:
        key = tuple(row[field] for field in ("pool", "seed", "condition", "method", "k"))
        prior = published[key]
        if (row["hits"] != prior["hidden_hits"] or row["n"] != prior["n"] or row["withheld"] != prior["hidden"]
            or any(row[field] != prior[field] for field in ("disturbed_hits", "merging_hits", "withheld_retained",
                                                           "withheld_lost", "withheld_gained"))
            or row["top_k_overlap"] != prior["overlap"] or row["mean_payload_bytes"] != prior["payload_bytes"] / prior["n"]):
            raise ValueError(f"Frozen queue counts or payload differ for {key}")
    for row in result["contrasts"]:
        if row["method"] != "knn":
            continue
        prior = summary["pool_results"][primary]["contrasts"][row["condition"]]
        for key, other in (("loss_recall", "loss"), ("h2", "h2"), ("loss_recall_ci", "loss_ci"), ("h2_ci", "h2_ci")):
            if not np.allclose(row[key], prior[other], rtol=0, atol=1e-12):
                raise ValueError(f"Historical paired estimator differs for {row['condition']}, {key}")
    example = [row for row in result["queues"] if (row["pool"], row["seed"], row["condition"], row["method"], row["k"])
               == (primary, 43, "jpeg_strong", "knn", 50)][0]
    if (example["hits"], example["withheld_retained"], example["withheld_lost"], example["withheld_gained"]) != (3, 0, 3, 3):
        raise ValueError("Historical changed-membership example differs")


def audit_core(root, protocol, sources):
    study_id, config = protocol["study_id"], protocol["config"]
    primary = f'p{config["primary_percentage"]:02d}'
    pool_table = stage_files(root, "freeze", ("pool.parquet",))["pool.parquet"]
    pools = defaultdict(dict)
    for row in read_table(pool_table, ("pool", "object_id")):
        pools[row["pool"]][row["object_id"]] = row["class_id"]
    evaluation = stage_files(root, f"evaluate-{study_id}", ("ranks.parquet", "metrics.parquet"))
    summary = stage_files(root, f"report-{study_id}", ("summary.json",))["summary.json"]
    sources["core"] = {key: digest(path) for key, path in evaluation.items()} | {
        "pool.parquet": digest(pool_table), "summary.json": digest(summary), "score_partitions": {},
    }
    all_ranks = defaultdict(dict)
    for row in read_table(evaluation["ranks.parquet"], ("pool", "seed", "condition", "method", "object_id")):
        all_ranks[row["pool"], row["seed"], row["condition"], row["method"]][row["object_id"]] = row
    payloads, distortion, parts = {}, {}, {}
    for condition in CONDITIONS:
        encodings = stage_files(root, f"encode-{study_id}-{condition}", ("encodings.parquet",))["encodings.parquet"]
        rows = read_table(encodings, ("object_id",))
        payloads[condition] = {row["object_id"]: row["bytes"] for row in rows}
        if condition.startswith("jpeg"):
            distortion[condition] = {row["object_id"]: row["mse"] for row in rows}
        for seed in config["seeds"]:
            score = stage_files(root, f"score-{study_id}-{condition}-{seed}", ("scores.parquet",))["scores.parquet"]
            cutoffs = {key: value["threshold"] for key, value in protocol["thresholds"][str(seed)].items()}
            parts[seed, condition] = partition(score, ("knn", "msp"), cutoffs)
            sources["core"]["score_partitions"][f"{seed}/{condition}"] = parts[seed, condition].score_sha256
    result = defaultdict(list)
    for pool, labels in sorted(pools.items()):
        archive = {key[1:]: rows for key, rows in all_ranks.items() if key[0] == pool}
        design = config | {"conditions": CONDITIONS, "bootstrap_draws": config["bootstrap_draws"] if pool == primary else 0}
        outputs, _ = analyze_pool({"study_id": study_id, "pool": pool}, labels, parts, payloads, distortion, {}, design, archive)
        for key, rows in outputs.items():
            result[key].extend(rows)
    check_core(result, read_json(summary), pq.read_table(evaluation["metrics.parquet"]).to_pylist(), primary)
    return result


def audit_external(report_path, cohort, protocol, sources):
    report, prior, pixels, calibration, _ = upstream(report_path)
    ledger_receipt = verify(cohort)
    provenance = read_json(cohort / "cohort_provenance.json")
    if (provenance["external_study_id"] != report["study_id"] or report["baseline_study_id"] != protocol["study_id"]
        or provenance["cohort_ledger_sha256"] != ledger_receipt["outputs"]["cohort_ledger.parquet"]):
        raise ValueError("External score and cohort provenance do not agree")
    kept = {r["object_id"]: r for r in read_table(cohort / "cohort_ledger.parquet", ("catalog_id",)) if r["frozen"]}
    if len(kept) != report["n"] or sum(r["class_id"] < 2 for r in kept.values()) != report["withheld"]:
        raise ValueError("External cohort denominators differ")
    ids = sorted(kept)
    subgroups = {field: np.array([kept[key][field] for key in ids]) for field in ("size_stratum", "brightness_stratum")}
    design = report["design"] | {"seeds": protocol["config"]["seeds"], "budgets": protocol["config"]["budgets"],
                                 "primary_budget": report["budget"]}
    payloads, parts = {}, {}
    bytes_by_id = read_table(pixels / "payloads.parquet", ("object_id",))
    payloads["jpeg_strong"] = {r["object_id"]: r["jpeg_bytes"] for r in bytes_by_id}
    payloads["original"] = {r["object_id"]: protocol["config"]["size"] ** 2 * 3 for r in bytes_by_id}
    for seed in design["seeds"]:
        cutoffs = {"knn": protocol["thresholds"][str(seed)]["knn"]["threshold"],
                   "class_normalized_knn": read_json(calibration[seed] / "calibration.json")["threshold"]["threshold"]}
        for condition in design["conditions"]:
            parts[seed, condition] = partition(prior[seed][0] / "scores.parquet", tuple(cutoffs), cutoffs, condition)
    labels = {key: value["class_id"] for key, value in kept.items()}
    distortion = {"jpeg_strong": {key: value["display_jpeg15_mse"] for key, value in kept.items()}}
    outputs, orders = analyze_pool({"study_id": report["study_id"], "pool": "gzd8"}, labels, parts, payloads,
                                   distortion, subgroups, design)
    metrics = {(r["seed"], r["condition"], r["method"]): r for r in outputs["queues"] if r["k"] == report["budget"]}
    for row in report["rows"]:
        key = row["seed"], row["condition"], row["method"]
        if (metrics[key]["hits"] != row["withheld_hits"]
            or [ids[i] for i in orders[key][:report["budget"]]] != row["top_k_ids"]):
            raise ValueError(f"Historical external queue differs for {key}")
    for row in outputs["contrasts"]:
        prior_loss = report["jpeg_recall_loss"][row["method"]]
        if (not np.isclose(row["loss_recall"], prior_loss["estimate"], atol=1e-12, rtol=0)
            or not np.allclose(row["loss_recall_ci"], prior_loss["interval_95"], atol=1e-12, rtol=0)):
            raise ValueError("External paired loss differs from the frozen result")
    sources["external"] = {"report": digest(report_path), "cohort_manifest": digest(cohort / "run_manifest.json"),
                           "payloads": digest(pixels / "payloads.parquet"),
                           "score_partitions": {str(seed): parts[seed, "original"].score_sha256 for seed in design["seeds"]},
                           "bootstrap_seed": design["bootstrap_seed"], "bootstrap_draws": design["bootstrap_draws"]}
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "external-results", "cohort", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    root = args.study.resolve()
    baseline = stage_files(root, "freeze", ("protocol.json",))["protocol.json"]
    protocol = read_json(baseline)
    if fingerprint({k: v for k, v in protocol.items() if k != "study_id"}) != protocol["study_id"]:
        raise ValueError("Baseline protocol hash mismatch")
    sources = {"core_protocol": digest(baseline), "script_sha256": digest(Path(__file__)),
               "resample_helper_sha256": digest(Path(__file__).with_name("replay_queue.py"))}
    core = audit_core(root, protocol, sources)
    print("Reproduced Galaxy10 rank, PNG, queue and paired interval evidence", flush=True)
    external = audit_external(args.external_results, args.cohort, protocol, sources)
    core_keys = ("study_id", "pool")
    keyed = {
        "queues": (*core_keys, "seed", "condition", "method", "k"),
        "members": (*core_keys, "seed", "condition", "method", "k", "object_id"),
        "deletions": (*core_keys, "seed", "condition", "method", "k", "removed_id"),
        "subgroups": (*core_keys, "seed", "condition", "method", "k", "stratification", "group"),
        "bootstrap": (*core_keys, "method", "condition", "k", "draw"),
    }
    summaries = core["contrasts"] + external["contrasts"]

    def build(out):
        for name, keys in keyed.items():
            write_table(out / f"{name}.parquet", core[name] + external[name], keys)
        save_json(out / "queue_audit.json", {
            "baseline_study_id": protocol["study_id"], "external_study_id": next(iter(external["queues"]))["study_id"],
            "status": "verified", "secondary_diagnostics": "retrospective",
            "loss_sign": "original minus encoded", "encoding_original_payload": "uncompressed model-input RGB bytes",
            "bootstrap": {"core_draws": protocol["config"]["bootstrap_draws"], "core_seed": protocol["config"]["bootstrap_seed"],
                          "target": "comparable objects at fixed class counts and fitted seeds",
                          "scheme": "paired class-stratified occurrences, then fresh top-K",
                          "quantiles": "linear 2.5 and 97.5 percentiles",
                          "repeat_diagnostic": "largest count over both encodings and all fitted seeds within each draw"},
            "deletion_sensitivity": "remove one object within ranks K-2 to K+2 of either queue, rerank both",
            "source_digests": sources, "contrasts": summaries,
            "queue_partitions": len(core["queues"]) + len(external["queues"]),
        })

    out = Store(args.output, "recount and exploratory diagnostics from frozen paired scores").run("queue-audit", sources, build)
    print(out / "queue_audit.json")


if __name__ == "__main__":
    main()
