"""Rebuild external rate and lossless-refetch queues from verified score receipts."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from lossy_universe.artifacts import Store, digest, fingerprint, read_json, read_table, save_json, verify, write_table
from lossy_universe.detection import rank
from lossy_universe.evaluation import occurrence_hits, random_reference

from evaluate_volunteer_transfer import METHODS, hash_script
from replay_queue import resample_counts
from score_volunteer_rates import find_stage, upstream


def refetch_order(original, preview, shortlist, k):
    selected = preview[:shortlist]
    return original[np.isin(original, selected, assume_unique=True)][:k]


def bootstrap_refetch(original, preview, counts, hidden, shortlist, k):
    ordered = counts[:, preview]
    before = np.cumsum(ordered, axis=1) - ordered
    fetched = np.empty_like(counts)
    fetched[:, preview] = np.minimum(ordered, np.maximum(shortlist - before, 0))
    return occurrence_hits(original, fetched, hidden, k)


def budget_prefixes(permutations, cumulative_bytes, budget):
    selected = np.empty(permutations.shape, dtype=bool)
    np.put_along_axis(selected, permutations, cumulative_bytes <= budget, axis=1)
    return selected


def loss_summary(baseline, observed, analytic):
    return {
        "loss": float(np.mean(np.asarray(baseline) - observed)),
        "loss_ci": np.quantile(analytic, (0.025, 0.975), method="linear").tolist(),
    }


def plot_rates(out, singles, policies, worked, png_bytes):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained", sharey=True)
    for method, axis in zip(METHODS, axes, strict=True):
        view = [row for row in singles if row["method"] == method and row["condition"] != "original"]
        view.sort(key=lambda row: row["quality"], reverse=True)
        for row in view:
            x, y = row["mean_payload_bytes"] / png_bytes, row["loss"] * 100
            axis.vlines(x, *(100 * np.asarray(row["loss_ci"])), color="#bd5b2b", alpha=0.7)
            axis.scatter(x, y, color="#bd5b2b", marker="o", label="JPEG only" if row is view[0] else None)
            axis.annotate(str(row["quality"]), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
        choices = [row for row in policies if row["method"] == method and row["condition"] == worked["condition"]]
        preview_quality = next(row["quality"] for row in view if row["condition"] == worked["condition"])
        for row in choices:
            x, y = row["mean_payload_bytes"] / png_bytes, row["loss"] * 100
            axis.vlines(x, *(100 * np.asarray(row["loss_ci"])), color="#1e597f", alpha=0.7)
            axis.scatter(x, y, color="#1e597f", marker="s",
                         label=f"JPEG {preview_quality} + PNG fetch" if row is choices[0] else None)
            axis.annotate(str(row["shortlist"]), (x, y), xytext=(4, -11), textcoords="offset points", fontsize=8)
        axis.scatter(1, 0, marker="D", color="#24352c", label="PNG for all")
        axis.axhline(5, color="0.5", linestyle="--")
        axis.axhline(0, color="0.8", linewidth=0.8)
        axis.set(xscale="log", xlabel="Payload fraction of PNG for all",
                 title="Pooled kNN" if method == "knn" else "Class-normalized kNN")
        axis.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("Recall@50 loss (percentage points)")
    fig.suptitle("GZD-8 external pool · Exploratory preview policies", fontsize=13)
    fig.savefig(out / "external_rate_policy.png", dpi=145)
    plt.close(fig)


def prepare_inputs(args):
    report, prior, old_pixels, fitted, _ = upstream(args.transfer)
    index = read_json(args.rates)
    if index != verify(args.rates.parent)["inputs"] or index["prior_transfer"] != digest(args.transfer):
        raise ValueError("Rate index is unrelated to the declared external results")
    protocol = read_json(args.external)
    verify(args.external.parent)
    design = index["design"]
    baseline = read_json(args.baseline)
    if (any(fingerprint({k: value for k, value in item.items() if k != "study_id"}) != item["study_id"]
            for item in (protocol, baseline))
        or protocol["study_id"] != report["study_id"] or protocol["study_id"] != design["external_study_id"]
        or protocol["baseline_study_id"] != baseline["study_id"] or report["baseline_study_id"] != baseline["study_id"]):
        raise ValueError("The rate, transfer and original experiment receipts disagree")
    root = args.rates.resolve().parents[2]
    pixels, _ = find_stage(root, "pixels", index["rate_pixels"])
    additional = {int(seed): find_stage(root, "score", sha) for seed, sha in index["scores"].items()}
    if set(additional) != set(prior) or any(
        (receipt["inputs"]["seed"], receipt["inputs"]["rate_pixels"], receipt["inputs"]["calibration"])
        != (seed, index["rate_pixels"], prior[seed][1]["inputs"]["calibration"])
        for seed, (_, receipt) in additional.items()
    ):
        raise ValueError("Additional score receipts differ from the frozen seed, calibration or rate")
    return protocol, baseline, report, design, prior, additional, fitted, old_pixels, pixels


def analyze(args, out, data):
    protocol, baseline, report, design, old, new, fitted, old_pixels, pixels = data
    custody = args.external.with_name("custody.parquet")
    if digest(custody) != protocol["custody_sha256"]:
        raise ValueError("External custody changed")
    labels = {row["object_id"]: row["class_id"] for row in read_table(custody, ("object_id",))}
    ids = sorted(labels)
    y = np.array([labels[key] for key in ids])
    hidden = y < 2
    m, n, k = int(hidden.sum()), len(ids), design["review_budget"]
    fetch_counts = sorted(set(design["shortlist_sizes"]))
    if ((n, m, k) != (protocol["n"], protocol["withheld"], protocol["review_budget"]) or not fetch_counts
        or not k <= min(fetch_counts) <= max(fetch_counts) <= n):
        raise ValueError("Invalid frozen pool or shortlist budget")
    conditions = ("original", *design["preview_rates"])
    bytes_by_cell = {}
    before = read_table(old_pixels / "payloads.parquet", ("object_id",))
    if {row["object_id"] for row in before} != set(ids):
        raise ValueError("Prior payload coverage differs from the frozen population")
    for row in before:
        bytes_by_cell[row["object_id"], "original"] = row["png_bytes"]
        bytes_by_cell[row["object_id"], "jpeg_strong"] = row["jpeg_bytes"]
    for row in read_table(pixels / "payloads.parquet", ("object_id", "condition")):
        key = (row["object_id"], row["condition"])
        if key in bytes_by_cell:
            raise ValueError("Duplicate payload accounting")
        bytes_by_cell[key] = row["payload_bytes"]
    expected_keys = {(key, name) for key in ids for name in conditions}
    if set(bytes_by_cell) != expected_keys or min(bytes_by_cell.values()) < 1:
        raise ValueError("Payload accounting differs from the complete score matrix")
    sizes = {name: np.array([bytes_by_cell[key, name] for key in ids], dtype=np.int64) for name in conditions}
    png_bytes = int(sizes["original"].sum())
    prior_rows = {(row["seed"], row["method"], row["condition"]): row for row in report["rows"]}
    repeats = resample_counts(y, design["bootstrap_draws"], design["bootstrap_seed"])
    rng = np.random.default_rng(design["random_fetch_seed"])
    permutations = np.stack([rng.permutation(n) for _ in range(design["random_fetch_draws"])])
    cumulative = np.cumsum(sizes["original"][permutations], axis=1)
    chance = random_reference(n, m, k)
    singles, policies, sampled, sampled_policies = [], [], {}, {}

    for seed in sorted(old):
        rows = [row for directory in (old[seed][0], new[seed][0])
                for row in read_table(directory / "scores.parquet", ("object_id", "condition"))]
        by_cell = {(row["object_id"], row["condition"]): row for row in rows}
        if len(by_cell) != len(rows) or set(by_cell) != expected_keys:
            raise ValueError(f"Score coverage or uniqueness failed for seed {seed}")
        alarm = {
            "knn": baseline["thresholds"][str(seed)]["knn"]["threshold"],
            "class_normalized_knn": read_json(fitted[seed] / "calibration.json")["threshold"]["threshold"],
        }
        for method in METHODS:
            orders = {}
            for condition in conditions:
                scores = [by_cell[key, condition][method] for key in ids]
                order = rank(scores, ids)
                orders[condition] = order
                hits = int(hidden[order[:k]].sum())
                published = prior_rows.get((seed, method, condition))
                if published and (hits != published["withheld_hits"] or [ids[i] for i in order[:k]] != published["top_k_ids"]):
                    raise ValueError(f"Existing external queue changed for seed {seed} and condition {condition}")
                sampled[seed, method, condition] = occurrence_hits(order, repeats, hidden, k) / m
                singles.append({"seed": seed, "method": method, "condition": condition,
                                "quality": baseline["recipes"][condition].get("quality"),
                                "withheld_hits": hits, "disturbed_hits": int(np.count_nonzero(y[order[:k]] == 0)),
                                "recall": hits / m, "payload_bytes": int(sizes[condition].sum()),
                                "familiar_alarm_rate": float((np.asarray(scores)[~hidden] > alarm[method]).mean())})
            for condition in design["preview_rates"]:
                for shortlist in fetch_counts:
                    preview, original = orders[condition], orders["original"]
                    to_fetch = preview[:shortlist]
                    fetch_budget = int(sizes["original"][to_fetch].sum())
                    order = refetch_order(original, preview, shortlist, k)
                    hits = int(hidden[order].sum())
                    sampled_policies[seed, method, condition, shortlist] = (
                        bootstrap_refetch(original, preview, repeats, hidden, shortlist, k) / m
                    )
                    random_selected = budget_prefixes(permutations, cumulative, fetch_budget)
                    random_hits = occurrence_hits(original, random_selected, hidden, k)
                    policies.append({
                        "seed": seed, "method": method, "condition": condition, "shortlist": shortlist,
                        "withheld_hits": hits, "recall": hits / m, "shortlist_withheld": int(hidden[to_fetch].sum()),
                        "payload_bytes": int(sizes[condition].sum()) + fetch_budget, "fetch_png_bytes": fetch_budget,
                        "random_fetch_mean_hits": float(np.mean(random_hits)),
                        "random_fetch_mean_candidates": float(np.mean(random_selected.sum(axis=1))),
                        "random_fetch_under_budget_k_shortfall_draws": int(np.count_nonzero(random_selected.sum(axis=1) < k)),
                    })

    single_summary, policy_summary = [], []
    for method in METHODS:
        ref = [row["recall"] for row in singles if row["method"] == method and row["condition"] == "original"]
        for condition in conditions:
            rows = [row for row in singles if row["method"] == method and row["condition"] == condition]
            draws = np.mean([sampled[s, method, "original"] - sampled[s, method, condition] for s in sorted(old)], axis=0)
            observed = [row["recall"] for row in rows]
            single_summary.append({"method": method, "condition": condition, "quality": rows[0]["quality"],
                                   "mean_recall": float(np.mean(observed)), "mean_payload_bytes": rows[0]["payload_bytes"],
                                   "seed_hits": [row["withheld_hits"] for row in rows],
                                   "mean_familiar_alarm_rate": float(np.mean([row["familiar_alarm_rate"] for row in rows])),
                                   **loss_summary(ref, observed, draws)})
            if condition == "original":
                continue
            for shortlist in fetch_counts:
                rows = [row for row in policies if (row["method"], row["condition"], row["shortlist"]) ==
                        (method, condition, shortlist)]
                resampled = [sampled_policies[s, method, condition, shortlist] for s in sorted(old)]
                delta = np.mean([sampled[s, method, "original"] - values
                                 for s, values in zip(sorted(old), resampled, strict=True)], axis=0)
                delta_preview = np.mean([values - sampled[s, method, condition]
                                         for s, values in zip(sorted(old), resampled, strict=True)], axis=0)
                observed = [row["recall"] for row in rows]
                policy_summary.append({
                    "method": method, "condition": condition, "shortlist": shortlist,
                    "mean_recall": float(np.mean(observed)), "mean_payload_bytes": float(np.mean([r["payload_bytes"] for r in rows])),
                    "seed_hits": [row["withheld_hits"] for row in rows],
                    "shortlist_withheld": [row["shortlist_withheld"] for row in rows],
                    "mean_random_fetch_recall": float(np.mean([row["random_fetch_mean_hits"] / m for row in rows])),
                    "gain_vs_preview": float(np.mean(observed) - next(s["mean_recall"] for s in single_summary
                                             if s["method"] == method and s["condition"] == condition)),
                    "gain_vs_preview_ci": np.quantile(delta_preview, (0.025, 0.975)).tolist(),
                    **loss_summary(ref, observed, delta),
                })
    save_json(out / "preview_policy.json", {
        "designation": "exploratory saved-score replay and payload accounting",
        "study_id": protocol["study_id"], "design": design, "seeds": sorted(old),
        "n": n, "withheld": m, "budget": k, "chance": chance, "png_all_bytes": png_bytes,
        "single_rate": single_summary, "preview_then_png": policy_summary,
    })
    write_table(out / "rates_by_seed.parquet", singles, ("seed", "method", "condition"))
    write_table(out / "policies_by_seed.parquet", policies, ("seed", "method", "condition", "shortlist"))
    plot_rates(out, single_summary, policy_summary, design["worked_policy"], png_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "external", "transfer", "rates", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    data = prepare_inputs(args)
    inputs = {"external_protocol": digest(args.external), "rate_index": digest(args.rates),
              "external_report": digest(args.transfer), "baseline_protocol": digest(args.baseline),
              "script_sha256": hash_script(Path(__file__).name)}
    print("Rebuilding rate and lossless-fetch queues with paired intervals and equal-byte random controls", flush=True)
    out = Store(args.output, "exploratory external preview policy evaluation").run(
        "assessment", inputs, lambda path: analyze(args, path, data),
    )
    print(out / "preview_policy.json")


if __name__ == "__main__":
    main()
