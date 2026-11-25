"""Independently recount the final utility decision and replay recorded transport traces."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from lossy_universe.artifacts import digest, read_json, read_table, verify
from trace_preview_transport import replay_trace


def verify_decision(root):
    plan = read_json(root / "plan/pool_plan.json")
    cohort = read_json(root / "cohort/external_protocol.json")
    verdict_path = root / "prospective/prospective_utility.json"
    verdict = read_json(verdict_path)
    design = plan["inputs"]["design"]
    if (verdict["design"] != design or verdict["study_id"] != cohort["study_id"]
        or verdict["locked_mixture"] != cohort["class_counts"] or cohort["n"] != plan["target_total"]):
        raise ValueError("Verdict does not use the locked mixture, design and study")
    labels = {row["object_id"]: row["class_id"] for row in
              read_table(root / "cohort/custody.parquet", ("object_id",))}
    if Counter(map(str, labels.values())) != cohort["class_counts"]:
        raise ValueError("Packaged custody does not match the declared cohort counts")
    ids = sorted(labels)
    classes = np.array([labels[key] for key in ids])
    positions = {key: i for i, key in enumerate(ids)}
    k, primary = design["review_budget"], design["primary_detector"]
    saved = {(r["seed"], r["method"]): r for r in verdict["queue_metrics"]}
    scores = read_table(root / "prospective/query_scores.parquet", ("seed", "object_id"))
    ranks = read_table(root / "prospective/review_ranks.parquet", ("seed", "method", "rank"))
    rng = np.random.default_rng(design["bootstrap_seed"])
    counts = np.zeros((design["bootstrap_draws"], len(ids)), dtype=np.int32)
    for label, count in sorted(Counter(classes).items()):
        counts[:, classes == label] = rng.multinomial(count, [1 / count] * count, size=len(counts))
    slots = np.arange(1, k + 1)

    def bootstrap_hits(order):
        indexed = np.array([positions[key] for key in order])
        cumulative = np.cumsum(counts[:, indexed], axis=1)
        picked = np.array([np.searchsorted(row, slots) for row in cumulative])
        return (classes[indexed[picked]] < 2).sum(axis=1)

    replay, per_seed_hits = {}, []
    for seed, method in saved:
        this = {r["object_id"]: r[method] for r in scores if r["seed"] == seed}
        if this.keys() != labels.keys() or not np.isfinite(list(this.values())).all():
            raise ValueError("Packaged score identities or values are invalid")
        order = sorted(ids, key=lambda key: (-this[key], key))
        archived = sorted((r for r in ranks if (r["seed"], r["method"]) == (seed, method)), key=lambda row: row["rank"])
        selected = Counter(labels[key] for key in order[:k])
        observed = saved[seed, method]
        if ([r["object_id"] for r in archived] != order or [r["rank"] for r in archived] != list(range(1, len(ids) + 1))
            or (observed["disturbed_hits"], observed["merging_hits"], observed["hits"])
            != (selected[0], selected[1], selected[0] + selected[1])):
            raise ValueError("Score order or hit counts do not reproduce")
        if method == primary:
            per_seed_hits.append(observed["hits"])
        if method in (primary, "shape_knn"):
            replay[seed, method] = bootstrap_hits(order)
    gains = np.mean([replay[seed, primary] - replay[seed, "shape_knn"] for seed in sorted({s for s, _ in replay})], axis=0)
    archived_gains = read_table(root / "prospective/paired_gains.parquet", ("draw",))
    if not np.array_equal(gains, [r["mean_gain_hits"] for r in sorted(archived_gains, key=lambda row: row["draw"])]):
        raise ValueError("Paired gain draws did not reproduce from the ranked occurrences")
    lower = float(np.quantile(gains, design["one_sided_alpha"]))
    passing = sum(hits >= design["minimum_hits_per_queue"] for hits in per_seed_hits)
    gate = verdict["utility_gate"]
    if (lower, passing, passing >= design["minimum_passing_seeds"] and lower > 0) != (
        gate["one_sided_lower_hit_gain_vs_shape"], gate["seeds_reaching_floor"], gate["pass"]
    ):
        raise ValueError("Prospective utility verdict does not reproduce")
    controls = read_table(root / "prospective/png_controls.parquet", ("object_id",))
    if {row["object_id"] for row in controls} != set(ids) or any(row["png_bytes"] <= 0 for row in controls):
        raise ValueError("PNG control coverage changed")
    qualification = read_table(root / "prospective/qualification_decisions.parquet", ("catalog_id",))
    if (len(qualification) != verdict["image_qualification"]["recorded_terminal_decisions"]
        or Counter(row["status"] for row in qualification) != verdict["image_qualification"]["status_counts"]
        or Counter(str(row["class_id"]) for row in qualification if row["selected"]) != cohort["class_counts"]):
        raise ValueError("Terminal image dispositions do not reproduce")
    if gate["pass"]:
        policy = read_json(root / "policy/prospective_policy.json")
        compressed = read_table(root / "policy/jpeg_scores.parquet", ("seed", "object_id"))
        if (policy["quality"] != design["policy_quality"]
            or set(row["seed"] for row in compressed) != {row["seed"] for row in policy["queue_metrics"]}):
            raise ValueError("Unexpected JPEG comparison or scoring partition coverage")
        reference_payload = None
        paired_losses = []
        for row in policy["queue_metrics"]:
            seed = row["seed"]
            values = {r["object_id"]: r for r in compressed if r["seed"] == seed}
            if values.keys() != labels.keys():
                raise ValueError("JPEG scores use different object identities")
            order = sorted(ids, key=lambda key: (-values[key]["msp"], key))
            jpg_hits = sum(labels[key] < 2 for key in order[:k])
            rgb_hits = saved[seed, primary]["hits"]
            if (row["jpeg_queue_ids"], row["jpeg_hits"], row["original_hits"], row["loss_hits"]) != (
                order[:k], jpg_hits, rgb_hits, rgb_hits - jpg_hits
            ):
                raise ValueError("The JPEG 95 queue or hit count does not reproduce")
            payload = [(values[key]["jpeg_bytes"], values[key]["jpeg_sha256"]) for key in ids]
            if reference_payload is None:
                reference_payload = payload
            if payload != reference_payload:
                raise ValueError("JPEG payload digests vary with the model seed")
            paired_losses.append(replay[seed, primary] - bootstrap_hits(order))
        reach = sum(row["jpeg_hits"] >= design["minimum_hits_per_queue"] for row in policy["queue_metrics"])
        upper = float(np.quantile(np.mean(paired_losses, axis=0), 1 - design["one_sided_alpha"]))
        jpeg_bytes = sum(n for n, _ in reference_payload)
        png_bytes = sum(row["png_bytes"] for row in controls)
        mean_loss = float(np.mean([row["loss_hits"] for row in policy["queue_metrics"]]))
        if (policy["png_bytes"], policy["jpeg_bytes"], policy["jpeg_payload_fraction_of_png"],
            policy["one_sided_upper_mean_loss_hits"], policy["seeds_reaching_floor"], policy["mean_loss_hits"],
            policy["passes_policy_gate"]) != (
            png_bytes, jpeg_bytes, jpeg_bytes / png_bytes, upper, reach, mean_loss,
            upper <= design["maximum_mean_loss_hits"] and reach >= design["minimum_passing_seeds"]
        ):
            raise ValueError("JPEG 95 payload, upper bound or policy decision does not reproduce")
    return len(saved), len(gains), gate["pass"]


def verify_transport(path):
    report = read_json(path)
    traces = report["passes"] + report["warmups"]
    for row in traces:
        direct = row["policy"] == "jpeg_95"
        recipe = "jpeg_mild" if direct else "jpeg_medium"
        replay_trace(row, report["sample_ids"], recipe, 0 if direct else report["refetch_count"], report["queue_budget"])
    for mode, summary in report["summary"].items():
        arms = [{r["pair"]: r["whole_ns"] / 1e9 for r in report["passes"] if r["mode"] == mode and r["policy"] == policy}
                for policy in ("jpeg_95", "jpeg_55_then_png")]
        left, right = arms
        if sorted(left) != list(range(1, 9)) or left.keys() != right.keys():
            raise ValueError("Incomplete timing pairs")
        deltas = [left[i] - right[i] for i in sorted(left)]
        if deltas != summary["jpeg95_minus_refetch_paired_s"] or median(deltas) != summary["median_paired_s"]:
            raise ValueError("Paired timing summaries do not reproduce")
    return len(traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("evidence/completion"))
    args = parser.parse_args()
    for name in ("search", "transport", "plan", "cohort", "prospective", "policy"):
        verify(args.evidence / name)
    root = args.evidence
    scores, draws, gate = verify_decision(root)
    policy = read_json(root / "policy/prospective_policy.json")
    if (policy["original_gate_passed"] != gate
        or (gate and policy["status"] != "evaluated")
        or (not gate and (policy["status"] != "closed_by_preregistered_stop" or policy["compressed_partitions_scored"] != 0))):
        raise ValueError("The JPEG policy branch disagrees with the locked decision")
    traces = verify_transport(root / "transport/transport_traces.json")
    search = read_json(root / "search/exact_search_assessment.json")
    total = sum(row["objects"] for row in search["partitions"])
    if len(search["partitions"]) != 15 or total != 36855 or not all(
        row["neighbour_ids_ranks_alarms_exact"] and row["max_absolute_distance_error"] <= 1e-12
        for row in search["partitions"]
    ):
        raise ValueError("Frozen search coverage or parity differs")
    print(f"Recounted {scores} prospective queues and {draws} paired draws; utility {'passed' if gate else 'missed'}.")
    print(f"Replayed {traces} online timing traces; checked exact-search receipts covering {total} frozen rows.")
    print(f"Prospective verdict SHA-256 {digest(root / 'prospective/prospective_utility.json')}")


if __name__ == "__main__":
    main()
