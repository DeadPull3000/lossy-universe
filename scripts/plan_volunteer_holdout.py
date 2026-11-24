"""Plan a separate volunteer-labelled pool before full image qualification."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from lossy_universe.artifacts import digest, fingerprint, read_json, read_table, save_json, write_table
from lossy_universe.data import CLASS_NAMES, FAMILIAR, WITHHELD
from lossy_universe.evaluation import random_reference


SELECTION_SEED = 1206
BUDGET = 50


def quotas(target, capacity):
    counts = {label: min(size, capacity[label]) for label, size in target.items()}
    if any(counts[label] != target[label] for label in WITHHELD):
        raise ValueError("The reserved capacity cannot support both withheld strata")
    missing = sum(target[label] - counts[label] for label in FAMILIAR)
    if sum(capacity[label] - counts[label] for label in FAMILIAR) < missing:
        raise ValueError("The reserved capacity cannot support the familiar pool size")
    for _ in range(missing):
        choices = (label for label in FAMILIAR if counts[label] < capacity[label])
        chosen = min(choices, key=lambda label: (Fraction(counts[label], target[label]), label))
        counts[chosen] += 1
    return counts


def plan(audit_path, pilot_path):
    audit, pilot = read_json(audit_path), read_json(pilot_path)
    metadata = audit_path.with_name("candidate_metadata.parquet")
    metadata_sha256 = digest(metadata)
    if (audit["catalog"]["zenodo_record"] != "8360385" or audit["study_id"] != pilot["study_id"]
        or audit["catalog"] != pilot["catalog"]
        or metadata_sha256 != audit["candidate_metadata_sha256"] or metadata_sha256 != pilot["candidate_metadata_sha256"]):
        raise ValueError("Use one verified GZD-8 audit and its associated cutout pilot")
    records = read_table(metadata, ("catalog_id",))
    exclusions = set(pilot["confirmation_exclusions"])
    if exclusions != {row["catalog_id"] for row in pilot["cutouts"]} or not exclusions <= {
        row["catalog_id"] for row in records
    }:
        raise ValueError("Pilot exclusion set does not match the inspected catalogue identities")
    target = {row["class_id"]: row["original_pool_target"] for row in audit["counts"]}
    if set(target) != set(FAMILIAR) | set(WITHHELD) or any(value < 1 for value in target.values()):
        raise ValueError("The source pool must contain all ten classes")
    available = Counter(row["class_id"] for row in records if row["catalog_id"] not in exclusions)
    capacity = {label: 9 * available[label] // 10 for label in target}
    selected = quotas(target, capacity)
    candidates = []
    for label in sorted(target):
        group = [row for row in records if row["class_id"] == label and row["catalog_id"] not in exclusions]
        group.sort(key=lambda row: sha256(f'{SELECTION_SEED}:{row["catalog_id"]}'.encode()).digest())
        candidates.extend({
            **row, "order_within_class": position, "first_pass": position <= selected[label],
        } for position, row in enumerate(group, start=1))
    n, m = sum(selected.values()), sum(selected[label] for label in WITHHELD)
    inputs = {
        "study_id": audit["study_id"], "catalog": audit["catalog"],
        "audit_sha256": digest(audit_path), "cutout_pilot_sha256": digest(pilot_path),
        "metadata_sha256": metadata_sha256, "selection_seed": SELECTION_SEED,
        "script_sha256": sha256(Path(__file__).read_text(encoding="utf-8").encode("utf-8")).hexdigest(),
        "max_fraction_initially_allocated_per_class": 0.9, "review_budget": BUDGET,
    }
    return {
        "plan_id": fingerprint(inputs), "inputs": inputs,
        "designation": "provisional external acquisition plan before image qualification",
        "cost_scope": "metadata only", "candidates": n, "withheld": m, "chance": random_reference(n, m, BUDGET),
        "excluded_cutout_pilot_ids": sorted(exclusions),
        "strata": [{
            "class_id": label, "class_name": CLASS_NAMES[label], "available_after_pilot": available[label],
            "original_pool_count": target[label], "planned_count": selected[label],
            "ordered_reserves": available[label] - selected[label],
        } for label in sorted(target)],
    }, candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result, candidates = plan(args.audit, args.pilot)
    args.output.mkdir(parents=True, exist_ok=True)
    ordering = args.output / "acquisition_order.parquet"
    write_table(ordering, candidates, ("catalog_id",))
    result["acquisition_order_sha256"] = digest(ordering)
    path = args.output / "pool_plan.json"
    save_json(path, result)
    print(path.resolve())


if __name__ == "__main__":
    main()
