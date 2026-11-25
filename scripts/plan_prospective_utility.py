"""Lock a fresh GZD-5 acquisition order and original-image decision before scoring."""

import argparse
from collections import Counter
from contextlib import closing
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import yaml

from lossy_universe.artifacts import Store, digest, fingerprint, read_json, read_table, save_json, verify, write_table
from lossy_universe.data import CLASS_NAMES, FAMILIAR, WITHHELD, _position_pairs

from audit_volunteer_pool import audit
from evaluate_volunteer_transfer import hash_script
from package_course_handoff import stage_files
from plan_volunteer_holdout import quotas


def historical_exclusions(old_cohort):
    receipt = verify(old_cohort)
    provenance = read_json(old_cohort / "cohort_provenance.json")
    if provenance["cohort_ledger_sha256"] != receipt["outputs"]["cohort_ledger.parquet"]:
        raise ValueError("Invalid earlier cohort ledger")
    rows = read_table(old_cohort / "cohort_ledger.parquet", ("catalog_id",))
    return [row for row in rows if row["decision_recorded"] or row["pilot_excluded"] or row["frozen"]]


def fresh_candidates(rows, past):
    old = [{"sample_id": f'old:{r["catalog_id"]}', "ra": r["ra"], "dec": r["dec"]} for r in past]
    old.append({"sample_id": "old:documented-endpoint-probe", "ra": 190.1086, "dec": 1.2005})
    new = [{"sample_id": f'new:{r["catalog_id"]}', "ra": r["ra"], "dec": r["dec"]} for r in rows]
    excluded = {key[4:] for pair in _position_pairs(new + old) for key in pair if key.startswith("new:")}
    return [row for row in rows if row["catalog_id"] not in excluded], sorted(excluded)


def plan_rows(eligible, historic, design):
    possible = Counter(row["class_id"] for row in eligible)
    desired = {label: Fraction(design["familiar_total"] * historic[label],
                               sum(historic[i] for i in FAMILIAR)) for label in FAMILIAR}
    target = {label: int(count) for label, count in desired.items()}
    remainder = design["familiar_total"] - sum(target.values())
    for label in sorted(FAMILIAR, key=lambda i: (target[i] - desired[i], i))[:remainder]:
        target[label] += 1
    target.update({label: design["withheld_per_class"] for label in WITHHELD})
    capacity = {label: int(possible[label] * design["maximum_initial_fraction_of_available"]) for label in target}
    locked = quotas(target, capacity)
    if min(locked.values()) < 1:
        raise ValueError("The prospective mixture must cover all familiar morphologies")
    ordered, strata = [], []
    for label in sorted(locked):
        rows = sorted((row for row in eligible if row["class_id"] == label),
                      key=lambda row: sha256(f'{design["selection_seed"]}:{row["catalog_id"]}'.encode()).digest())
        ordered.extend(row | {"order_within_class": i, "first_pass": i <= locked[label]}
                       for i, row in enumerate(rows, 1))
        strata.append({"class_id": label, "class_name": CLASS_NAMES[label], "available": len(rows),
                       "original_pool_count": target[label], "planned_count": locked[label]})
    return ordered, strata


def prior_attempt(plan_path, database):
    if verify(plan_path.parent)["outputs"].get(plan_path.name) != digest(plan_path):
        raise ValueError("The earlier attempt must use a committed plan")
    earlier = read_json(plan_path)
    rows = read_table(plan_path.with_name("acquisition_order.parquet"), ("catalog_id",))
    classes = {row["catalog_id"]: row["class_id"] for row in rows}
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        decisions = {key: json.loads(raw) for key, raw in db.execute("SELECT id,result FROM images")}
    if not decisions or not decisions.keys() <= classes.keys():
        raise ValueError("The earlier decisions do not match the original candidate order")
    classifications = Counter((classes[key], row["status"]) for key, row in decisions.items())
    return {"initial_plan_sha256": digest(plan_path), "qualification_db_sha256": digest(database),
            "attempted": len(decisions), "by_class": [
                {"class_id": label, "qualified": classifications[label, "qualified"],
                 "rejected": classifications[label, "rejected"]} for label in sorted({classes[k] for k in decisions})
            ], "initial_target": earlier["target_total"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "catalog", "cohort", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--design", type=Path, default=Path("configs/extensions/r5-prospective-gzd5.yaml"))
    parser.add_argument("--image-only-amendment", type=Path, nargs=2, metavar=("OLD_PLAN", "QUALIFICATION_DB"))
    args = parser.parse_args()
    root = args.study.resolve()
    p = stage_files(root, "freeze", ("protocol.json", "pool.parquet"))
    baseline = read_json(p["protocol.json"])
    design = yaml.safe_load(args.design.read_text(encoding="utf-8"))
    if (baseline["study_id"] != design["baseline_study_id"] or design["review_budget"] != 50
        or baseline["recipes"][design["policy_condition"]]["quality"] != design["policy_quality"]):
        raise ValueError("The declared design does not match the frozen source or codec")
    audited, eligible = audit(root, args.catalog)
    past = historical_exclusions(args.cohort)
    if (audited["catalog"]["zenodo_record"] != design["catalog_record"]
        or read_json(args.cohort / "cohort_provenance.json")["baseline_study_id"] != baseline["study_id"]):
        raise ValueError("Expected the GZD-5 volunteers and the paired historical study")
    fresh, excluded = fresh_candidates(eligible, past)
    primary = f'p{baseline["config"]["primary_percentage"]:02d}'
    historic = Counter(row["class_id"] for row in read_table(p["pool.parquet"], ("pool", "object_id"))
                       if row["pool"] == primary)
    ordered, strata = plan_rows(fresh, historic, design)
    inputs = {"study_id": baseline["study_id"], "baseline": digest(p["protocol.json"]),
              "catalog": audited["catalog"], "previous_cohort": digest(args.cohort / "run_manifest.json"),
              "review_budget": design["review_budget"], "design": design,
              "scripts": {name: hash_script(name) for name in (
                  Path(__file__).name, "audit_volunteer_pool.py", "plan_volunteer_holdout.py",
              )}}
    if args.image_only_amendment:
        inputs["image_only_amendment"] = prior_attempt(*args.image_only_amendment)
    if bool(design.get("reallocate_familiar_on_exhaustion")) != bool(args.image_only_amendment):
        raise ValueError("Reallocation requires a documented image-only amendment")
    plan_id = fingerprint(inputs)

    def build(out):
        path = out / "acquisition_order.parquet"
        write_table(path, ordered, ("catalog_id",))
        save_json(out / "pool_plan.json", {
            "plan_id": plan_id, "inputs": inputs, "strata": strata,
            "acquisition_order_sha256": digest(path), "excluded_cutout_pilot_ids": [],
            "positionally_excluded_from_gzd5": excluded, "old_objects_screened": len(past) + 1,
            "catalogue_audit": audited, "target_total": sum(row["planned_count"] for row in strata),
            "rule": ("fixed within-class order; fill declared totals, shifting familiar quotas only when exhausted"
                     if args.image_only_amendment else
                     "first passing objects in fixed within-class order; fill each locked quota or stop"),
        })

    out = Store(args.output, "prospective original-image utility plan before acquisition").run("prospective-plan", inputs, build)
    print(out / "pool_plan.json")


if __name__ == "__main__":
    main()
