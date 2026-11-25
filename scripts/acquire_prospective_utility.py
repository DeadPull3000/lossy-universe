"""Acquire and freeze the prospectively locked GZD-5 cohort."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
from shutil import copyfile
import sqlite3

from filelock import FileLock

from acquire_volunteer_pool import examine, qualified_rows, verify_plan, write_freeze
from lossy_universe.artifacts import digest, fingerprint, read_json, read_table, verify
from package_course_handoff import stage_files
from plan_gzd8_replication import journal_decisions
from plan_prospective_utility import historical_exclusions
from plan_volunteer_holdout import quotas
from volunteer_image_rules import IMAGE_RULES
from evaluate_volunteer_transfer import hash_script


def reuse_qualification(database, cache, amendment, allowed):
    database = database.resolve()
    if digest(database) != amendment["qualification_db_sha256"]:
        raise ValueError("Prior qualification database differs from the documented amendment")
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as earlier:
        decisions = {key: json.loads(raw) for key, raw in earlier.execute("SELECT id,result FROM images")}
    if len(decisions) != amendment["attempted"] or not decisions.keys() <= allowed:
        raise ValueError("Prior terminal decisions do not match the amended sample plan")
    for item in decisions.values():
        if item.get("source_file"):
            path = (database.parent / item["source_file"]).resolve()
            if not path.is_relative_to(database.parent / "cache") or digest(path) != item["source_sha256"]:
                raise ValueError("A cutout reused from the prior qualification run changed")
            copyfile(path, cache / path.name)
    return decisions


def acquisition(args):
    output = args.output.resolve()
    plan, groups, _, locked = verify_plan(args.plan)
    targets = locked.copy()
    design = plan["inputs"]["design"]
    amendment = plan["inputs"].get("image_only_amendment")
    replication = plan["inputs"].get("prior_exclusion_journal_sha256")
    if bool(amendment) != bool(args.reuse_qualification):
        raise ValueError("The earlier qualification database is required for the registered amendment")
    if bool(replication) != bool(args.exclude_qualification):
        raise ValueError("The declared earlier journal is required for replication exclusions")
    if verify(args.plan.parent)["outputs"].get(args.plan.name) != digest(args.plan):
        raise ValueError("The acquisition choice must be a committed prospective plan")
    baseline = stage_files(args.study.resolve(), "freeze", ("protocol.json",))["protocol.json"]
    old_digest = digest(args.cohort / "run_manifest.json")
    if plan["inputs"]["previous_cohort"] != old_digest or plan["inputs"]["baseline"] != digest(baseline):
        raise ValueError("Prospective plan and exclusion sources differ")
    historic = historical_exclusions(args.cohort)
    known_pixels = {row["pixel_sha256"] for row in historic if row["pixel_sha256"]}
    known_sources = {row["source_sha256"] for row in historic if row["source_sha256"]}
    if replication:
        prior = journal_decisions(args.exclude_qualification, replication)
        known_pixels.update(row["pixel_sha256"] for row in prior.values() if row.get("pixel_sha256"))
        known_sources.update(row["source_sha256"] for row in prior.values() if row.get("source_sha256"))
    audit_images = stage_files(args.study.resolve(), "audit", ("images.parquet",))["images.parquet"]
    known_pixels.update(row["pixel_sha256"] for row in read_table(audit_images, ("sample_id",)))
    cache = output / "cache"
    cache.mkdir(exist_ok=True, parents=True)
    inputs = {"baseline_study_id": read_json(baseline)["study_id"], "plan_id": plan["plan_id"],
              "plan_sha256": digest(args.plan), "previous_cohort": old_digest, "image_rules": IMAGE_RULES,
              "image_rules_sha256": digest(Path(__file__).with_name("volunteer_image_rules.py")),
              "scripts": {name: hash_script(name) for name in (Path(__file__).name, "acquire_volunteer_pool.py",
                                                               "pilot_volunteer_cutouts.py")}}
    run_key = fingerprint(inputs)
    attempted = 0
    blocked = set()
    with (
        FileLock(output / "acquire.lock", timeout=0),
        closing(sqlite3.connect(output / "progress.sqlite")) as db,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        db.execute("CREATE TABLE IF NOT EXISTS run (id TEXT PRIMARY KEY)")
        db.execute("CREATE TABLE IF NOT EXISTS images (id TEXT PRIMARY KEY, result TEXT NOT NULL)")
        existing = db.execute("SELECT id FROM run").fetchall()
        if existing and existing != [(run_key,)]:
            raise ValueError("Acquisition cannot resume with different prospective inputs")
        db.execute("INSERT OR IGNORE INTO run VALUES (?)", (run_key,))
        allowed = {row["catalog_id"] for group in groups.values() for row in group}
        if not existing and amendment:
            imported = reuse_qualification(args.reuse_qualification, cache, amendment, allowed)
            db.executemany("INSERT INTO images VALUES (?,?)", [(key, json.dumps(value)) for key, value in imported.items()])
        db.commit()
        decisions = {key: json.loads(value) for key, value in db.execute("SELECT id, result FROM images")}
        if not decisions.keys() <= allowed:
            raise ValueError("Acquisition ledger has IDs outside the locked order")
        print(f"Starting from {len(decisions)} terminal image decisions", flush=True)
        while attempted < args.max_attempts:
            qualified = qualified_rows(groups, decisions, known_pixels)
            remaining = {label: [row for row in group if row["catalog_id"] not in decisions]
                         for label, group in groups.items()}
            if amendment or replication:
                capacity = {label: min(len(qualified[label]) + len(remaining[label]),
                                       int(len(group) * design["maximum_initial_fraction_of_available"]))
                            for label, group in groups.items()}
                if any(capacity[label] < design["minimum_familiar_per_class"] for label in range(2, 10)):
                    raise ValueError("Image qualification cannot preserve the minimum familiar stratum coverage")
                updated = quotas(locked, capacity)
                if updated != targets:
                    print(f"Reassigned familiar quotas after image exclusions: {updated}", flush=True)
                    targets = updated
            needs = {label: count - len(qualified[label]) for label, count in targets.items()}
            if max(needs.values()) <= 0:
                break
            jobs = []
            limit = min(args.workers, args.max_attempts - attempted)
            scan_order = sorted(needs, key=lambda label: (len(groups[label]), label)) if replication else sorted(needs)
            for label in scan_order:
                pending = remaining[label]
                if needs[label] > len(pending):
                    raise ValueError(f"Image qualification exhausted class {label} under the fixed mixture")
                if needs[label] > 0 and label not in blocked:
                    jobs.extend(pending[:min(needs[label], limit - len(jobs))])
            if not jobs:
                break
            attempted += len(jobs)
            for row, result in zip(jobs, pool.map(lambda r: examine(r, cache), jobs), strict=True):
                if result["status"] == "pending":
                    blocked.add(row["class_id"])
                    print(f"Temporary request failure for {row['catalog_id']}: {result['reason']}", flush=True)
                    continue
                if result.get("source_sha256") in known_sources:
                    result |= {"status": "rejected", "reason": "previous_source_digest"}
                decisions[row["catalog_id"]] = result
                db.execute("INSERT INTO images VALUES (?,?)", (row["catalog_id"], json.dumps(result)))
            db.commit()
            if attempted % 50 < len(jobs):
                print(f"Checked {len(decisions)} candidates so far", flush=True)
        qualified = qualified_rows(groups, decisions, known_pixels)
        if any(len(qualified[label]) < count for label, count in targets.items()):
            print(f"Acquisition paused with deficits { {i: targets[i] - len(qualified[i]) for i in targets} }",
                  flush=True)
            return 75
        selected = [row for label in sorted(targets) for row in qualified[label][:targets[label]]]
        out = write_freeze(output, plan, inputs, selected, decisions, targets)
    print(out / "external_protocol.json")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "plan", "cohort", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reuse-qualification", type=Path)
    parser.add_argument("--exclude-qualification", type=Path)
    parser.add_argument("--max-attempts", type=int, default=800)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or args.max_attempts < 1:
        parser.error("Use 1 to 8 workers and a positive attempt count")
    return acquisition(args)


if __name__ == "__main__":
    raise SystemExit(main())
