"""Acquire, checkpoint, qualify, and freeze an independent DR8 transfer pool."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from filelock import FileLock

from lossy_universe.artifacts import Store, digest, fingerprint, read_json, read_table, save_json, write_table
from lossy_universe.data import WITHHELD

from package_course_handoff import stage_files
from pilot_volunteer_cutouts import MAX_BYTES, cutout_url
from plan_volunteer_holdout import quotas
from volunteer_image_rules import IMAGE_RULES, qualifying_pixels


def examine(row, cache):
    url = cutout_url(row)
    key = sha256(url.encode()).hexdigest()
    path = cache / f"{key}.jpg"
    if path.exists():
        raw = path.read_bytes()
        pixels, info = qualifying_pixels(raw)
    else:
        for attempt in range(3):
            try:
                request = Request(url, headers={"User-Agent": "LossyUniverseResearch/1.0 (public DR8 preview study)"})
                with urlopen(request, timeout=18) as response:
                    raw = response.read(MAX_BYTES + 1)
                pixels, info = qualifying_pixels(raw)
                break
            except (OSError, ValueError) as error:
                if isinstance(error, HTTPError) and error.code == 404:
                    return {"status": "rejected", "reason": "dr8_not_found", "url": url}
                if attempt == 2:
                    return {"status": "pending", "reason": str(error), "url": url}
                sleep(2**attempt)
        sleep(0.25)
        pending = path.with_suffix(".partial")
        pending.write_bytes(raw)
        pending.replace(path)
    return {
        **info, "status": "qualified" if pixels is not None else "rejected", "url": url,
        "source_file": f"cache/{path.name}", "source_sha256": sha256(raw).hexdigest(),
        "pixel_sha256": sha256(pixels.tobytes()).hexdigest() if pixels is not None else None,
    }


def verify_plan(path):
    plan = read_json(path)
    ordering = path.with_name("acquisition_order.parquet")
    if plan["plan_id"] != fingerprint(plan["inputs"]) or plan["acquisition_order_sha256"] != digest(ordering):
        raise ValueError("Acquisition plan or order changed")
    rows = read_table(ordering, ("catalog_id",))
    if any(row["catalog_id"] in set(plan["excluded_cutout_pilot_ids"]) for row in rows):
        raise ValueError("An inspected pilot object entered the acquisition order")
    grouped = {stratum["class_id"]: [] for stratum in plan["strata"]}
    for row in sorted(rows, key=lambda item: (item["class_id"], item["order_within_class"])):
        grouped[row["class_id"]].append(row)
    original = {stratum["class_id"]: stratum["original_pool_count"] for stratum in plan["strata"]}
    planned = {stratum["class_id"]: stratum["planned_count"] for stratum in plan["strata"]}
    for label, group in grouped.items():
        if [row["order_within_class"] for row in group] != list(range(1, len(group) + 1)):
            raise ValueError(f"Acquisition order is not contiguous for class {label}")
        if sum(row["first_pass"] for row in group) != planned[label]:
            raise ValueError(f"First-pass membership does not match the plan for class {label}")
    return plan, grouped, original, planned


def qualified_rows(groups, decisions, original_hashes):
    hashes = Counter(value["pixel_sha256"] for value in decisions.values() if value["status"] == "qualified")
    return {label: [
        row for row in group if row["catalog_id"] in decisions and decisions[row["catalog_id"]]["status"] == "qualified"
        and (pixel := decisions[row["catalog_id"]]["pixel_sha256"]) not in original_hashes and hashes[pixel] == 1
    ] for label, group in groups.items()}


def write_freeze(output, plan, inputs, selected, decisions, targets):
    def build(directory):
        inference, custody = [], []
        for row in selected:
            result = decisions[row["catalog_id"]]
            if digest(output / result["source_file"]) != result["source_sha256"]:
                raise ValueError(f"Cached JPEG has changed for {row['catalog_id']}")
            object_id = fingerprint({"plan_id": plan["plan_id"], "catalog_id": row["catalog_id"]})
            inference.append({"object_id": object_id, **{key: result[key] for key in (
                "source_file", "source_sha256", "pixel_sha256", "historical_size_pass", "transform",
            )}})
            custody.append({"object_id": object_id, "catalog_id": row["catalog_id"], "class_id": row["class_id"]})
        inference.sort(key=lambda row: row["object_id"])
        custody.sort(key=lambda row: row["object_id"])
        write_table(directory / "inference.parquet", inference, ("object_id",))
        write_table(directory / "custody.parquet", custody, ("object_id",))
        metadata = {
            **inputs, "n": len(selected), "withheld": sum(targets[label] for label in WITHHELD),
            "review_budget": plan["inputs"]["review_budget"], "class_counts": {str(k): v for k, v in targets.items()},
            "historical_size_pass": sum(row["historical_size_pass"] for row in inference),
            "inference_sha256": digest(directory / "inference.parquet"),
            "custody_sha256": digest(directory / "custody.parquet"),
        }
        save_json(directory / "external_protocol.json", metadata | {"study_id": fingerprint(metadata)})

    return Store(output, "external DR8 transfer pool").run("freeze", inputs | {
        "selected_source_hashes": [decisions[row["catalog_id"]]["source_sha256"] for row in selected],
    }, build)


def acquire(args):
    output = args.output.resolve()
    root = args.study.resolve()
    plan, groups, original, targets = verify_plan(args.plan)
    frozen = stage_files(root, "freeze", ("protocol.json",))["protocol.json"]
    baseline = read_json(frozen)
    if (baseline["study_id"] != plan["inputs"]["study_id"]
        or baseline["audit"] != read_json(root / "index" / "audit.json")):
        raise ValueError("Plan and coordinate evidence differ from the frozen Galaxy10 study")
    images = stage_files(root, "audit", ("images.parquet",))["images.parquet"]
    original_hashes = {row["pixel_sha256"] for row in read_table(images, ("sample_id",))}
    cache = output / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    rules = Path(__file__).with_name("volunteer_image_rules.py")
    inputs = {"plan_id": plan["plan_id"], "baseline_study_id": baseline["study_id"], "image_rules": IMAGE_RULES,
              "image_rules_sha256": digest(rules), "acquisition_sha256": digest(__file__),
              "preview_code_sha256": digest(Path(__file__).with_name("pilot_volunteer_cutouts.py"))}
    attempted, blocked = 0, set()
    with FileLock(output / "acquire.lock", timeout=0), sqlite3.connect(output / "progress.sqlite") as db, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        db.execute("CREATE TABLE IF NOT EXISTS run (id TEXT PRIMARY KEY)")
        db.execute("CREATE TABLE IF NOT EXISTS images (id TEXT PRIMARY KEY, result TEXT NOT NULL)")
        run_key = fingerprint(inputs)
        recorded = db.execute("SELECT id FROM run").fetchall()
        if recorded and recorded != [(run_key,)]:
            raise ValueError("The acquisition ledger uses different inputs or image rules")
        db.execute("INSERT OR IGNORE INTO run VALUES (?)", (run_key,))
        db.commit()
        decisions = {key: json.loads(value) for key, value in db.execute("SELECT id, result FROM images")}
        print(f"Resuming from {len(decisions)} cutout decisions", flush=True)
        while True:
            qualified = qualified_rows(groups, decisions, original_hashes)
            pending = {label: [row for row in group if row["catalog_id"] not in decisions]
                       for label, group in groups.items()}
            capacity = {label: len(qualified[label]) + len(pending[label]) for label in groups}
            if any(capacity[label] < targets[label] for label in targets):
                targets = quotas(original, capacity)
                print(f"Reallocated familiar quotas using image-qualified capacity: {targets}", flush=True)
            needs = {label: targets[label] - len(qualified[label]) for label in groups}
            if all(missing <= 0 for missing in needs.values()):
                selected = [row for label in sorted(targets) for row in qualified[label][:targets[label]]]
                final = write_freeze(output, plan, inputs, selected, decisions, targets)
                print(final / "external_protocol.json", flush=True)
                return 0
            remaining = args.max_attempts - attempted
            jobs = []
            for label in sorted(targets):
                if needs[label] > 0 and label not in blocked:
                    jobs.extend(pending[label][:min(needs[label], args.workers - len(jobs), remaining - len(jobs))])
                if len(jobs) >= min(remaining, args.workers):
                    break
            if not jobs:
                print(f"Acquisition paused with {sum(map(len, qualified.values()))} qualified and deficits {needs}", flush=True)
                return 75
            attempted += len(jobs)
            results = list(pool.map(lambda row: examine(row, cache), jobs))
            for row, result in zip(jobs, results, strict=True):
                if result["status"] == "pending":
                    blocked.add(row["class_id"])
                    print(f"Retry needed for {row['catalog_id']}: {result['reason']}", flush=True)
                    continue
                key = row["catalog_id"]
                decisions[key] = result
                db.execute("INSERT INTO images VALUES (?, ?)", (key, json.dumps(result)))
            db.commit()
            if attempted % 100 < len(jobs):
                print(f"{len(decisions)} cutouts checked, {sum(map(len, qualified.values()))} qualified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-attempts", type=int, default=4000)
    args = parser.parse_args()
    if min(args.workers, args.max_attempts) < 1:
        parser.error("Use positive workers and attempt counts")
    return acquire(args)


if __name__ == "__main__":
    raise SystemExit(main())
