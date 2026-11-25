"""Reconcile the frozen GZD-8 cohort with volunteer votes and cutout decisions."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import sqlite3

import numpy as np
import pyarrow.parquet as pq

from lossy_universe.artifacts import Store, digest, fingerprint, read_json, read_table, save_json, verify, write_table
from lossy_universe.data import CLASS_NAMES

from acquire_volunteer_pool import qualified_rows, verify_plan
from audit_volunteer_pool import VOTE_COLUMNS, audit, gzd5_vote_masks
from package_course_handoff import stage_files
from plan_volunteer_holdout import plan as rebuild_plan
from volunteer_image_rules import IMAGE_RULES


def recorded_decisions(path, protocol):
    keys = ("plan_id", "baseline_study_id", "image_rules", "image_rules_sha256",
            "acquisition_sha256", "preview_code_sha256")
    run_key = fingerprint({key: protocol[key] for key in keys})
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("SELECT id FROM run").fetchall() != [(run_key,)]:
            raise ValueError("Qualification database is not from the frozen acquisition")
        decisions = {key: json.loads(value) for key, value in db.execute("SELECT id, result FROM images")}
    if any(value["status"] not in ("qualified", "rejected") for value in decisions.values()):
        raise ValueError("Unexpected persisted acquisition status")
    return decisions


def verify_selection(protocol_path, plan, groups, raw, decisions):
    receipt = verify(protocol_path.parent)
    protocol = read_json(protocol_path)
    body = {key: value for key, value in protocol.items() if key != "study_id"}
    if (fingerprint(body) != protocol["study_id"] or protocol["plan_id"] != plan["plan_id"]
        or protocol["baseline_study_id"] != plan["inputs"]["study_id"] or protocol["image_rules"] != IMAGE_RULES):
        raise ValueError("Frozen acquisition does not match the verified plan or image rules")
    for filename, key in (("custody.parquet", "custody_sha256"), ("inference.parquet", "inference_sha256")):
        if receipt["outputs"][filename] != protocol[key]:
            raise ValueError(f"Frozen acquisition does not bind {filename}")
    custody = read_table(protocol_path.with_name("custody.parquet"), ("object_id",))
    inference = read_table(protocol_path.with_name("inference.parquet"), ("object_id",))
    inferred = {row["object_id"]: row for row in inference}
    if set(inferred) != {row["object_id"] for row in custody}:
        raise ValueError("Inference and custody cover different objects")
    selected = {row["catalog_id"]: row for row in custody}
    if len(selected) != len(custody) or not decisions.keys() <= raw.keys():
        raise ValueError("Duplicate final catalogue ID or unplanned image decision")
    counts = {int(key): value for key, value in protocol["class_counts"].items()}
    if Counter(row["class_id"] for row in custody) != counts or len(custody) != protocol["n"]:
        raise ValueError("Frozen class counts do not reconcile")
    expected = [row for label in sorted(groups) for row in groups[label][:counts[label]]]
    if {row["catalog_id"] for row in expected} != set(selected):
        raise ValueError("Final selection differs from the first qualified IDs at the frozen quotas")
    hashes = [decisions[row["catalog_id"]]["source_sha256"] for row in expected]
    if receipt["inputs"]["selected_source_hashes"] != hashes:
        raise ValueError("Final selection does not match the source digests in the freeze receipt")
    for key, item in selected.items():
        expected_id = fingerprint({"plan_id": plan["plan_id"], "catalog_id": key})
        inference_row = inferred[item["object_id"]]
        if (item["object_id"] != expected_id or item["class_id"] != raw[key]["class_id"]
            or any(value != decisions[key][field] for field, value in inference_row.items() if field != "object_id")):
            raise ValueError(f"Frozen per-object receipt differs for {key}")
    return protocol, selected, inferred


def image_proxies(external, protocol, inferred, pixels, decisions):
    pixel_receipt = verify(pixels)
    if pixel_receipt["inputs"]["external_study_id"] != protocol["study_id"]:
        raise ValueError("Pixel arrays are from another external study")
    rows = read_table(pixels / "payloads.parquet", ("object_id",))
    ids = [row["object_id"] for row in rows]
    original = np.load(pixels / "original.npy", mmap_mode="r", allow_pickle=False)
    jpeg = np.load(pixels / "jpeg_strong.npy", mmap_mode="r", allow_pickle=False)
    size = protocol["image_rules"]["model_size"]
    if (ids != sorted(inferred) or original.shape != (len(ids), size, size, 3)
        or original.shape != jpeg.shape or original.dtype != np.uint8 or jpeg.dtype != np.uint8):
        raise ValueError("Unexpected evaluated external pixel coverage or row order")
    resolution = protocol["image_rules"]["pixel_scale"]
    proxies = {}
    for i, key in enumerate(ids):
        frozen = inferred[key]
        source = (external / frozen["source_file"]).resolve()
        if (not source.is_relative_to(external) or digest(source) != frozen["source_sha256"]
            or sha256(original[i].tobytes()).hexdigest() != frozen["pixel_sha256"]):
            raise ValueError(f"Frozen source or model-input pixel digest failed for {key}")
        delta = original[i].astype(np.float32) - jpeg[i]
        proxies[key] = {
            "display_mean_rgb": float(original[i].mean() / 255),
            "display_jpeg15_mse": float(np.mean(delta * delta, dtype=np.float64)),
            "model_arcsec_per_pixel": resolution * (2 if frozen["transform"] == "bicubic_resize" else 1),
            "historical_size_pass": frozen["historical_size_pass"],
        }
    boundary = float(np.median([row["display_mean_rgb"] for row in proxies.values()]))
    for item in decisions.values():
        if item["status"] == "qualified" and item["historical_size_pass"] != (
            item["image_size_pixels"] > IMAGE_RULES["historical_minimum_size_exclusive"]
        ):
            raise ValueError("A persisted size flag differs from its native-pixel measurement")
    return proxies, boundary, digest(pixels / "run_manifest.json")


def build_ledger(eligible, raw, decisions, selected, valid_ids, proxies, boundary, vote_rows):
    hashes = Counter(row["pixel_sha256"] for row in decisions.values() if row["status"] == "qualified")
    ledger = []
    for candidate in eligible:
        key = candidate["catalog_id"]
        ordered, decision, member = raw.get(key, {}), decisions.get(key, {}), selected.get(key, {})
        object_id = member.get("object_id")
        measures = proxies.get(object_id, {})
        image_size = decision.get("image_size_pixels")
        status = decision.get("status")
        reason = decision.get("reason")
        if status == "qualified" and key not in valid_ids:
            reason = "duplicate_qualified_cutout" if hashes[decision["pixel_sha256"]] > 1 else "galaxy10_pixel_match"
        brightness = measures.get("display_mean_rgb")
        ledger.append(candidate | {
            **vote_rows[key], "pilot_excluded": not ordered,
            "candidate_order": ordered.get("order_within_class"), "planned": ordered.get("first_pass", False),
            "decision_recorded": bool(decision), "image_qualified": status == "qualified",
            "accepted_after_pixel_screen": key in valid_ids, "rejection_reason": reason,
            "frozen": bool(member), "reserve_frozen": bool(member) and not ordered["first_pass"],
            "object_id": object_id,
            **{field: decision.get(field) for field in (
                "url", "source_sha256", "pixel_sha256", "transform", "strong_vertical_sobel_channels",
            )},
            "image_size_pixels": image_size, "historical_size_pass": decision.get("historical_size_pass"),
            "model_arcsec_per_pixel": measures.get("model_arcsec_per_pixel"), "display_mean_rgb": brightness,
            "display_jpeg15_mse": measures.get("display_jpeg15_mse"),
            "size_stratum": None if not member else ("above_historical_size" if measures["historical_size_pass"]
                                                     else "at_or_below_historical_size"),
            "brightness_stratum": None if brightness is None else ("above_median" if brightness > boundary
                                                                   else "at_or_below_median"),
        })
    return ledger


def by_class(ledger, protocol):
    counts = []
    for label, name in enumerate(CLASS_NAMES):
        group = [row for row in ledger if row["class_id"] == label]
        totals = {key: sum(row[key] for row in group) for key in (
            "pilot_excluded", "planned", "decision_recorded", "image_qualified", "accepted_after_pixel_screen",
            "frozen", "reserve_frozen",
        )}
        rejections = Counter(row["rejection_reason"] for row in group if row["rejection_reason"])
        frozen = [row for row in group if row["frozen"]]
        if totals["decision_recorded"] != totals["accepted_after_pixel_screen"] + sum(rejections.values()):
            raise ValueError(f"Acquisition dispositions do not reconcile for {name}")
        counts.append({"class_id": label, "class_name": name, "eligible": len(group), **totals,
                       "planned_not_frozen": sum(row["planned"] and not row["frozen"] for row in group),
                       "rejections": dict(rejections),
                       "frozen_above_historical_size": sum(row["historical_size_pass"] for row in frozen)})
    if ({str(row["class_id"]): row["frozen"] for row in counts} != protocol["class_counts"]
        or sum(row["frozen_above_historical_size"] for row in counts) != protocol["historical_size_pass"]):
        raise ValueError("Final class or size counts differ from the protocol")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "catalog", "audit", "pilot", "plan", "protocol", "pixels", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    root = args.study.resolve()
    external = args.protocol.resolve().parents[2]
    db = external / "progress.sqlite"
    plan, groups, _, _ = verify_plan(args.plan)
    rebuilt, order = rebuild_plan(args.audit, args.pilot)
    local_audit, eligible = audit(root, args.catalog)
    if (local_audit != {key: value for key, value in read_json(args.audit).items() if key != "candidate_metadata_sha256"}
        or eligible != read_table(args.audit.with_name("candidate_metadata.parquet"), ("catalog_id",))
        or rebuilt != {key: value for key, value in plan.items() if key != "acquisition_order_sha256"}
        or order != [row for group in groups.values() for row in group]):
        raise ValueError("Local vote/position audit or acquisition plan does not reproduce")
    table = pq.read_table(args.catalog, columns=["dr8_id", *VOTE_COLUMNS])
    chosen = {row["catalog_id"] for row in eligible}
    vote_rows = {row.pop("dr8_id"): row for row in table.to_pylist() if row["dr8_id"] in chosen}
    decisions = recorded_decisions(db, read_json(args.protocol))
    images = stage_files(root, "audit", ("images.parquet",))["images.parquet"]
    original_hashes = set(pq.read_table(images, columns=["pixel_sha256"])["pixel_sha256"].to_pylist())
    qualified = qualified_rows(groups, decisions, original_hashes)
    valid_ids = {row["catalog_id"] for group in qualified.values() for row in group}
    raw = {row["catalog_id"]: row for row in order}
    protocol, frozen, inferred = verify_selection(args.protocol, plan, qualified, raw, decisions)
    print(f"Verified vote rules, positional screens and acquisition selection for {len(frozen):,} objects", flush=True)
    proxies, boundary, pixel_manifest = image_proxies(external, protocol, inferred, args.pixels, decisions)
    ledger = build_ledger(eligible, raw, decisions, frozen, valid_ids, proxies, boundary, vote_rows)
    counts = by_class(ledger, protocol)
    inputs = {"source_sha256": digest(Path(__file__)), "external_study_id": protocol["study_id"],
              "baseline_study_id": protocol["baseline_study_id"], "external_protocol": digest(args.protocol),
              "catalog_sha256": local_audit["catalog"]["sha256"], "catalog_audit": digest(args.audit),
              "pilot": digest(args.pilot), "plan": digest(args.plan), "acquisition_db": digest(db),
              "pixel_manifest": pixel_manifest, "galaxy10_images": digest(images)}

    def build(out):
        write_table(out / "cohort_ledger.parquet", ledger, ("catalog_id",))
        save_json(out / "cohort_provenance.json", {
            **inputs, "catalog_audit": local_audit, "catalog_filename": args.catalog.name,
            "label_provenance": "Galaxy Zoo DESI volunteer vote fractions and counts, mapped by campaign-C masks",
            "catalogue_key": "dr8_id", "vote_fields": VOTE_COLUMNS, "label_rules_python": getsource(gzd5_vote_masks),
            "selection_seed": plan["inputs"]["selection_seed"], "image_rules": IMAGE_RULES,
            "pilot_exclusions": plan["excluded_cutout_pilot_ids"], "by_class": counts,
            "size_strata": "original native-frame foreground-pixel count above 3000 or at/below 3000",
            "brightness_strata": "mean decoded display RGB above or at/below the frozen-cohort image-only median",
            "brightness_boundary": boundary, "brightness_scale": "mean of RGB byte values divided by 255",
            "attempt_count_scope": "one row per persisted terminal image decision; transient retries were not journalled",
            "reserve_count_scope": "frozen from beyond the first-pass quota, including reallocations",
            "cohort_ledger_sha256": digest(out / "cohort_ledger.parquet"),
        })

    out = Store(args.output, "retrospective GZD-8 provenance audit").run("cohort", inputs, build)
    print(out / "cohort_provenance.json")


if __name__ == "__main__":
    main()
