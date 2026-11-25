"""Export the frozen Lossy Universe evidence into a portable static exhibit."""

import argparse
from contextlib import ExitStack
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

import pyarrow.parquet as pq
from PIL import Image

from verify_course_evidence import sha256_file, verify_members


RELEASES = {
    "core": ("Final_Submission", "Original final submission", "2183bda",
             "Frozen Atlas, Galaxy10 queues, external studies and original verification."),
    "followup": ("Followup_Submission", "Follow-up submission", "8ed7dd8",
                 "Verified hit membership, payload sums, chronology and budget comparisons."),
    "systems": ("MSP_Systems_Supplement", "Matched MSP delivery supplement", "b54e2a2",
                "The 12 timed PNG/JPEG 95 pairs, request traces and independent proof."),
    "replication": ("GZD8_Replication", "Fresh GZD-8 replication", "6c655e9",
                    "Frozen allocation, original queues and the preregistered JPEG stop."),
}
CLASSES = ("Disturbed", "Merging", "Round smooth", "Intermediate smooth", "Cigar-shaped smooth",
           "Barred spiral", "Tight unbarred spiral", "Loose unbarred spiral",
           "Edge-on without bulge", "Edge-on with bulge")
CAPACITY = 50
SEEDS = (17, 43, 101)
COMPLETION = "evidence/completion/"
REPLICATION = "evidence/replication/"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))


def json_file(path, data):
    write(path, json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")


def csv_file(path, rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write(path, stream.getvalue())


def document(bundle, member):
    return json.loads(bundle.read(member))


def table(bundle, member):
    return pq.read_table(BytesIO(bundle.read(member))).to_pylist()


def export_case(bundle, root, out):
    receipt_path = "evidence/jpeg_quality_15_replay.json"
    receipt = document(bundle, receipt_path)
    case, = [r for r in document(bundle, "atlas/case_index.json")
             if (r["object_id"], r["seed"], r["condition"]) ==
             (receipt["object_id"], receipt["seed"], receipt["condition"])]
    require(all(case[k] == receipt[k] for k in case), "The atlas card differs from the replay receipt")
    contrast = receipt["primary_contrast"]
    rows = [r for r in table(bundle, "evidence/evaluation/ranks.parquet")
            if (r["pool"], r["seed"], r["method"]) == (case["pool"], case["seed"], case["method"])]
    states, queues = {}, []
    for name, condition in (("original", "original"), ("jpeg", "jpeg_strong")):
        ordered = sorted([r for r in rows if r["condition"] == condition], key=lambda row: row["rank"])
        measured, = [r for r in ordered if r["object_id"] == case["object_id"]]
        queue = ordered[:contrast["k"]]
        withheld = sum(r["class_id"] < 2 for r in queue)
        require(measured["rank"] == receipt["replayed_ranks"][condition], f"Case rank differs for {condition}")
        recorded, = [r for r in contrast["counts"] if r["seed"] == case["seed"]]
        require(withheld == recorded["original_hits" if name == "original" else "encoded_hits"],
                "The held-out count differs from the replay")
        states[name] = dict(condition=condition, rank=measured["rank"], hits=withheld)
        queues.extend(dict(condition=condition, rank=r["rank"], object_id=r["object_id"],
                           morphology=CLASSES[r["class_id"]], withheld=r["class_id"] < 2) for r in queue)
    require([(s["rank"], s["hits"]) for s in states.values()] == [(47, 3), (360, 5)] and contrast["k"] == CAPACITY,
            "The selected case differs from the exhibit baseline")
    assets = {}
    for role in ("original", "reconstruction", "difference"):
        source = f"atlas/{case['path']}-{role}.png"
        content = bundle.read(source)
        with Image.open(BytesIO(content)) as image:
            require(image.size == (256, 256), "Atlas image dimensions differ")
        filename = f"{role}.png"
        write(out / "assets/cutout" / filename, content)
        assets[role] = dict(file=f"assets/cutout/{filename}", archive_member=source, sha256=sha256(content).hexdigest())
    stage_index, = (root / "artifacts/development/index").glob("encode-*-jpeg_strong.json")
    stage = root / "artifacts/development" / json.loads(stage_index.read_text())["directory"]
    jpeg = stage / "payload" / (case["object_id"] + ".jpeg")
    require(sha256_file(jpeg) == case["payload_sha256"], "Measured JPEG bitstream differs")
    with Image.open(jpeg) as raw, Image.open(out / "assets/cutout/reconstruction.png") as plotted:
        require(raw.convert("RGB").tobytes() == plotted.convert("RGB").tobytes(),
                "The archived reconstruction differs from the measured bitstream")
    copyfile(jpeg, out / "assets/cutout/measured-jpeg15.jpeg")
    assets["bitstream"] = dict(file="assets/cutout/measured-jpeg15.jpeg", sha256=case["payload_sha256"],
                               bytes=jpeg.stat().st_size, source_stage=stage.name)
    csv_file(out / "data/galaxy10-queues.csv", queues)
    json_file(out / "data/replay-receipt.json", receipt)
    json_file(out / "data/cutout-manifest.json", dict(case=case, assets=assets))
    json_file(out / "data/case.json", dict(study=case["study_id"], pool=case["pool"], seed=case["seed"], scorer="pooled kNN",
                                         measure="rank and withheld hits", unit="rank and objects", review_slots=CAPACITY,
                                         withheld_population=contrast["hidden"], seed_contrasts=contrast["counts"],
                                         evidence="data/replay-receipt.json", states=states, objects=queues))


def export_membership(bundle, out):
    verdict_path = COMPLETION + "prospective/prospective_utility.json"
    policy_path = COMPLETION + "policy/prospective_policy.json"
    verdict, policy = document(bundle, verdict_path), document(bundle, policy_path)
    records = table(bundle, COMPLETION + "prospective/review_ranks.parquet")
    jpeg = table(bundle, COMPLETION + "policy/jpeg_scores.parquet")
    png = table(bundle, COMPLETION + "prospective/png_controls.parquet")
    custody = {r["object_id"]: r["class_id"] for r in table(bundle, COMPLETION + "cohort/custody.parquet")}
    require(verdict["utility_gate"]["pass"] and policy["passes_policy_gate"] and policy["quality"] == 95,
            "Expected the passed prospective JPEG 95 branch")
    seeds, distinct, rows = [], set(), []
    for seed in SEEDS:
        lhs = sorted([r for r in records if r["seed"] == seed and r["method"] == "msp"], key=lambda r: r["rank"])
        rhs = sorted([r for r in jpeg if r["seed"] == seed], key=lambda r: (-r["msp"], r["object_id"]))
        require({r["object_id"] for r in lhs} == {r["object_id"] for r in rhs} == set(custody)
                and len(lhs) == len(rhs) == len(png) == verdict["objects"], "GZD-5 score rows are incomplete")
        require(sum(r["png_bytes"] for r in png) == policy["png_bytes"]
                and sum(r["jpeg_bytes"] for r in rhs) == policy["jpeg_bytes"], "Payload totals disagree")
        original = [r["object_id"] for r in lhs[:CAPACITY]]
        encoded = [r["object_id"] for r in rhs[:CAPACITY]]
        known, = [r for r in policy["queue_metrics"] if r["seed"] == seed]
        require(encoded == known["jpeg_queue_ids"], "JPEG ranking differs from policy receipt")
        a, b = set(original), set(encoded)
        held = lambda keys: {key for key in keys if custody[key] < 2}
        require(len(held(a)) == known["original_hits"] and len(held(b)) == known["jpeg_hits"]
                and held(a) == held(b), "Withheld retention differs from receipt")
        distinct.update(held(a))
        seeds.append(dict(seed=seed, overlap=len(a & b), lost=len(a - b), gained=len(b - a),
                          disturbed=sum(custody[key] == 0 for key in held(a)),
                          merging=sum(custody[key] == 1 for key in held(a)), original_hits=len(held(a)), jpeg_hits=len(held(b)),
                          original=original, jpeg=encoded))
        for label, ids, intersection in (("original", original, b), ("jpeg_mild", encoded, a)):
            rows.extend(dict(seed=seed, condition=label, rank=rank, object_id=key,
                             morphology=CLASSES[custody[key]], withheld=custody[key] < 2,
                             status="retained" if key in intersection else "lost" if label == "original" else "gained")
                        for rank, key in enumerate(ids, 1))
    require([s["overlap"] for s in seeds] == [49, 48, 49] and sum(s["original_hits"] for s in seeds) == 31,
            "GZD-5 retention differs from the approved claim")
    csv_file(out / "data/gzd5-queues.csv", rows)
    for name, member in (("gzd5-utility.json", verdict_path), ("gzd5-policy.json", policy_path),
                         ("gzd5-hit-membership.csv", "evidence/followup/tables/gzd5_hit_membership.csv")):
        write(out / "data" / name, bundle.read(member))
    return dict(status="measured", study=verdict["study_id"], pool="gzd5_amended", scorer="MSP",
                candidate_count=verdict["objects"], withheld_count=verdict["withheld"], review_slots=CAPACITY,
                unit="hit occurrences and encoded-image bytes", uniform=verdict["uniform_review"]["expected_hits"],
                gain=verdict["utility_gate"], loss_upper_hits=policy["one_sided_upper_mean_loss_hits"],
                png_bytes=policy["png_bytes"], jpeg_bytes=policy["jpeg_bytes"], distinct_withheld=len(distinct),
                sources=[verdict_path, policy_path], seeds=seeds, rows=rows)


def export_other(bundles, out):
    gate = document(bundles["replication"], REPLICATION + "prospective/prospective_utility.json")
    branch_path = REPLICATION + "policy/prospective_policy.json"
    branch = document(bundles["replication"], branch_path)
    hits = [r["hits"] for r in sorted(gate["queue_metrics"], key=lambda r: r["seed"]) if r["method"] == "msp"]
    require(hits == [6, 7, 7] and not gate["utility_gate"]["pass"]
            and branch["status"] == "closed_by_preregistered_stop" and branch["compressed_partitions_scored"] == 0,
            "Fresh GZD-8 decision differs from the locked stop")
    timing_path = "evidence/msp-transport/verification.json"
    timing = document(bundles["systems"], timing_path)
    experiment = document(bundles["systems"], "evidence/msp-transport/msp_transport.json")
    summary = timing["summary"]
    require(len(summary["pairs"]) == summary["faster_jpeg_pairs"] == 12
            and experiment["config"]["link"] == {"mbps": 100, "rtt_ms": 30}, "Unexpected MSP timing workload")
    search = document(bundles["core"], COMPLETION + "search/exact_search_assessment.json")
    trace = document(bundles["core"], COMPLETION + "transport/transport_traces.json")
    for bundle, member, name in (
        (bundles["replication"], REPLICATION + "prospective/prospective_utility.json", "gzd8-utility.json"),
        (bundles["replication"], branch_path, "gzd8-stop.json"),
        (bundles["systems"], timing_path, "msp-delivery.json"),
        (bundles["core"], COMPLETION + "search/exact_search_assessment.json", "exact-search.json"),
        (bundles["core"], "evidence/external-transfer/external_transfer.json", "historical-transfer.json"),
    ):
        write(out / "data" / name, bundle.read(member))
    csv_file(out / "data/msp-pairs.csv", [dict(seed=r["seed"], pair=r["pair"], png_seconds=r["png"] / 1e9,
                                           jpeg95_seconds=r["jpeg_mild"] / 1e9, gain_seconds=r["gain_ns"] / 1e9)
                                      for r in summary["pairs"]])
    fresh = dict(status="not_run_utility_floor_missed", study=gate["study_id"], scorer="MSP",
                 condition="original", candidate_count=gate["objects"], withheld_count=gate["withheld"],
                 review_slots=gate["review_budget"], seeds=SEEDS, original_hits=hits, jpeg95_hits=None,
                 unit="withheld objects", gate=gate["utility_gate"], source=branch_path)
    whole = search["whole_pipeline"]["batch_timings"]["1"]["median_ns"]
    case = dict(study=search["study_id"], scorer="pooled kNN", candidate_count=256, batch_size=1,
                unit="seconds", verified_rows=sum(r["objects"] for r in search["partitions"]),
                full_sort=whole["full_sort"]["whole"] / 1e9, prepared=whole["cached_partial"]["whole"] / 1e9)
    network = dict(study=trace["study_id"], scorer="pooled kNN", status="ordering_unresolved",
                   candidate_count=len(trace["sample_ids"]), review_slots=trace["queue_budget"],
                   unit="seconds", link=trace["link"], comparisons=trace["summary"])
    json_file(out / "data/refetch-summary.json", network)
    return dict(gzd8=fresh, timing=dict(study=timing["study_id"], scorer="MSP", candidate_count=400,
                review_slots=experiment["config"]["review_budget"], unit="seconds", source=timing_path,
                link=experiment["config"]["link"], scope=experiment["timing_scope"], summary=summary),
                exact_search=case, refetch=network)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("site"))
    parser.add_argument("--without-downloads", action="store_true", help="Keep only the small report evidence exports")
    args = parser.parse_args()
    out = args.output.resolve()
    archives = args.root / "artifacts/course-handoff"
    releases = []
    with ExitStack() as stack:
        bundles = {}
        for key, (suffix, title, revision, description) in RELEASES.items():
            path = archives / f"Lossy_Universe_{suffix}.zip"
            sidecar = path.with_suffix(".zip.sha256")
            digest, name = sidecar.read_text(encoding="ascii").split()
            require(name == path.name and sha256_file(path) == digest, f"Invalid release checksum for {path.name}")
            bundle = stack.enter_context(ZipFile(path))
            index = verify_members(bundle)
            require(index["archive_revision"].startswith(revision), f"Wrong archive revision for {path.name}")
            bundles[key] = bundle
            item = dict(key=key, title=title, description=description, filename=path.name, bytes=path.stat().st_size,
                        revision=index["archive_revision"], sha256=digest, members=len(index["members_sha256"]),
                        checksum=f"downloads/{path.name}.sha256", parts=[])
            write(out / item["checksum"], sidecar.read_bytes())
            if not args.without_downloads:
                with path.open("rb") as stream:
                    part = 0
                    while chunk := stream.read(8 * 1024 * 1024):
                        part += 1
                        asset = f"downloads/{path.name}" if path.stat().st_size <= 8 * 1024 * 1024 else (
                            f"downloads/{path.name}.{part:03d}")
                        item["parts"].append(dict(file=asset, bytes=len(chunk)))
                        write(out / asset, chunk)
            releases.append(item)
        export_case(bundles["core"], args.root, out)
        result = export_other(bundles, out)
        result["gzd5"] = export_membership(bundles["followup"], out)
    json_file(out / "data/studies.json", result | {"schema_version": 1})
    json_file(out / "data/releases.json", releases)
    for report in ("COURSE_REPORT.md", "FOLLOWUP_REVIEW.md", "MSP_SYSTEMS_REPORT.md",
                   "GZD8_REPLICATION_REPORT.md", "LOSSY_UNIVERSE_WORK_LOG.md"):
        write(out / "reports" / report, (args.root / report).read_bytes())
    print("Verified four archives and exported the measured case, 300 membership rows and 12 timing pairs.")


if __name__ == "__main__":
    main()
