"""Package the verified study and link each atlas figure to its source rows."""

import argparse
import csv
from html import escape
from html.parser import HTMLParser
from io import BytesIO, StringIO
from pathlib import Path
import posixpath
import re
import subprocess
from urllib.parse import unquote, urlsplit
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import pyarrow.parquet as pq

from lossy_universe.artifacts import digest, fingerprint, read_json, verify
from lossy_universe.config import CONDITIONS


def stage_files(root, label, filenames=None):
    ref = read_json(root / "index" / f"{label}.json")
    stage = (root / ref["directory"]).resolve()
    manifest = stage / "run_manifest.json"
    if not stage.is_relative_to(root) or digest(manifest) != ref["manifest_sha256"]:
        raise ValueError(f"Invalid stage receipt for {label}")
    receipt = read_json(manifest)
    if receipt["status"] != "complete":
        raise ValueError(f"Incomplete stage {label}")
    outputs = receipt["outputs"]
    files = {}
    for name in filenames if filenames is not None else outputs:
        path = (stage / name).resolve()
        if not path.is_relative_to(stage) or digest(path) != outputs[name]:
            raise ValueError(f"Invalid output {name} for {label}")
        files[name] = path
    return files


def figure_sources(summary, config, ranks_path, encodings):
    primary = summary["primary"]
    pool = f'p{config["primary_percentage"]:02d}'
    k, seed = config["primary_budget"], config["seeds"][0]
    jpeg = tuple(condition for condition in CONDITIONS if condition.startswith("jpeg"))
    detail = pq.read_table(ranks_path, filters=[
        ("pool", "=", pool), ("method", "=", "knn"), ("seed", "=", seed), ("condition", "in", list(jpeg)),
    ]).to_pylist()
    near, distortion = [], []
    for condition in jpeg:
        rows = [row for row in detail if row["condition"] == condition]
        if len(rows) != summary["pool_results"][pool]["n"]:
            raise ValueError(f"Incomplete rank evidence for {condition}")
        mse = {row["object_id"]: row["mse"] for row in pq.read_table(
            encodings[condition], columns=["object_id", "mse"],
        ).to_pylist()}
        near.extend(sorted(rows, key=lambda row: (
            min(abs(row["rank"] - k), abs(row["original_rank"] - k)), row["object_id"],
        ))[:120])
        distortion.extend({
            "pool": pool, "seed": seed, "condition": condition, "object_id": row["object_id"],
            "class_id": row["class_id"], "mse": mse[row["object_id"]],
            "absolute_knn_score_change": abs(row["score"] - row["original_score"]),
        } for row in rows)

    return {
        "recall_vs_bytes": [{
            **{key: row[key] for key in ("pool", "seed", "condition", "k", "n", "hidden", "hidden_hits", "payload_bytes")},
            "bytes_per_cutout": row["payload_bytes"] / row["n"], "recall_percent": 100 * row["recall"],
            "random_recall_percent": 100 * row["chance"]["expected_recall"],
            "recall_ceiling_percent": 100 * row["chance"]["recall_ceiling"],
        } for row in primary],
        "paired_loss": [{
            "pool": pool, "budget": k, "condition": condition, "withheld": summary["pool_results"][pool]["hidden"],
            "loss_pp": 100 * row["loss"], "lower_95_pp": 100 * row["loss_ci"][0],
            "upper_95_pp": 100 * row["loss_ci"][1], "tolerance_pp": 5,
        } for condition, row in summary["pool_results"][pool]["contrasts"].items()],
        "rank_movement": [row | {"review_budget": k} for row in near],
        "distortion": distortion,
        "transfer": [{
            "profile": profile, "condition": condition, "bandwidth_mbps": int(rate),
            "payload_bytes": rows["bytes"], "median_local_seconds": rows["median_ns"] / 1e9,
            "modelled_total_seconds": seconds,
        } for profile in ("immediate", "stored")
            for condition, rows in summary["benchmark"]["profiles"][profile].items()
            for rate, seconds in sorted(rows["modelled_seconds"].items(), key=lambda pair: int(pair[0]))],
    }


def csv_text(rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def link_atlas(html, figures, case):
    for figure in figures:
        pattern = re.compile(rf'<img src="{re.escape(figure)}\.png"[^>]*>')
        name = figure.replace("_", " ").capitalize()
        link = f'<a href="../evidence/figures/{figure}.csv">{escape(name)} source table (CSV)</a>'
        html, matches = pattern.subn(lambda match: (
            f"<figure>{match[0]}<figcaption>{link}</figcaption></figure>"
        ), html)
        if matches != 1:
            raise ValueError(f"Expected one atlas image for {figure}")
    picture = html.index(f'src="{escape(case["path"])}-original.png"')
    article = html.rindex("<article>", 0, picture)
    if "</article>" in html[article:picture]:
        raise ValueError("Reproduced case image is outside its atlas card")
    position = html.index("</p>") + len("</p>")
    html = html[:article] + '<article id="jpeg-15-replayed-case">' + html[article + len("<article>"):]
    return html[:position] + (
        '<nav aria-label="Demo evidence"><p><a href="#jpeg-15-replayed-case">Replayed JPEG 15 case</a>'
        ' · <a href="../evidence/queue-replay/queue_replay.json">Four-way queue replay</a>'
        ' · <a href="../evidence/development/familiar_contact.png">Familiar validation contact sheet</a>'
        '</p></nav>'
    ) + html[position:]


class AtlasLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()
        self.anchors = set()
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name == "id":
                self.ids.add(value)
            if name not in {"src", "href"} or not value:
                continue
            url = urlsplit(value)
            if url.scheme or url.netloc:
                continue
            if url.path:
                self.paths.add(posixpath.normpath(posixpath.join("atlas", unquote(url.path))))
            elif url.fragment:
                self.anchors.add(unquote(url.fragment))


def package(root, replay, recount, output, full_pair=None, volunteer_transfer=None, preview_policy=None,
            preview_timing=None, preview_transport=None, streamed_preview=None, matched_bank_assessment=None):
    p = stage_files(root, "freeze", ("protocol.json",))["protocol.json"]
    protocol = read_json(p)
    study_id = protocol.pop("study_id")
    if fingerprint(protocol) != study_id:
        raise ValueError("Frozen protocol hash mismatch")
    atlas = stage_files(root, f"report-{study_id}")
    evaluation = stage_files(root, f"evaluate-{study_id}")
    benchmark = stage_files(root, f"benchmark-{study_id}")
    case = stage_files(root, f"reproduce-{study_id}-21")["reproduction.json"]
    pilot = stage_files(root, "pilot-codec")
    encodings = {
        condition: stage_files(root, f"encode-{study_id}-{condition}", ("encodings.parquet",))["encodings.parquet"]
        for condition in CONDITIONS if condition.startswith("jpeg")
    }
    summary = read_json(atlas["summary.json"])
    replay_json = replay / "queue_replay.json"
    members_csv = replay / "queue_membership.csv"
    replay_data = read_json(replay_json)
    case_data = read_json(case)
    inputs = replay_data["inputs"]
    if (summary["study_id"] != study_id or inputs["config"]["study_id"] != study_id
        or inputs["ranks_sha256"] != digest(evaluation["ranks.parquet"])
        or inputs["summary_sha256"] != digest(atlas["summary.json"])
        or replay_data["membership_sha256"] != digest(members_csv)
        or read_json(recount)["study_id"] != study_id
        or (case_data["study_id"], case_data["status"], case_data["condition"])
        != (study_id, "verified", "jpeg_strong")):
        raise ValueError("Handoff evidence differs from the frozen study")
    if full_pair is not None:
        pair = read_json(full_pair)
        if (pair["study_id"], pair["status"]) != (study_id, "verified") or set(pair["partitions"]) != {
            "original", "jpeg_strong",
        }:
            raise ValueError("Full-pair evidence differs from the frozen study")
    if volunteer_transfer is not None:
        external, transfer, transfer_recount = map(read_json, volunteer_transfer)
        if (external["baseline_study_id"] != study_id or transfer["baseline_study_id"] != study_id
            or external["study_id"] != fingerprint({key: value for key, value in external.items() if key != "study_id"})
            or external["study_id"] != transfer["study_id"] or transfer["study_id"] != transfer_recount["study_id"]
            or transfer_recount["status"] != "verified" or transfer_recount["results_sha256"] != digest(volunteer_transfer[1])
            or transfer_recount["queues_verified"] != len(transfer["rows"])):
            raise ValueError("External transfer evidence and independent recount must agree")
    if preview_policy is not None:
        policy = read_json(preview_policy)
        receipt = verify(preview_policy.parent)
        if (volunteer_transfer is None or policy["study_id"] != transfer["study_id"]
            or receipt["inputs"]["external_report"] != digest(volunteer_transfer[1])
            or receipt["outputs"]["preview_policy.json"] != digest(preview_policy)):
            raise ValueError("Package the preview policy with the external result it reuses")
    if preview_timing is not None:
        timing = read_json(preview_timing)
        receipt = verify(preview_timing.parent)
        if (preview_policy is None or timing["study_id"] != policy["study_id"]
            or receipt["inputs"]["policy_sha256"] != digest(preview_policy)
            or receipt["outputs"]["preview_timing.json"] != digest(preview_timing)):
            raise ValueError("Package preview timing with the policy it measures")
    if preview_transport is not None:
        transport = read_json(preview_transport)
        receipt = verify(preview_transport.parent)
        if (preview_timing is None or transport["study_id"] != timing["study_id"]
            or transport["sample_ids"] != timing["sample_ids"]
            or receipt["inputs"]["local_timing_sha256"] != digest(preview_timing)
            or receipt["outputs"]["preview_transport.json"] != digest(preview_transport)):
            raise ValueError("Package transport timing with its matched local timing receipt")
    if streamed_preview is not None:
        streaming = read_json(streamed_preview)
        receipt = verify(streamed_preview.parent)
        if (preview_transport is None or streaming["study_id"] != transport["study_id"]
            or streaming["sample_ids"] != transport["sample_ids"]
            or receipt["inputs"]["transport_sha256"] != digest(preview_transport)
            or receipt["outputs"]["streamed_preview.json"] != digest(streamed_preview)):
            raise ValueError("Package streaming timings with their matched transport evidence")
    if matched_bank_assessment is not None:
        matched = read_json(matched_bank_assessment)
        receipt = verify(matched_bank_assessment.parent)
        if (volunteer_transfer is None or matched["baseline_study_id"] != study_id
            or matched["external_study_id"] != transfer["study_id"]
            or receipt["inputs"]["baseline"] != digest(p)
            or receipt["inputs"]["external_protocol"] != digest(volunteer_transfer[0])
            or receipt["inputs"]["external_results"] != digest(volunteer_transfer[1])
            or receipt["outputs"]["matched_bank_assessment.json"] != digest(matched_bank_assessment)):
            raise ValueError("Package the matched bank assessment with both frozen studies")
    figures = figure_sources(summary, protocol["config"], evaluation["ranks.parquet"], encodings)
    html = link_atlas(atlas["index.html"].read_text(encoding="utf-8"), figures, case_data)
    source = subprocess.run(["git", "archive", "--format=zip", "HEAD"], check=True, capture_output=True).stdout
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid4().hex}.tmp")
    try:
        with ZipFile(BytesIO(source)) as tracked, ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=3) as bundle:
            for name in tracked.namelist():
                if not name.endswith("/"):
                    bundle.writestr(name, tracked.read(name))
            bundle.writestr("PACKAGE.md", "# Lossy Universe course submission\n\n"
                            "Extract the archive and start with the [demo walkthrough](DEMO.md). "
                            "The [course report](COURSE_REPORT.md) describes the full study.\n")
            for name, path in atlas.items():
                if name != "index.html":
                    bundle.write(path, f"atlas/{name}")
            bundle.writestr("atlas/index.html", html)
            for figure, rows in figures.items():
                bundle.writestr(f"evidence/figures/{figure}.csv", csv_text(rows))
            for name, path in evaluation.items():
                bundle.write(path, f"evidence/evaluation/{name}")
            bundle.write(benchmark["benchmark.json"], "evidence/benchmark.json")
            bundle.write(benchmark["timings.parquet"], "evidence/timings.parquet")
            bundle.write(case, "evidence/jpeg_quality_15_replay.json")
            if full_pair is not None:
                bundle.write(full_pair, "evidence/full_pair_verification.json")
            if volunteer_transfer is not None:
                for name, path in zip(("external_protocol.json", "external_transfer.json", "independent_recount.json"),
                                      volunteer_transfer, strict=True):
                    bundle.write(path, f"evidence/external-transfer/{name}")
            if preview_policy is not None:
                for name in ("preview_policy.json", "rates_by_seed.parquet", "policies_by_seed.parquet",
                             "external_rate_policy.png"):
                    bundle.write(preview_policy.parent / name, f"evidence/preview-policy/{name}")
            if preview_timing is not None:
                bundle.write(preview_timing, "evidence/preview-policy/preview_timing.json")
            if preview_transport is not None:
                bundle.write(preview_transport, "evidence/preview-policy/preview_transport.json")
            if streamed_preview is not None:
                bundle.write(streamed_preview, "evidence/preview-policy/streamed_preview.json")
            if matched_bank_assessment is not None:
                for name in ("matched_bank_assessment.json", "paired_scores.parquet", "run_manifest.json"):
                    bundle.write(matched_bank_assessment.parent / name, f"evidence/matched-bank/{name}")
            bundle.write(recount, "evidence/independent_queue_recount.json")
            bundle.write(replay_json, "evidence/queue-replay/queue_replay.json")
            bundle.write(members_csv, "evidence/queue-replay/queue_membership.csv")
            for name, path in pilot.items():
                bundle.write(path, f"evidence/development/{name}")
        with ZipFile(temporary) as bundle:
            links = AtlasLinks()
            links.feed(bundle.read("atlas/index.html").decode("utf-8"))
            if bundle.testzip() is not None or not links.paths <= set(bundle.namelist()) or not links.anchors <= links.ids:
                raise ValueError("Invalid archive contents or atlas links")
            required = {"DEMO.md", "COURSE_REPORT.md", "uv.lock", "scripts/replay_queue.py"}
            if not required <= set(bundle.namelist()):
                raise ValueError("Commit the handoff source and demo guide before packaging")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{output.resolve()} ({len(links.paths)} verified local atlas links)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--queue-replay", type=Path, required=True)
    parser.add_argument("--recount", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full-pair", type=Path)
    parser.add_argument("--volunteer-transfer", type=Path, nargs=3, metavar=("PROTOCOL", "RESULTS", "RECOUNT"))
    parser.add_argument("--preview-policy", type=Path)
    parser.add_argument("--preview-timing", type=Path)
    parser.add_argument("--preview-transport", type=Path)
    parser.add_argument("--streamed-preview", type=Path)
    parser.add_argument("--matched-bank-assessment", type=Path)
    args = parser.parse_args()
    package(args.study.resolve(), args.queue_replay, args.recount, args.output, args.full_pair, args.volunteer_transfer,
            args.preview_policy, args.preview_timing, args.preview_transport, args.streamed_preview,
            args.matched_bank_assessment)


if __name__ == "__main__":
    main()
