"""Package the verified study and link each atlas figure to its source rows."""

import argparse
import csv
from html import escape
from html.parser import HTMLParser
from io import BytesIO, StringIO
import json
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

from verify_course_evidence import INDEX, member_digests, verify_members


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


def historical_timeline(root, study_id, protocol):
    labels = ["audit", "split", "pilot-codec", *(f"train-{s}" for s in protocol["config"]["seeds"]), "freeze"]
    scores = [f"score-{study_id}-{c}-{s}" for c in CONDITIONS for s in protocol["config"]["seeds"]]
    pinned = {"audit": protocol["audit"], "split": protocol["split"], "pilot-codec": protocol["codec_pilot"]}
    pinned.update({f"train-{seed}": ref for seed, ref in protocol["models"].items()})
    stages = {}
    for label in labels + scores + [f"{name}-{study_id}" for name in ("evaluate", "benchmark", "report")]:
        stage_files(root, label, ())
        ref = read_json(root / "index" / f"{label}.json")
        if label in pinned and ref != pinned[label]:
            raise ValueError(f"Local {label} index differs from the frozen reference")
        receipt = read_json(root / ref["directory"] / "run_manifest.json")
        stages[label] = {key: receipt[key] for key in (
            "run_id", "started", "ended", "source_sha256", "environment", "outputs",
        )} | {"run_manifest_sha256": ref["manifest_sha256"]}
    if (any(stages[label]["ended"] > stages["freeze"]["started"] for label in labels[:-1])
        or any(stages[label]["started"] < stages["freeze"]["ended"] for label in scores)
        or any(stages[label]["ended"] > stages[f"evaluate-{study_id}"]["started"] for label in scores)):
        raise ValueError("Historical fitting, freeze, scoring and evaluation chronology does not reconcile")
    audit = stage_files(root, "audit", ("data_manifest.json",))["data_manifest.json"]
    source = read_json(audit)
    if source["row_count"] != sum(source["counts"].values()):
        raise ValueError("Source row dispositions do not reconcile")
    return {"study_id": study_id, "reported_core_revision": "5914c19", "original_handoff_revision": "a655eb8",
            "source": {name: source[name] for name in ("source_name", "sha256", "md5", "row_count", "counts",
                                                      "class_counts", "unresolved_pairs")},
            "stages": stages}


def revision_directories(paths, baseline, external_results, streamed, previews):
    cohort, audit, figures = paths
    receipts = {name: verify(path) for name, path in zip(("cohort", "queue-audit", "figures"), paths, strict=True)}
    report = read_json(audit / "queue_audit.json")
    provenance = read_json(cohort / "cohort_provenance.json")
    inputs = receipts["figures"]["inputs"]
    transfer = read_json(external_results)
    if (report["baseline_study_id"] != read_json(baseline)["study_id"]
        or report["external_study_id"] != transfer["study_id"]
        or provenance["external_study_id"] != transfer["study_id"]
        or report["source_digests"]["core_protocol"] != digest(baseline)
        or report["source_digests"]["external"]["report"] != digest(external_results)
        or report["source_digests"]["external"]["cohort_manifest"] != digest(cohort / "run_manifest.json")
        or any(inputs[field] != digest(path / "run_manifest.json") for field, path in (
            ("cohort", cohort), ("queue_audit", audit), ("streaming", streamed.parent), ("previews", previews.parent)
        ))):
        raise ValueError("Revised evidence does not belong to the archived studies and timing receipts")
    return [(Path("evidence/revision") / name / output, path / output)
            for name, path in zip(receipts, paths, strict=True) for output in (*receipts[name]["outputs"], "run_manifest.json")]


def evidence_index(bundle, revision, study_id, external_id, figures, revised):
    claims = [
        {"claim": "Galaxy10 primary queue table", "members": ["atlas/summary.json", "evidence/evaluation/ranks.parquet",
                                                            "evidence/evaluation/metrics.parquet"],
         "selector": {"pool": "p05", "method": "knn", "k": 50}, "reproduction": "See DEMO.md"},
        {"claim": "Seed 17 JPEG 15 rank loss", "members": ["atlas/case_index.json", "evidence/jpeg_quality_15_replay.json",
                                                           "atlas/index.html"],
         "selector": {"seed": 17, "condition": "jpeg_strong", "case_index": 21}},
    ]
    for figure in figures:
        claims.append({"claim": f"Atlas {figure}", "members": [f"atlas/{figure}.png", f"evidence/figures/{figure}.csv"],
                       "selector": {"atlas_caption_source": f"evidence/figures/{figure}.csv"}})
    if external_id:
        members = [
            "evidence/external-transfer/external_protocol.json", "evidence/external-transfer/external_transfer.json",
            "evidence/external-transfer/independent_recount.json",
        ]
        members.extend(f"evidence/external-transfer/{name}" for name in ("freeze_manifest.json", "evaluation_manifest.json")
                       if f"evidence/external-transfer/{name}" in bundle.namelist())
        claims.append({"claim": "External JPEG 15 transfer", "members": members,
                       "selector": {"method": "knn", "condition": "jpeg_strong", "k": 50}})
    if revised:
        for name, sources in read_json(revised / "figure_sources.json").items():
            claims.append({"claim": name, "members": [f"evidence/revision/figures/{name}", *(
                posixpath.normpath(f"evidence/revision/{path}") for path in sources
            )]})
        claims.append({"claim": "Across-rate historical and exploratory hypothesis table",
                       "members": ["evidence/revision/queue-audit/queue_audit.json",
                                   "evidence/revision/queue-audit/bootstrap.parquet"],
                       "selector": {"pool": "p05", "k": 50, "sign": "original minus encoded"}})
        claims.append({"claim": "GZD-8 cohort membership and historical size",
                       "members": ["evidence/revision/cohort/cohort_provenance.json",
                                   "evidence/revision/cohort/cohort_ledger.parquet"],
                       "selector": {"frozen": True}})
        cases = json.loads(bundle.read("atlas/case_index.json"))
        selected = [next(row for row in cases if (row["seed"], row["condition"], row["case"])
                         == (seed, "jpeg_strong", role)) for seed, role in (
            (17, "stable"), (17, "lost withheld"), (17, "promoted familiar"),
            (43, "lost withheld"), (43, "gained withheld at equal yield"),
        )]
        claims.append({"claim": "Atlas examples with fixed display and residual scales",
                       "members": ["atlas/case_index.json", "evidence/revision/queue-audit/members.parquet", *(
                           f'atlas/{row["path"]}-{kind}.png' for row in selected
                           for kind in ("original", "reconstruction", "difference")
                       )],
                       "selector": {"rule": "first eligible card for each frozen seed and role in the atlas index",
                                    "residual_scale_rgb_levels": [0, 32], "cases": selected}})
    if "evidence/systems/exact_search.json" in bundle.namelist():
        claims.append({"claim": "Exact search and accelerator timing", "members": [
            "evidence/systems/exact_search.json", "evidence/systems/npu.json",
        ]})
    if "evidence/calibration/bank_calibration_audit.json" in bundle.namelist():
        claims.append({"claim": "JPEG 15 bank and alarm calibration matrix",
                       "members": ["evidence/calibration/bank_calibration_audit.json",
                                   "evidence/calibration/validation_scores.parquet",
                                   "evidence/calibration/alarm_matrix.parquet",
                                   "evidence/calibration/run_manifest.json",
                                   "evidence/matched-bank/paired_scores.parquet"],
                       "selector": {"query_encoding": "jpeg_strong",
                                    "keys": ["pool", "seed", "bank", "validation_encoding"]}})
    if "evidence/proxy-utility/proxy_utility.json" in bundle.namelist():
        claims.append({"claim": "Development-only detector utility comparison",
                       "members": [f"evidence/proxy-utility/{name}" for name in (
                           "proxy_utility.json", "proxy_pool_membership.parquet", "proxy_query_scores.parquet",
                           "proxy_queue_metrics.parquet", "proxy_review_members.parquet", "run_manifest.json",
                       )],
                       "selector": {"pool": "proxy_p05", "budget": 50, "withheld_galaxy10_class": 7}})
    if "evidence/completion/prospective/prospective_utility.json" in bundle.namelist():
        claims.extend([
            {"claim": "Prospective GZD-5 original-image utility decision",
             "members": [f"evidence/completion/{name}" for name in (
                 "plan/pool_plan.json", "plan/acquisition_order.parquet", "cohort/external_protocol.json",
                 "cohort/custody.parquet", "prospective/prospective_utility.json", "prospective/query_scores.parquet",
                 "prospective/review_ranks.parquet", "prospective/paired_gains.parquet", "prospective/png_controls.parquet",
                 "prospective/qualification_decisions.parquet", "policy/prospective_policy.json",
             )], "selector": {"budget": 50, "primary_score": "msp"}},
            {"claim": "Independent search audit and matched resource measurements",
             "members": ["evidence/completion/search/exact_search_assessment.json", "tests/test_exact_search.py"]},
            {"claim": "Online shortlist and paired loopback timing replay",
             "members": ["evidence/completion/transport/transport_traces.json", "scripts/trace_preview_transport.py"],
             "selector": {"mbps": 100, "rtt_ms": 30}},
        ])
        if "evidence/completion/policy/jpeg_scores.parquet" in bundle.namelist():
            claims.append({"claim": "Locked JPEG 95 payload and paired utility decision",
                           "members": ["evidence/completion/policy/prospective_policy.json",
                                       "evidence/completion/policy/jpeg_scores.parquet",
                                       "evidence/completion/prospective/query_scores.parquet",
                                       "evidence/completion/prospective/png_controls.parquet"],
                           "selector": {"quality": 95, "budget": 50, "primary_score": "msp"}})
    return {"schema": 1, "archive_revision": revision, "baseline_study_id": study_id,
            "external_study_id": external_id, "historical_run_timeline": "evidence/historical/timeline.json",
            "digest_verification": "python scripts/verify_course_evidence.py --archive PATH_TO_ZIP",
            "offline_replay": "python scripts/replay_queue.py --ranks evidence/evaluation/ranks.parquet "
                              "--summary atlas/summary.json --output artifacts/demo-replay",
            "claims": claims, "members_sha256": member_digests(bundle)}


def final_evidence(paths, baseline, streaming):
    search, trace, plan, cohort, verdict, policy = paths
    reports, receipts = {}, {}
    out = []
    for name, path in zip(("search", "transport", "plan", "cohort", "prospective", "policy"), paths, strict=True):
        receipt = verify(path.parent)
        if receipt["outputs"].get(path.name) != digest(path):
            raise ValueError(f"Uncommitted final evidence at {path}")
        reports[name] = read_json(path)
        receipts[name] = receipt["inputs"]
        for file in (*receipt["outputs"], "run_manifest.json"):
            out.append((f"evidence/completion/{name}/{file}", path.parent / file))
    base = digest(baseline)
    study_id = read_json(baseline)["study_id"]
    if (reports["search"]["study_id"] != study_id or receipts["search"]["baseline"] != base
        or receipts["transport"]["baseline"] != base or receipts["transport"]["historical"] != digest(streaming)
        or receipts["plan"]["baseline"] != base or receipts["cohort"]["plan_sha256"] != digest(plan)
        or receipts["prospective"]["baseline"] != base or receipts["prospective"]["plan"] != digest(plan)
        or receipts["prospective"]["cohort"] != digest(cohort)
        or reports["prospective"]["study_id"] != reports["cohort"]["study_id"]
        or receipts["policy"]["verdict"] != digest(verdict)
        or reports["policy"]["study_id"] != reports["prospective"]["study_id"]
        or reports["policy"]["original_gate_passed"] != reports["prospective"]["utility_gate"]["pass"]):
        raise ValueError("The final evidence artifacts do not share the planned sources")
    return out


def package(root, replay, recount, output, full_pair=None, volunteer_transfer=None, preview_policy=None,
            preview_timing=None, preview_transport=None, streamed_preview=None, matched_bank_assessment=None,
            revision_evidence=None, systems_pilots=None, bank_calibration_audit=None, proxy_utility=None,
            completion_evidence=None):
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
    if bank_calibration_audit is not None:
        calibration = read_json(bank_calibration_audit)
        receipt = verify(bank_calibration_audit.parent)
        if (matched_bank_assessment is None or calibration["baseline_study_id"] != study_id
            or calibration["external_study_id"] != matched["external_study_id"]
            or receipt["inputs"]["baseline"] != digest(p)
            or receipt["inputs"]["matched_assessment"] != digest(matched_bank_assessment)
            or receipt["inputs"]["paired_queries"] != digest(matched_bank_assessment.with_name("paired_scores.parquet"))
            or receipt["outputs"]["bank_calibration_audit.json"] != digest(bank_calibration_audit)):
            raise ValueError("Package the calibration audit with the exact matched-bank query scores")
    if proxy_utility is not None:
        proxy = read_json(proxy_utility)
        receipt = verify(proxy_utility.parent)
        if (proxy["baseline_study_id"] != study_id or proxy["designation"] != "development proxy"
            or receipt["inputs"]["baseline"] != digest(p)
            or receipt["outputs"].get(proxy_utility.name) != digest(proxy_utility)):
            raise ValueError("Development utility evidence does not use the frozen familiar split")
        if "cohort_manifest" in receipt["inputs"] and (
            revision_evidence is None or receipt["inputs"]["cohort_manifest"] != digest(revision_evidence[0] / "run_manifest.json")
        ):
            raise ValueError("Package the fresh-capacity check with its verified GZD-8 cohort ledger")
    revised = []
    if revision_evidence is not None:
        if volunteer_transfer is None or streamed_preview is None or preview_policy is None:
            raise ValueError("Revised evidence requires the external, preview and streaming receipts")
        revised = revision_directories(revision_evidence, p, volunteer_transfer[1], streamed_preview, preview_policy)
    if systems_pilots is not None and any(read_json(path)["study_id"] != study_id for path in systems_pilots):
        raise ValueError("Systems pilot does not match the frozen study")
    completed = []
    if completion_evidence is not None:
        if streamed_preview is None:
            raise ValueError("Package final evidence with the archived streaming comparison")
        completed = final_evidence(completion_evidence, p, streamed_preview)
    timeline = historical_timeline(root, study_id, protocol)
    figures = figure_sources(summary, protocol["config"], evaluation["ranks.parquet"], encodings)
    html = link_atlas(atlas["index.html"].read_text(encoding="utf-8"), figures, case_data)
    if revision_evidence is not None:
        position = html.index("</nav>")
        html = html[:position] + (
            '<p><a href="../evidence/index.json">Evidence index</a> · '
            '<a href="../evidence/revision/figures/review_yield.png">Per-seed review yield</a> · '
            '<a href="../evidence/revision/figures/withheld_turnover.png">Withheld membership changes</a> · '
            '<a href="../evidence/revision/figures/cohort_rate.png">Cohort size and paired loss</a> · '
            '<a href="../evidence/revision/figures/transport_variability.png">Paired transport runs</a></p>'
        ) + html[position:]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    source = subprocess.check_output(["git", "archive", "--format=zip", revision])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid4().hex}.tmp")
    try:
        with ZipFile(BytesIO(source)) as tracked, ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=3) as bundle:
            for name in tracked.namelist():
                if not name.endswith("/"):
                    bundle.writestr(name, tracked.read(name))
            bundle.writestr("PACKAGE.md", "# Lossy Universe course submission\n\n"
                            "Extract the archive and start with the [demo walkthrough](DEMO.md). "
                            "The [course report](COURSE_REPORT.md) describes the full study. "
                            "The [evidence index](evidence/index.json) links claims to archived files.\n")
            bundle.writestr("evidence/historical/timeline.json", json.dumps(timeline, indent=2, sort_keys=True))
            bundle.write(p, "evidence/historical/frozen_protocol.json")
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
                for name, evidence in zip(("freeze_manifest", "evaluation_manifest"), volunteer_transfer[:2], strict=True):
                    path = evidence.parent / "run_manifest.json"
                    if path.is_file():
                        if verify(evidence.parent)["outputs"].get(evidence.name) != digest(evidence):
                            raise ValueError(f"Invalid external receipt for {evidence}")
                        bundle.write(path, f"evidence/external-transfer/{name}.json")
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
            if bank_calibration_audit is not None:
                for name in ("bank_calibration_audit.json", "validation_scores.parquet",
                             "alarm_matrix.parquet", "run_manifest.json"):
                    bundle.write(bank_calibration_audit.parent / name, f"evidence/calibration/{name}")
            if proxy_utility is not None:
                for name in ("proxy_utility.json", "proxy_pool_membership.parquet", "proxy_query_scores.parquet",
                             "proxy_queue_metrics.parquet", "proxy_review_members.parquet", "run_manifest.json"):
                    bundle.write(proxy_utility.parent / name, f"evidence/proxy-utility/{name}")
            bundle.write(recount, "evidence/independent_queue_recount.json")
            bundle.write(replay_json, "evidence/queue-replay/queue_replay.json")
            bundle.write(members_csv, "evidence/queue-replay/queue_membership.csv")
            for name, path in pilot.items():
                bundle.write(path, f"evidence/development/{name}")
            for name, path in revised:
                bundle.write(path, name.as_posix())
            for name, path in completed:
                bundle.write(path, name)
            if systems_pilots is not None:
                for name, path in zip(("exact_search", "npu"), systems_pilots, strict=True):
                    bundle.write(path, f"evidence/systems/{name}.json")
        with ZipFile(temporary, "a", ZIP_DEFLATED, compresslevel=3) as bundle:
            index = evidence_index(bundle, revision, study_id, transfer["study_id"] if volunteer_transfer else None,
                                   figures, revision_evidence[2] if revision_evidence else None)
            bundle.writestr(INDEX, json.dumps(index, indent=2, sort_keys=True))
        with ZipFile(temporary) as bundle:
            links = AtlasLinks()
            links.feed(bundle.read("atlas/index.html").decode("utf-8"))
            verify_members(bundle)
            if not links.paths <= set(bundle.namelist()) or not links.anchors <= links.ids:
                raise ValueError("Invalid archive contents or atlas links")
            required = {"DEMO.md", "COURSE_REPORT.md", "uv.lock", "scripts/replay_queue.py"}
            if not required <= set(bundle.namelist()):
                raise ValueError("Commit the handoff source and demo guide before packaging")
        archive_sha256 = digest(temporary)
        sidecar = output.with_suffix(output.suffix + ".sha256")
        temporary_sidecar = temporary.with_suffix(".sha256")
        try:
            temporary_sidecar.write_text(f"{archive_sha256}  {output.name}\n", encoding="ascii")
            temporary.replace(output)
            temporary_sidecar.replace(sidecar)
        finally:
            temporary_sidecar.unlink(missing_ok=True)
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
    parser.add_argument("--revision-evidence", type=Path, nargs=3, metavar=("COHORT", "QUEUES", "FIGURES"))
    parser.add_argument("--systems-pilots", type=Path, nargs=2, metavar=("EXACT_SEARCH", "NPU"))
    parser.add_argument("--bank-calibration-audit", type=Path)
    parser.add_argument("--proxy-utility", type=Path)
    parser.add_argument("--completion-evidence", type=Path, nargs=6,
                        metavar=("SEARCH", "TRACE", "PLAN", "COHORT", "VERDICT", "POLICY"))
    args = parser.parse_args()
    package(args.study.resolve(), args.queue_replay, args.recount, args.output, args.full_pair, args.volunteer_transfer,
            args.preview_policy, args.preview_timing, args.preview_transport, args.streamed_preview,
            args.matched_bank_assessment, args.revision_evidence, args.systems_pilots, args.bank_calibration_audit,
            args.proxy_utility, args.completion_evidence)


if __name__ == "__main__":
    main()
