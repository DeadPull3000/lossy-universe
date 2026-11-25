"""Independently check a timed MSP run against the verified course archive."""

import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import pyarrow.parquet as pq

from verify_course_evidence import sha256_file, verify_members


TIMED_FIELDS = (
    "connection_setup_ns", "sender_read_encode_ns", "sender_paced_write_ns", "request_to_last_byte_ns",
    "decode_ns", "infer_ns", "msp_ns", "rank_ns", "whole_ns",
)


def demand(condition, message):
    if not condition:
        raise ValueError(message)


def archived_baseline(archive, inputs):
    completion = "evidence/completion/"
    names = {"baseline": "evidence/historical/frozen_protocol.json",
             "cohort": completion + "cohort/external_protocol.json",
             "verdict": completion + "prospective/prospective_utility.json",
             "policy": completion + "policy/prospective_policy.json"}
    with ZipFile(archive) as bundle:
        index = verify_members(bundle)
        expected_sources = names | {"scores": "evidence/followup/inputs/score_index/prospective_scores.json"}
        demand(all(inputs[name] == index["members_sha256"][path] for name, path in expected_sources.items()),
               "The timed run is not linked to the bundled prospective records")
        score_index = json.loads(bundle.read(expected_sources["scores"]))
        demand(inputs["pixels"] == score_index["pixels"], "The timed pixel receipt differs from the prospective source")
        table = lambda path: pq.read_table(BytesIO(bundle.read(completion + path))).to_pylist()
        policy = json.loads(bundle.read(names["policy"]))
        custody = table("cohort/custody.parquet")
        labels = {r["object_id"]: r["class_id"] for r in custody}
        sizes = {r["object_id"]: r["png_bytes"] for r in table("prospective/png_controls.parquet")}
        rgb = table("prospective/query_scores.parquet")
        jpg = table("policy/jpeg_scores.parquet")
    demand(len(custody) == len(labels) and labels.keys() == sizes.keys(), "Unexpected custody or PNG control coverage")
    return labels, sizes, rgb, jpg, policy


def verify_row(row, config, ids, labels, reference, sizes, payload_hashes, expected_queue, expected_hits):
    trace, = row["requests_trace"]
    scores = trace["scores"]
    sizes_sent = row["image_bytes"]
    n = len(ids)
    demand(row["requests"] == 1 and trace["encoding"] == row["condition"] and trace["ids"] == ids
           and len(scores) == len(sizes_sent) == len(row["image_payload_sha256"]) == n
           and all(isfinite(x) for x in scores), "Invalid request trace")
    expected_sizes = [sizes[key] for key in ids]
    request_bytes, framing_bytes = 3 + 32 * n, 4 * n
    demand(sizes_sent == expected_sizes and row["payload_bytes"] == sum(sizes_sent)
           and row["request_bytes"] == request_bytes and row["response_framing_bytes"] == framing_bytes
           and row["wire_application_bytes"] == sum(sizes_sent) + request_bytes + framing_bytes
           and all(trace[key] == row[key] for key in (
               "payload_bytes", "request_bytes", "response_framing_bytes", "request_to_last_byte_ns",
               "decode_infer_score_ns",
           )), "Application byte accounting does not reproduce")
    demand(row["image_payload_sha256"] == payload_hashes, "Payload identity changed in the timed run")
    order = sorted(zip(ids, scores, strict=True), key=lambda pair: (-pair[1], pair[0]))
    queue = [key for key, _ in order[:config["review_budget"]]]
    demand(queue == expected_queue == row["queue_ids"] and sum(labels[key] < 2 for key in queue) == expected_hits,
           "Timed queue, order or withheld count differs from its reference")
    error = max(abs(value - reference[key]) for key, value in order)
    demand(error == row["max_absolute_msp_error"] and error <= config["score_max_absolute_error"],
           "The timed MSP scores exceed the locked tolerance")
    floor = row["wire_application_bytes"] * 8000 / config["link"]["mbps"] + config["link"]["rtt_ms"] * 1e6
    demand(floor == row["link_floor_ns"] <= row["whole_ns"]
           and 0 <= trace["request_started_ns"] <= trace["scores_ready_ns"]
           <= trace["ranking_complete_ns"] <= row["whole_ns"]
           and all(isinstance(row[field], int) and row[field] >= 0 for field in TIMED_FIELDS)
           and row["decode_ns"] + row["infer_ns"] + row["msp_ns"] <= row["decode_infer_score_ns"],
           "Timing boundaries or paced byte floor do not reconcile")


def verify(timing, archive):
    receipt = json.loads(timing.with_name("run_manifest.json").read_text(encoding="utf-8"))
    timer_sha = sha256_file(timing)
    demand(receipt["stage"] == "gzd5-msp-transport" and receipt["status"] == "complete"
           and receipt["outputs"] == {timing.name: timer_sha}, "Timing file does not match its receipt")
    report = json.loads(timing.read_text(encoding="utf-8"))
    config = report["config"]
    config_bytes = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    config_hash = sha256(config_bytes).hexdigest()
    demand(report["config"] == receipt["inputs"]["config"]
           and config_hash == report["config_fingerprint"] == receipt["inputs"]["config_fingerprint"],
           "The delivered config does not match the locked timing run")
    labels, png_sizes, rgb, jpg, policy = archived_baseline(archive, receipt["inputs"])
    ids = sorted(labels)
    demand(report["study_id"] == config["study_id"] == policy["study_id"] and config["scorer"] == "msp"
           and config["conditions"] == ["png", "jpeg_mild"] and policy["quality"] == 95
           and report["sample_ids"] == ids and report["png_exact_pixel_controls"] == len(ids) == config["candidate_count"],
           "The timed source does not match the frozen MSP workload")
    results = report["passes"] + report["warmups"]
    refs = {}
    for seed in config["seeds"]:
        metric, = [r for r in policy["queue_metrics"] if r["seed"] == seed]
        original = {r["object_id"]: r["msp"] for r in rgb if r["seed"] == seed}
        compressed = {r["object_id"]: r for r in jpg if r["seed"] == seed}
        k = config["review_budget"]
        refs[seed, "png"] = (
            original, png_sizes, sorted(ids, key=lambda key: (-original[key], key))[:k], metric["original_hits"],
        )
        refs[seed, "jpeg_mild"] = (
            {key: value["msp"] for key, value in compressed.items()},
            {key: value["jpeg_bytes"] for key, value in compressed.items()}, metric["jpeg_queue_ids"], metric["jpeg_hits"],
        )
    png_hashes = next(r["image_payload_sha256"] for r in report["warmups"] if r["condition"] == "png")
    demand(len(png_hashes) == len(ids) and all(len(bytes.fromhex(value)) == 32 for value in png_hashes),
           "Malformed PNG payload hashes")
    jpeg_hashes = {r["object_id"]: r["jpeg_sha256"] for r in jpg if r["seed"] == config["seeds"][0]}
    grouped = defaultdict(list)
    for row in results:
        seed, condition = row["seed"], row["condition"]
        scores, sizes, queue, hits = refs[seed, condition]
        hashes = png_hashes if condition == "png" else [jpeg_hashes[key] for key in ids]
        verify_row(row, config, ids, labels, scores, sizes, hashes, queue, hits)
        grouped[seed, row["pair"]].append(row)
    demand(all(row["pair"] == 0 for row in report["warmups"])
           and all(row["pair"] > 0 for row in report["passes"]), "Startup and timed rows were mixed")
    pairs, gains_with_setup = [], []
    repeats = config["measured_pairs_per_seed"]
    demand(set(grouped) == {(seed, p) for seed in config["seeds"] for p in range(repeats + 1)},
           "Timing blocks are incomplete")
    for i, seed in enumerate(config["seeds"]):
        for pair in range(repeats + 1):
            block = sorted(grouped[seed, pair], key=lambda row: row["order"])
            order = config["conditions"][::(-1 if (i + pair) % 2 else 1)]
            demand([r["order"] for r in block] == [1, 2] and [r["condition"] for r in block] == order,
                   "Timing row order differs from the locked design")
            if pair:
                arms = {row["condition"]: row for row in block}
                png, jpeg = arms["png"], arms["jpeg_mild"]
                gain = png["whole_ns"] - jpeg["whole_ns"]
                pairs.append(dict(seed=seed, pair=pair, order=order, png=png["whole_ns"],
                                  jpeg_mild=jpeg["whole_ns"], gain_ns=gain))
                gains_with_setup.append(gain + png["connection_setup_ns"] - jpeg["connection_setup_ns"])
    gains = [row["gain_ns"] for row in pairs]
    verdict = median(gains) >= config["practical_advantage_ns"] and sum(value > 0 for value in gains) >= (
        config["minimum_faster_jpeg_pairs"])
    summary = report["summary"]
    demand(summary["pairs"] == pairs and summary["median_gain_ns"] == median(gains)
           and summary["min_gain_ns"] == min(gains) and summary["max_gain_ns"] == max(gains)
           and summary["faster_jpeg_pairs"] == sum(value > 0 for value in gains)
           and summary["practical_advantage"] == verdict
           and summary["measured_passes"] == 2 * len(gains), "The primary paired result did not reproduce")
    for seed in config["seeds"]:
        selected = [row["gain_ns"] for row in pairs if row["seed"] == seed]
        demand(summary["per_seed"][str(seed)] == dict(median_gain_ns=median(selected), min_gain_ns=min(selected),
                                                     max_gain_ns=max(selected)), "Seed-level timing summary differs")
    for condition in config["conditions"]:
        rows = [row for row in report["passes"] if row["condition"] == condition]
        demand(summary["condition_medians_ns"][condition] == {
            key: median(row[key] for row in rows) for key in TIMED_FIELDS
        }, "Stage medians differ from the raw passes")
    return dict(study_id=report["study_id"], timing_sha256=timer_sha, timing_run_id=receipt["run_id"],
                source_archive_sha256=sha256_file(archive), config_fingerprint=config_hash, candidate_count=len(ids),
                startup_passes=len(report["warmups"]), measured_passes=len(report["passes"]),
                exact_queue_orders=len(results), score_rows_checked=len(ids) * len(results),
                max_score_error=max(row["max_absolute_msp_error"] for row in results), summary=summary,
                median_gain_including_setup_ns=median(gains_with_setup))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("timing", "archive", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    receipt = verify(args.timing, args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = receipt["summary"]
    print(f"Verified {receipt['exact_queue_orders']} exact queues and {receipt['score_rows_checked']} scores.")
    print(f"Median paired gain {summary['median_gain_ns'] / 1e9:.3f} s; "
          f"JPEG faster in {summary['faster_jpeg_pairs']}/{len(summary['pairs'])} pairs.")


if __name__ == "__main__":
    main()
