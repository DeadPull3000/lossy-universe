"""Compare buffered and batched streaming TCP for the frozen external preview policies."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import socket
from statistics import median
from time import perf_counter_ns, sleep

import numpy as np
from threadpoolctl import threadpool_limits

from lossy_universe.artifacts import Store, digest, read_json, read_table, save_json, verify
from lossy_universe.codecs import decode, encode
from lossy_universe.detection import normalise
from lossy_universe.models import batches, predict
from lossy_universe.pipeline import FrozenRun, Scorer

from benchmark_preview_transport import LENGTH, MAX_IMAGE, network_pass, read_exact, read_request, request_message, send_paced
from evaluate_volunteer_transfer import hash_script
from exact_search import ExactSearch
from score_volunteer_rates import upstream


def one_ahead(executor, groups, work):
    """Schedule at most one next batch while the caller consumes a completed batch."""
    groups = iter(groups)
    first = next(groups, None)
    if first is None:
        return
    pending = executor.submit(work, first)
    for group in groups:
        ready = pending.result()
        pending = executor.submit(work, group)
        yield ready
    yield pending.result()


def serve_streamed(peer, messages, lookup, images, recipes, mbps, half_rtt, *, batch_size):
    read_encode_ns = send_ns = 0
    with peer, ThreadPoolExecutor(max_workers=1) as encoder:
        for _ in range(messages):
            recipe_name, indices = read_request(peer, lookup)
            sleep(half_rtt)
            recipe = recipes[recipe_name]

            def frame_batch(indices):
                start = perf_counter_ns()
                parts = []
                for index in indices:
                    payload = encode(np.array(images[index], copy=True), recipe)
                    parts.extend((LENGTH.pack(len(payload)), payload))
                data = b"".join(parts)
                return data, perf_counter_ns() - start

            for ordinal, (data, encode_ns) in enumerate(one_ahead(encoder, batches(indices, batch_size), frame_batch)):
                read_encode_ns += encode_ns
                if ordinal == 0:
                    sleep(half_rtt)
                start = perf_counter_ns()
                send_paced(peer, data, mbps)
                send_ns += perf_counter_ns() - start
    return {"sender_read_encode_ns": read_encode_ns, "sender_paced_write_ns": send_ns}


def receive_streamed(peer, indices, recipe_name, keys, run, scorer, search, mbps, accounting):
    started = perf_counter_ns()
    message = request_message(recipe_name, [keys[i] for i in indices])
    send_paced(peer, message, mbps)
    accounting["requests"] += 1
    accounting["request_bytes"] += len(message)

    def read_group(indices):
        frames = []
        for _ in indices:
            length, = LENGTH.unpack(read_exact(peer, LENGTH.size))
            if not 0 < length <= MAX_IMAGE:
                raise ValueError("Invalid encoded response length")
            frames.append(read_exact(peer, length))
        return frames, perf_counter_ns()

    scores = []
    recipe = run.recipes[recipe_name]
    with ThreadPoolExecutor(max_workers=1) as reader:
        try:
            for frames, received in one_ahead(reader, batches(indices, run.config.batch_size), read_group):
                accounting["response_framing_bytes"] += LENGTH.size * len(frames)
                accounting["payload_bytes"] += sum(map(len, frames))
                start = perf_counter_ns()
                rgb = [decode(payload, recipe, run.config.size) for payload in frames]
                features = predict(scorer.model, rgb, scorer.info["means"], scorer.info["std"], scorer.device)[1]
                scores.extend(search.query(normalise(features), run.config.neighbours)[0][:, -1])
                accounting["decode_infer_score_ns"] += perf_counter_ns() - start
        except BaseException:
            # Release a pending read before waiting for the reader thread if decode/inference failed.
            try:
                peer.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            raise
    accounting["request_to_last_byte_ns"] += received - started
    return scores


def median_timings(rows):
    return {key.removesuffix("_ns"): median(row[key] for row in rows) / 1e6 for key in (
        "whole_ns", "sender_read_encode_ns", "sender_paced_write_ns",
        "request_to_last_byte_ns", "decode_infer_score_ns", "rank_ns",
    )}


def benchmark(run, pixels, local, historical, out):
    config = historical["config"]
    scorer = Scorer(run._model(local["seed"]), run.config)
    search = ExactSearch(scorer.bank, scorer.ids)
    ids = [row["object_id"] for row in read_table(pixels / "payloads.parquet", ("object_id",))]
    keys = [bytes.fromhex(key) for key in ids]
    images = np.load(pixels / "original.npy", mmap_mode="r", allow_pickle=False)
    indices = {key: i for i, key in enumerate(ids)}
    sample = np.array([indices[key] for key in local["sample_ids"]])
    if len(set(sample)) != len(sample) or images.shape != (len(ids), run.config.size, run.config.size, 3):
        raise ValueError("Invalid matched sample or image shape")
    policies = {"jpeg_95": ("jpeg_mild", 0), "jpeg_55_then_png": ("jpeg_medium", local["fetch_count"])}
    modes = {"serial": {}, "streamed": {
        "serve_response": partial(serve_streamed, batch_size=run.config.batch_size),
        "receive_response": receive_streamed,
    }}
    order = [(policy, mode) for policy in policies for mode in modes]
    stable = ("queue_ids", "payload_bytes", "requests", "wire_application_bytes",
              "request_bytes", "response_framing_bytes")
    matrix = []
    with threadpool_limits(limits=run.config.threads):
        for link in historical["links"]:
            measured = {pair: [] for pair in order}
            for repeat in range(config["warmup_passes"] + config["repeats"]):
                offset = repeat % len(order)
                for policy, mode in order[offset:] + order[:offset]:
                    row = network_pass(run, scorer, search, images, ids, keys, sample, *policies[policy],
                                       local["budget"], link, **modes[mode])
                    reference = link["profiles"][policy]["passes"][0]
                    if any(row[key] != reference[key] for key in stable):
                        raise ValueError(f"{mode} changed the {policy} queue or application byte accounting")
                    if repeat >= config["warmup_passes"]:
                        measured[policy, mode].append(row)
                print(f"{link['mbps']} Mbps, {link['rtt_ms']} ms RTT: matched pass {repeat + 1} complete", flush=True)
            profiles = {}
            for policy in policies:
                serial, streamed = (measured[policy, mode] for mode in ("serial", "streamed"))
                serial_ms, streamed_ms = (median_timings(rows) for rows in (serial, streamed))
                profiles[policy] = {
                    "median_serial_ms": serial_ms, "median_streamed_ms": streamed_ms,
                    "median_speedup": serial_ms["whole"] / streamed_ms["whole"],
                    "median_paired_time_saved_ms": median(
                        a["whole_ns"] - b["whole_ns"] for a, b in zip(serial, streamed, strict=True)
                    ) / 1e6,
                    "passes": {mode: measured[policy, mode] for mode in modes},
                }
            matrix.append({"mbps": link["mbps"], "rtt_ms": link["rtt_ms"], "profiles": profiles})
    save_json(out / "streamed_preview.json", {
        "study_id": local["study_id"], "sample_ids": local["sample_ids"], "seed": local["seed"],
        "queue_budget": local["budget"], "refetch_count": local["fetch_count"], "config": config,
        "batch_size": run.config.batch_size, "maximum_lookahead_batches_per_worker": 1,
        "measurement_note": "stage intervals overlap in streaming mode and are not additive",
        "wire_equivalence": "every pass matches the historical TCP queue, request count and application bytes",
        "links": matrix,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "transfer", "local-timing", "transport", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    report, _, pixels, _, _ = upstream(args.transfer)
    local_manifest = verify(args.local_timing.parent)
    transport_manifest = verify(args.transport.parent)
    local, historical = (read_json(path) for path in (args.local_timing, args.transport))
    run = FrozenRun(args.baseline)
    if (report["baseline_study_id"] != run.study_id
        or not report["study_id"] == local["study_id"] == historical["study_id"]
        or local_manifest["inputs"]["pixel_stage_sha256"] != digest(pixels / "run_manifest.json")
        or transport_manifest["inputs"]["local_timing_sha256"] != digest(args.local_timing)
        or local["sample_ids"] != historical["sample_ids"]):
        raise ValueError("The transport, local timing and external source artifacts must match")
    inputs = {"local_timing_sha256": digest(args.local_timing), "transport_sha256": digest(args.transport),
              "scripts": {name: hash_script(name) for name in (
                  Path(__file__).name, "benchmark_preview_transport.py", "exact_search.py",
              )}}
    output = Store(args.output, "matched serial and streamed TCP").run(
        "streaming", inputs, lambda out: benchmark(run, pixels, local, historical, out),
    )
    print(output / "streamed_preview.json")


if __name__ == "__main__":
    main()
