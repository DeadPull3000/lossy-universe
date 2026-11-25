"""Run the frozen preview workload over paced TCP on IPv4 loopback."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import socket
from statistics import median
from struct import Struct
from time import perf_counter_ns, sleep

import numpy as np
from threadpoolctl import threadpool_limits
import yaml

from lossy_universe.artifacts import Store, digest, read_json, read_table, save_json, verify
from lossy_universe.codecs import decode, encode
from lossy_universe.detection import normalise, rank
from lossy_universe.models import batches, predict
from lossy_universe.pipeline import FrozenRun, Scorer

from evaluate_volunteer_transfer import hash_script
from exact_search import ExactSearch
from score_volunteer_rates import upstream


RECIPES = ("png", "jpeg_mild", "jpeg_medium")
REQUEST = Struct("!BH")
LENGTH = Struct("!I")
ID_BYTES = 32
MAX_IMAGE = 1024 * 1024
CHUNK = 64 * 1024


def read_exact(peer, size):
    data = bytearray(size)
    segments = memoryview(data)
    while segments:
        count = peer.recv_into(segments)
        if count == 0:
            raise EOFError(f"Socket closed with {len(segments)} bytes remaining")
        segments = segments[count:]
    return data


def request_message(recipe, keys):
    if not 0 < len(keys) <= 65535 or len(set(keys)) != len(keys) or any(len(key) != ID_BYTES for key in keys):
        raise ValueError("Invalid requested object identities")
    return REQUEST.pack(RECIPES.index(recipe), len(keys)) + b"".join(keys)


def read_request(peer, lookup):
    recipe_id, count = REQUEST.unpack(read_exact(peer, REQUEST.size))
    if recipe_id >= len(RECIPES) or not 0 < count <= len(lookup):
        raise ValueError("Invalid request header")
    data = read_exact(peer, count * ID_BYTES)
    keys = [bytes(data[i:i + ID_BYTES]) for i in range(0, len(data), ID_BYTES)]
    if len(set(keys)) != count or any(key not in lookup for key in keys):
        raise ValueError("Unrecognized or repeated requested object")
    return RECIPES[recipe_id], [lookup[key] for key in keys]


def send_paced(peer, data, mbps):
    """Pace cumulative application bytes, with one deadline across the entire message."""
    start = perf_counter_ns()
    view = memoryview(data)
    for offset in range(0, len(data), CHUNK):
        end = min(offset + CHUNK, len(data))
        deadline = start + (end * 8_000) / mbps
        while (remaining := deadline - perf_counter_ns()) > 0:
            sleep(remaining / 1e9)
        peer.sendall(view[offset:end])


def serve(peer, messages, lookup, images, recipes, mbps, half_rtt):
    read_encode_ns, send_ns = 0, 0
    with peer:
        for _ in range(messages):
            recipe_name, indices = read_request(peer, lookup)
            sleep(half_rtt)
            start = perf_counter_ns()
            frames = []
            for index in indices:
                rgb = np.array(images[index], copy=True)
                payload = encode(rgb, recipes[recipe_name])
                frames.extend((LENGTH.pack(len(payload)), payload))
            response = b"".join(frames)
            read_encode_ns += perf_counter_ns() - start
            sleep(half_rtt)
            start = perf_counter_ns()
            send_paced(peer, response, mbps)
            send_ns += perf_counter_ns() - start
    return {"sender_read_encode_ns": read_encode_ns, "sender_paced_write_ns": send_ns}


def receive_frames(peer, indices, recipe_name, keys, mbps, accounting):
    start = perf_counter_ns()
    message = request_message(recipe_name, [keys[i] for i in indices])
    send_paced(peer, message, mbps)
    frames = []
    for _ in indices:
        length, = LENGTH.unpack(read_exact(peer, LENGTH.size))
        if not 0 < length <= MAX_IMAGE:
            raise ValueError("Invalid encoded response length")
        frames.append(read_exact(peer, length))
    accounting["request_to_last_byte_ns"] += perf_counter_ns() - start
    accounting["requests"] += 1
    accounting["request_bytes"] += len(message)
    accounting["response_framing_bytes"] += LENGTH.size * len(frames)
    accounting["payload_bytes"] += sum(map(len, frames))
    return frames


def receive_scored(peer, indices, recipe_name, keys, run, scorer, search, mbps, accounting):
    frames = receive_frames(peer, indices, recipe_name, keys, mbps, accounting)
    start = perf_counter_ns()
    scores = []
    recipe = run.recipes[recipe_name]
    for group in batches(frames, run.config.batch_size):
        rgb = [decode(payload, recipe, run.config.size) for payload in group]
        features = predict(scorer.model, rgb, scorer.info["means"], scorer.info["std"], scorer.device)[1]
        scores.extend(search.query(normalise(features), run.config.neighbours)[0][:, -1])
    accounting["decode_infer_score_ns"] += perf_counter_ns() - start
    return scores


def network_pass(run, scorer, search, images, ids, keys, sample, recipe, fetch, budget, link, *,
                 serve_response=serve, receive_response=receive_scored, trace_requests=False, measure_setup=False):
    # This listener accepts one private, in-process client. Connection setup is outside the timing window.
    lookup = {keys[i]: int(i) for i in sample}
    mbps, rtt_ms = link["mbps"], link["rtt_ms"]
    if measure_setup:
        setup_start = perf_counter_ns()
    with socket.create_server(("127.0.0.1", 0), reuse_port=False) as listener:
        listener.settimeout(10)
        client = socket.create_connection(listener.getsockname(), timeout=10)
        sender, _ = listener.accept()
    with ThreadPoolExecutor(max_workers=1) as worker, client, sender:
        for peer in (client, sender):
            peer.settimeout(90)
            peer.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if measure_setup:
            setup_ns = perf_counter_ns() - setup_start
        serving = worker.submit(serve_response, sender, 2 if fetch else 1, lookup, images, run.recipes, mbps,
                                rtt_ms / 2e3)
        accounting = dict.fromkeys(("requests", "request_bytes", "response_framing_bytes", "payload_bytes",
                                   "request_to_last_byte_ns", "decode_infer_score_ns", "rank_ns"), 0)
        trace = []

        def order(indices, condition):
            if trace_requests:
                requested = perf_counter_ns() - start
                prior = tuple(accounting[key] for key in ("request_to_last_byte_ns", "decode_infer_score_ns",
                                                         "payload_bytes", "request_bytes", "response_framing_bytes"))
            scores = receive_response(client, indices, condition, keys, run, scorer, search, mbps, accounting)
            ranked_at = perf_counter_ns()
            ranked = indices[rank(scores, [ids[i] for i in indices])]
            completed = perf_counter_ns()
            accounting["rank_ns"] += completed - ranked_at
            if trace_requests:
                trace.append((condition, indices, scores, requested, ranked_at - start, completed - start, prior,
                              tuple(accounting[key] for key in ("request_to_last_byte_ns", "decode_infer_score_ns",
                                                               "payload_bytes", "request_bytes", "response_framing_bytes"))))
            return ranked

        start = perf_counter_ns()
        queue = order(sample, recipe)
        if fetch:
            queue = order(np.sort(queue[:fetch]), "png")
        whole = perf_counter_ns() - start
        server = serving.result()
    wire = accounting["request_bytes"] + accounting["response_framing_bytes"] + accounting["payload_bytes"]
    floor = wire * 8_000 / mbps + accounting["requests"] * rtt_ms * 1e6
    if whole < floor:
        raise ValueError("The observed run missed its configured application-byte or delay floor")
    result = accounting | server | {"whole_ns": whole, "wire_application_bytes": wire, "link_floor_ns": floor,
                                   "queue_ids": [ids[i] for i in queue[:budget]]}
    if measure_setup:
        result["connection_setup_ns"] = setup_ns
    if trace_requests:
        fields = ("request_to_last_byte_ns", "decode_infer_score_ns", "payload_bytes",
                  "request_bytes", "response_framing_bytes")
        result["requests_trace"] = [
            {"encoding": coding, "ids": [ids[i] for i in requested_ids], "scores": [float(value) for value in scores],
             "request_started_ns": requested, "scores_ready_ns": ready, "ranking_complete_ns": completed,
             **{key: after - before for key, before, after in zip(fields, prior, current, strict=True)}}
            for coding, requested_ids, scores, requested, ready, completed, prior, current in trace
        ]
    return result


def benchmark(run, pixels, local, config, out):
    scorer = Scorer(run._model(local["seed"]), run.config)
    search = ExactSearch(scorer.bank, scorer.ids)
    ids = [row["object_id"] for row in read_table(pixels / "payloads.parquet", ("object_id",))]
    keys = [bytes.fromhex(key) for key in ids]
    images = np.load(pixels / "original.npy", mmap_mode="r", allow_pickle=False)
    indices = {key: i for i, key in enumerate(ids)}
    sample = np.array([indices[key] for key in local["sample_ids"]])
    if len(set(sample)) != len(sample) or images.shape != (len(ids), run.config.size, run.config.size, 3):
        raise ValueError("The matched local sample has invalid identities or pixels")
    profiles = {
        "png_all": ("png", 0), "jpeg_95": ("jpeg_mild", 0), "jpeg_55": ("jpeg_medium", 0),
        "jpeg_55_then_png": ("jpeg_medium", local["fetch_count"]),
    }
    links = []
    with threadpool_limits(limits=run.config.threads):
        for link in config["links"]:
            measured = {name: [] for name in profiles}
            for repeat in range(config["warmup_passes"] + config["repeats"]):
                cyclic = tuple(profiles)
                rotation = repeat % len(cyclic)
                for name in cyclic[rotation:] + cyclic[:rotation]:
                    row = network_pass(run, scorer, search, images, ids, keys, sample, *profiles[name], local["budget"], link)
                    if (row["payload_bytes"] != local["profiles"][name]["payload_bytes"]
                        or row["queue_ids"] != local["profiles"][name]["passes"][0]["queue_ids"]):
                        raise ValueError(f"Transport changed payload bytes or the final queue for {name}")
                    if repeat >= config["warmup_passes"]:
                        measured[name].append(row)
                print(f"{link['mbps']} Mbps, {link['rtt_ms']} ms RTT: pass {repeat + 1} complete", flush=True)
            summary = {
                name: {"median_whole_ms": median(row["whole_ns"] for row in rows) / 1e6,
                       "wire_application_bytes": rows[0]["wire_application_bytes"],
                       "application_framing_and_requests": rows[0]["wire_application_bytes"] - rows[0]["payload_bytes"],
                       "modelled_ms_from_local_timing": (
                           local["profiles"][name]["median_ns"]["whole"] + rows[0]["link_floor_ns"]
                       ) / 1e6,
                       "passes": rows}
                for name, rows in measured.items()
            }
            links.append(link | {"profiles": summary})
    save_json(out / "preview_transport.json", {
        "designation": "measured TCP loopback with application bandwidth and propagation pacing",
        "study_id": local["study_id"], "sample_ids": local["sample_ids"], "seed": local["seed"],
        "budget": local["budget"], "fetch_count": local["fetch_count"], "config": config,
        "socket": "persistent IPv4 TCP connection per timed pass", "connection_setup_timed": False,
        "wire_scope": "request headers and IDs, response frames and encoded image bytes",
        "queue_and_payload_equivalence": "every timed and warmup pass matched the local receipt",
        "links": links,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "transfer", "local-timing", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/extensions/gzd8-preview-link.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if (config["repeats"] < 1 or config["warmup_passes"] < 0 or not config["links"]
        or any(link["mbps"] <= 0 or link["rtt_ms"] < 0 for link in config["links"])):
        raise ValueError("Invalid link configuration")
    report, _, pixels, _, _ = upstream(args.transfer)
    local_receipt = verify(args.local_timing.parent)
    local = read_json(args.local_timing)
    run = FrozenRun(args.baseline)
    if (report["baseline_study_id"] != run.study_id or local["study_id"] != report["study_id"]
        or local_receipt["inputs"]["pixel_stage_sha256"] != digest(pixels / "run_manifest.json")
        or local["seed"] not in run.config.seeds):
        raise ValueError("The prior local workload and frozen inputs differ")
    inputs = {"local_timing_sha256": digest(args.local_timing), "external_study_id": report["study_id"],
              "config": config, "script_sha256": hash_script(Path(__file__).name)}
    output = Store(args.output, "controlled external preview network timing").run(
        "transport", inputs, lambda out: benchmark(run, pixels, local, config, out),
    )
    print(output / "preview_transport.json")


if __name__ == "__main__":
    main()
