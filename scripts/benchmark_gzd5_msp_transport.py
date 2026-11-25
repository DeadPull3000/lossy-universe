"""Run matched PNG and JPEG 95 delivery through the frozen GZD-5 MSP path."""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits
import torch
import yaml

from benchmark_preview_transport import ID_BYTES, LENGTH, REQUEST, network_pass, receive_frames
from evaluate_volunteer_transfer import hash_script
from lossy_universe.artifacts import Store, digest, fingerprint, read_json, read_table, save_json, verify
from lossy_universe.benchmark import process_peak_rss_bytes
from lossy_universe.codecs import decode
from lossy_universe.detection import softmax_score
from lossy_universe.models import FamiliarCNN, batches, configure_device, to_tensor
from lossy_universe.pipeline import FrozenRun
from score_volunteer_rates import find_stage
from trace_preview_transport import replay_trace


STAGE_FIELDS = (
    "connection_setup_ns", "sender_read_encode_ns", "sender_paced_write_ns",
    "request_to_last_byte_ns", "decode_ns", "infer_ns", "msp_ns", "rank_ns", "whole_ns",
)


def read_committed(path):
    receipt = verify(path.parent)
    if receipt["outputs"].get(path.name) != digest(path):
        raise ValueError(f"Missing committed source for {path.name}")
    return read_json(path), receipt


def references(cohort_path, verdict_path, policy_path):
    cohort, _ = read_committed(cohort_path)
    verdict, verdict_receipt = read_committed(verdict_path)
    policy, policy_receipt = read_committed(policy_path)
    cohort_sha = digest(cohort_path)
    if (cohort["study_id"] != verdict["study_id"] or cohort["study_id"] != policy["study_id"]
        or verdict_receipt["inputs"]["cohort"] != cohort_sha or policy_receipt["inputs"]["cohort"] != cohort_sha
        or policy_receipt["inputs"]["verdict"] != digest(verdict_path)
        or policy["status"] != "evaluated" or not policy["passes_policy_gate"]):
        raise ValueError("MSP timing requires the same passing prospective cohort and policy")
    original = read_table(verdict_path.with_name("query_scores.parquet"), ("seed", "object_id"))
    compressed = read_table(policy_path.with_name("jpeg_scores.parquet"), ("seed", "object_id"))
    controls = read_table(verdict_path.with_name("png_controls.parquet"), ("object_id",))
    frozen = {}
    ids = [row["object_id"] for row in controls]
    for metrics in policy["queue_metrics"]:
        seed = metrics["seed"]
        prior = {r["object_id"]: r["msp"] for r in original if r["seed"] == seed}
        jpeg = {r["object_id"]: r for r in compressed if r["seed"] == seed}
        if set(prior) != set(ids) or set(jpeg) != set(ids):
            raise ValueError("Reference score identities differ")
        frozen[seed] = {
            "png": {"scores": [prior[key] for key in ids],
                    "queue": sorted(ids, key=lambda key: (-prior[key], key))[:verdict["review_budget"]],
                    "sizes": [row["png_bytes"] for row in controls], "hits": metrics["original_hits"]},
            "jpeg_mild": {"scores": [jpeg[key]["msp"] for key in ids], "queue": metrics["jpeg_queue_ids"],
                          "sizes": [jpeg[key]["jpeg_bytes"] for key in ids], "hits": metrics["jpeg_hits"],
                          "hashes": [jpeg[key]["jpeg_sha256"] for key in ids]},
        }
    if (policy["quality"] != 95 or sum(row["png_bytes"] for row in controls) != policy["png_bytes"]
        or any(sum(arms["jpeg_mild"]["sizes"]) != policy["jpeg_bytes"] for arms in frozen.values())):
        raise ValueError("The prospective byte counts or recipe differ")
    if digest(cohort_path.with_name("custody.parquet")) != cohort["custody_sha256"]:
        raise ValueError("Frozen custody differs")
    labels = {row["object_id"]: row["class_id"]
              for row in read_table(cohort_path.with_name("custody.parquet"), ("object_id",))}
    if set(labels) != set(ids) or ids != sorted(ids) or len(ids) != cohort["n"]:
        raise ValueError("Candidate order and frozen membership differ")
    return cohort, ids, labels, frozen


class MSPReceiver:
    def __init__(self, model, info, device):
        self.model, self.info, self.device = model, info, device
        self.frames = None
        self.timings = dict.fromkeys(("decode_ns", "infer_ns", "msp_ns"), 0)

    def __call__(self, peer, indices, condition, keys, run, scorer, search, mbps, accounting):
        if scorer is not None or search is not None or self.frames is not None:
            raise ValueError("The MSP path accepts one request and does not use a reference bank")
        self.frames = receive_frames(peer, indices, condition, keys, mbps, accounting)
        recipe, size = run.recipes[condition], run.config.size
        start = perf_counter_ns()
        scores = []
        for group in batches(self.frames, run.config.batch_size):
            tick = perf_counter_ns()
            images = [decode(payload, recipe, size) for payload in group]
            decoded = perf_counter_ns()
            with torch.inference_mode():
                inputs = to_tensor(images, self.info["means"], self.info["std"], self.model.input_layout)
                logits, _ = self.model(inputs.to(self.device))
                logits = logits.cpu().numpy()
            inferred = perf_counter_ns()
            if not np.isfinite(logits).all():
                raise ValueError("MSP logits are nonfinite")
            scores.extend(softmax_score(logits))
            scored = perf_counter_ns()
            self.timings["decode_ns"] += decoded - tick
            self.timings["infer_ns"] += inferred - decoded
            self.timings["msp_ns"] += scored - inferred
        accounting["decode_infer_score_ns"] += perf_counter_ns() - start
        return scores


def check_pass(row, ids, label_map, reference, config):
    condition = row["condition"]
    replay_trace(row, ids, condition, 0, config["review_budget"])
    received = row["requests_trace"][0]["scores"]
    error = max(abs(a - b) for a, b in zip(received, reference["scores"], strict=True))
    expected_wire = sum(reference["sizes"]) + REQUEST.size + (ID_BYTES + LENGTH.size) * len(ids)
    if (not np.isfinite(received).all() or error > config["score_max_absolute_error"]
        or row["queue_ids"] != reference["queue"] or row["image_bytes"] != reference["sizes"]
        or row["payload_bytes"] != sum(reference["sizes"]) or row["wire_application_bytes"] != expected_wire
        or row["request_bytes"] != REQUEST.size + len(ids) * ID_BYTES
        or row["response_framing_bytes"] != len(ids) * LENGTH.size
        or sum(label_map[key] < 2 for key in row["queue_ids"]) != reference["hits"]
        or any(row[key] < 0 for key in STAGE_FIELDS)
        or row["decode_ns"] + row["infer_ns"] + row["msp_ns"] > row["decode_infer_score_ns"]):
        raise ValueError(f"Timed payload, score or queue disagrees with frozen {condition} evidence")
    if condition == "jpeg_mild" and row["image_payload_sha256"] != reference["hashes"]:
        raise ValueError("A timed JPEG payload hash differs from the prospective record")
    return error


def pass_order(seed_index, pair):
    arm = ("png", "jpeg_mild")
    return arm if (seed_index + pair) % 2 == 0 else arm[::-1]


def summarize(passes, config):
    arms = tuple(config["conditions"])
    result = {"pairs": [], "per_seed": {}, "condition_medians_ns": {}, "measured_passes": len(passes)}
    for seed in config["seeds"]:
        rows = [row for row in passes if row["seed"] == seed]
        if len(rows) != 2 * config["measured_pairs_per_seed"]:
            raise ValueError(f"Incomplete measured pairs for seed {seed}")
        for pair in range(1, config["measured_pairs_per_seed"] + 1):
            block = sorted([row for row in rows if row["pair"] == pair], key=lambda row: row["order"])
            expected = pass_order(config["seeds"].index(seed), pair)
            if tuple(row["condition"] for row in block) != expected or [r["order"] for r in block] != [1, 2]:
                raise ValueError("Paired policy order differs from the locked schedule")
            timing = {row["condition"]: row["whole_ns"] for row in block}
            result["pairs"].append(dict(seed=seed, pair=pair, order=list(expected), **timing,
                                        gain_ns=timing["png"] - timing["jpeg_mild"]))
        gains = [row["gain_ns"] for row in result["pairs"] if row["seed"] == seed]
        result["per_seed"][str(seed)] = dict(median_gain_ns=median(gains), min_gain_ns=min(gains), max_gain_ns=max(gains))
    if len(passes) != 2 * len(result["pairs"]):
        raise ValueError("Unexpected measured rows")
    gains = [row["gain_ns"] for row in result["pairs"]]
    for condition in arms:
        rows = [r for r in passes if r["condition"] == condition]
        result["condition_medians_ns"][condition] = {key: median(row[key] for row in rows) for key in STAGE_FIELDS}
    result.update(median_gain_ns=median(gains), min_gain_ns=min(gains), max_gain_ns=max(gains),
                  faster_jpeg_pairs=sum(gain > 0 for gain in gains))
    result["practical_advantage"] = (result["median_gain_ns"] >= config["practical_advantage_ns"]
                                    and result["faster_jpeg_pairs"] >= config["minimum_faster_jpeg_pairs"])
    return result


def load_msp(run, seed, device):
    start = perf_counter_ns()
    directory = run._model(seed)
    info = read_json(directory / "model.json")
    model = FamiliarCNN(info["widths"], info["embedding_dim"], len(info["labels"]), info["memory_format"]).to(device)
    model.load_state_dict(torch.load(directory / "checkpoint.pt", weights_only=True, map_location=device))
    model.eval()
    if device.type == "xpu":
        torch.xpu.synchronize(device)
    return model, info, perf_counter_ns() - start


def run_block(run, images, ids, labels, frozen, config):
    device = configure_device(run.config)
    keys = [bytes.fromhex(key) for key in ids]
    sample = np.arange(len(ids))
    passes, warmups, pixel_parity, setup = [], [], None, {}
    watch_memory = (device.type == "xpu" and hasattr(torch.xpu, "reset_peak_memory_stats")
                    and hasattr(torch.xpu, "max_memory_allocated"))
    with threadpool_limits(limits=run.config.threads):
        for i, seed in enumerate(config["seeds"]):
            model, info, layout_ns = load_msp(run, seed, device)
            setup[str(seed)] = layout_ns
            for pair in range(config["measured_pairs_per_seed"] + 1):
                for order, condition in enumerate(pass_order(i, pair), 1):
                    receiver = MSPReceiver(model, info, device)
                    if watch_memory:
                        torch.xpu.reset_peak_memory_stats(device)
                    row = network_pass(run, None, None, images, ids, keys, sample, condition, 0,
                                       config["review_budget"], config["link"], receive_response=receiver,
                                       trace_requests=True, measure_setup=True)
                    allocation = int(torch.xpu.max_memory_allocated(device)) if watch_memory else None
                    frames = receiver.frames
                    hashes = [sha256(payload).hexdigest() for payload in frames]
                    if condition == "png":
                        if pixel_parity is None:
                            for source, frame in zip(images, frames, strict=True):
                                if not np.array_equal(source, decode(frame, run.recipes["png"], run.config.size)):
                                    raise ValueError("Timed PNG changed the qualified pixels")
                            pixel_parity = hashes
                        elif hashes != pixel_parity:
                            raise ValueError("Timed PNG payload digests changed between passes")
                    row.update(receiver.timings, seed=seed, pair=pair, order=order, condition=condition,
                               image_bytes=list(map(len, frames)), image_payload_sha256=hashes,
                               accelerator_peak_tensor_bytes=allocation)
                    row["max_absolute_msp_error"] = check_pass(row, ids, labels, frozen[seed][condition], config)
                    (passes if pair else warmups).append(row)
                    del frames, receiver
                print(f"Seed {seed}: {'startup' if pair == 0 else f'measured pair {pair}'} verified", flush=True)
            del model
    return dict(study_id=config["study_id"], config=config, config_fingerprint=fingerprint(config), sample_ids=ids,
                timing_scope="serial encode-on-request, request start through top-50 scoring and ranking",
                setup_scope="new loopback listener, connection, accept and socket options measured separately",
                cache_scope="one startup pair per seed retained separately; OS page cache unmanaged",
                memory_scope="lifetime process peak RSS; XPU peak allocated tensor bytes reset per pass with resident model",
                sender_scope="source memmap read, codec, frame assembly and paced socket write",
                infer_scope="preprocessing, input transfer, forward and synchronized logits transfer; no bank or kNN",
                link_overhead_scope="application payload, request IDs and length framing; TCP/IP headers not counted",
                process_peak_rss_bytes=process_peak_rss_bytes(), model_setup_ns_by_seed=setup,
                png_exact_pixel_controls=len(pixel_parity), passes=passes, warmups=warmups,
                summary=summarize(passes, config))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "cohort", "scores", "verdict", "policy", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/extensions/gzd5-msp-transport.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run = FrozenRun(args.baseline)
    cohort, ids, labels, frozen = references(args.cohort, args.verdict, args.policy)
    score_index, _ = read_committed(args.scores)
    base = digest(args.baseline)
    if (score_index["baseline"] != base or score_index["external"] != digest(args.cohort)
        or read_json(args.verdict.parent / "run_manifest.json")["inputs"]["scores"] != digest(args.scores)
        or config["conditions"] != ["png", "jpeg_mild"] or run.recipes["jpeg_mild"]["quality"] != 95
        or config["scorer"] != "msp" or config["study_id"] != cohort["study_id"]
        or config["seeds"] != list(run.config.seeds) or set(config["seeds"]) != set(frozen)
        or config["batch_size"] != run.config.batch_size or config["candidate_count"] != len(ids)
        or config["review_budget"] != cohort["review_budget"] or config["warmup_pairs_per_seed"] != 1
        or config["delivery"] != "serial_encode_on_request"
        or config["primary_contrast"] != "png_minus_jpeg95_request_start_to_ranked_queue"
        or config["measured_pairs_per_seed"] < 2 or config["measured_pairs_per_seed"] % 2
        or not 1 <= config["minimum_faster_jpeg_pairs"] <= len(frozen) * config["measured_pairs_per_seed"]
        or config["practical_advantage_ns"] <= 0 or config["score_max_absolute_error"] < 0
        or config["link"]["mbps"] <= 0 or config["link"]["rtt_ms"] < 0):
        raise ValueError("Timing plan differs from the locked cohort, scorer or paired benchmark protocol")
    stage, receipt = find_stage(args.scores.resolve().parents[2], "prospective-pixels", score_index["pixels"])
    if (receipt["inputs"]["external"] != digest(args.cohort)
        or digest(stage / "controls.parquet") != digest(args.verdict.with_name("png_controls.parquet"))):
        raise ValueError("Timed source pixels differ from the prospective control")
    prepared = np.load(stage / "original.npy", mmap_mode="r", allow_pickle=False)
    if prepared.shape != (len(ids), run.config.size, run.config.size, 3) or prepared.dtype != np.uint8:
        raise ValueError("Prospective pixel dimensions or dtype differ")
    inputs = {key: digest(getattr(args, key)) for key in ("baseline", "cohort", "scores", "verdict", "policy")}
    inputs.update(config=config, config_fingerprint=fingerprint(config), pixels=score_index["pixels"],
                  scripts={name: hash_script(name) for name in
                           (Path(__file__).name, "benchmark_preview_transport.py", "trace_preview_transport.py")})
    out = Store(args.output, "matched paced delivery through the frozen GZD-5 MSP policy").run(
        "gzd5-msp-transport", inputs, lambda path: save_json(
            path / "msp_transport.json", run_block(run, prepared, ids, labels, frozen, config)),
    )
    print(out / "msp_transport.json")


if __name__ == "__main__":
    main()
