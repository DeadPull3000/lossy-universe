"""Compare Arc and Intel AI Boost on familiar validation cutouts."""

import argparse
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from uuid import uuid4

import numpy as np
import torch

from lossy_universe.artifacts import digest, read_table, save_json
from lossy_universe.data import FAMILIAR, PixelStore
from lossy_universe.detection import normalise, rank
from lossy_universe.models import batches, checked_arrays, to_tensor
from lossy_universe.pipeline import FrozenRun, Scorer


def validation_sample(run, seed, per_class):
    split = run.resolve(run.protocol["split"])
    familiar = read_table(split / "familiar.parquet", ("object_id",))
    rng = np.random.default_rng(seed)
    sample = []
    for label in FAMILIAR:
        candidates = sorted(
            (row for row in familiar if row["role"] == "validation" and row["class_id"] == label),
            key=lambda row: row["object_id"],
        )
        if len(candidates) < per_class:
            raise ValueError(f"Class {label} has fewer than {per_class} familiar validation images")
        sample.extend(candidates[index] for index in rng.choice(len(candidates), per_class, replace=False))
    return sorted(sample, key=lambda row: row["object_id"])


def measure_pass(pixels, sample, batch_size, scorer, infer, layout):
    ids = [item["object_id"] for item in sample]
    elapsed = dict.fromkeys(("read", "preprocess", "cnn_with_transfer", "exact_scoring", "rank"), 0)

    def measure(stage, operation):
        start = perf_counter_ns()
        value = operation()
        elapsed[stage] += perf_counter_ns() - start
        return value

    started = perf_counter_ns()
    rows, features = [], []
    for batch in batches(sample, batch_size):
        images = measure("read", lambda: [pixels.read_rgb(item["source_row"]) for item in batch])
        inputs = measure("preprocess", lambda: to_tensor(
            images, scorer.info["means"], scorer.info["std"], layout))
        logits, embeddings = measure("cnn_with_transfer", lambda: infer(inputs))
        if not (np.isfinite(logits).all() and np.isfinite(embeddings).all()):
            raise ValueError("Backend returned nonfinite logits or embeddings")
        rows.extend(measure("exact_scoring", lambda: scorer.score_features(logits, embeddings)))
        features.append(embeddings)
    order = measure("rank", lambda: {method: rank([row[method] for row in rows], ids) for method in ("knn", "msp")})
    elapsed["whole"] = perf_counter_ns() - started
    return elapsed, (rows, np.concatenate(features), order)


def compare(reference, candidate, thresholds, k):
    arc_rows, arc_features, arc_order = reference
    npu_rows, npu_features, npu_order = candidate
    logit_error = np.abs(np.asarray([row["logits"] for row in arc_rows]) -
                         np.asarray([row["logits"] for row in npu_rows]))
    movement = np.linalg.norm(normalise(npu_features) - normalise(arc_features), axis=1)
    agreement = {
        "logit_mae": float(logit_error.mean()),
        "logit_max_abs": float(logit_error.max()),
        "normalized_embedding_max_l2": float(movement.max()),
        "prediction_flips": sum(a["prediction"] != b["prediction"] for a, b in zip(arc_rows, npu_rows, strict=True)),
        "top_k": k,
    }
    for method in ("knn", "msp"):
        arc = np.asarray([row[method] for row in arc_rows])
        npu = np.asarray([row[method] for row in npu_rows])
        threshold = thresholds[method]["threshold"]
        overlap = len(set(arc_order[method][:k]) & set(npu_order[method][:k]))
        agreement[method] = {
            "max_abs_score_delta": float(np.max(np.abs(arc - npu))),
            "max_rank_change": int(np.max(np.abs(np.argsort(arc_order[method]) - np.argsort(npu_order[method])))),
            "top_k_overlap": overlap,
            "alarm_flips": int(np.count_nonzero((arc > threshold) != (npu > threshold))),
        }
    return agreement


def run_batch(ov, core, pixels, sample, size, repeats, scorer, thresholds, k, export_model):
    start = perf_counter_ns()
    example = torch.zeros((size, 3, *pixels.images.shape[1:3]), dtype=torch.float32)
    ir = ov.convert_model(export_model, example_input=example, input=example.shape)
    compiled = core.compile_model(ir, "NPU", {"PERFORMANCE_HINT": "LATENCY"})
    setup_ns = perf_counter_ns() - start
    device = compiled.get_property("EXECUTION_DEVICES")
    if isinstance(device, str):
        device = [device]
    if not device or any(item.split(".", 1)[0] != "NPU" for item in device):
        raise RuntimeError(f"Requested NPU execution and received {device!r}")
    request = compiled.create_infer_request()

    def arc_infer(inputs):
        with torch.inference_mode():
            return checked_arrays(*scorer.model(inputs.to(scorer.device)))

    def npu_infer(inputs):
        outputs = request.infer({0: inputs.numpy()})
        logits, embeddings = outputs[0], outputs[1]
        if logits.shape != (size, len(scorer.info["labels"])) or embeddings.shape != (size, scorer.info["embedding_dim"]):
            raise ValueError("Unexpected output shapes from the NPU CNN")
        return logits, embeddings

    backends = {
        "arc": (arc_infer, scorer.model.input_layout),
        "npu": (npu_infer, torch.contiguous_format),
    }
    times = {name: [] for name in backends}
    agreement = []
    for repeat in range(repeats + 1):
        order = tuple(backends) if repeat % 2 == 0 else tuple(reversed(backends))
        results = {}
        for name in order:
            stats, output = measure_pass(pixels, sample, size, scorer, *backends[name])
            if repeat:
                times[name].append(stats)
                results[name] = output
        if repeat:
            agreement.append(compare(results["arc"], results["npu"], thresholds, k))
    medians = {name: {key: median(row[key] for row in rows) for key in rows[0]} for name, rows in times.items()}
    return {
        "status": "complete", "batch_size": size, "npu_execution_devices": device,
        "npu_conversion_and_compile_ns": setup_ns, "pass_ns": times, "median_ns": medians,
        "arc_over_npu_whole_speedup": medians["arc"]["whole"] / medians["npu"]["whole"],
        "agreement_by_repeat": agreement,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17, help="Fitted seed")
    parser.add_argument("--sample-seed", type=int, default=821)
    parser.add_argument("--per-class", type=int, default=16)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    n = args.per_class * len(FAMILIAR)
    if n < 2 or args.repeats < 1 or any(size <= 0 or n % size for size in args.batch_sizes):
        parser.error("Use positive repeats and batch sizes that divide the familiar sample")

    import openvino as ov
    from threadpoolctl import threadpool_limits

    core = ov.Core()
    if "NPU" not in core.available_devices:
        raise RuntimeError(f"Intel AI Boost unavailable to OpenVINO. Detected devices: {core.available_devices}")
    run = FrozenRun(args.protocol)
    if run.config.device != "xpu":
        parser.error("Use a protocol with an Intel XPU Arc baseline")
    reference = run.protocol["models"][str(args.seed)]
    source = run.resolve(reference)
    sample = validation_sample(run, args.sample_seed, args.per_class)
    scorer = Scorer(source, run.config)
    export_model = deepcopy(scorer.model).to(device="cpu", memory_format=torch.contiguous_format)
    k = min(run.config.primary_budget, n)
    receipt = {
        "designation": "exploratory familiar-validation inference pilot",
        "study_id": run.study_id, "model_reference": reference, "model_seed": args.seed,
        "script_sha256": digest(__file__), "checkpoint_sha256": scorer.info["checkpoint_sha256"],
        "bank_sha256": scorer.info["bank_sha256"], "sample_seed": args.sample_seed,
        "sample_per_class": args.per_class, "sample_ids": [row["object_id"] for row in sample],
        "torch": torch.__version__, "openvino": ov.__version__, "threads": run.config.threads,
        "arc": scorer.backend.get_device_name(scorer.device),
        "npu": core.get_property("NPU", "FULL_DEVICE_NAME"),
        "npu_driver_version": core.get_property("NPU", "NPU_DRIVER_VERSION"),
        "measured_repeats": args.repeats, "warmup_passes_per_backend": 1,
        "workload": "original RGB read through exact CPU scoring and rank, one synchronous request at a time",
        "batches": [],
    }
    for size in args.batch_sizes:
        print(f"Comparing Arc and Intel AI Boost at batch {size}", flush=True)
        try:
            with PixelStore(run.release) as pixels, threadpool_limits(limits=run.config.threads):
                batch = run_batch(ov, core, pixels, sample, size, args.repeats, scorer,
                                  run.thresholds[args.seed], k, export_model)
        except RuntimeError as error:
            batch = {"status": "failed", "batch_size": size, "error": str(error)}
            print(str(error), flush=True)
        receipt["batches"].append(batch)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(f".{args.output.name}.{uuid4().hex}.tmp")
    try:
        save_json(partial, receipt)
        partial.replace(args.output)
    finally:
        partial.unlink(missing_ok=True)
    print(args.output.resolve())
    return 0 if any(batch["status"] == "complete" for batch in receipt["batches"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
