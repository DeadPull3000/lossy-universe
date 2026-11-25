"""Measure local encode, inference and ranking for the declared refetch policy."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from lossy_universe.artifacts import Store, digest, read_json, read_table, save_json, verify
from lossy_universe.codecs import decode, encode
from lossy_universe.detection import normalise, rank
from lossy_universe.models import batches, predict
from lossy_universe.pipeline import FrozenRun, Scorer

from evaluate_volunteer_transfer import hash_script
from exact_search import ExactSearch
from score_volunteer_rates import upstream


def run_pass(run, scorer, search, images, ids, source_indices, recipe, fetch, budget):
    ns = dict.fromkeys(("source_read", "encode_decode", "cnn_and_exact_knn", "rank"), 0)

    def measure(stage, operation):
        start = perf_counter_ns()
        result = operation()
        ns[stage] += perf_counter_ns() - start
        return result

    def score(indices, recipe_name):
        payload_bytes, values = 0, []
        recipe = run.recipes[recipe_name]
        for batch in batches(indices, run.config.batch_size):
            raw = measure("source_read", lambda: [np.array(images[i], copy=True) for i in batch])

            def reconstruct():
                payload = [encode(image, recipe) for image in raw]
                return [decode(data, recipe, run.config.size) for data in payload], sum(map(len, payload))

            encoded, count = measure("encode_decode", reconstruct)
            payload_bytes += count

            def infer():
                features = predict(scorer.model, encoded, scorer.info["means"], scorer.info["std"], scorer.device)[1]
                return search.query(normalise(features), run.config.neighbours)[0][:, -1]

            values.extend(measure("cnn_and_exact_knn", infer))
        return values, payload_bytes

    start = perf_counter_ns()
    values, initial_bytes = score(source_indices, recipe)
    order = measure("rank", lambda: rank(values, [ids[i] for i in source_indices]))
    final_indices = source_indices[order]
    fetch_bytes = 0
    if fetch:
        shortlist = np.sort(final_indices[:fetch])
        values, fetch_bytes = score(shortlist, "png")
        order = measure("rank", lambda: rank(values, [ids[i] for i in shortlist]))
        final_indices = shortlist[order]
    ns["whole"] = perf_counter_ns() - start
    return ns | {"initial_bytes": initial_bytes, "refetch_bytes": fetch_bytes,
                 "queue_ids": [ids[i] for i in final_indices[:budget]]}


def benchmark(run, pixels, report, design, out):
    seed = run.config.seeds[0]
    scorer = Scorer(run._model(seed), run.config)
    search = ExactSearch(scorer.bank, scorer.ids)
    ids = [row["object_id"] for row in read_table(pixels / "payloads.parquet", ("object_id",))]
    images = np.load(pixels / "original.npy", mmap_mode="r", allow_pickle=False)
    if images.shape != (len(ids), run.config.size, run.config.size, 3):
        raise ValueError("Unexpected external source array shape")
    rng = np.random.default_rng(run.config.benchmark_seed)
    sample = np.sort(rng.choice(len(ids), min(run.config.benchmark_max, len(ids)), replace=False))
    budget = max(1, round(report["budget"] * len(sample) / len(ids)))
    fetch = max(budget, round(design["worked_policy"]["shortlist"] * len(sample) / len(ids)))
    profiles = {
        "png_all": ("png", 0), "jpeg_95": ("jpeg_mild", 0), "jpeg_55": ("jpeg_medium", 0),
        "jpeg_55_then_png": ("jpeg_medium", fetch),
    }
    measured = {name: [] for name in profiles}
    with threadpool_limits(limits=run.config.threads):
        for repeat in range(run.config.benchmark_repeats + 1):
            order = tuple(profiles)
            rotation = repeat % len(order)
            for name in order[rotation:] + order[:rotation]:
                r = run_pass(run, scorer, search, images, ids, sample, *profiles[name], budget)
                if repeat:
                    measured[name].append(r)
            print(f"Completed {'warmup' if not repeat else f'measured pass {repeat}'} across four profiles", flush=True)
    profile_summary = {}
    for name, passes in measured.items():
        first = passes[0]
        if any(any(row[key] != first[key] for key in ("initial_bytes", "refetch_bytes", "queue_ids")) for row in passes):
            raise ValueError(f"Repeated local policy results changed for {name}")
        profile_summary[name] = {
            "median_ns": {key: median(row[key] for row in passes) for key in (
                "whole", "source_read", "encode_decode", "cnn_and_exact_knn", "rank",
            )},
            "payload_bytes": first["initial_bytes"] + first["refetch_bytes"], "passes": passes,
        }
    save_json(out / "preview_timing.json", {
        "designation": "measured local preview pipeline without network transfer",
        "study_id": report["study_id"], "seed": seed, "threads": run.config.threads,
        "accelerator": scorer.backend.get_device_name(scorer.device),
        "sample_ids": [ids[i] for i in sample], "budget": budget, "fetch_count": fetch,
        "warmup_passes": 1, "repeats": run.config.benchmark_repeats, "profiles": profile_summary,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "transfer", "policy", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    report, _, pixels, _, _ = upstream(args.transfer)
    verify(args.policy.parent)
    policy = read_json(args.policy)
    run = FrozenRun(args.baseline)
    if (policy["study_id"] != report["study_id"] or report["baseline_study_id"] != run.study_id
        or policy["design"]["worked_policy"] != {"condition": "jpeg_medium", "shortlist": 200, "method": "knn"}):
        raise ValueError("Expected the declared JPEG 55 policy and its frozen model inputs")
    inputs = {"study_id": report["study_id"], "policy_sha256": digest(args.policy),
              "pixel_stage_sha256": digest(pixels / "run_manifest.json"), "script_sha256": hash_script(Path(__file__).name)}
    out = Store(args.output, "local external preview timing").run(
        "timing", inputs, lambda path: benchmark(run, pixels, report, policy["design"], path),
    )
    print(out / "preview_timing.json")


if __name__ == "__main__":
    main()
