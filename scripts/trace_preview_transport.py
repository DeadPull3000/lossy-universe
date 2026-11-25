"""Re-test the 100 Mbps ordering with matched online shortlist and request traces."""

import argparse
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_preview_transport import network_pass
from benchmark_streamed_preview import receive_streamed, serve_streamed
from evaluate_volunteer_transfer import hash_script
from exact_search import ExactSearch
from lossy_universe.artifacts import Store, digest, read_json, read_table, save_json, verify
from lossy_universe.pipeline import FrozenRun, Scorer
from score_volunteer_rates import upstream


LINK = {"mbps": 100, "rtt_ms": 30}
REPEATS = 8
POLICIES = ("jpeg_95", "jpeg_55_then_png")


def replay_trace(run, sample_ids, recipe, fetch, budget):
    events = run["requests_trace"]
    if len(events) != (2 if fetch else 1) or len(events) != run["requests"]:
        raise ValueError("Unexpected traced number of requests")
    if (events[0]["ids"] != sample_ids or events[0]["encoding"] != recipe
        or any(len(event["ids"]) != len(set(event["ids"])) or len(event["ids"]) != len(event["scores"]) for event in events)
        or any(not 0 <= event["request_started_ns"] <= event["scores_ready_ns"]
               <= event["ranking_complete_ns"] <= run["whole_ns"] for event in events)):
        raise ValueError("Incomplete trace or invalid barrier ordering")
    ranking = lambda event: [key for key, _ in sorted(zip(event["ids"], event["scores"], strict=True),
                                                     key=lambda pair: (-pair[1], pair[0]))]
    first = ranking(events[0])
    if fetch:
        if (events[1]["encoding"] != "png" or events[1]["ids"] != sorted(first[:fetch])
            or events[1]["request_started_ns"] < events[0]["ranking_complete_ns"]):
            raise ValueError("The online PNG shortlist is not reproducible from the first request")
    if ranking(events[-1])[:budget] != run["queue_ids"]:
        raise ValueError("The final queue differs from the independently sorted request trace")
    for key in ("payload_bytes", "response_framing_bytes", "request_bytes"):
        if sum(event[key] for event in events) != run[key]:
            raise ValueError(f"Request traces do not reconcile {key}")


def benchmark(run, pixels, history):
    ids = [row["object_id"] for row in read_table(pixels / "payloads.parquet", ("object_id",))]
    if ids != sorted(ids):
        raise ValueError("Expected canonical storage order for transmitted PNG IDs")
    keys = [bytes.fromhex(key) for key in ids]
    positions = {key: i for i, key in enumerate(ids)}
    sample_ids, fetch, budget = (history[key] for key in ("sample_ids", "refetch_count", "queue_budget"))
    sample = np.array([positions[key] for key in sample_ids])
    images = np.load(pixels / "original.npy", mmap_mode="r", allow_pickle=False)
    scorer = Scorer(run._model(history["seed"]), run.config)
    search = ExactSearch(scorer.bank, scorer.ids)
    modes = {"serial": {}, "streamed": {"serve_response": partial(serve_streamed, batch_size=run.config.batch_size),
                                       "receive_response": receive_streamed}}
    profiles = dict(zip(POLICIES, (("jpeg_mild", 0), ("jpeg_medium", fetch)), strict=True))
    order = [(policy, mode) for policy in profiles for mode in modes]
    reference = next(link["profiles"] for link in history["links"] if all(link[key] == value for key, value in LINK.items()))
    passes, warmups = [], []
    stable = ("queue_ids", "payload_bytes", "wire_application_bytes", "requests", "request_bytes", "response_framing_bytes")
    with threadpool_limits(limits=run.config.threads):
        for slot in range(REPEATS + 1):
            offset = slot % len(order)
            for policy, mode in order[offset:] + order[:offset]:
                row = network_pass(run, scorer, search, images, ids, keys, sample, *profiles[policy], budget,
                                   LINK, trace_requests=True, **modes[mode])
                if any(row[key] != reference[policy]["passes"][mode][0][key] for key in stable):
                    raise ValueError(f"Traced policy changed historical accounting or rankings for {policy}/{mode}")
                replay_trace(row, sample_ids, *profiles[policy], budget)
                (passes if slot else warmups).append(row | {"policy": policy, "mode": mode, "pair": slot})
            print(f"Finished {'warmup' if slot == 0 else f'traced timing pair {slot}/{REPEATS}'}", flush=True)
    summary = {}
    for mode in modes:
        per_policy = {policy: [r["whole_ns"] / 1e9 for r in passes if r["policy"] == policy and r["mode"] == mode]
                      for policy in profiles}
        paired = [a - b for a, b in zip(*per_policy.values(), strict=True)]
        summary[mode] = {"medians_s": {name: median(rows) for name, rows in per_policy.items()},
                         "jpeg95_minus_refetch_paired_s": paired, "median_paired_s": median(paired),
                         "minimum_paired_s": min(paired), "maximum_paired_s": max(paired)}
    return {"study_id": history["study_id"], "link": LINK, "sample_ids": sample_ids, "refetch_count": fetch,
            "queue_budget": budget, "summary": summary, "passes": passes, "warmups": warmups,
            "cold_cache_scope": "initial warmups retained; OS file cache was left unmanaged",
            "scope": "one host; new connection per pass; online requests; setup and TCP/IP overhead outside timing"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "transfer", "historical", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run = FrozenRun(args.baseline)
    transfer, _, pixels, _, _ = upstream(args.transfer)
    history = read_json(args.historical)
    if (verify(args.historical.parent)["outputs"].get(args.historical.name) != digest(args.historical)
        or history["study_id"] != transfer["study_id"] or transfer["baseline_study_id"] != run.study_id):
        raise ValueError("Historical streamed reference does not match the archived input")
    inputs = {"baseline": digest(args.baseline), "external": digest(args.transfer),
              "historical": digest(args.historical), "pixel_manifest": digest(pixels / "run_manifest.json"),
              "link": LINK, "measured_pairs": REPEATS,
              "scripts": {name: hash_script(name) for name in (
                  Path(__file__).name, "benchmark_preview_transport.py", "benchmark_streamed_preview.py",
              )}}
    out = Store(args.output, "paired online request traces at the 100 Mbps crossover").run(
        "transport-traces", inputs, lambda path: save_json(path / "transport_traces.json", benchmark(run, pixels, history)))
    print(out / "transport_traces.json")


if __name__ == "__main__":
    main()
