from time import perf_counter_ns
from collections import defaultdict
import ctypes
import platform

import numpy as np

from .artifacts import save_json, write_table
from .codecs import decode, encode
from .data import PixelStore


BANDWIDTHS = (1, 10, 100, 1000)


def model_link(local_ns, payload_bytes, mbps):
    if mbps <= 0 or payload_bytes < 0 or local_ns < 0:
        raise ValueError("Invalid link inputs")
    return local_ns / 1e9 + 8 * payload_bytes / (1e6 * mbps)


def process_peak_rss_bytes():
    if platform.system() == "Windows":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("page_faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "peak_working_set", "working_set", "peak_paged", "paged", "peak_nonpaged",
                    "nonpaged", "pagefile", "peak_pagefile",
                )
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        query = kernel.K32GetProcessMemoryInfo
        query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        query.restype = wintypes.BOOL
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        return int(counters.peak_working_set) if query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb) else None
    import resource

    units = 1 if platform.system() == "Darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * units


def benchmark(source, samples, recipes, config, out, score_batch=None, rank_all=None, *, accelerator=None):
    rows, summaries = [], {}
    device = config.device if score_batch is not None else "cpu"
    conditions = list(recipes)
    payload_root = out / "stored"
    payload_root.mkdir()
    encode_once = {}
    with PixelStore(source) as pixels:
        originals = [pixels.read_rgb(row["source_row"]) for row in samples]
        for condition in conditions:
            stored = payload_root / condition
            stored.mkdir()
            started = perf_counter_ns()
            for index, rgb in enumerate(originals):
                (stored / str(index)).write_bytes(encode(rgb, recipes[condition]))
            encode_once[condition] = perf_counter_ns() - started

        def run(profile, condition, repeat):
            recipe = recipes[condition]
            predictions, payload_bytes = [], 0
            batch_size = config.batch_size if profile == "batched" else 1

            def measure(stage, unit, count, operation):
                start = perf_counter_ns()
                result = operation()
                ns = perf_counter_ns() - start
                if repeat >= 0:
                    rows.append({
                        "profile": profile, "condition": condition, "repeat": repeat,
                        "stage": stage, "unit": unit, "count": count, "elapsed_ns": ns,
                    })
                return result

            started = perf_counter_ns()
            for start in range(0, len(samples), batch_size):
                images = []
                for i in range(start, min(start + batch_size, len(samples))):
                    if profile == "stored":
                        payload = measure("read_payload", i, 1, (payload_root / condition / str(i)).read_bytes)
                    else:
                        rgb = originals[i] if profile == "codec" else measure(
                            "read_source", i, 1, lambda: pixels.read_rgb(samples[i]["source_row"]))
                        payload = measure("encode", i, 1, lambda: encode(rgb, recipe))
                    payload_bytes += len(payload)
                    image = measure("decode", i, 1, lambda: decode(payload, recipe, config.size))
                    images.append(image)
                if profile != "codec":
                    predictions.extend(score_batch(images, lambda stage, operation: measure(stage, start, len(images), operation)))
            if profile != "codec":
                measure("rank", 0, len(samples), lambda: rank_all(predictions))
            ns = perf_counter_ns() - started
            if repeat >= 0:
                rows.append({
                    "profile": profile, "condition": condition, "repeat": repeat,
                    "stage": "whole", "unit": 0, "count": len(samples), "elapsed_ns": ns,
                })
            return ns, payload_bytes

        profiles = ("codec", "immediate", "stored", "batched") if score_batch else ("codec",)
        for profile in profiles:
            results = {condition: [] for condition in conditions}
            accelerator_peaks = defaultdict(list)
            for repeat in range(-1, config.benchmark_repeats):
                order = conditions[repeat % len(conditions):] + conditions[:repeat % len(conditions)]
                for condition in order:
                    measure_memory = accelerator is not None and profile != "codec" and repeat >= 0
                    if measure_memory:
                        accelerator.reset_peak_memory_stats(device)
                    result = run(profile, condition, repeat)
                    if measure_memory:
                        accelerator_peaks[condition].append(int(accelerator.max_memory_allocated(device)))
                    if repeat >= 0:
                        results[condition].append(result)
            latency = {condition: int(np.median([ns for ns, _ in values])) for condition, values in results.items()}
            payloads = {condition: values[0][1] for condition, values in results.items()}
            summaries[profile] = {}
            for condition, ns in latency.items():
                entry = {
                    "median_ns": ns, "p95_whole_ns": float(np.percentile([n for n, _ in results[condition]], 95)),
                    "bytes": payloads[condition], "images_per_second": len(samples) * 1e9 / max(ns, 1),
                }
                if profile in {"immediate", "stored"}:
                    entry["modelled_seconds"] = {str(b): model_link(ns, payloads[condition], b) for b in BANDWIDTHS}
                    extra_time = (ns - latency["png"]) / 1e9
                    bytes_saved = payloads["png"] - payloads[condition]
                    entry["break_even_mbps"] = 8 * bytes_saved / (1e6 * extra_time) if extra_time > 0 and bytes_saved > 0 else None
                if profile == "stored":
                    entry["one_time_write_and_encode_ns"] = encode_once[condition]
                if condition in accelerator_peaks:
                    entry["accelerator_peak_allocated_bytes"] = max(accelerator_peaks[condition])
                    entry["accelerator_peak_allocated_bytes_by_repeat"] = accelerator_peaks[condition]
                summaries[profile][condition] = entry
    totals = defaultdict(list)
    for row in rows:
        totals[row["profile"], row["condition"], row["stage"]].append(row["elapsed_ns"])
    for (profile, condition, stage), values in totals.items():
        summaries[profile][condition].setdefault("stages", {})[stage] = {
            "n": len(values), "p50_ns": float(np.median(values)), "p95_ns": float(np.percentile(values, 95)),
        }
    write_table(out / "timings.parquet", rows, ("profile", "condition", "repeat", "stage", "unit"))
    save_json(out / "benchmark.json", {
        "profiles": summaries, "cache": "prewarmed by a full pass", "repeats": config.benchmark_repeats,
        "threads_torch": config.threads, "stored_encoding": "one-time generation outside replay",
        "source_storage": "native RGB mmap" if str(source).endswith(".npy") else "HDF5",
        "sample_ids": [row["object_id"] for row in samples],
        "scoring_device": device if score_batch is not None else None,
        "scoring_accelerator_name": accelerator.get_device_name(device) if accelerator is not None else None,
        "memory": {
            "process_peak_rss_bytes": process_peak_rss_bytes(), "scope": "process lifetime",
            "accelerator_scope": (
                "peak tensor allocation in each measured scoring pass, including resident model tensors"
                if accelerator is not None else None
            ),
        },
    })
