"""Render the revised course figures from verified retrospective evidence."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pyarrow.parquet as pq

from lossy_universe.artifacts import Store, digest, read_json, save_json, verify


RATES = {"original": "Raw RGB", "png": "PNG", "jpeg_mild": "JPEG 95",
         "jpeg_medium": "JPEG 55", "jpeg_strong": "JPEG 15", "refetch": "JPEG 55 + PNG"}
COLORS = ("#1F6590", "#AF5727", "#56814F")


def finish(fig, out, name):
    fig.savefig(out / name, dpi=180, facecolor="white")
    plt.close(fig)


def review_yield(out, queues):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True, layout="constrained")
    for ax, pool, title in zip(axes, ("p05", "gzd8"), ("Galaxy10 primary", "GZD-8 external"), strict=True):
        rows = [r for r in queues if r["pool"] == pool]
        conditions = list(dict.fromkeys(r["condition"] for r in rows))
        ax.axhspan(rows[0]["lower_hits"], rows[0]["upper_hits"], color="#E7EEF2", label="Central random range")
        ax.axhline(rows[0]["expected_hits"], color="#657985", linestyle=":", linewidth=1.2)
        for i, (seed, color) in enumerate(zip((17, 43, 101), COLORS, strict=True)):
            points = {r["condition"]: r["hits"] for r in rows if r["seed"] == seed}
            ax.plot(np.arange(len(conditions)) + (i - 1) * 0.13, [points[name] for name in conditions],
                    "o-", label=f"Seed {seed}", color=color, alpha=0.9)
        ax.set(xticks=np.arange(len(conditions)), xticklabels=[RATES[name] for name in conditions],
               title=title, ylim=(-0.3, 9.1), yticks=np.arange(0, 10, 2))
    axes[0].set_ylabel("Withheld hits in 50 reviews")
    axes[1].legend(loc="upper right", fontsize=8)
    finish(fig, out, "review_yield.png")


def turnover(out, members):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), sharey=True, layout="constrained")
    for ax, label, title in zip(axes, (0, 1), ("Disturbed", "Merging"), strict=True):
        for i, (name, color) in enumerate(zip(("lost", "retained", "gained"), COLORS, strict=True)):
            nums = [sum(r["class_id"] == label and r["seed"] == seed and r["disposition"] == name for r in members)
                    for seed in (17, 43, 101)]
            ax.bar(np.arange(3) + (i - 1) * 0.23, nums, width=0.22, color=color, label=name.capitalize())
        ax.set(xticks=range(3), xticklabels=["Seed 17", "Seed 43", "Seed 101"], title=title)
    axes[0].set_ylabel("Withheld objects")
    axes[1].legend(fontsize=8)
    fig.suptitle("Galaxy10 JPEG 15 top-50 membership relative to original")
    finish(fig, out, "withheld_turnover.png")


def cohort_rate(out, ledger, queues, audit, previews):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    ax = axes[0]
    for name, color, classes in zip(("Familiar", "Disturbed", "Merging"), COLORS, (range(2, 10), (0,), (1,)), strict=True):
        values = np.sort([r["image_size_pixels"] for r in ledger if r["class_id"] in classes])
        ax.step(values + 1, np.arange(1, len(values) + 1) / len(values), where="post", color=color, label=name)
    ax.axvline(3001, color="#40484D", linestyle=":")
    ax.set(xscale="log", xlabel="Native foreground pixels + 1", ylabel="Cumulative fraction", title="GZD-8 cohort size")
    ax.legend(fontsize=8, loc="lower right")
    for ax, pool, title in zip(axes[1:], ("p05", "gzd8"), ("Galaxy10", "GZD-8"), strict=True):
        rows = []
        for c in audit["contrasts"]:
            if c["pool"] == pool and c["method"] == "knn":
                q = next(r for r in queues if r["pool"] == pool and r["condition"] == c["condition"])
                rows.append((c["condition"], q["mean_payload_bytes"], c["loss_recall"], c["loss_recall_ci"], False))
        if pool == "gzd8":
            candidates = [r for r in previews["single_rate"] if r["method"] == "knn"
                          and r["condition"] in ("jpeg_mild", "jpeg_medium")]
            refetch = next(r for r in previews["preview_then_png"] if r["method"] == "knn"
                           and r["condition"] == "jpeg_medium" and r["shortlist"] == 200)
            rows.extend((r["condition"], r["mean_payload_bytes"] / previews["n"], r["loss"], r["loss_ci"], True)
                        for r in candidates)
            rows.append(("refetch", refetch["mean_payload_bytes"] / previews["n"], refetch["loss"], refetch["loss_ci"], True))
        ax.axhline(0, color="#7B8993", linestyle=":", linewidth=1)
        for label, payload, loss, (low, high), exploratory in rows:
            color = COLORS[int(exploratory)]
            x = payload / 1000
            ax.vlines(x, 100 * low, 100 * high, color=color, linewidth=1.5)
            ax.plot(x, 100 * loss, "o", color=color, markerfacecolor="white" if exploratory else color)
            offset = (-25, -17) if label == "jpeg_mild" else (4, 6)
            ax.annotate(RATES[label], (x, 100 * loss), xytext=offset, textcoords="offset points", fontsize=8)
        ax.set(xscale="log", xlim=(3, 66), xlabel="Mean payload (kB / object)",
               ylabel="Paired recall loss (pp)", title=title, ylim=(-3, 9))
        ax.set_xticks([4, 8, 16, 32, 64], labels=["4", "8", "16", "32", "64"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        if pool == "gzd8":
            ax.plot([], [], "o", color=COLORS[1], markerfacecolor="white", label="Exploratory policy")
            ax.legend(loc="upper right", fontsize=8)
    finish(fig, out, "cohort_rate.png")


def transport(out, streaming):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
    ax = axes[0]
    labels, sample = [], None
    for i, link in enumerate(streaming["links"]):
        labels.append(f'{link["mbps"]:,} Mbps\n{link["rtt_ms"]} ms')
        if link["mbps"] == 100:
            sample = link
        for j, mode in enumerate(("serial", "streamed")):
            passes = [link["profiles"][policy]["passes"][mode] for policy in ("jpeg_95", "jpeg_55_then_png")]
            delta = [(a["whole_ns"] - b["whole_ns"]) / 1e9 for a, b in zip(*passes, strict=True)]
            position = i + (j - 0.5) * 0.28
            ax.scatter([position] * len(delta), delta, color=COLORS[j], alpha=0.7)
            ax.plot(position, np.median(delta), "_", markersize=17, color=COLORS[j],
                    label=mode.capitalize() if i == 0 else None)
    ax.axhline(0, color="#7B8993", linestyle=":")
    ax.set(xticks=range(len(labels)), xticklabels=labels, ylabel="JPEG 95 minus refetch (s)", title="Paired whole-pass differences")
    ax.legend(fontsize=8)
    ax = axes[1]
    stage_names = ("whole_ns", "sender_read_encode_ns", "sender_paced_write_ns", "decode_infer_score_ns")
    for i, (policy, mode) in enumerate((p, m) for p in ("jpeg_95", "jpeg_55_then_png") for m in ("serial", "streamed")):
        passes = sample["profiles"][policy]["passes"][mode]
        totals = [np.median([row[stage] / 1e9 for row in passes]) for stage in stage_names]
        ax.bar(np.arange(len(stage_names)) + (i - 1.5) * 0.19, totals, width=0.18, color=COLORS[i // 2],
               alpha=0.88 if mode == "streamed" else 0.43,
               label=f'{"JPEG 95" if i < 2 else "Refetch"} {mode}')
    ax.set(xticks=range(len(stage_names)), xticklabels=["Whole pass", "Read + encode", "Paced write", "Decode + score"],
           ylabel="Median seconds", title="100 Mbps stage intervals overlap")
    ax.legend(fontsize=7)
    finish(fig, out, "transport_variability.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("queue-audit", "cohort", "streaming", "previews", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    upstream = {"queue_audit": args.queue_audit, "cohort": args.cohort,
                "streaming": args.streaming.parent, "previews": args.previews.parent}
    receipts = {name: verify(path) for name, path in upstream.items()}
    audit = read_json(args.queue_audit / "queue_audit.json")
    streaming, previews = read_json(args.streaming), read_json(args.previews)
    if (streaming["study_id"] != audit["external_study_id"] or previews["study_id"] != audit["external_study_id"]
        or audit["source_digests"]["external"]["cohort_manifest"] != digest(args.cohort / "run_manifest.json")
        or receipts["streaming"]["outputs"].get(args.streaming.name) != digest(args.streaming)
        or receipts["previews"]["outputs"].get(args.previews.name) != digest(args.previews)):
        raise ValueError("Figure sources use different cohorts or evidence stages")
    inputs = {name: digest(path / "run_manifest.json") for name, path in upstream.items()} | {
        "plotter_sha256": digest(Path(__file__)), "matplotlib": matplotlib.__version__,
    }

    def build(out):
        queues = pq.read_table(args.queue_audit / "queues.parquet", filters=[
            ("method", "=", "knn"), ("k", "=", 50), ("pool", "in", ["p05", "gzd8"]),
        ]).to_pylist()
        members = pq.read_table(args.queue_audit / "members.parquet", filters=[
            ("pool", "=", "p05"), ("method", "=", "knn"), ("condition", "=", "jpeg_strong"), ("k", "=", 50),
            ("class_id", "<", 2),
        ]).to_pylist()
        ledger = pq.read_table(args.cohort / "cohort_ledger.parquet", columns=["class_id", "image_size_pixels"],
                               filters=[("frozen", "=", True)]).to_pylist()
        review_yield(out, queues)
        turnover(out, members)
        cohort_rate(out, ledger, queues, audit, previews)
        transport(out, streaming)
        save_json(out / "figure_sources.json", {
            "review_yield.png": ["queue-audit/queues.parquet"],
            "withheld_turnover.png": ["queue-audit/members.parquet"],
            "cohort_rate.png": ["cohort/cohort_ledger.parquet", "queue-audit/queues.parquet",
                                "queue-audit/queue_audit.json", "../preview-policy/preview_policy.json"],
            "transport_variability.png": ["../preview-policy/streamed_preview.json"],
        })

    out = Store(args.output, "retrospective revision figures").run("figures", inputs, build)
    print(out)


if __name__ == "__main__":
    main()
