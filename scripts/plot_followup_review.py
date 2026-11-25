"""Render the follow-up's separately scoped membership, search and transport panels."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lossy_universe.artifacts import read_json


TEAL = "#127c78"
PURPLE = "#6943ac"
GRAY = "#5b626e"


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def membership_panel(rows, output):
    seeds = sorted({r["seed"] for r in rows})
    fig, ax = plt.subplots(figsize=(8.2, 3.3), layout="constrained")
    positions = np.arange(len(seeds))
    disturbed = [next(r["kept"] for r in rows if r["seed"] == seed and r["class_id"] == 0) for seed in seeds]
    merging = [next(r["kept"] for r in rows if r["seed"] == seed and r["class_id"] == 1) for seed in seeds]
    ax.bar(positions, disturbed, width=0.49, color=TEAL, label="Disturbed")
    ax.bar(positions, merging, bottom=disturbed, width=0.49, color=PURPLE, label="Merging")
    for x, (d, m) in enumerate(zip(disturbed, merging, strict=True)):
        ax.text(x, d / 2, str(d), color="white", ha="center", va="center", weight="bold")
        ax.text(x, d + m / 2, str(m), color="white", ha="center", va="center", weight="bold")
    ax.set(xticks=positions, xticklabels=[f"Seed {seed}" for seed in seeds], ylabel="Retained withheld hits",
           ylim=(0, max(np.add(disturbed, merging)) + 3),
           title="GZD-5 MSP at 50 reviews · 400 candidates, 20 withheld")
    ax.legend(loc="upper right", frameon=False, ncols=2)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, output, "gzd5_membership")


def search_panel(systems, output):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")
    limit = max(row["full_sort_s"] for row in systems["search"]) * 1.05
    for axis, mode, name in zip(axes, ("saved_embedding_search", "whole_kNN_pass"),
                                ("Saved-embedding search", "Whole kNN pass"), strict=True):
        rows = [r for r in systems["search"] if r["workload"] == mode]
        y = np.arange(len(rows))
        axis.barh(y - 0.17, [row["full_sort_s"] for row in rows], 0.31, color=GRAY, label="Full sort")
        axis.barh(y + 0.17, [row["prepared_s"] for row in rows], 0.31, color=TEAL, label="Prepared exact")
        axis.set(yticks=y, yticklabels=[f"Batch {row['batch']}" for row in rows],
                 title=name, xlabel="Median seconds · separate timed runs", xlim=(0, limit))
        axis.invert_yaxis()
        axis.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle("Galaxy10 · 256 queries, 10,318 bank rows, four numerical threads")
    save(fig, output, "exact_search_timings")


def transport_panel(rows, output):
    fig, ax = plt.subplots(figsize=(8.2, 3.6), layout="constrained")
    ax.axvline(0, color=GRAY, linewidth=1, linestyle="--")
    modes = sorted({r["mode"] for r in rows})
    for i, mode in enumerate(modes):
        values = [r["jpeg95_minus_refetch_s"] for r in rows if r["mode"] == mode]
        ax.scatter(values, i + np.linspace(-0.14, 0.14, len(values)), color=TEAL, s=32)
        ax.scatter(np.median(values), i, color=PURPLE, marker="D", s=55,
                   label="Median within-pair difference" if i == 0 else None)
    ax.set(yticks=range(len(modes)), yticklabels=[name.title() for name in modes], ylim=(-0.55, 1.65),
           xlabel="JPEG 95 minus JPEG 55 + PNG refetch · seconds",
           title="GZD-8 loopback · 100 Mbps, 30 ms RTT, eight pairs per mode")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, output, "transport_pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = read_json(args.summary)
    membership_panel(report["membership"], args.output)
    search_panel(report["systems"], args.output)
    transport_panel(report["systems"]["transport"], args.output)


if __name__ == "__main__":
    main()
