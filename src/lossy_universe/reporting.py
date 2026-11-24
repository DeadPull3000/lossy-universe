from html import escape

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image

from .artifacts import save_json
from .codecs import load_encoded
from .config import CONDITIONS
from .data import CLASS_NAMES, PixelStore


def write_report(out, protocol, metrics, ranks, summary, timing, config, source, union, encodings, directories, scores):
    main = f"p{config.primary_percentage:02d}"
    label = protocol["provenance"]
    title = f"Lossy Universe · {label}"
    rows = [row for row in metrics if row["pool"] == main and row["method"] == "knn" and row["k"] == config.primary_budget]
    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    for condition in ("png", "jpeg_mild", "jpeg_medium", "jpeg_strong"):
        points = [row for row in rows if row["condition"] == condition]
        axis.scatter([row["payload_bytes"] / row["n"] for row in points],
                     [row["recall"] * 100 for row in points], label=condition)
    baseline = [row for row in rows if row["condition"] == "original"]
    axis.axhline(np.mean([row["recall"] for row in baseline]) * 100, label="Original mean", linestyle="--")
    axis.axhline(baseline[0]["chance"]["expected_recall"] * 100, label="Random review", color="0.5", linestyle=":")
    axis.axhline(baseline[0]["chance"]["recall_ceiling"] * 100, label="Recall ceiling", color="0.3", linestyle=":")
    axis.set(xlabel="Mean payload bytes per cutout", ylabel=f"Recall@{config.primary_budget} (%)", title=title)
    axis.legend(ncols=2)
    figure.savefig(out / "recall_vs_bytes.png", dpi=140)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(8, 3.2), layout="constrained")
    contrasts = summary[main]["contrasts"]
    for i, (condition, values) in enumerate(contrasts.items()):
        axis.hlines(i, *(100 * bound for bound in values["loss_ci"]), color="#2a5278")
        axis.scatter(values["loss"] * 100, i, color="#162736")
    axis.set_yticks(range(len(contrasts)), list(contrasts))
    axis.axvline(5, linestyle="--", color="#ba5950")
    axis.set(xlabel="Recall loss (percentage points)", title=f"{label} · Paired conditional intervals")
    figure.savefig(out / "paired_loss.png", dpi=140)
    plt.close(figure)
    _diagnostic_figures(out, label, main, config, ranks, encodings, timing)

    cases, cards = [], []
    (out / "cases").mkdir()
    k = config.primary_budget
    with PixelStore(source) as pixels:
        for seed in config.seeds:
            for condition in contrasts:
                subset = [row for row in ranks if row["pool"] == main and row["seed"] == seed
                          and row["condition"] == condition and row["method"] == "knn"]
                ordered = sorted(subset, key=lambda row: (-abs(row["rank"] - row["original_rank"]), row["object_id"]))
                lost = [row for row in ordered if row["class_id"] < 2 and row["original_rank"] <= k < row["rank"]]
                gained = [row for row in ordered if row["class_id"] < 2 and row["rank"] <= k < row["original_rank"]]
                promoted = [row for row in ordered if row["class_id"] >= 2 and row["rank"] <= k < row["original_rank"]]
                stable = [row for row in ordered if (row["rank"] <= k) == (row["original_rank"] <= k)]
                rng = np.random.default_rng(np.random.SeedSequence([config.atlas_seed, seed]))
                stable_indices = rng.permutation(len(stable))[:6]
                heading = (f"Seed {seed} · {condition} · {len(lost)} lost · {len(gained)} gained · "
                           f"{len(promoted)} familiar promotions · {len(stable)} stable")
                cards.append(f"<h2>{escape(heading)}</h2>")
                for role, selected in (("lost withheld", lost[:6]), ("promoted familiar", promoted[:6]),
                                       ("gained withheld at equal yield", gained[:1] if len(lost) == len(gained) else []),
                                       ("stable", [stable[i] for i in stable_indices])):
                    for row in selected:
                        key = row["object_id"]
                        encoded = encodings[condition][key]
                        source_row = union[key]["source_row"]
                        original = pixels.read_rgb(source_row)
                        recon = load_encoded(encoded, directories[condition], protocol["recipes"][condition],
                                             config.size, pixels, source_row)
                        absdiff = np.abs(original.astype(float) - recon).mean(axis=2)
                        display = np.uint8(np.minimum(absdiff / 32, 1) * 255)
                        stem = f"cases/{seed}-{condition}-{key}"
                        for kind, array in (("original", original), ("reconstruction", recon), ("difference", display)):
                            Image.fromarray(array).save(out / f"{stem}-{kind}.png")
                        cases.append({
                            "study_id": protocol["study_id"], "pool": main, "seed": seed, "condition": condition,
                            "method": "knn", "object_id": key, "case": role, "rank": row["rank"],
                            "original_rank": row["original_rank"], "payload_sha256": encoded["sha256"],
                            "path": stem,
                        })
                        class_name = CLASS_NAMES[row["class_id"]]
                        psnr = "exact match" if encoded["exact_match"] else f'{encoded["psnr_db"]:.1f} dB'
                        nearest = scores[seed, condition][key]["neighbour_ids"][0]
                        cards.append(
                            f"<article><h3>{escape(role)} · {escape(class_name)}</h3>"
                            f"<p>Object <code>{key}</code>. Rank {row['original_rank']} → {row['rank']}, cutoff {k}. "
                            f"Score change {row['score'] - row['original_score']:+.5f}. "
                            f"{encoded['bytes']} bytes. PSNR {psnr}. Nearest familiar <code>{nearest}</code>.</p>"
                            '<div class="images">' +
                            "".join(f'<figure><img src="{stem}-{kind}.png" alt="{kind} of {escape(class_name)}">'
                                    f"<figcaption>{kind}</figcaption></figure>"
                                    for kind in ("original", "reconstruction", "difference")) + "</div></article>"
                        )
    save_json(out / "case_index.json", cases)
    save_json(out / "summary.json", {"study_id": protocol["study_id"], "provenance": label,
                                    "pool_results": summary, "primary": rows, "benchmark": timing})
    (out / "index.html").write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{escape(title)}</title><style>"
        "body{font:16px system-ui;color:#182735;background:#f9fafb;margin:2rem auto;max-width:70rem;padding:0 1rem}"
        "img{max-width:100%}.images{display:flex;flex-wrap:wrap;gap:1rem}.images img{width:12rem;image-rendering:pixelated}"
        "figure{margin:0}article{border-block-start:1px solid #ccd4dc;padding-bottom:1rem}"
        "code{overflow-wrap:anywhere}</style></head><body>"
        f"<h1>{escape(title)}</h1><p>Study <code>{protocol['study_id']}</code>. Primary pool {main}.</p>"
        '<img src="recall_vs_bytes.png" alt="Recall versus achieved payload bytes">'
        '<img src="paired_loss.png" alt="Paired recall loss intervals for three JPEG conditions">'
        '<img src="rank_movement.png" alt="Original and JPEG rank for objects near the review cutoff">'
        '<img src="distortion.png" alt="Per-object image distortion and absolute score change">'
        '<img src="transfer.png" alt="Modelled transfer total by bandwidth and encoding">'
        "<p>Difference panels show mean absolute RGB changes on a fixed 0–32 display-level scale.</p>"
        + "".join(cards) + "</body></html>", encoding="utf-8",
    )


def _diagnostic_figures(out, provenance, pool, config, ranks, encodings, timing):
    jpeg = [condition for condition in CONDITIONS if condition.startswith("jpeg")]
    seed, k = config.seeds[0], config.primary_budget
    subsets = [[row for row in ranks if row["pool"] == pool and row["seed"] == seed
                and row["condition"] == condition and row["method"] == "knn"] for condition in jpeg]
    groups = (("Familiar", "o", "#667385"), ("Disturbed", "^", "#ac463b"), ("Merging", "s", "#195783"))
    for name in ("rank_movement", "distortion"):
        figure, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
        for axis, condition, rows in zip(axes, jpeg, subsets, strict=True):
            if name == "rank_movement":
                rows = sorted(rows, key=lambda row: (min(abs(row["rank"] - k), abs(row["original_rank"] - k)),
                                                     row["object_id"]))[:120]
            for category, (label, marker, color) in enumerate(groups):
                selected = [row for row in rows if (row["class_id"] + 1 if row["class_id"] < 2 else 0) == category]
                if name == "rank_movement":
                    x = [row["original_rank"] for row in selected]
                    y = [row["rank"] for row in selected]
                else:
                    x = [encodings[condition][row["object_id"]]["mse"] for row in selected]
                    y = [abs(row["score"] - row["original_score"]) for row in selected]
                axis.scatter(x, y, marker=marker, color=color, label=label, s=17, alpha=.7)
            axis.set_title(condition)
            if name == "rank_movement":
                axis.axvline(k + .5, color="0.3", linestyle=":")
                axis.axhline(k + .5, color="0.3", linestyle=":")
                axis.set(xlabel="Original rank", ylabel="JPEG rank")
            else:
                axis.set(xlabel="RGB mean squared error", ylabel="Absolute kNN score change")
        axes[-1].legend()
        figure.suptitle(f"{provenance} · {pool} · Seed {seed} · "
                        + ("Cases nearest the cutoff" if name == "rank_movement" else "Full pool"))
        figure.savefig(out / f"{name}.png", dpi=130)
        plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for axis, profile in zip(axes, ("immediate", "stored"), strict=True):
        for condition in CONDITIONS:
            totals = timing["profiles"][profile][condition]["modelled_seconds"]
            rates = sorted(map(int, totals))
            axis.plot(rates, [totals[str(rate)] for rate in rates], marker="o", label=condition)
        axis.set_title("Encode and send" if profile == "immediate" else "Stored replay")
        axis.set(xscale="log", xlabel="Bandwidth (decimal Mbps)", ylabel="Modelled seconds for sample")
    axes[-1].legend()
    figure.suptitle(f"{provenance} · Modelled transfer")
    figure.savefig(out / "transfer.png", dpi=130)
    plt.close(figure)
