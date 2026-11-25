"""Resolve the conditional JPEG comparison under the locked prospective utility gate."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from lossy_universe.artifacts import Store, digest, read_json, read_table, save_json, verify, write_table
from lossy_universe.codecs import decode, encode
from lossy_universe.detection import rank, softmax_score
from lossy_universe.evaluation import occurrence_hits
from lossy_universe.models import predict
from lossy_universe.pipeline import FrozenRun, Scorer

from evaluate_volunteer_transfer import hash_script
from replay_queue import resample_counts
from score_volunteer_rates import find_stage


def score_jpeg(run, store, pixels, ids, seed, condition, inputs):
    def build(out):
        model = Scorer(run._model(seed), run.config)
        recipe = run.recipes[condition]
        size, batch = run.config.size, run.config.batch_size
        rows = []
        for start in range(0, len(ids), batch):
            payloads = [encode(rgb, recipe) for rgb in pixels[start:start + batch]]
            images = [decode(payload, recipe, size) for payload in payloads]
            logits, _ = predict(model.model, images, model.info["means"], model.info["std"], model.device)
            rows.extend({"object_id": key, "msp": float(score), "jpeg_bytes": len(payload),
                         "jpeg_sha256": sha256(payload).hexdigest()}
                        for key, score, payload in zip(ids[start:start + len(images)], softmax_score(logits),
                                                       payloads, strict=True))
        write_table(out / "jpeg_scores.parquet", rows, ("object_id",))

    return store.run("prospective-jpeg-score", inputs | {"seed": seed, "model": run.protocol["models"][str(seed)]}, build)


def qualified_comparison(args, store, verdict, inputs, design):
    run = FrozenRun(args.baseline)
    condition = design["policy_condition"]
    if (run.study_id != verdict["baseline_study_id"] or run.recipes[condition]["quality"] != design["policy_quality"]
        or design["primary_detector"] != "msp"):
        raise ValueError("The JPEG policy differs from the declared original study")
    index = read_json(args.scores)
    root = args.scores.resolve().parents[2]
    pixels_dir, _ = find_stage(root, "prospective-pixels", index["pixels"])
    controls = read_table(pixels_dir / "controls.parquet", ("object_id",))
    ids = [row["object_id"] for row in controls]
    pixels = np.load(pixels_dir / "original.npy", mmap_mode="r", allow_pickle=False)
    if pixels.shape != (len(ids), run.config.size, run.config.size, 3):
        raise ValueError("Frozen prospective pixels are not aligned")
    compressed = {}
    for seed in run.config.seeds:
        part = score_jpeg(run, store, pixels, ids, seed, condition, inputs)
        rows = read_table(part / "jpeg_scores.parquet", ("object_id",))
        if [row["object_id"] for row in rows] != ids:
            raise ValueError("JPEG score order differs from the frozen inputs")
        compressed[seed] = rows
    # Label custody is opened after all JPEG partitions have committed.
    custody = read_table(args.cohort.with_name("custody.parquet"), ("object_id",))
    labels = {row["object_id"]: row["class_id"] for row in custody}
    classes = np.array([labels[key] for key in ids])
    hidden = classes < 2
    original_rows = read_table(args.verdict.with_name("query_scores.parquet"), ("seed", "object_id"))
    k = design["review_budget"]
    draws = resample_counts(classes, design["bootstrap_draws"], design["bootstrap_seed"])
    metrics, losses = [], []
    payloads = [(row["jpeg_bytes"], row["jpeg_sha256"]) for row in compressed[run.config.seeds[0]]]
    if any([(row["jpeg_bytes"], row["jpeg_sha256"]) for row in rows] != payloads for rows in compressed.values()):
        raise ValueError("JPEG payloads differ between model passes")
    for seed, rows in compressed.items():
        old = {row["object_id"]: row["msp"] for row in original_rows if row["seed"] == seed}
        before, after = rank([old[key] for key in ids], ids), rank([row["msp"] for row in rows], ids)
        first, second = int(hidden[before[:k]].sum()), int(hidden[after[:k]].sum())
        published = next(row["hits"] for row in verdict["queue_metrics"] if row["seed"] == seed and row["method"] == "msp")
        if first != published:
            raise ValueError("Original comparator no longer reproduces")
        losses.append(occurrence_hits(before, draws, hidden, k) - occurrence_hits(after, draws, hidden, k))
        metrics.append({"seed": seed, "original_hits": first, "jpeg_hits": second, "loss_hits": first - second,
                        "jpeg_queue_ids": [ids[i] for i in after[:k]]})
    upper = float(np.quantile(np.mean(losses, axis=0), 1 - design["one_sided_alpha"]))
    reach = sum(row["jpeg_hits"] >= design["minimum_hits_per_queue"] for row in metrics)
    png = sum(row["png_bytes"] for row in controls)
    payload = sum(size for size, _ in payloads)
    result = {"status": "evaluated", "quality": design["policy_quality"], "png_bytes": png, "jpeg_bytes": payload,
            "jpeg_payload_fraction_of_png": payload / png, "queue_metrics": metrics,
            "mean_loss_hits": float(np.mean([row["loss_hits"] for row in metrics])),
            "one_sided_upper_mean_loss_hits": upper, "seeds_reaching_floor": reach,
            "passes_policy_gate": upper <= design["maximum_mean_loss_hits"] and reach >= design["minimum_passing_seeds"]}
    raw = [{"seed": seed, **row} for seed, rows in compressed.items() for row in rows]
    return result, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "plan", "cohort", "scores", "verdict", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    verdict, plan = read_json(args.verdict), read_json(args.plan)
    verified = verify(args.verdict.parent)
    expected = {key: digest(getattr(args, key)) for key in ("baseline", "plan", "cohort", "scores")}
    if (any(verified["inputs"][key] != value for key, value in expected.items())
        or verified["outputs"].get(args.verdict.name) != digest(args.verdict)
        or verdict["design"] != plan["inputs"]["design"]):
        raise ValueError("R7 must use the same inputs and previously chosen policy as the utility decision")
    inputs = expected | {"verdict": digest(args.verdict), "script": hash_script(Path(__file__).name)}
    store = Store(args.output, "conditional prospective JPEG decision")

    def build(out):
        passed = verdict["utility_gate"]["pass"]
        if passed:
            result, raw = qualified_comparison(args, store, verdict, inputs, verdict["design"])
            write_table(out / "jpeg_scores.parquet", raw, ("seed", "object_id"))
        else:
            result = {"status": "closed_by_preregistered_stop", "reason": "Original-image utility missed the locked gate",
                      "compressed_partitions_scored": 0}
        save_json(out / "prospective_policy.json", {"study_id": verdict["study_id"], "original_gate_passed": passed, **result})

    out = store.run("prospective-policy", inputs, build)
    print(out / "prospective_policy.json")


if __name__ == "__main__":
    main()
