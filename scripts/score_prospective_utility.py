"""Score frozen GZD-5 original RGB queries without opening custody labels."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from lossy_universe.artifacts import Store, digest, fingerprint, read_json, read_table, save_json, verify, write_table
from lossy_universe.codecs import decode, encode
from lossy_universe.data import FAMILIAR, PixelStore
from lossy_universe.detection import normalise, softmax_score
from lossy_universe.models import predict
from lossy_universe.pipeline import FrozenRun, Scorer

from evaluate_volunteer_transfer import hash_script
from exact_search import ExactSearch
from score_proxy_utility import display_features, simple_scores
from volunteer_image_rules import qualifying_pixels


def inputs_ok(run, plan_path, external_path):
    plan, external = read_json(plan_path), read_json(external_path)
    for path in (plan_path, external_path):
        if verify(path.parent)["outputs"].get(path.name) != digest(path):
            raise ValueError("The prospective plan and cohort must have committed receipts")
    declared = {str(row["class_id"]): row["planned_count"] for row in plan["strata"]}
    mixture = external["class_counts"]
    design = plan["inputs"]["design"]
    if plan["inputs"].get("image_only_amendment") or plan["inputs"].get("prior_exclusion_journal_sha256"):
        mixture_matches = (mixture.keys() == declared.keys() and sum(mixture.values()) == plan["target_total"]
                           and all(mixture[str(label)] == declared[str(label)] for label in (0, 1))
                           and all(mixture[str(label)] >= design["minimum_familiar_per_class"] for label in FAMILIAR))
    else:
        mixture_matches = mixture == declared
    if (plan["plan_id"] != fingerprint(plan["inputs"]) or plan["inputs"]["study_id"] != run.study_id
        or external["study_id"] != fingerprint({k: v for k, v in external.items() if k != "study_id"})
        or external["plan_id"] != plan["plan_id"] or external["plan_sha256"] != digest(plan_path)
        or external["n"] != plan["target_total"] or not mixture_matches):
        raise ValueError("The frozen cohort must exactly meet the prospective plan")
    return plan, external


def prepare_pixels(run, store, external_path, external, inputs):
    inference = external_path.with_name("inference.parquet")
    if digest(inference) != external["inference_sha256"]:
        raise ValueError("The label-free inference table changed")
    rows = read_table(inference, ("object_id",))
    keys = {"object_id", "source_file", "source_sha256", "pixel_sha256", "historical_size_pass", "transform"}
    if len(rows) != external["n"] or any(set(row) != keys for row in rows):
        raise ValueError("Unexpected data in label-free prospective inference projection")
    root = external_path.resolve().parents[2]

    def build(out):
        size, recipe = run.config.size, run.recipes["png"]
        pixels = np.lib.format.open_memmap(out / "original.npy", mode="w+", dtype=np.uint8,
                                          shape=(len(rows), size, size, 3))
        controls = []
        for i, row in enumerate(rows):
            source = (root / row["source_file"]).resolve()
            if not source.is_relative_to(root):
                raise ValueError("Cutout escaped the acquisition cache")
            payload = source.read_bytes()
            rgb, _ = qualifying_pixels(payload)
            if (sha256(payload).hexdigest() != row["source_sha256"] or rgb is None
                or sha256(rgb.tobytes()).hexdigest() != row["pixel_sha256"]):
                raise ValueError(f"Acquired pixels differ for {row['object_id']}")
            png = encode(rgb, recipe)
            if not np.array_equal(rgb, decode(png, recipe, size)):
                raise ValueError("PNG control changed the prospective input pixels")
            pixels[i] = rgb
            controls.append({"object_id": row["object_id"], "png_bytes": len(png)})
        pixels.flush()
        del pixels
        write_table(out / "controls.parquet", controls, ("object_id",))
        print(f"Verified exact PNG pixels for {len(rows)} fresh candidate cutouts", flush=True)

    return store.run("prospective-pixels", inputs, build)


def fit_comparator(run, store, inputs):
    split = run.resolve(run.protocol["split"])
    rows = read_table(split / "familiar.parquet", ("object_id",))
    train = [row for row in rows if row["role"] == "train"]
    if not train or {row["class_id"] for row in train} != set(FAMILIAR):
        raise ValueError("Shape fitting requires the original familiar training population")

    def build(out):
        fitted = []
        with PixelStore(run.release) as pixels:
            for row in train:
                features = display_features(pixels.read_rgb(row["source_row"]))
                if features is not None:
                    fitted.append({"object_id": row["object_id"], **features})
        write_table(out / "fit_features.parquet", fitted, ("object_id",))
        save_json(out / "fit_counts.json", {"training_objects": len(train), "measurable": len(fitted)})

    return store.run("prospective-shape", inputs | {"train_split": run.protocol["split"]}, build)


def shape_values(pixels, ids, train_stage, design, k):
    valid = []
    for key, rgb in zip(ids, pixels, strict=True):
        features = display_features(rgb)
        if features is not None:
            valid.append({"object_id": key, **features})
    train = read_table(train_stage / "fit_features.parquet", ("object_id",))
    scores = dict.fromkeys(ids, float(design["shape_invalid_query_score"]))
    if valid:
        shape, _, _ = simple_scores(train, valid, k)
        scores.update({row["object_id"]: float(value) for row, value in zip(valid, shape, strict=True)})
    return scores, len(ids) - len(valid)


def score_seed(run, store, seed, pixels, ids, shape, inputs):
    def build(out):
        scorer = Scorer(run._model(seed), run.config)
        search = ExactSearch(scorer.bank, scorer.ids)
        rows = []
        for offset in range(0, len(pixels), run.config.batch_size):
            images = pixels[offset:offset + run.config.batch_size]
            logits, features = predict(scorer.model, list(images), scorer.info["means"], scorer.info["std"], scorer.device)
            knn = search.query(normalise(features), run.config.neighbours)[0][:, -1]
            rows.extend({"object_id": key, "msp": float(msp), "knn": float(distance), "shape_knn": shape[key]}
                        for key, msp, distance in zip(ids[offset:offset + len(images)], softmax_score(logits), knn, strict=True))
        write_table(out / "scores.parquet", rows, ("object_id",))
        print(f"Scored candidate RGB cutouts for seed {seed}", flush=True)

    return store.run("prospective-score", inputs | {"seed": seed, "model": run.protocol["models"][str(seed)]}, build)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "plan", "cohort", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run = FrozenRun(args.baseline)
    plan, external = inputs_ok(run, args.plan, args.cohort)
    inputs = {"baseline": digest(args.baseline), "baseline_study_id": run.study_id,
              "plan": digest(args.plan), "external": digest(args.cohort), "external_study_id": external["study_id"],
              "scripts": {name: hash_script(name) for name in (
                  Path(__file__).name, "exact_search.py", "score_proxy_utility.py", "volunteer_image_rules.py",
              )}}
    store = Store(args.output, "prospective original-image utility scoring")
    prepared = prepare_pixels(run, store, args.cohort, external, inputs)
    train = fit_comparator(run, store, {"baseline": inputs["baseline"], "scripts": inputs["scripts"]})
    controls = read_table(prepared / "controls.parquet", ("object_id",))
    ids = [row["object_id"] for row in controls]
    pixels = np.load(prepared / "original.npy", mmap_mode="r", allow_pickle=False)
    parts = {}
    with threadpool_limits(limits=run.config.threads):
        shape, invalid = shape_values(pixels, ids, train, plan["inputs"]["design"], run.config.neighbours)
        scored = inputs | {"pixels": digest(prepared / "run_manifest.json"), "shape": digest(train / "run_manifest.json"),
                           "shape_invalid_query_count": invalid}
        for seed in run.config.seeds:
            directory = score_seed(run, store, seed, pixels, ids, shape, scored)
            parts[str(seed)] = digest(directory / "run_manifest.json")
    index = scored | {"scores": parts}
    out = store.run("prospective-score-index", index, lambda path: save_json(path / "prospective_scores.json", index))
    print(out / "prospective_scores.json")


if __name__ == "__main__":
    main()
