"""Score two additional JPEG rates from an already frozen external image stage."""

import argparse
from pathlib import Path

import numpy as np
import yaml

from lossy_universe.artifacts import Store, digest, fingerprint, read_json, read_table, save_json, verify, write_table
from lossy_universe.codecs import decode, encode
from lossy_universe.models import batches
from lossy_universe.pipeline import FrozenRun, Scorer

from evaluate_volunteer_transfer import TransferScorers, familiar_split, hash_script


def find_stage(root, stage, sha256):
    matches = [path.parent for path in (root / stage).glob("*/run_manifest.json") if digest(path) == sha256]
    if len(matches) != 1:
        raise ValueError(f"Expected one {stage} receipt with the declared digest")
    return matches[0], verify(matches[0])


def upstream(path):
    report = read_json(path)
    manifest = verify(path.parent)["inputs"]
    root = path.resolve().parents[2]
    if report["study_id"] != manifest["external_study_id"]:
        raise ValueError("Transfer report differs from its receipt")
    scores = {int(seed): find_stage(root, "score", value) for seed, value in manifest["scores"].items()}
    pixel_refs = {stage["inputs"]["pixels"] for _, stage in scores.values()}
    if len(pixel_refs) != 1 or any(receipt["inputs"]["seed"] != seed or
                                  receipt["inputs"]["external_study_id"] != report["study_id"]
                                  for seed, (_, receipt) in scores.items()):
        raise ValueError("Prior scores differ in image source, study or seed")
    pixels, _ = find_stage(root, "pixels", pixel_refs.pop())
    calibration = {seed: find_stage(root, "calibrate", stage["inputs"]["calibration"])[0]
                   for seed, (_, stage) in scores.items()}
    return report, scores, pixels, calibration, manifest


def prepare_rates(run, store, originals, ids, rates, inputs):
    def build(out):
        source = np.load(originals, mmap_mode="r", allow_pickle=False)
        expected = (len(ids), run.config.size, run.config.size, 3)
        if source.shape != expected or source.dtype != np.uint8:
            raise ValueError("Original model inputs must be aligned uint8 RGB")
        rows = []
        for condition in rates:
            output = np.lib.format.open_memmap(out / f"{condition}.npy", mode="w+", dtype=np.uint8, shape=source.shape)
            recipe = run.recipes[condition]
            for index, rgb in enumerate(source):
                payload = encode(rgb, recipe)
                output[index] = decode(payload, recipe, run.config.size)
                rows.append({"object_id": ids[index], "condition": condition, "payload_bytes": len(payload)})
            output.flush()
            del output
        write_table(out / "payloads.parquet", rows, ("object_id", "condition"))

    print("Encoding JPEG 95 and JPEG 55 from the frozen external originals", flush=True)
    return store.run("pixels", inputs, build)


def score_rates(run, store, seed, training, calibration, pixels, ids, rates, inputs):
    def build(out):
        scorer = TransferScorers(Scorer(run._model(seed), run.config), training)
        fitted = read_json(calibration / "calibration.json")
        if fitted["seed"] != seed or set(scorer.scorer.ids) != set(training):
            raise ValueError("Rate sweep model and calibration differ from the declared reference")
        scales = np.asarray(fitted["scales"])
        rows = []
        for condition in rates:
            images = np.load(pixels / f"{condition}.npy", mmap_mode="r", allow_pickle=False)
            index = 0
            for batch in batches(images, run.config.batch_size):
                pooled, per_class = scorer.distances(scorer.embed(batch))
                candidate = np.min(per_class / scales, axis=1)
                for offset, (base, other) in enumerate(zip(pooled, candidate, strict=True)):
                    rows.append({"object_id": ids[index + offset], "condition": condition,
                                 "knn": float(base), "class_normalized_knn": float(other)})
                index += len(batch)
        write_table(out / "scores.parquet", rows, ("object_id", "condition"))

    print(f"Scoring additional external JPEG rates for seed {seed}", flush=True)
    return store.run("score", inputs | {"seed": seed, "model": run.protocol["models"][str(seed)],
                                        "calibration": digest(calibration / "run_manifest.json"),
                                        "rate_pixels": digest(pixels / "run_manifest.json")}, build)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--transfer", type=Path, required=True)
    parser.add_argument("--design", type=Path, default=Path("configs/extensions/gzd8-preview-policy.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    design = yaml.safe_load(args.design.read_text(encoding="utf-8"))
    report, scores, originals, fitted, manifest = upstream(args.transfer)
    protocol = read_json(args.external)
    verify(args.external.parent)
    run = FrozenRun(args.baseline)
    if (fingerprint({key: val for key, val in protocol.items() if key != "study_id"}) != protocol["study_id"]
        or (protocol["study_id"], protocol["baseline_study_id"]) != (report["study_id"], run.study_id)
        or protocol["study_id"] != design["external_study_id"] or set(scores) != set(run.config.seeds)):
        raise ValueError("Rate sweep must use the same frozen external pool and fitted seeds")
    if any(hash_script(name) != value for name, value in manifest["scripts"].items()):
        raise ValueError("The prior external scoring code differs from the locked receipt")
    rates = tuple(design["additional_rates"])
    if rates != ("jpeg_mild", "jpeg_medium") or [run.recipes[name]["quality"] for name in rates] != [95, 55]:
        raise ValueError("Expected the two additional frozen JPEG recipes")
    inference = args.external.with_name("inference.parquet")
    if digest(inference) != protocol["inference_sha256"]:
        raise ValueError("External inference projection changed")
    ids = [row["object_id"] for row in read_table(inference, ("object_id",))]
    if len(ids) != protocol["n"] or ids != sorted(ids):
        raise ValueError("External model-input order changed")
    files = [row["object_id"] for row in read_table(originals / "payloads.parquet", ("object_id",))]
    if files != ids:
        raise ValueError("Previously scored model inputs differ from the frozen order")
    store = Store(args.output, "exploratory external JPEG rates")
    inputs = {"design": design, "script_sha256": hash_script(Path(__file__).name),
              "prior_transfer": digest(args.transfer), "original_pixels": digest(originals / "run_manifest.json")}
    pixels = prepare_rates(run, store, originals / "original.npy", ids, rates, inputs)
    training, _ = familiar_split(run)
    new_scores = {seed: score_rates(run, store, seed, training, fitted[seed], pixels, ids, rates, inputs)
                  for seed in run.config.seeds}
    meta = inputs | {"rate_pixels": digest(pixels / "run_manifest.json"),
                     "scores": {str(seed): digest(path / "run_manifest.json") for seed, path in new_scores.items()}}
    meta_path = store.run("index", meta, lambda out: save_json(out / "rate_scores.json", meta))
    print(meta_path / "rate_scores.json")


if __name__ == "__main__":
    main()
