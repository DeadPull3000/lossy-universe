"""Build JPEG-matched familiar banks and score their fixed compressed queries."""

import argparse
from pathlib import Path

import numpy as np
import yaml

from lossy_universe.artifacts import Store, digest, read_json, read_table, save_json, write_table
from lossy_universe.codecs import decode, encode
from lossy_universe.data import FAMILIAR, PixelStore
from lossy_universe.detection import alarm_threshold, normalise, rank
from lossy_universe.models import batches, predict
from lossy_universe.pipeline import FrozenRun, Scorer

from evaluate_volunteer_transfer import hash_script
from exact_search import ExactSearch
from score_volunteer_rates import upstream


BANKS = ("original_bank", "jpeg_bank")
POOLS = ("external", "galaxy10")


def embed(scorer, images):
    return predict(scorer.model, images, scorer.info["means"], scorer.info["std"], scorer.device)[1]


def frozen_development(run):
    split = run.resolve(run.protocol["split"])
    rows = read_table(split / "familiar.parquet", ("object_id",))
    if any(row["class_id"] not in FAMILIAR or row["role"] not in ("train", "validation") for row in rows):
        raise ValueError("Expected only the familiar training and validation split")
    training = {row["object_id"]: row["source_row"] for row in rows if row["role"] == "train"}
    validation = [row["source_row"] for row in rows if row["role"] == "validation"]
    return training, validation


def build_bank(run, store, scorer, training, validation, inputs):
    def build(out):
        if set(training) != set(scorer.ids):
            raise ValueError("The matched bank must use exactly the original training objects")
        recipe = run.recipes[inputs["design"]["condition"]]
        training_order = [training[key] for key in scorer.ids]

        def compressed_features(pixels, indices):
            for chunk in batches(indices, run.config.batch_size):
                decoded = [decode(encode(pixels.read_rgb(index), recipe), recipe, run.config.size) for index in chunk]
                yield normalise(embed(scorer, decoded))

        with PixelStore(run.release) as pixels:
            bank = np.concatenate(list(compressed_features(pixels, training_order)))
            if bank.shape != scorer.bank.shape:
                raise ValueError("The JPEG bank and original bank must have identical dimensions and rows")
            searches = {
                "original_bank": ExactSearch(scorer.bank, scorer.ids),
                "jpeg_bank": ExactSearch(bank, scorer.ids),
            }
            results = {name: [] for name in searches}
            for features in compressed_features(pixels, validation):
                for name, search in searches.items():
                    results[name].append(search.query(features, run.config.neighbours)[0][:, -1])
        np.save(out / "bank.npy", bank, allow_pickle=False)
        save_json(out / "bank_ids.json", scorer.ids)
        save_json(out / "calibration.json", {
            "thresholds": {name: alarm_threshold(np.concatenate(values)) for name, values in results.items()},
            "validation_objects": len(validation), "reference_objects": len(bank),
        })
        print(f"Fitted {len(bank):,} JPEG reference vectors and checked {len(validation):,} validation images", flush=True)

    return store.run("bank", inputs, build)


def compare_and_rows(run, scorer, target, ids, source_scores, features, bank, k):
    jpeg_ids = read_json(bank / "bank_ids.json")
    if jpeg_ids != scorer.ids:
        raise ValueError("JPEG bank identity order differs from the frozen original bank")
    searches = {
        "original_bank": ExactSearch(scorer.bank, scorer.ids),
        "jpeg_bank": ExactSearch(np.load(bank / "bank.npy", allow_pickle=False), jpeg_ids),
    }
    new = {name: [] for name in searches}
    for chunk in features:
        vectors = normalise(chunk)
        for name, search in searches.items():
            new[name].extend(search.query(vectors, k)[0][:, -1])
    if any(len(values) != len(ids) for values in new.values()):
        raise ValueError(f"Incomplete matched-bank scoring for {target}")
    first = np.asarray(new["original_bank"])
    original = np.array([row["knn"] for row in source_scores])
    cutoff = run.thresholds[scorer.info["seed"]]["knn"]["threshold"]
    if (not np.allclose(first, original, rtol=1e-12, atol=1e-12)
        or not np.array_equal(rank(first, ids), rank(original, ids))
        or not np.array_equal(first > cutoff, original > cutoff)):
        raise ValueError(f"Replayed original-bank score, ordering or alarm changed for {target}")
    return [{
        "object_id": key, "pool_source": target, "original_bank": float(original[i]),
        "jpeg_bank": float(new["jpeg_bank"][i]),
    } for i, key in enumerate(ids)], float(np.max(abs(first - original)))


def feature_batches(memory, scorer, *, embed_pixels):
    for chunk in batches(memory, scorer.config.batch_size):
        yield embed(scorer, chunk) if embed_pixels else chunk


def score(run, store, scorer, external_pixels, external_prior, internal_prior, bank, inputs):
    def build(out):
        rows = []
        checks = {}
        for name in POOLS:
            if name == "external":
                prior = [r for r in read_table(external_prior / "scores.parquet", ("object_id", "condition"))
                         if r["condition"] == "jpeg_strong"]
                ids = [row["object_id"] for row in read_table(external_pixels / "payloads.parquet", ("object_id",))]
                memory = np.load(external_pixels / "jpeg_strong.npy", mmap_mode="r", allow_pickle=False)
                if memory.shape != (len(ids), run.config.size, run.config.size, 3) or memory.dtype != np.uint8:
                    raise ValueError("Unexpected frozen JPEG query arrays")
            else:
                prior = read_table(internal_prior / "scores.parquet", ("object_id",))
                ids = run.ids
                memory = np.load(internal_prior / "embeddings.npy", mmap_mode="r", allow_pickle=False)
                if memory.shape != (len(ids), run.config.embedding_dim) or any(
                    row["embedding_row"] != index for index, row in enumerate(prior)
                ):
                    raise ValueError("Incorrect internal JPEG embedding order")
            if [row["object_id"] for row in prior] != ids:
                raise ValueError(f"Stored paired identities differ for {name}")
            extra, error = compare_and_rows(
                run, scorer, name, ids, prior, feature_batches(memory, scorer, embed_pixels=name == "external"),
                bank, run.config.neighbours,
            )
            rows.extend(extra)
            checks[name] = {"objects": len(extra), "max_original_bank_replay_error": error}
        write_table(out / "scores.parquet", rows, ("pool_source", "object_id"))
        save_json(out / "replay_checks.json", checks)

    print(f"Comparing both reference banks on the two fixed JPEG query sets for seed {inputs['seed']}", flush=True)
    return store.run("score", inputs | {
        "external_pixels": digest(external_pixels / "run_manifest.json"),
        "external_scores": digest(external_prior / "run_manifest.json"),
        "internal_scores": digest(internal_prior / "run_manifest.json"),
        "bank": digest(bank / "run_manifest.json"),
    }, build)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "external-results", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--design", type=Path, default=Path("configs/extensions/jpeg15-matched-bank.yaml"))
    args = parser.parse_args()
    design = yaml.safe_load(args.design.read_text(encoding="utf-8"))
    run = FrozenRun(args.baseline)
    external, prior, pixels, _, _ = upstream(args.external_results)
    if (design["baseline_study_id"] != run.study_id or external["baseline_study_id"] != run.study_id
        or external["study_id"] != design["external_study_id"] or set(prior) != set(run.config.seeds)
        or design["condition"] != "jpeg_strong" or run.recipes[design["condition"]]["quality"] != design["quality"]):
        raise ValueError("Expected the declared JPEG 15 recipe, frozen model seeds and external study")
    training, validation = frozen_development(run)
    store = Store(args.output, "exploratory JPEG matched reference bank")
    inputs = {"design": design, "external_results": digest(args.external_results),
              "source": {name: hash_script(name) for name in (Path(__file__).name, "exact_search.py")}}
    bank_refs, scores = {}, {}
    for seed in run.config.seeds:
        inputs_seed = inputs | {"seed": seed, "original_model": run.protocol["models"][str(seed)]}
        scorer = Scorer(run._model(seed), run.config)
        print(f"Building JPEG 15 reference bank and thresholds for seed {seed}", flush=True)
        bank = build_bank(run, store, scorer, training, validation, inputs_seed)
        internal = run.path(run._index("score", design["condition"], seed))
        partition = score(run, store, scorer, pixels, prior[seed][0], internal, bank, inputs_seed)
        bank_refs[str(seed)] = digest(bank / "run_manifest.json")
        scores[str(seed)] = digest(partition / "run_manifest.json")
    index = inputs | {"banks": bank_refs, "scores": scores}
    out = store.run("index", index, lambda path: save_json(path / "matched_bank_scores.json", index))
    print(out / "matched_bank_scores.json")


if __name__ == "__main__":
    main()
