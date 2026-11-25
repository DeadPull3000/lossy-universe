"""Fit the four bank and validation-encoding cutoffs using familiar images only."""

import argparse
from pathlib import Path

import numpy as np

from lossy_universe.artifacts import Store, digest, fingerprint, read_json, save_json, verify, write_table
from lossy_universe.codecs import decode, encode
from lossy_universe.data import PixelStore
from lossy_universe.detection import alarm_threshold, neighbours, normalise
from lossy_universe.models import batches
from lossy_universe.pipeline import FrozenRun, Scorer

from evaluate_volunteer_transfer import familiar_split, hash_script
from exact_search import ExactSearch
from score_matched_bank import BANKS, embed
from score_volunteer_rates import find_stage


ENCODINGS = ("original", "jpeg_strong")


def load_bank_index(path, baseline):
    index = read_json(path)
    receipt = verify(path.parent)
    design = index["design"]
    seeds = {str(seed) for seed in baseline["config"]["seeds"]}
    if (receipt["inputs"] != index or receipt["outputs"].get(path.name) != digest(path)
        or design["baseline_study_id"] != baseline["study_id"]
        or design["condition"] != ENCODINGS[1]
        or baseline["recipes"][ENCODINGS[1]]["quality"] != design["quality"]
        or set(index["banks"]) != seeds or set(index["scores"]) != seeds):
        raise ValueError("The matched-bank index does not match the frozen Galaxy10 protocol")
    return index


def fit_thresholds(rows):
    groups = {encoding: [row for row in rows if row["validation_encoding"] == encoding] for encoding in ENCODINGS}
    if sum(map(len, groups.values())) != len(rows):
        raise ValueError("Unexpected validation encoding")
    first, second = ([row["object_id"] for row in group] for group in groups.values())
    if not first or first != second or len(first) != len(set(first)):
        raise ValueError("Validation encodings must use the same unique, ordered familiar IDs")
    return {bank: {encoding: alarm_threshold([row[bank] for row in group])
                   for encoding, group in groups.items()} for bank in BANKS}


def fit_seed(run, store, seed, training, validation, matched, inputs):
    def build(out):
        scorer = Scorer(run._model(seed), run.config)
        jpeg_bank = np.load(matched / "bank.npy", allow_pickle=False)
        if (set(scorer.ids) != set(training) or read_json(matched / "bank_ids.json") != scorer.ids
            or jpeg_bank.shape != scorer.bank.shape):
            raise ValueError("Both banks must use the same frozen familiar training objects and dimensions")
        searches = {"original_bank": ExactSearch(scorer.bank, scorer.ids),
                    "jpeg_bank": ExactSearch(jpeg_bank, scorer.ids)}
        recipe = run.recipes[ENCODINGS[1]]
        size, k = run.config.size, run.config.neighbours
        rows = []
        with PixelStore(run.release) as pixels:
            for coding in ENCODINGS:
                features = []
                for chunk in batches(validation, run.config.batch_size):
                    originals = [pixels.read_rgb(row["source_row"]) for row in chunk]
                    images = originals if coding == "original" else [
                        decode(encode(rgb, recipe), recipe, size) for rgb in originals
                    ]
                    features.append(normalise(embed(scorer, images)))
                columns = {}
                for bank, search in searches.items():
                    if (bank, coding) == ("original_bank", "original"):
                        # Reproduce the original fit with the same reference search and query tiling.
                        columns[bank] = neighbours(np.concatenate(features), scorer.bank, scorer.ids, k)[0][:, -1]
                    else:
                        columns[bank] = np.concatenate([search.query(chunk, k)[0][:, -1] for chunk in features])
                for object_row, scores in zip(validation, np.column_stack(list(columns.values())), strict=True):
                    rows.append({"object_id": object_row["object_id"], "validation_encoding": coding,
                                 **{bank: float(value) for bank, value in zip(columns, scores, strict=True)}})
        thresholds = fit_thresholds(rows)
        historical = read_json(matched / "calibration.json")
        if (thresholds["original_bank"]["original"] != run.thresholds[seed]["knn"]
            or {bank: cells[ENCODINGS[1]] for bank, cells in thresholds.items()} != historical["thresholds"]
            or len(validation) != historical["validation_objects"]):
            raise ValueError(f"Could not reproduce the three archived calibration cells for seed {seed}")
        write_table(out / "validation_scores.parquet", rows, ("validation_encoding", "object_id"))
        save_json(out / "thresholds.json", thresholds)
        print(f"Seed {seed} calibrated all four cells on {len(validation):,} familiar validation IDs", flush=True)

    return store.run("validation-fit", inputs, build)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "matched", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run = FrozenRun(args.baseline)
    index = load_bank_index(args.matched, run.protocol)
    training, validation = familiar_split(run)
    validation_ids = [row["object_id"] for row in validation]
    if (set(training) & set(validation_ids)) or (set(training) | set(validation_ids)) & set(run.ids):
        raise ValueError("Known fitting identities overlap the scoring union or each other")
    store = Store(args.output, "familiar-only bank calibration")
    inputs = {
        "baseline": digest(args.baseline), "baseline_study_id": run.study_id, "matched_index": digest(args.matched),
        "external_study_id": index["design"]["external_study_id"], "split": run.protocol["split"],
        "validation_ids_sha256": fingerprint(validation_ids),
        "scripts": {name: hash_script(name) for name in (
            Path(__file__).name, "exact_search.py", "evaluate_volunteer_transfer.py", "score_matched_bank.py",
        )},
    }
    bank_root = args.matched.resolve().parents[2]
    fits = {}
    for seed in run.config.seeds:
        key = str(seed)
        bank, receipt = find_stage(bank_root, "bank", index["banks"][key])
        model = run.protocol["models"][key]
        if (receipt["inputs"]["seed"] != seed or receipt["inputs"]["original_model"] != model
            or receipt["inputs"]["design"] != index["design"]):
            raise ValueError(f"Matched bank receipt mismatch for seed {seed}")
        out = fit_seed(run, store, seed, training, validation, bank, inputs | {
            "seed": seed, "original_model": model, "matched_bank": index["banks"][key],
        })
        fits[key] = digest(out / "run_manifest.json")
    indexed = inputs | {"fits": fits}
    out = store.run("fit-index", indexed, lambda path: save_json(path / "calibration_fits.json", indexed))
    print(out / "calibration_fits.json")


if __name__ == "__main__":
    main()
