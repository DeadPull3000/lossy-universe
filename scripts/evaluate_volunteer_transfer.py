"""Calibrate an alternative on familiar Galaxy10 data and evaluate frozen DR8 transfer."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import yaml

from lossy_universe.artifacts import Store, digest, fingerprint, read_json, read_table, save_json, verify, write_table
from lossy_universe.codecs import decode, encode
from lossy_universe.data import FAMILIAR, PixelStore
from lossy_universe.detection import alarm_threshold, normalise, rank
from lossy_universe.evaluation import occurrence_hits, random_reference
from lossy_universe.models import batches, predict
from lossy_universe.pipeline import FrozenRun, Scorer

from exact_search import ExactSearch
from volunteer_image_rules import qualifying_pixels


METHODS = ("knn", "class_normalized_knn")
CONDITIONS = ("original", "jpeg_strong")


class TransferScorers:
    def __init__(self, scorer, training):
        self.scorer = scorer
        labels = np.array([training[key] for key in scorer.ids])
        indexes = np.asarray(scorer.ids)
        self.pooled = ExactSearch(scorer.bank, scorer.ids)
        self.classes = {label: ExactSearch(scorer.bank[labels == label], indexes[labels == label]) for label in FAMILIAR}

    def distances(self, features):
        normalized = normalise(features)
        k = self.scorer.config.neighbours
        pooled = self.pooled.query(normalized, k)[0][:, -1]
        per_class = np.column_stack([bank.query(normalized, k)[0][:, -1] for bank in self.classes.values()])
        return pooled, per_class

    def embed(self, rgb):
        s = self.scorer
        return predict(s.model, rgb, s.info["means"], s.info["std"], s.device)[1]


def familiar_split(run):
    split = run.resolve(run.protocol["split"])
    rows = read_table(split / "familiar.parquet", ("object_id",))
    if any(row["class_id"] not in FAMILIAR or row["role"] not in ("train", "validation") for row in rows):
        raise ValueError("Calibration needs familiar training and validation objects only")
    train = {row["object_id"]: row["class_id"] for row in rows if row["role"] == "train"}
    validation = [row for row in rows if row["role"] == "validation"]
    return train, validation


def hash_script(name):
    return sha256(Path(__file__).with_name(name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def calibrate(run, store, design, seed, training, validation, inputs):
    def build(out):
        sc = TransferScorers(Scorer(run._model(seed), run.config), training)
        classes = np.array([row["class_id"] for row in validation])
        if set(sc.scorer.ids) != set(training):
            raise ValueError("The reference bank differs from the frozen training projection")
        distances = []
        with PixelStore(run.release) as pixels:
            for batch in batches(validation, run.config.batch_size):
                images = [pixels.read_rgb(row["source_row"]) for row in batch]
                distances.append(sc.distances(sc.embed(images))[1])
        distances = np.concatenate(distances)
        scales = np.array([np.quantile(distances[classes == label, j], design["class_scale_quantile"], method="higher")
                           for j, label in enumerate(FAMILIAR)])
        if not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("Invalid class scales on familiar validation")
        normalized = np.min(distances / scales, axis=1)
        save_json(out / "calibration.json", {
            "seed": seed, "class_order": list(FAMILIAR), "scales": scales.tolist(),
            "threshold": alarm_threshold(normalized), "objects": len(validation),
        })

    print(f"Calibrating seed {seed} on familiar validation images", flush=True)
    return store.run("calibrate", inputs | {"seed": seed, "model": run.protocol["models"][str(seed)]}, build)


def prepare_pixels(run, store, protocol, path, inputs):
    inference_path = path.with_name("inference.parquet")
    if digest(inference_path) != protocol["inference_sha256"]:
        raise ValueError("Label-free external inference manifest changed")
    inference = read_table(inference_path, ("object_id",))
    allowed = {"object_id", "source_file", "source_sha256", "pixel_sha256", "historical_size_pass", "transform"}
    if len(inference) != protocol["n"] or any(set(row) != allowed for row in inference):
        raise ValueError("Unexpected external inference manifest coverage or fields")
    acquisition = path.resolve().parent.parent.parent

    def build(out):
        shape = (len(inference), run.config.size, run.config.size, 3)
        original = np.lib.format.open_memmap(out / "original.npy", mode="w+", dtype=np.uint8, shape=shape)
        jpeg = np.lib.format.open_memmap(out / "jpeg_strong.npy", mode="w+", dtype=np.uint8, shape=shape)
        sizes = []
        for i, row in enumerate(inference):
            source = (acquisition / row["source_file"]).resolve()
            if not source.is_relative_to(acquisition):
                raise ValueError("External source escaped its acquisition directory")
            raw = source.read_bytes()
            if sha256(raw).hexdigest() != row["source_sha256"]:
                raise ValueError(f"External preview digest changed for {row['object_id']}")
            rgb, meta = qualifying_pixels(raw)
            if rgb is None or sha256(rgb.tobytes()).hexdigest() != row["pixel_sha256"]:
                raise ValueError(f"Frozen image transformation no longer reproduces {row['object_id']}")
            png_bytes = encode(rgb, run.recipes["png"])
            jpeg_bytes = encode(rgb, run.recipes["jpeg_strong"])
            if not np.array_equal(decode(png_bytes, run.recipes["png"], run.config.size), rgb):
                raise ValueError("PNG pixel control failed")
            original[i] = rgb
            jpeg[i] = decode(jpeg_bytes, run.recipes["jpeg_strong"], run.config.size)
            sizes.append({"object_id": row["object_id"], "png_bytes": len(png_bytes), "jpeg_bytes": len(jpeg_bytes),
                          "historical_size_pass": meta["historical_size_pass"]})
        original.flush()
        jpeg.flush()
        write_table(out / "payloads.parquet", sizes, ("object_id",))

    print(f"Preparing {len(inference)} aligned original and JPEG arrays with independent PNG pixel checks", flush=True)
    return store.run("pixels", inputs | {"external_study_id": protocol["study_id"]}, build), inference


def score(run, store, seed, training, calibration, pixels, inference, protocol, inputs):
    def build(out):
        sc = TransferScorers(Scorer(run._model(seed), run.config), training)
        scales = np.asarray(read_json(calibration / "calibration.json")["scales"])
        rows = []
        for condition in CONDITIONS:
            images = np.load(pixels / f"{condition}.npy", mmap_mode="r", allow_pickle=False)
            start = 0
            for batch in batches(images, run.config.batch_size):
                base, per_class = sc.distances(sc.embed(batch))
                other = np.min(per_class / scales, axis=1)
                for offset, (knn, candidate) in enumerate(zip(base, other, strict=True)):
                    rows.append({"object_id": inference[start + offset]["object_id"], "condition": condition,
                                 "knn": float(knn), "class_normalized_knn": float(candidate)})
                start += len(batch)
        write_table(out / "scores.parquet", rows, ("object_id", "condition"))

    print(f"Scoring both encodings for seed {seed} on the label-free external projection", flush=True)
    return store.run("score", inputs | {"external_study_id": protocol["study_id"], "seed": seed,
                                     "calibration": digest(calibration / "run_manifest.json"),
                                     "pixels": digest(pixels / "run_manifest.json")}, build)


def evaluate(run, store, design, path, protocol, inference, pixels, fitted, computed, inputs):
    def build(out):
        custody = path.with_name("custody.parquet")
        if digest(custody) != protocol["custody_sha256"]:
            raise ValueError("External labels changed")
        labels = {row["object_id"]: row["class_id"] for row in read_table(custody, ("object_id",))}
        ids = [row["object_id"] for row in inference]
        if set(labels) != set(ids):
            raise ValueError("Custody and inference identities differ")
        classes = np.array([labels[key] for key in ids])
        hidden = classes < 2
        n, m, k = len(ids), int(hidden.sum()), design["review_budget"]
        if m != protocol["withheld"] or k != protocol["review_budget"]:
            raise ValueError("The scoring design differs from the external pool")
        rng = np.random.default_rng(design["bootstrap_seed"])
        draws = np.empty((design["bootstrap_draws"], len(ids)), dtype=np.int32)
        for label in np.unique(classes):
            idx = np.flatnonzero(classes == label)
            draws[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=len(draws))
        chance = random_reference(n, m, k)
        rows, bootstrap = [], {}
        for seed, directory in computed.items():
            scores = read_table(directory / "scores.parquet", ("object_id", "condition"))
            for condition in CONDITIONS:
                grouped = {row["object_id"]: row for row in scores if row["condition"] == condition}
                if set(grouped) != set(ids):
                    raise ValueError("External score coverage differs from the frozen pool")
                for method in METHODS:
                    values = np.array([grouped[key][method] for key in ids])
                    order = rank(values, ids)
                    hits = int(hidden[order[:k]].sum())
                    threshold = (run.thresholds[seed]["knn"]["threshold"] if method == "knn" else
                                 read_json(fitted[seed] / "calibration.json")["threshold"]["threshold"])
                    bootstrap[seed, method, condition] = occurrence_hits(order, draws, hidden, k) / m
                    rows.append({"seed": seed, "condition": condition, "method": method, "withheld_hits": hits,
                                 "recall": hits / m, "above_chance": hits > chance["upper_hits"],
                                 "familiar_alarm_rate": float((values[~hidden] > threshold).mean()),
                                 "disturbed_hits": int(np.count_nonzero(classes[order[:k]] == 0)),
                                 "merging_hits": int(np.count_nonzero(classes[order[:k]] == 1)),
                                 "top_k_ids": [ids[i] for i in order[:k]]})
        points = {(row["seed"], row["method"], row["condition"]): row["recall"] for row in rows}

        def comparison(first, second):
            delta = np.mean([bootstrap[seed, *first] - bootstrap[seed, *second] for seed in computed], axis=0)
            estimate = np.mean([points[seed, *first] - points[seed, *second] for seed in computed])
            return {"estimate": float(estimate), "interval_95": np.quantile(delta, (0.025, 0.975)).tolist()}

        gain = comparison(("class_normalized_knn", "original"), ("knn", "original"))
        jpeg_loss = {method: comparison((method, "original"), (method, "jpeg_strong")) for method in METHODS}
        majority = sum(row["above_chance"] for row in rows if row["method"] == "class_normalized_knn"
                       and row["condition"] == "original") > len(computed) / 2
        payloads = read_table(pixels / "payloads.parquet", ("object_id",))
        png_bytes = sum(row["png_bytes"] for row in payloads)
        jpeg_bytes = sum(row["jpeg_bytes"] for row in payloads)
        save_json(out / "external_transfer.json", {
            "study_id": protocol["study_id"], "baseline_study_id": run.study_id, "design": design,
            "n": n, "withheld": m, "budget": k, "chance": chance, "rows": rows,
            "candidate_original_recall_gain": gain, "candidate_above_chance_majority": majority,
            "candidate_clears_gain_gate": bool(majority and gain["interval_95"][0] > 0),
            "jpeg_recall_loss": jpeg_loss, "png_pixel_controls_passed": len(payloads),
            "jpeg_bytes": jpeg_bytes, "png_bytes": png_bytes, "jpeg_savings_vs_png": 1 - jpeg_bytes / png_bytes,
        })

    scores = {str(seed): digest(directory / "run_manifest.json") for seed, directory in computed.items()}
    return store.run("evaluate", inputs | {"external_study_id": protocol["study_id"], "scores": scores}, build)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--design", type=Path, default=Path("configs/extensions/gzd8-transfer.yaml"))
    parser.add_argument("--external", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    design = yaml.safe_load(args.design.read_text(encoding="utf-8"))
    run = FrozenRun(args.baseline)
    if (design["baseline_study_id"] != run.study_id or tuple(design["conditions"]) != CONDITIONS
        or design["candidate"] != METHODS[1] or not 0 < design["class_scale_quantile"] < 1):
        raise ValueError("Transfer design does not match the frozen baseline or supported candidate")
    training, validation = familiar_split(run)
    inputs = {"design": design, "scripts": {name: hash_script(name) for name in (
        Path(__file__).name, "exact_search.py", "volunteer_image_rules.py", "pilot_volunteer_cutouts.py",
    )}}
    store = Store(args.output, "independent DR8 transfer evaluation")
    fitted = {seed: calibrate(run, store, design, seed, training, validation, inputs) for seed in run.config.seeds}
    if args.external is None:
        for seed, directory in fitted.items():
            print(f"Seed {seed}: {directory / 'calibration.json'}")
        return
    verify(args.external.parent)
    protocol = read_json(args.external)
    if (fingerprint({key: value for key, value in protocol.items() if key != "study_id"}) != protocol["study_id"]
        or protocol["baseline_study_id"] != run.study_id
        or protocol["image_rules_sha256"] != digest(Path(__file__).with_name("volunteer_image_rules.py"))):
        raise ValueError("External freeze, baseline or image rules do not match")
    pixels, inference = prepare_pixels(run, store, protocol, args.external, inputs)
    computed = {seed: score(run, store, seed, training, directory, pixels, inference, protocol, inputs)
                for seed, directory in fitted.items()}
    for directory in computed.values():
        verify(directory)
    out = evaluate(run, store, design, args.external, protocol, inference, pixels, fitted, computed, inputs)
    print(out / "external_transfer.json")


if __name__ == "__main__":
    main()
