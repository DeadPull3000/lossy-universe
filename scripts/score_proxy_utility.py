"""Build label-free proxy scores for a bounded seven-class development rehearsal."""

import argparse
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from filelock import FileLock
import numpy as np
import yaml

from lossy_universe.artifacts import Store, digest, fingerprint, read_table, save_json, write_table
from lossy_universe.codecs import decode, encode
from lossy_universe.data import FAMILIAR, PixelStore
from lossy_universe.detection import normalise, softmax_score
from lossy_universe.models import batches, fit_model, predict
from lossy_universe.pipeline import FrozenRun, Scorer

from evaluate_volunteer_transfer import hash_script
from exact_search import ExactSearch


FEATURES = ("concentration", "asymmetry", "log_area")


@lru_cache(maxsize=2)
def geometry(size):
    axis = (np.arange(size) - (size - 1) / 2) / size
    radii = np.hypot(axis[:, None], axis[None, :])
    aperture = radii <= 0.375
    background = (radii >= 0.39) & (radii <= 0.47)
    radial_order = np.argsort(radii[aperture], kind="stable")
    return aperture, background, radial_order, radii[aperture][radial_order]


def display_features(rgb):
    if (rgb.ndim != 3 or rgb.shape[0] != rgb.shape[1] or rgb.shape[2] != 3
        or rgb.shape[0] < 16 or rgb.dtype != np.uint8):
        raise ValueError("Expected a square uint8 RGB cutout at least 16 pixels wide")
    aperture, ring, radial_order, radii = geometry(len(rgb))
    gray = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]) / 255
    background = np.median(gray[ring])
    residual = np.maximum(gray - background, 0)
    signal = residual[aperture]
    flux = np.cumsum(signal[radial_order])
    total = flux[-1]
    if total <= 0:
        return None
    inner, outer = radii[np.searchsorted(flux, total * np.array([0.2, 0.8]))]
    if inner <= 0:
        return None
    noise = 1.4826 * np.median(abs(gray[ring] - background))
    area = np.count_nonzero(signal > max(3 * noise, 1 / 255))
    return {"concentration": float(5 * np.log10(outer / inner)),
            "asymmetry": float(abs(residual - residual[::-1, ::-1])[aperture].sum() / (2 * total)),
            "log_area": float(np.log1p(area))}


def sample(rows, cap, seed, label, stream):
    rng = np.random.default_rng(np.random.SeedSequence([seed, label, stream]))
    picks = sorted(rng.choice(len(rows), size=min(cap, len(rows)), replace=False))
    return [rows[i] for i in picks]


def select_roles(rows, split_seed, design):
    holdout = design["proxy_class"]
    labels = [label for label in FAMILIAR if label != holdout]
    seed = design["sampling_seed"]
    train, early_stop, query = [], [], []
    for label in labels:
        training = [row for row in rows if row["class_id"] == label and row["role"] == "train"]
        validation = [row for row in rows if row["class_id"] == label and row["role"] == "validation"]
        # Preserve the query half of the historical rehearsal's familiar validation split.
        rng = np.random.default_rng(np.random.SeedSequence([split_seed, label, holdout]))
        validation = [validation[i] for i in rng.permutation(len(validation))]
        mid = len(validation) // 2
        train.extend(sample(training, design["training_cap_per_class"], seed, label, 0))
        early_stop.extend(sample(validation[:mid], design["early_stop_cap_per_class"], seed, label, 1))
        query.extend(validation[mid:])
    query.extend(row for row in rows if row["class_id"] == holdout and row["role"] == "validation")
    key = lambda row: row["object_id"]
    return {"train": sorted(train, key=key), "early_stop": sorted(early_stop, key=key), "query": sorted(query, key=key)}


def prepare(run, store, roles, inputs):
    def build(out):
        fits, fit_features, queries, labels, excluded = [], [], [], [], []
        with PixelStore(run.release) as source:
            for role, group in roles.items():
                for row in group:
                    rgb = source.read_rgb(row["source_row"])
                    features = display_features(rgb)
                    key = row["object_id"]
                    if features is None:
                        excluded.append({"object_id": key, "role": role, "reason": "no measurable aperture flux"})
                    elif role == "query":
                        recipe = run.recipes["png"]
                        if not np.array_equal(rgb, decode(encode(rgb, recipe), recipe, run.config.size)):
                            raise ValueError("PNG pixel parity failed on a proxy query")
                        queries.append({"object_id": key, "source_row": row["source_row"], **features})
                        labels.append({"object_id": key, "class_id": row["class_id"]})
                    else:
                        fits.append(row)
                        if role == "train":
                            fit_features.append({"object_id": key, **features})
        write_table(out / "fit.parquet", fits, ("object_id",))
        write_table(out / "train_features.parquet", fit_features, ("object_id",))
        write_table(out / "queries.parquet", queries, ("object_id",))
        write_table(out / "query_labels.parquet", labels, ("object_id",))
        save_json(out / "input_checks.json", {"requested": {key: len(rows) for key, rows in roles.items()},
                                               "excluded": excluded, "png_pixel_controls": len(queries)})
        print(f"Prepared {len(queries):,} disjoint proxy queries with exact PNG pixels", flush=True)

    return store.run("proxy-inputs", inputs, build)


def simple_scores(fits, queries, k):
    ids = [row["object_id"] for row in fits]
    train, test = [np.array([[row[name] for name in FEATURES] for row in rows]) for rows in (fits, queries)]
    center, spread = train.mean(axis=0), train.std(axis=0)
    spread[spread == 0] = 1
    train, test = (train - center) / spread, (test - center) / spread
    shape = ExactSearch(train[:, :2], ids).query(test[:, :2], k)[0][:, -1]
    size = ExactSearch(train[:, 2:], ids).query(test[:, 2:], k)[0][:, -1]
    return shape, size, dict(zip(FEATURES, zip(center.tolist(), spread.tolist()), strict=True))


def score_seed(run, store, config, seed, fit, queries, simple, kept_labels, inputs):
    def build(out):
        resume = store.root / "proxy-checkpoints" / f"{fingerprint(inputs)}.pt"
        resume.parent.mkdir(exist_ok=True, parents=True)
        with FileLock(str(resume) + ".lock", timeout=0):
            fit_model(run.release, fit, config, seed, out, labels=kept_labels, progress=resume)
        scorer = Scorer(out, config)
        expected = [row["object_id"] for row in fit if row["role"] == "train"]
        if scorer.ids != expected:
            raise ValueError("Proxy CNN bank differs from the familiar shape and size reference IDs")
        rows = []
        search = ExactSearch(scorer.bank, scorer.ids)
        # Each encoding-free forward produces logits and embeddings for both CNN scores.
        with PixelStore(run.release) as source:
            for group in batches(queries, config.batch_size):
                rgb = [source.read_rgb(row["source_row"]) for row in group]
                logits, vectors = predict(scorer.model, rgb, scorer.info["means"], scorer.info["std"], scorer.device)
                distances = search.query(normalise(vectors), config.neighbours)[0][:, -1]
                for row, knn, msp in zip(group, distances, softmax_score(logits), strict=True):
                    key = row["object_id"]
                    shape, size = simple[key]
                    rows.append({"object_id": key, "knn": float(knn), "msp": float(msp),
                                 "shape_knn": float(shape), "size_knn": float(size)})
        write_table(out / "proxy_scores.parquet", rows, ("object_id",))
        print(f"Scored all proxy queries with seed {seed}", flush=True)

    return store.run("proxy-score", inputs, build)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--design", type=Path, default=Path("configs/extensions/r5-proxy-utility.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run = FrozenRun(args.baseline)
    design = yaml.safe_load(args.design.read_text(encoding="utf-8"))
    if (design["baseline_study_id"] != run.study_id or design["proxy_class"] != 7
        or tuple(design["budgets"]) != run.config.budgets or not 0 < design["rare_prevalence"] < 1
        or len(set(design["seeds"])) != len(design["seeds"]) or len(design["seeds"]) < 2):
        raise ValueError("Proxy design differs from the intended familiar-only rehearsal")
    config = replace(run.config, profile="development", seeds=tuple(design["seeds"]), widths=tuple(design["widths"]),
                     embedding_dim=design["embedding_dim"], epochs=design["epochs"], patience=design["patience"])
    rows = read_table(run.resolve(run.protocol["split"]) / "familiar.parquet", ("object_id",))
    if any(row["class_id"] not in FAMILIAR or row["role"] not in ("train", "validation") for row in rows):
        raise ValueError("Proxy development requires only the frozen familiar projection")
    roles = select_roles(rows, run.config.split_seed, design)
    ids = [{row["object_id"] for row in group} for group in roles.values()]
    if len(set.union(*ids)) != sum(map(len, ids)) or set.union(*ids) & set(run.ids):
        raise ValueError("Development roles overlap each other or the frozen scoring union")
    store = Store(args.output, "bounded familiar-only development proxy utility")
    common = {"baseline": digest(args.baseline), "design": design, "profile": config.resolved(), "split": run.protocol["split"],
              "source": {name: hash_script(name) for name in (Path(__file__).name, "exact_search.py")}}
    prepared = prepare(run, store, roles, common)
    fit = read_table(prepared / "fit.parquet", ("object_id",))
    queries = read_table(prepared / "queries.parquet", ("object_id",))
    training = read_table(prepared / "train_features.parquet", ("object_id",))
    kept = tuple(label for label in FAMILIAR if label != design["proxy_class"])
    if {row["class_id"] for row in fit} != set(kept) or [row["object_id"] for row in training] != [
        row["object_id"] for row in fit if row["role"] == "train"
    ]:
        raise ValueError("Fit rows expose the proxy class or differ across detectors")
    shape, size, scaling = simple_scores(training, queries, config.neighbours)
    simple = {row["object_id"]: (left, right) for row, left, right in zip(queries, shape, size, strict=True)}
    inputs = common | {"prepared": digest(prepared / "run_manifest.json"), "feature_scaling": scaling}
    parts = {}
    for seed in config.seeds:
        out = score_seed(run, store, config, seed, fit, queries, simple, kept, inputs | {"seed": seed})
        parts[str(seed)] = digest(out / "run_manifest.json")
    indexed = inputs | {"scores": parts}
    out = store.run("proxy-score-index", indexed, lambda path: save_json(path / "proxy_score_index.json", indexed))
    print(out / "proxy_score_index.json")


if __name__ == "__main__":
    main()
