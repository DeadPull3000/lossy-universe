from hashlib import sha256
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from filelock import FileLock, Timeout

from .artifacts import Store, digest, fingerprint, read_json, read_table, save_json, verify, write_table
from .benchmark import benchmark
from .codecs import encode, encode_condition, load_encoded, pilot_codec
from .config import CONDITIONS, Config
from .data import FAMILIAR, PixelStore, audit_release, build_pools, source_stamp, split_release, write_fixture
from .detection import neighbours, normalise, rank, softmax_score
from .evaluation import check_embedding_bound, evaluate, random_reference, replay_primary_contrast
from .models import FamiliarCNN, accelerator_backend, batches, checked_arrays, configure_device, fit_model, predict, to_tensor


def _keyed(path):
    return {row["object_id"]: row for row in read_table(path, ("object_id",))}


def _fitting_contract():
    root = Path(__file__).parent
    return {name: digest(root / name) for name in ("models.py", "detection.py", "data.py")}


class Study:
    def __init__(self, root, provenance):
        self.store = Store(root, provenance)
        self.root = self.store.root

    def _run(self, name, inputs, build, *, index=None):
        directory = self.store.run(name, inputs, build)
        pointers = self.root / "index"
        pointers.mkdir(parents=True, exist_ok=True)
        key = index or name
        partial = pointers / f".{key}.{uuid4().hex}.tmp"
        save_json(partial, {"directory": directory.relative_to(self.root).as_posix(),
                            "manifest_sha256": digest(directory / "run_manifest.json")})
        os.replace(partial, pointers / f"{key}.json")
        return directory

    def path(self, label):
        pointer = self.root / "index" / f"{label}.json"
        if not pointer.exists():
            raise ValueError(f"Missing upstream stage {label} in {self.root}")
        return self.resolve(read_json(pointer))

    def resolve(self, ref):
        directory = (self.root / ref["directory"]).resolve()
        if not directory.is_relative_to(self.root):
            raise ValueError("Stage path outside the study root")
        if digest(directory / "run_manifest.json") != ref["manifest_sha256"]:
            raise ValueError(f"Receipt changed for {directory}")
        verify(directory)
        return directory

    def reference(self, directory):
        return {"directory": directory.relative_to(self.root).as_posix(),
                "manifest_sha256": digest(directory / "run_manifest.json")}

    def source(self, data_manifest, audit=None):
        source = Path(data_manifest["source"])
        if source_stamp(source) != data_manifest["source_stamp"]:
            raise ValueError("Audited file changed. Re-audit the source before continuing")
        if cache := data_manifest.get("pixel_cache"):
            source = audit / cache["path"]
            if source_stamp(source) != cache["stamp"]:
                raise ValueError("Audited native RGB cache changed")
        return source

    def audit(self, config, source, decisions=None):
        source = Path(source).resolve()
        dispositions = read_json(decisions) if decisions else None
        return self._run("audit", {"source": str(source), "sha256": digest(source), "config": config.resolved(),
                                   "dispositions": dispositions},
                         lambda out: audit_release(source, config, out, dispositions))

    def split(self, config):
        audit = self.path("audit")
        return self._run("split", {"audit": self.reference(audit), "split_seed": config.split_seed},
                         lambda out: split_release(audit, config, out))

    def _familiar(self):
        audit, split = self.path("audit"), self.path("split")
        if verify(split)["inputs"]["audit"] != self.reference(audit):
            raise ValueError("The split references a different audit")
        rows = read_table(split / "familiar.parquet", ("object_id",))
        if any(row["role"] not in {"train", "validation"} or row["class_id"] not in FAMILIAR for row in rows):
            raise ValueError("Unexpected data in familiar projection")
        manifest = read_json(audit / "data_manifest.json")
        return self.source(manifest, audit), rows, self.reference(split)

    def pilot(self, config):
        source, rows, split = self._familiar()
        return self._run("pilot-codec", {"split": split, "config": config.resolved()},
                         lambda out: pilot_codec(source, rows, config, out))

    def train(self, config, seed, preflight=False, *, through_epoch=None):
        if through_epoch is not None and (preflight or not 1 <= through_epoch <= config.epochs):
            raise ValueError("through_epoch must fall within the fitting schedule and cannot be used in preflight")
        source, rows, split = self._familiar()
        key = f"{'preflight' if preflight else 'train'}-{seed}"
        inputs = {"split": split, "seed": seed, "preflight": preflight, "config": config.resolved(),
                  "fitting_contract": _fitting_contract()}

        def build(out):
            if preflight:
                fit_model(source, rows, config, seed, out, preflight=True)
                return
            checkpoint_dir = self.root / "training-checkpoints"
            checkpoint_dir.mkdir(exist_ok=True)
            checkpoint_id = fingerprint({"inputs": inputs, "environment": self.store.env})
            progress = checkpoint_dir / f"{checkpoint_id}.pt"
            try:
                with FileLock(str(progress) + ".lock", timeout=0):
                    fit_model(source, rows, config, seed, out, progress=progress, through_epoch=through_epoch)
            except Timeout as error:
                raise ValueError(f"Another worker is fitting seed {seed} with this configuration") from error

        return self._run("train", inputs, build, index=key)

    def rehearse(self, config):
        source, rows, split = self._familiar()

        def build(out):
            holdout, fit, queries = 7, [], []
            labels = tuple(label for label in FAMILIAR if label != holdout)
            fit.extend(row for row in rows if row["role"] == "train" and row["class_id"] in labels)
            for label in labels:
                validation = [row for row in rows if row["role"] == "validation" and row["class_id"] == label]
                rng = np.random.default_rng(np.random.SeedSequence([config.split_seed, label, holdout]))
                validation = [validation[i] for i in rng.permutation(len(validation))]
                midpoint = len(validation) // 2
                fit.extend(validation[:midpoint])
                queries.extend(validation[midpoint:])
            hidden = [row for row in rows if row["role"] == "validation" and row["class_id"] == holdout]
            queries.extend(hidden)
            queries.sort(key=lambda row: row["object_id"])
            fit_model(source, fit, config, config.seeds[0], out, labels=labels)
            scorer = Scorer(out, config)
            with PixelStore(source) as pixels:
                values = [row["knn"] for batch in batches(queries, config.batch_size)
                          for row in scorer.score([pixels.read_rgb(item["source_row"]) for item in batch])[0]]
            k = min(config.primary_budget, len(queries))
            ordered = rank(values, [row["object_id"] for row in queries])
            hits = sum(queries[index]["class_id"] == holdout for index in ordered[:k])
            save_json(out / "rehearsal.json", {"proxy_class": holdout, "k": k, "hits": hits, "count": len(queries),
                                              "hidden": len(hidden), "chance": random_reference(len(queries), len(hidden), k)})

        return self._run("rehearse", {"split": split, "config": config.resolved()}, build)

    def freeze(self, config):
        if config.profile == "development":
            raise ValueError("Development profiles cannot freeze a production pool")
        _, familiar, split = self._familiar()
        pilot = self.path("pilot-codec")
        pilot_receipt = verify(pilot)
        pilot_inputs = pilot_receipt["inputs"]
        if (
            pilot_inputs["split"] != split or pilot_receipt["environment"] != self.store.env
            or any(fingerprint(pilot_inputs["config"][key]) != fingerprint(config.resolved()[key])
                   for key in ("size", "pilot_seed", "quality_grid", "rate_gap"))
        ):
            raise ValueError("Codec pilot was made with another split, build or rate policy")
        recipes = read_json(pilot / "recipes.json")["recipes"]
        models, thresholds = {}, {}
        for seed in config.seeds:
            directory = self.path(f"train-{seed}")
            info = read_json(directory / "model.json")
            training_receipt = verify(directory)
            inputs = training_receipt["inputs"]
            compared = ("widths", "embedding_dim", "epochs", "patience", "batch_size", "neighbours", "device", "threads",
                        "memory_format")
            expected = config.resolved()
            if (
                inputs["split"] != split or info["seed"] != seed or info["preflight"]
                or training_receipt["environment"] != self.store.env or inputs["fitting_contract"] != _fitting_contract()
                or any(fingerprint(inputs["config"].get(key)) != fingerprint(expected[key]) for key in compared)
            ):
                raise ValueError(f"Seed {seed} checkpoint doesn't match the requested protocol")
            bank_ids = read_json(directory / "bank_ids.json")
            if bank_ids != [row["object_id"] for row in familiar if row["role"] == "train"]:
                raise ValueError(f"Seed {seed} bank does not match the familiar train IDs")
            if config.profile == "core" and info["validation_macro_f1"] <= info["majority_macro_f1"]:
                raise ValueError(f"Seed {seed} failed the familiar majority gate")
            models[str(seed)] = self.reference(directory)
            thresholds[str(seed)] = info["thresholds"]
        audit = self.path("audit")
        data = read_json(audit / "data_manifest.json")
        split_path = self.resolve(split)
        candidates = read_table(split_path / "custody.parquet", ("object_id",))
        pools, unavailable = build_pools(candidates, config)
        union = {row["object_id"]: {field: row[field] for field in ("object_id", "sample_id", "source_row")}
                 for rows in pools.values() for row in rows}
        primary = pools[f"p{config.primary_percentage:02d}"]
        indices = np.random.default_rng(config.benchmark_seed).permutation(len(primary))[:config.benchmark_max]
        sample = [union[primary[i]["object_id"]] for i in indices]
        custody = [{key: row[key] for key in ("object_id", "sample_id", "class_id")} | {"pool": pool}
                   for pool, members in pools.items() for row in members]
        provenance = "synthetic" if config.profile == "synthetic" else (
            "frozen core" if config.seeds == (17, 43, 101) and config.widths == (16, 32, 64, 128) else "frozen reduced"
        )
        body = {"config": config.resolved(), "models": models, "thresholds": thresholds, "recipes": recipes,
                "provenance": provenance,
                "release_sha256": data["sha256"], "source": data["source"], "source_stamp": data["source_stamp"],
                "pixel_cache": data["pixel_cache"],
                "audit": self.reference(audit), "split": split, "codec_pilot": self.reference(pilot),
                "source_sha256": self.store.code, "environment": self.store.env, "unavailable": unavailable}

        def build(out):
            write_table(out / "pool.parquet", custody, ("pool", "object_id"))
            write_table(out / "scoring_union.parquet", [union[key] for key in sorted(union)], ("object_id",))
            write_table(out / "benchmark_samples.parquet", sample, ("object_id",))
            checked = body | {"custody_sha256": digest(out / "pool.parquet"),
                              "union_sha256": digest(out / "scoring_union.parquet"),
                              "benchmark_sha256": digest(out / "benchmark_samples.parquet")}
            save_json(out / "protocol.json", checked | {"study_id": fingerprint(checked)})

        return self._run("freeze", body, build)

    def development_benchmark(self, config):
        source, rows, split = self._familiar()
        pilot = self.path("pilot-codec")
        if verify(pilot)["inputs"]["split"] != split:
            raise ValueError("Codec pilot references a different split")
        recipes = read_json(pilot / "recipes.json")["recipes"]
        validation = [row for row in rows if row["role"] == "validation"]
        indices = np.random.default_rng(config.benchmark_seed).permutation(len(validation))[:config.benchmark_max]
        samples = [validation[i] for i in indices]
        return self._run("benchmark-codec", {"pilot": self.reference(pilot), "config": config.resolved()},
                         lambda out: benchmark(source, samples, recipes, config, out))


class Scorer:
    def __init__(self, directory, config):
        self.info = read_json(directory / "model.json")
        self.config = config
        self.device = configure_device(config)
        self.backend = accelerator_backend(self.device)
        self.model = FamiliarCNN(self.info["widths"], self.info["embedding_dim"], len(self.info["labels"]),
                                 self.info.get("memory_format", "contiguous")).to(self.device)
        self.model.load_state_dict(torch.load(directory / "checkpoint.pt", weights_only=True, map_location=self.device))
        self.model.eval()
        self.bank = np.load(directory / "bank.npy", allow_pickle=False)
        self.ids = read_json(directory / "bank_ids.json")

    def score(self, images):
        logits, features = predict(self.model, images, self.info["means"], self.info["std"], self.device)
        return self.score_features(logits, features), features

    def score_features(self, logits, features):
        distances, ids = neighbours(normalise(features), self.bank, self.ids, self.config.neighbours)
        msp = softmax_score(logits)
        predictions = logits.argmax(axis=1)
        return [{
            "logits": logits[i].tolist(), "knn": float(distances[i, -1]), "msp": float(msp[i]),
            "prediction": self.info["labels"][predictions[i]],
            "neighbour_ids": [self.ids[j] for j in ids[i]], "neighbour_distances": distances[i].tolist(),
        } for i in range(len(logits))]

    def timed_scores(self, images, measure):
        inputs = measure("preprocess", lambda: to_tensor(
            images, self.info["means"], self.info["std"], self.model.input_layout))

        def synchronized(operation):
            result = operation()
            if self.backend is not None:
                self.backend.synchronize(self.device)
            return result

        inputs = measure("device_transfer", lambda: synchronized(lambda: inputs.to(self.device)))
        with torch.inference_mode():
            logits, features = measure("forward", lambda: synchronized(lambda: self.model(inputs)))
        logits, features = measure("output_transfer", lambda: checked_arrays(logits, features))
        rows = measure("exact_search_and_msp", lambda: self.score_features(logits, features))
        return [row["knn"] for row in rows]


class FrozenRun(Study):
    def __init__(self, path):
        self.directory = Path(path).resolve().parent
        self.protocol = read_json(path)
        self.study_id = self.protocol["study_id"]
        if self.study_id != fingerprint({key: value for key, value in self.protocol.items() if key != "study_id"}):
            raise ValueError("Frozen protocol hash mismatch")
        self.config = Config(**self.protocol["config"])
        super().__init__(self.directory.parent.parent, self.protocol["provenance"])
        if self.store.code != self.protocol["source_sha256"] or self.store.env != self.protocol["environment"]:
            raise ValueError("Runtime or source differs from the frozen protocol")
        audit = (self.root / self.protocol["audit"]["directory"]).resolve()
        if not audit.is_relative_to(self.root):
            raise ValueError("Audited pixel path is outside the study root")
        self.release = self.source(self.protocol, audit)
        self.recipes = self.protocol["recipes"]
        self.thresholds = {int(key): value for key, value in self.protocol["thresholds"].items()}
        self.union = self._verified_table("scoring_union.parquet", "union_sha256", ("object_id",))
        allowed = {"object_id", "sample_id", "source_row"}
        if any(set(row) != allowed for row in self.union):
            raise ValueError("Invalid or label-bearing inference projection")
        self.ids = [row["object_id"] for row in self.union]
        if self.ids != sorted(self.ids):
            raise ValueError("Scoring union is out of order")

    def _verified_table(self, name, hash_key, keys):
        path = self.directory / name
        if digest(path) != self.protocol[hash_key]:
            raise ValueError(f"Frozen {name} hash mismatch")
        return read_table(path, keys)

    def _index(self, stage, *parts):
        return "-".join((stage, self.study_id, *map(str, parts)))

    def _produce(self, stage, build, *parts, inputs=None):
        return self._run(stage, {"study_id": self.study_id, "parts": parts, "dependencies": inputs},
                         build, index=self._index(stage, *parts))

    def encode(self, condition):
        return self._produce("encode", lambda out: encode_condition(
            self.release, self.union, condition, self.recipes[condition], self.config.size, out), condition)

    def _encoding(self, condition):
        directory = self.path(self._index("encode", condition))
        rows = _keyed(directory / "encodings.parquet")
        if set(rows) != set(self.ids) or any(row["condition"] != condition or row["status"] != "complete"
                                           or row["bytes"] <= 0 for row in rows.values()):
            raise ValueError(f"Incomplete encodings for {condition}")
        return directory, rows

    def _model(self, seed):
        return self.resolve(self.protocol["models"][str(seed)])

    def score_partition(self, condition, seed):
        directory, encodings = self._encoding(condition)
        model = self._model(seed)
        original = self.path(self._index("score", "original", seed)) if condition == "png" else None

        def build(out):
            scorer = Scorer(model, self.config)
            rows, embeddings = [], []
            with PixelStore(self.release) as pixels:
                for batch in batches(self.union, self.config.batch_size):
                    decoded = [load_encoded(encodings[row["object_id"]], directory, self.recipes[condition],
                                            self.config.size, pixels, row["source_row"]) for row in batch]
                    scores, features = scorer.score(decoded)
                    embeddings.append(features)
                    for member, score in zip(batch, scores, strict=True):
                        key = member["object_id"]
                        if encodings[key]["sample_id"] != member["sample_id"]:
                            raise ValueError(f"Mismatched sample for {key}")
                        rows.append(score | {"object_id": key, "sample_id": member["sample_id"], "condition": condition,
                                             "seed": seed, "status": "complete", "embedding_row": len(rows)})
            embeddings = np.concatenate(embeddings)
            if original:
                self._control(_keyed(original / "scores.parquet"), {row["object_id"]: row for row in rows},
                              np.load(original / "embeddings.npy", allow_pickle=False), embeddings, seed)
            np.save(out / "embeddings.npy", embeddings, allow_pickle=False)
            write_table(out / "scores.parquet", rows, ("object_id",))

        dependencies = [self.reference(directory), self.reference(model)]
        if original:
            dependencies.append(self.reference(original))
        return self._produce("score", build, condition, seed, inputs=dependencies)

    def _control(self, original, png, original_features, png_features, seed):
        first = [original[key] for key in self.ids]
        second = [png[key] for key in self.ids]
        for left, right in (([row["logits"] for row in first], [row["logits"] for row in second]),
                            (original_features, png_features)):
            if not np.allclose(left, right, rtol=1e-5, atol=1e-6):
                raise ValueError(f"Seed {seed} PNG inference control failed")
        for method in ("knn", "msp"):
            a, b = (np.array([row[method] for row in group]) for group in (first, second))
            cutoff = self.thresholds[seed][method]["threshold"]
            if not np.array_equal(rank(a, self.ids), rank(b, self.ids)) or not np.array_equal(a > cutoff, b > cutoff):
                raise ValueError(f"Seed {seed} PNG ranking or alarm control failed for {method}")
        if [row["prediction"] for row in first] != [row["prediction"] for row in second]:
            raise ValueError(f"Seed {seed} PNG predictions changed")

    def validate_scores(self):
        directories, encodings, references = {}, {}, []
        scores, original_features, embedding_checks = {}, {}, []
        for condition in CONDITIONS:
            directories[condition], encodings[condition] = self._encoding(condition)
            references.append(self.reference(directories[condition]))
            for seed in self.config.seeds:
                directory = self.path(self._index("score", condition, seed))
                references.append(self.reference(directory))
                bindings = verify(directory)["inputs"]["dependencies"]
                if bindings[:2] != [self.reference(directories[condition]), self.protocol["models"][str(seed)]]:
                    raise ValueError(f"Wrong encoder or model receipt for {condition}/{seed}")
                scores[seed, condition] = rows = _keyed(directory / "scores.parquet")
                if set(rows) != set(self.ids) or any(
                    row["seed"] != seed or row["condition"] != condition or row["status"] != "complete"
                    or not np.isfinite([row["knn"], row["msp"], *row["logits"]]).all()
                    or encodings[condition][key]["sample_id"] != row["sample_id"] for key, row in rows.items()
                ):
                    raise ValueError(f"Incomplete or mismatched scores for {condition}/{seed}")
                features = np.load(directory / "embeddings.npy", allow_pickle=False)
                if features.shape != (len(self.ids), self.config.embedding_dim) or any(
                    rows[key]["embedding_row"] != index for index, key in enumerate(self.ids)
                ) or not np.isfinite(features).all():
                    raise ValueError(f"Invalid embedding matrix or row binding for {condition}/{seed}")
                if condition == "original":
                    original_features[seed] = features
                    continue
                original = scores[seed, "original"]
                if condition == "png":
                    self._control(original, rows, original_features[seed], features, seed)
                try:
                    bounds = check_embedding_bound(
                        original_features[seed], features, [original[key]["knn"] for key in self.ids],
                        [rows[key]["knn"] for key in self.ids], self.ids,
                    )
                except ValueError as error:
                    raise ValueError(f"Seed {seed}, {condition}: {error}") from error
                embedding_checks.append({"seed": seed, "condition": condition} | bounds)
        if any(not row["exact_match"] for row in encodings["png"].values()):
            raise ValueError("PNG pixel control failed")
        sample_ids = {row["object_id"]: row["sample_id"] for row in self.union}
        if any(row["sample_id"] != sample_ids[key] for condition in encodings.values() for key, row in condition.items()):
            raise ValueError("Object and sample IDs no longer match the frozen union")
        return directories, encodings, scores, references, embedding_checks

    def evaluate(self, check_only=False):
        _, encodings, scores, references, embedding_checks = self.validate_scores()
        if check_only:
            return {"study_id": self.study_id, "validated_objects": len(self.ids), "score_partitions": len(scores),
                    "embedding_checks": len(embedding_checks)}
        custody = self._verified_table("pool.parquet", "custody_sha256", ("pool", "object_id"))
        union = {row["object_id"]: row["sample_id"] for row in self.union}
        if {row["object_id"] for row in custody} != set(union) or any(
            row["sample_id"] != union[row["object_id"]] for row in custody
        ):
            raise ValueError("Custody membership differs from the scored union")
        pools = {}
        for row in custody:
            pools.setdefault(row["pool"], []).append(row)

        def build(out):
            metrics, ranks, movement, summary = evaluate(pools, scores, encodings, self.thresholds, self.config)
            write_table(out / "metrics.parquet", metrics, ("pool", "seed", "condition", "method", "k"))
            write_table(out / "ranks.parquet", ranks, ("pool", "seed", "condition", "method", "object_id"))
            write_table(out / "diagnostics.parquet", movement, ("pool", "seed", "condition", "method", "group"))
            write_table(out / "embedding_checks.parquet", embedding_checks, ("seed", "condition"))
            save_json(out / "summary.json", summary)

        return self._produce("evaluate", build, inputs=references)

    def benchmark(self):
        samples = self._verified_table("benchmark_samples.parquet", "benchmark_sha256", ("object_id",))
        model = self._model(self.config.seeds[0])

        def build(out):
            scorer = Scorer(model, self.config)
            benchmark(self.release, samples, {key: self.recipes[key] for key in CONDITIONS}, self.config, out,
                      scorer.timed_scores,
                      lambda values: rank(values, [row["object_id"] for row in samples]),
                      accelerator=scorer.backend)

        return self._produce("benchmark", build, inputs=self.reference(model))

    def report(self):
        from .reporting import write_report

        evaluation = self.path(self._index("evaluate"))
        timing = self.path(self._index("benchmark"))
        directories, encodings, scores, references, _ = self.validate_scores()
        metrics = read_table(evaluation / "metrics.parquet", ("pool", "seed", "condition", "method", "k"))
        ranks = read_table(evaluation / "ranks.parquet", ("pool", "seed", "condition", "method", "object_id"))

        def build(out):
            write_report(out, self.protocol, metrics, ranks, read_json(evaluation / "summary.json"),
                         read_json(timing / "benchmark.json"), self.config, self.release,
                         {row["object_id"]: row for row in self.union}, encodings, directories, scores)

        return self._produce("report", build, inputs=[self.reference(evaluation), self.reference(timing), *references])

    def verify_case(self, index):
        report = self.path(self._index("report"))
        cases = read_json(report / "case_index.json")
        if not 0 <= index < len(cases):
            raise ValueError(f"Case index must be in [0, {len(cases)})")
        case = cases[index]
        key, seed, condition = case["object_id"], case["seed"], case["condition"]
        directories, encodings, scores, receipts, _ = self.validate_scores()
        custody = self._verified_table("pool.parquet", "custody_sha256", ("pool", "object_id"))
        pool_rows = [row for row in custody if row["pool"] == case["pool"]]
        members = [row["object_id"] for row in pool_rows]
        size = self.config.batch_size
        position = self.ids.index(key)
        start = position // size * size
        batch = self.union[start:start + size]

        def build(out):
            scorer = Scorer(self._model(seed), self.config)
            regenerated = {}
            with PixelStore(self.release) as pixels:
                original = pixels.read_rgb(self.union[position]["source_row"])
                if sha256(encode(original, self.recipes[condition])).hexdigest() != case["payload_sha256"]:
                    raise ValueError("Re-encoding the case changed the payload digest")
                for variant in ("original", condition):
                    images = [load_encoded(encodings[variant][item["object_id"]], directories[variant],
                                           self.recipes[variant], self.config.size, pixels,
                                           item["source_row"]) for item in batch]
                    actual = scorer.score(images)[0][position - start]
                    expected = scores[seed, variant][key]
                    for name in ("logits", "knn", "msp"):
                        if not np.allclose(actual[name], expected[name], rtol=1e-5, atol=1e-6):
                            raise ValueError(f"Case {index} failed replay of {variant}/{name}")
                    ordered = rank([scores[seed, variant][object_id][case["method"]] for object_id in members], members)
                    ranks = {members[member_index]: rank_index + 1 for rank_index, member_index in enumerate(ordered)}
                    regenerated[variant] = ranks[key]
            if (regenerated["original"], regenerated[condition]) != (case["original_rank"], case["rank"]):
                raise ValueError("Case ranks differ from committed scores")
            if encodings[condition][key]["sha256"] != case["payload_sha256"]:
                raise ValueError("Case payload digest differs from atlas index")
            primary = replay_primary_contrast(pool_rows, scores, read_json(report / "summary.json"), self.config, condition)
            save_json(out / "reproduction.json", case | {
                "status": "verified", "replayed_ranks": regenerated, "primary_contrast": primary,
            })

        return self._produce("reproduce", build, index, inputs=[self.reference(report), *receipts])


def smoke(config, root):
    if config.profile != "synthetic":
        raise ValueError("Smoke requires a synthetic profile")
    study = Study(root, "synthetic")
    fixture = study._run("fixture", {"size": config.size}, lambda out: write_fixture(out / "fixture.h5", config.size))
    audit = study.audit(config, fixture / "fixture.h5")
    if read_json(audit / "data_manifest.json")["counts"] != {"canonical": 136, "duplicate_view": 1}:
        raise ValueError("Synthetic identity oracle failed")
    study.split(config)
    study.pilot(config)
    for seed in config.seeds:
        study.train(config, seed)
    frozen = study.freeze(config) / "protocol.json"
    run = FrozenRun(frozen)
    for condition in CONDITIONS:
        run.encode(condition)
        for seed in config.seeds:
            run.score_partition(condition, seed)
    run.evaluate()
    run.benchmark()
    return run.report()
