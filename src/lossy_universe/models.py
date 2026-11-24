from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
import random
import shutil
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
import torch
from torch import nn

from .artifacts import StagePaused, digest, save_json, write_table
from .benchmark import process_peak_rss_bytes
from .data import FAMILIAR, PixelStore


class FamiliarCNN(nn.Module):
    def __init__(self, widths, embedding_dim, num_classes, memory_format="contiguous"):
        super().__init__()
        blocks = []
        channels = 3
        for width in widths:
            blocks.extend((nn.Conv2d(channels, width, 3, padding=1), nn.BatchNorm2d(width),
                           nn.ReLU(), nn.MaxPool2d(2)))
            channels = width
        self.blocks = nn.Sequential(*blocks)
        self.embedding = nn.Linear(channels, embedding_dim)
        self.head = nn.Linear(embedding_dim, num_classes)
        self.input_layout = torch.channels_last if memory_format == "channels_last" else torch.contiguous_format
        self.to(memory_format=self.input_layout)

    def forward(self, batch):
        features = self.embedding(self.blocks(batch).mean(dim=(2, 3)))
        return self.head(features), features


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def fit_normalisation(pixels, train):
    columns, squares, count = np.zeros(3), np.zeros(3), 0
    for row in train:
        rgb = pixels.read_rgb(row["source_row"]).reshape(-1, 3).astype(np.float64) / 255
        columns += rgb.sum(axis=0)
        squares += np.square(rgb).sum(axis=0)
        count += len(rgb)
    mean = columns / count
    std = np.sqrt(np.maximum(squares / count - mean**2, 0))
    if not (np.isfinite(std).all() and (std > 1e-8).all()):
        raise ValueError("A familiar training channel has invalid variance")
    return mean.tolist(), std.tolist()


def to_tensor(images, mean, std, memory_format=torch.contiguous_format):
    batch = np.stack(images).astype(np.float32) / 255
    batch -= np.asarray(mean, dtype=np.float32)
    batch /= np.asarray(std, dtype=np.float32)
    return torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous(memory_format=memory_format)


def accelerator_backend(device):
    return getattr(torch, device.type) if device.type != "cpu" else None


def configure_device(config):
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    if config.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(config.device)
    backend = accelerator_backend(device)
    if backend is not None and not backend.is_available():
        raise ValueError(f"{config.device.upper()} requested but unavailable in this PyTorch build")
    return device


def predict(model, arrays, mean, std, device):
    with torch.inference_mode():
        logits, features = model(to_tensor(arrays, mean, std, model.input_layout).to(device))
    return checked_arrays(logits, features)


def checked_arrays(logits, features):
    logits, features = logits.cpu().numpy(), features.cpu().numpy()
    if not (np.isfinite(logits).all() and np.isfinite(features).all()):
        raise ValueError("Model returned nonfinite logits or embeddings")
    return logits, features


def save_epoch(path, state):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def fit_model(source, familiar, config, seed, out, *, labels=FAMILIAR, preflight=False, progress=None, through_epoch=None):
    from .detection import alarm_threshold, neighbours, normalise, softmax_score

    if through_epoch is not None and progress is None:
        raise ValueError("An epoch boundary requires a recovery checkpoint path")
    intended = config
    if preflight:
        config = replace(config, epochs=1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = configure_device(config)
    backend = accelerator_backend(device)
    if backend is not None:
        backend.reset_peak_memory_stats(device)
    order = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    rotation = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    classes = {label: index for index, label in enumerate(labels)}
    train = [row for row in familiar if row["role"] == "train" and row["class_id"] in classes]
    validation = [row for row in familiar if row["role"] == "validation" and row["class_id"] in classes]
    if {row["class_id"] for row in train} != set(labels) or {row["class_id"] for row in validation} != set(labels):
        raise ValueError("Every fitted class must occur in both familiar splits")
    if len(train) < config.neighbours or (config.profile != "synthetic" and len(validation) < 20):
        raise ValueError("Insufficient train or validation candidates for calibration")
    full_train, full_validation = len(train), len(validation)
    if preflight:
        def sample(rows):
            selected = []
            for label in labels:
                group = [row for row in rows if row["class_id"] == label]
                pilot_rng = np.random.default_rng(np.random.SeedSequence([seed, label, 2]))
                selected.extend(group[i] for i in pilot_rng.permutation(len(group))[:16])
            return selected

        train, validation = sample(train), sample(validation)
    model = FamiliarCNN(config.widths, config.embedding_dim, len(labels), config.memory_format).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    label_indices = list(range(len(labels)))
    target = [classes[row["class_id"]] for row in validation]
    majority = int(np.argmax(np.bincount([classes[row["class_id"]] for row in train])))
    majority_f1 = float(f1_score(target, [majority] * len(target), labels=label_indices, average="macro", zero_division=0))
    epochs, best_f1, best_epoch = [], -1, 0
    with PixelStore(source) as pixels:
        if progress is not None and progress.exists():
            state = torch.load(progress, weights_only=True, map_location="cpu")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            epochs, best_f1, best_epoch = state["epochs"], state["best_f1"], state["best_epoch"]
            confusion, weights = state["confusion"], state["best_weights"]
            mean, std = state["mean"], state["std"]
            order.bit_generator.state = state["shuffle"]
            rotation.bit_generator.state = state["rotation"]
            torch.set_rng_state(state["torch_rng"])
            if backend is not None:
                backend.set_rng_state_all(state["accelerator_rng"])
            print(f"Seed {seed} resumed after epoch {epochs[-1]['epoch']}", file=sys.stderr, flush=True)
        else:
            mean, std = fit_normalisation(pixels, train)

        start_epoch = epochs[-1]["epoch"] + 1 if epochs else 1
        if epochs and epochs[-1]["epoch"] - best_epoch >= config.patience:
            start_epoch = config.epochs + 1
        end_epoch = config.epochs if through_epoch is None else through_epoch
        for epoch in range(start_epoch, end_epoch + 1):
            started = perf_counter()
            model.train()
            total_loss, io_seconds = 0.0, 0.0
            shuffled = [train[i] for i in order.permutation(len(train))]
            for batch in batches(shuffled, config.batch_size):
                read_started = perf_counter()
                arrays = [pixels.read_rgb(row["source_row"]) for row in batch]
                io_seconds += perf_counter() - read_started
                inputs = to_tensor([np.rot90(rgb, int(rotation.integers(4))) for rgb in arrays],
                                   mean, std, model.input_layout).to(device)
                targets = torch.tensor([classes[row["class_id"]] for row in batch], device=device)
                optimizer.zero_grad(set_to_none=True)
                logits, _ = model(inputs)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(batch)
            validation_started = perf_counter()
            model.eval()
            predicted = []
            for batch in batches(validation, config.batch_size):
                logits, _ = predict(model, [pixels.read_rgb(row["source_row"]) for row in batch], mean, std, device)
                predicted.extend(logits.argmax(axis=1).tolist())
            score = float(f1_score(target, predicted, labels=label_indices, average="macro", zero_division=0))
            finished = perf_counter()
            epochs.append({
                "epoch": epoch, "validation_macro_f1": score, "training_loss": total_loss / len(train),
                "seconds": finished - started, "io_seconds": io_seconds,
                "fit_seconds": validation_started - started, "validation_seconds": finished - validation_started,
            })
            if score > best_f1:
                best_f1, best_epoch, weights = score, epoch, deepcopy(model.state_dict())
                confusion = confusion_matrix(target, predicted, labels=label_indices).tolist()
            if progress is not None:
                save_epoch(progress, {
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epochs": epochs, "best_f1": best_f1, "best_epoch": best_epoch,
                    "confusion": confusion, "best_weights": weights, "mean": mean, "std": std,
                    "shuffle": order.bit_generator.state, "rotation": rotation.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    "accelerator_rng": backend.get_rng_state_all() if backend is not None else [],
                })
            print(f"Seed {seed} epoch {epoch}/{config.epochs}. Familiar validation macro F1 {score:.4f}",
                  file=sys.stderr, flush=True)
            if epoch - best_epoch >= config.patience:
                break
        last = epochs[-1]
        if last["epoch"] < config.epochs and last["epoch"] - best_epoch < config.patience:
            raise StagePaused({
                "seed": seed, "checkpoint": str(progress), "checkpoint_sha256": digest(progress),
                "completed_epoch": last, "best_epoch": best_epoch, "best_macro_f1": best_f1,
                "majority_macro_f1": majority_f1, "train": len(train), "validation": len(validation),
            })
        model.load_state_dict(weights)
        model.eval()
        bank, validation_logits, validation_features = [], [], []
        started = perf_counter()
        for batch in batches(train, config.batch_size):
            _, features = predict(model, [pixels.read_rgb(row["source_row"]) for row in batch], mean, std, device)
            bank.append(normalise(features))
        bank = np.concatenate(bank)
        for batch in batches(validation, config.batch_size):
            arrays = [pixels.read_rgb(row["source_row"]) for row in batch]
            logits, features = predict(model, arrays, mean, std, device)
            if not validation_logits:
                repeated = predict(model, arrays, mean, std, device)
                if not (np.array_equal(logits, repeated[0]) and np.array_equal(features, repeated[1])):
                    raise ValueError("Repeated checkpoint inference changed")
            validation_logits.append(logits)
            validation_features.append(normalise(features))
        bank_seconds = perf_counter() - started
    ids = [row["object_id"] for row in train]
    distances, _ = neighbours(np.concatenate(validation_features), bank, ids, config.neighbours)
    thresholds = {
        "knn": alarm_threshold(distances[:, -1]),
        "msp": alarm_threshold(softmax_score(np.concatenate(validation_logits))),
    }
    np.save(out / "bank.npy", bank, allow_pickle=False)
    save_json(out / "bank_ids.json", ids)
    torch.save({key: value.cpu() for key, value in weights.items()}, out / "checkpoint.pt")
    write_table(out / "training.parquet", epochs, ("epoch",))
    save_json(out / "model.json", {
        "seed": seed, "labels": labels, "means": mean, "std": std, "best_epoch": best_epoch,
        "validation_macro_f1": best_f1, "majority_macro_f1": majority_f1, "confusion": confusion,
        "thresholds": thresholds, "validation": len(validation), "train": len(train),
        "batch_size": config.batch_size, "widths": config.widths,
        "embedding_dim": config.embedding_dim, "preflight": preflight, "memory_format": config.memory_format,
        "device_name": backend.get_device_name(device) if backend is not None else "CPU",
        "training_seconds": sum(row["seconds"] for row in epochs), "bank_seconds": bank_seconds,
        "checkpoint_sha256": digest(out / "checkpoint.pt"), "bank_sha256": digest(out / "bank.npy"),
        "bank_ids_sha256": digest(out / "bank_ids.json"),
        "zero_norm_bank_features": int(np.count_nonzero(np.linalg.norm(bank, axis=1) < 1e-12)),
    })
    if preflight:
        sampled = epochs[0]
        estimate = sampled["fit_seconds"] * full_train / len(train) + (
            sampled["validation_seconds"] * full_validation / len(validation)
        )
        save_json(out / "resource_forecast.json", {
            "method": "sampled single-epoch estimate scaled separately by fitting and validation counts",
            "sample_train": len(train), "sample_validation": len(validation), "full_train": full_train,
            "full_validation": full_validation, "sample_epoch_seconds": sampled["seconds"],
            "sample_fit_seconds": sampled["fit_seconds"], "sample_validation_seconds": sampled["validation_seconds"],
            "estimated_epoch_seconds": estimate, "bank_and_validation_feature_seconds": bank_seconds,
            "checkpoint_target_seconds_at_cap": estimate * intended.epochs * len(intended.seeds),
            "forecast_epochs_per_seed": {"initial_review": min(intended.patience + 1, intended.epochs),
                                         "cap": intended.epochs},
            "disk_free_bytes": shutil.disk_usage(Path(source).parent).free, "device": config.device, "threads": config.threads,
            "memory_format": config.memory_format,
            "process_peak_rss_bytes": process_peak_rss_bytes(),
            "device_peak_allocated_bytes": backend.max_memory_allocated(device) if backend is not None else None,
        })
