from dataclasses import asdict, dataclass
from pathlib import Path
import re

import yaml


CONDITIONS = ("original", "png", "jpeg_mild", "jpeg_medium", "jpeg_strong")


@dataclass(frozen=True)
class Config:
    profile: str
    dtype: str
    size: int
    release_md5: str | None
    widths: tuple[int, ...]
    embedding_dim: int
    seeds: tuple[int, ...]
    epochs: int
    patience: int
    batch_size: int
    device: str
    threads: int
    split_seed: int
    pool_seed: int
    pilot_seed: int
    bootstrap_seed: int
    bootstrap_draws: int
    benchmark_seed: int
    benchmark_max: int
    benchmark_repeats: int
    atlas_seed: int
    percentage: tuple[int, ...]
    primary_percentage: int
    budgets: tuple[int, ...]
    primary_budget: int
    neighbours: int
    quality_grid: tuple[int, ...]
    rate_gap: float
    memory_format: str = "contiguous"

    def __post_init__(self):
        if self.profile not in {"core", "development", "synthetic"}:
            raise ValueError("Unknown experiment profile")
        if self.dtype != "uint8" or type(self.size) is not int or self.size < 16:
            raise ValueError("Expected uint8 and size >= 16 for four pooling blocks")
        if self.profile == "synthetic":
            if self.release_md5 is not None or self.device != "cpu":
                raise ValueError("Synthetic mode requires CPU and a generated release")
        elif self.size != 256 or not re.fullmatch(r"[a-f0-9]{32}", self.release_md5 or ""):
            raise ValueError("Galaxy10 profiles require native shape and a release MD5")
        if self.device not in {"cpu", "cuda", "xpu"}:
            raise ValueError("device must be cpu, cuda or xpu")
        if self.memory_format not in {"contiguous", "channels_last"}:
            raise ValueError("memory_format must be contiguous or channels_last")
        for name in (
            "embedding_dim", "epochs", "patience", "batch_size", "threads", "bootstrap_draws",
            "benchmark_max", "benchmark_repeats", "neighbours", "primary_percentage", "primary_budget",
        ):
            if type(value := getattr(self, name)) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("split_seed", "pool_seed", "pilot_seed", "bootstrap_seed", "benchmark_seed", "atlas_seed"):
            if type(value := getattr(self, name)) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("widths", "seeds", "percentage", "budgets", "quality_grid"):
            values = getattr(self, name)
            if not isinstance(values, (list, tuple)) or not values or any(
                type(value) is not int or value < (0 if name == "seeds" else 1) for value in values
            ):
                raise ValueError(f"Invalid integer sequence {name}")
            if name != "widths" and len(set(values)) != len(values):
                raise ValueError(f"Repeated value in {name}")
            object.__setattr__(self, name, tuple(values))
        if len(self.widths) != 4:
            raise ValueError("Expected four model widths")
        if max(self.percentage) >= 100 or self.primary_percentage not in self.percentage:
            raise ValueError("Invalid pool percentage")
        if self.primary_budget not in self.budgets:
            raise ValueError("Primary budget must occur in budgets")
        if len(self.quality_grid) < 3 or max(self.quality_grid) > 95 or self.quality_grid != tuple(sorted(self.quality_grid)):
            raise ValueError("JPEG quality grid must contain three or more ascending values in [1, 95]")
        if type(self.rate_gap) not in (int, float) or not 0 < self.rate_gap < 1:
            raise ValueError("rate_gap must be between zero and one")

    def resolved(self):
        return asdict(self)


def load(path: str | Path) -> Config:
    path = Path(path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    parent = payload.pop("extends", None)
    if parent is not None:
        if not isinstance(parent, str) or Path(parent).name != parent or parent == path.name:
            raise ValueError("extends must name a sibling base config")
        base = yaml.safe_load(path.with_name(parent).read_text(encoding="utf-8"))
        if not isinstance(base, dict) or "extends" in base:
            raise ValueError("Expected a single base config mapping")
        payload = base | payload
    return Config(**payload)
