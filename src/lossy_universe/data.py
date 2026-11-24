from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import shutil

import h5py
import numpy as np
from scipy.spatial import cKDTree

from .artifacts import digest, fingerprint, read_table, save_json, write_table


FAMILIAR = tuple(range(2, 10))
WITHHELD = (0, 1)
CLASS_NAMES = (
    "disturbed", "merging", "round smooth", "intermediate smooth", "cigar shaped smooth",
    "barred spiral", "tight unbarred spiral", "loose unbarred spiral",
    "edge-on without bulge", "edge-on with bulge",
)


def source_stamp(path):
    details = Path(path).stat()
    return {"bytes": details.st_size, "modified_ns": details.st_mtime_ns}


def _number(value):
    number = float(value)
    return number if np.isfinite(number) else None


def _position_pairs(rows):
    positioned = [row for row in rows if row["ra"] is not None and row["dec"] is not None]
    if len(positioned) < 2:
        return
    ra, dec = np.deg2rad([(row["ra"], row["dec"]) for row in positioned]).T
    vectors = np.column_stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)))
    radius = 2 * np.sin(np.deg2rad(1 / 3600) / 2)
    for first, second in sorted(cKDTree(vectors).query_pairs(radius)):
        yield tuple(sorted((positioned[first]["sample_id"], positioned[second]["sample_id"])))


def resolve_groups(rows, dispositions=None):
    by_id = {row["sample_id"]: row for row in rows}
    by_hash = defaultdict(list)
    for row in rows:
        by_hash[row["pixel_sha256"]].append(row["sample_id"])
    parent = {key: key for key in by_id}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def merge(first, second):
        low, high = sorted((root(first), root(second)))
        parent[high] = low

    decisions = {}
    for group in by_hash.values():
        for first, second in combinations(sorted(group), 2):
            merge(first, second)
            decisions[first, second] = ("identical_pixels", "merge")
    for pair in _position_pairs(rows):
        decisions.setdefault(pair, ("within_one_arcsecond", "review"))

    seen = set()
    for item in dispositions or []:
        pair = tuple(sorted((item["first_id"], item["second_id"])))
        if pair in seen or pair not in decisions or decisions[pair][1] != "review":
            raise ValueError(f"Invalid or duplicate review disposition for {pair}")
        status = item["disposition"]
        if status not in {"merge", "distinct", "quarantine"} or not item.get("reason"):
            raise ValueError(f"Missing valid disposition and evidence for {pair}")
        seen.add(pair)
        decisions[pair] = (item["reason"], status)
        if status == "merge":
            merge(*pair)
    unresolved = {
        root(key) for pair, (_, status) in decisions.items() if status in {"review", "quarantine"} for key in pair
    }
    groups = defaultdict(list)
    for row in rows:
        groups[root(row["sample_id"])].append(row)
    for object_id, members in groups.items():
        conflict = len({row["class_id"] for row in members}) != 1
        reason = "conflicting_labels" if conflict else "unresolved_identity" if object_id in unresolved else None
        representative = min(members, key=lambda row: row["source_row"])
        for row in members:
            row.update(object_id=object_id, is_canonical=reason is None and row is representative,
                       exclusion_reason=reason if reason else None if row is representative else "duplicate_view")
    return [
        {"first_id": pair[0], "second_id": pair[1], "evidence": reason, "disposition": status}
        for pair, (reason, status) in sorted(decisions.items())
    ]


def audit_release(source, config, out, dispositions=None):
    source = Path(source).resolve()
    stamp = source_stamp(source)
    md5 = digest(source, "md5")
    if config.release_md5 is not None and config.release_md5 != md5:
        raise ValueError(f"Release MD5 mismatch for {source.name}: expected {config.release_md5}, got {md5}")
    release = digest(source)
    rows = []
    cache_path = out / "pixels.npy"
    cache = None
    with h5py.File(source, "r") as h5:
        images = h5["images"]
        labels = h5["ans"]
        if images.ndim != 4 or images.shape[1:] != (config.size, config.size, 3) or images.dtype != np.uint8:
            raise ValueError(f"Unexpected image schema {images.shape} {images.dtype}")
        if labels.shape != (len(images),) or labels.dtype.kind not in "iu":
            raise ValueError(f"Misaligned or non-integer label schema {labels.shape} {labels.dtype}")
        if len(images) == 0:
            raise ValueError("Release contains no rows")
        schema = {key: {"shape": value.shape, "dtype": str(value.dtype), "chunks": value.chunks,
                        "compression": value.compression}
                  for key, value in h5.items() if isinstance(value, h5py.Dataset)}
        columns = {
            name: h5[name][:] for name in ("ra", "dec", "redshift", "pxscale")
            if name in schema and h5[name].shape == (len(images),) and h5[name].dtype.kind in "fiu"
        }
        global_min, global_max = 255, 0
        step = 64
        if images.chunks and images.chunks[0] > 1:
            row_bytes = config.size * config.size * 3
            if shutil.disk_usage(out).free < len(images) * row_bytes + 64 * 1024**2:
                raise ValueError("Insufficient disk for a native RGB cache of the HDF5 chunks")
            step = min(images.chunks[0], max(1, (128 * 1024**2) // row_bytes))
            cache = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.uint8, shape=images.shape)
        for start in range(0, len(images), step):
            pixels = images[start:start + step]
            if cache is not None:
                cache[start:start + len(pixels)] = pixels
            class_ids = labels[start:start + len(pixels)]
            global_min = min(global_min, int(pixels.min()))
            global_max = max(global_max, int(pixels.max()))
            for offset, (image, label) in enumerate(zip(pixels, class_ids, strict=True)):
                row = start + offset
                if not 0 <= label < 10:
                    raise ValueError(f"Unexpected class {label} at row {row}")
                metadata = {name: _number(values[row]) for name, values in columns.items()}
                ra, dec = metadata.get("ra"), metadata.get("dec")
                rows.append({
                    "sample_id": sha256(f"{release}:{row}".encode()).hexdigest(),
                    "source_row": row, "class_id": int(label),
                    "pixel_sha256": sha256(image.tobytes(order="C")).hexdigest(),
                    "ra": ra if ra is not None and 0 <= ra <= 360 else None,
                    "dec": dec if dec is not None and -90 <= dec <= 90 else None,
                    "redshift": metadata.get("redshift"), "pxscale": metadata.get("pxscale"),
                })
    if cache is not None:
        cache.flush()
        del cache
        cached = np.load(cache_path, mmap_mode="r", allow_pickle=False)
        for index in {0, len(rows) // 2, len(rows) - 1}:
            if sha256(cached[index].tobytes(order="C")).hexdigest() != rows[index]["pixel_sha256"]:
                raise ValueError(f"Native RGB cache changed pixels at source row {index}")
        del cached
    if stamp != source_stamp(source):
        raise ValueError("Source changed during audit")
    decisions = resolve_groups(rows, dispositions)
    write_table(out / "images.parquet", rows, ("sample_id",))
    if decisions:
        write_table(out / "pair_decisions.parquet", decisions, ("first_id", "second_id"))
    save_json(out / "data_manifest.json", {
        "source": str(source), "source_name": source.name, "source_stamp": stamp,
        "md5": md5, "sha256": release, "schema": schema, "range": [global_min, global_max],
        "class_names": CLASS_NAMES, "row_count": len(rows),
        "counts": dict(Counter(row["exclusion_reason"] or "canonical" for row in rows)),
        "class_counts": dict(Counter(row["class_id"] for row in rows if row["is_canonical"])),
        "positions": sum(row["ra"] is not None and row["dec"] is not None for row in rows),
        "pair_decisions_sha256": fingerprint(decisions), "pair_candidates": len(decisions),
        "unresolved_pairs": sum(row["disposition"] == "review" for row in decisions),
        "pixel_cache": {"path": cache_path.name, "stamp": source_stamp(cache_path)} if cache_path.exists() else None,
    })


class PixelStore:
    def __init__(self, source):
        self.source = source

    def __enter__(self):
        self.handle = None
        if Path(self.source).suffix == ".npy":
            self.images = np.load(self.source, mmap_mode="r", allow_pickle=False)
        else:
            self.handle = h5py.File(self.source, "r")
            self.images = self.handle["images"]
        return self

    def __exit__(self, *error):
        if self.handle is not None:
            self.handle.close()
        del self.images

    def read_rgb(self, row):
        if not 0 <= row < len(self.images):
            raise ValueError(f"Source row out of range: {row}")
        return self.images[row]


def _shuffle(rows, seed, class_id):
    rows = sorted(rows, key=lambda row: row["object_id"])
    rng = np.random.default_rng(np.random.SeedSequence([seed, class_id]))
    return [rows[i] for i in rng.permutation(len(rows))]


def allocate_strata(count):
    quotas = [divmod(count * percentage, 100) for percentage in (70, 15, 15)]
    counts = [whole for whole, _ in quotas]
    remaining = count - sum(counts)
    for i in sorted(range(3), key=lambda i: (-quotas[i][1], i))[:remaining]:
        counts[i] += 1
    return counts


def split_release(audit, config, out):
    rows = read_table(audit / "images.parquet", ("sample_id",))
    strata = defaultdict(list)
    for row in rows:
        if row["is_canonical"]:
            strata[row["class_id"]].append({
                key: row[key] for key in ("sample_id", "object_id", "source_row", "class_id", "pixel_sha256")
            })
    splits = []
    for class_id in FAMILIAR:
        values = _shuffle(strata[class_id], config.split_seed, class_id)
        train, valid, test = allocate_strata(len(values))
        if min(train, valid, test) == 0:
            raise ValueError(f"Cannot populate all familiar splits for class {class_id}")
        for index, row in enumerate(values):
            role = "train" if index < train else "validation" if index < train + valid else "test"
            splits.append(row | {"role": role})
    for class_id in WITHHELD:
        splits.extend(row | {"role": "withheld"} for row in strata[class_id])
    splits.sort(key=lambda row: row["object_id"])
    if len({row["pixel_sha256"] for row in splits}) != len(splits):
        raise ValueError("Canonical duplicate pixels across assigned objects")
    write_table(out / "custody.parquet", splits, ("object_id",))
    write_table(out / "familiar.parquet", [row for row in splits if row["role"] in {"train", "validation"}], ("object_id",))
    save_json(out / "counts.json", dict(Counter(f'{row["role"]}/{row["class_id"]}' for row in splits)))


def build_pools(rows, config):
    known = [row for row in rows if row["role"] == "test"]
    hidden = {
        label: _shuffle([row for row in rows if row["class_id"] == label and row["role"] == "withheld"], config.pool_seed, label)
        for label in WITHHELD
    }
    pools, unavailable = {}, {}
    for percentage in sorted(config.percentage):
        denominator = 100 - percentage
        slots = (2 * len(known) * percentage + denominator) // (2 * denominator)
        disturbed = slots // 2
        merging = slots - disturbed
        pool_id = f"p{percentage:02d}"
        if not disturbed or disturbed > len(hidden[0]) or merging > len(hidden[1]) or len(known) + slots < max(config.budgets):
            if percentage == config.primary_percentage:
                raise ValueError(f"Required pool {pool_id} cannot support both classes and every budget")
            unavailable[pool_id] = "insufficient candidates or withheld class supply"
            continue
        members = known + hidden[0][:disturbed] + hidden[1][:merging]
        pools[pool_id] = sorted(members, key=lambda row: row["object_id"])
    return pools, unavailable


def write_fixture(path, size=32, conflict=False):
    rng = np.random.default_rng(276)
    y, x = np.mgrid[:size, :size].astype(np.float64)
    y, x = (y - size / 2) / size, (x - size / 2) / size
    angle, radius = np.arctan2(y, x), np.hypot(y, x)
    images, labels = [], []
    for label in range(10):
        for index in range(16 if label in FAMILIAR else 4):
            shape = np.exp(-((x * (1 + label % 3)) ** 2 + y ** 2) * 18)
            wave = 0.65 + 0.35 * np.cos((label % 4 + 1) * angle + radius * (4 + label))
            colour = np.array([140 + 8 * label, 190 - 5 * label, 85 + 9 * label])
            scene = 14 + (shape * wave)[..., None] * colour + rng.normal(0, 5, (size, size, 3))
            scene[index % size, :, label % 3] += label + 8
            images.append(np.clip(scene, 0, 255).astype(np.uint8))
            labels.append(label)
    images.append(images[-1])
    labels.append(8 if conflict else labels[-1])
    with h5py.File(path, "w") as h5:
        h5.create_dataset("images", data=np.stack(images), track_times=False)
        h5.create_dataset("ans", data=np.array(labels), track_times=False)
