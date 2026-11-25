"""Collect receipt-backed inputs from the original workstation for offline review replay."""

import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import numpy as np
import pyarrow.parquet as pq

from audit_volunteer_pool import VOTE_COLUMNS
from lossy_universe.artifacts import digest, read_json, read_table, verify, write_table
from score_volunteer_rates import find_stage


def one(root, stage):
    paths = list((root / stage).glob("*/run_manifest.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected one committed {stage} stage")
    verify(paths[0].parent)
    return paths[0].parent


def collect_stage(source, target, *files):
    target.mkdir(parents=True, exist_ok=True)
    for name in ("run_manifest.json", *files):
        copyfile(source / name, target / name)


def collect(root, output):
    revision = root / "artifacts/revision"
    freeze = one(root / "artifacts/prospective-gzd5-amended", "freeze")
    verdict_dir = one(revision, "prospective-verdict")
    old = one(revision, "prospective-plan")
    plan = one(revision / "amendment", "prospective-plan")
    inputs = read_json(plan / "pool_plan.json")["inputs"]
    manifest = read_json(verdict_dir / "run_manifest.json")
    output.mkdir(parents=True, exist_ok=True)
    collect_stage(old, output / "initial", "pool_plan.json", "acquisition_order.parquet")
    for source, filename, expected in (
        ("prospective-gzd5", "initial_qualification.sqlite", inputs["image_only_amendment"]["qualification_db_sha256"]),
        ("prospective-gzd5-amended", "amended_qualification.sqlite", manifest["inputs"]["qualification_db"]),
    ):
        copyfile(root / "artifacts" / source / "progress.sqlite", output / filename)
        if digest(output / filename) != expected:
            raise ValueError("A qualification journal differs from the recorded snapshot")
    index_dir = one(revision, "prospective-score-index")
    collect_stage(index_dir, output / "score_index", "prospective_scores.json")
    index = read_json(index_dir / "prospective_scores.json")
    prepared, _ = find_stage(revision, "prospective-pixels", index["pixels"])
    collect_stage(prepared, output / "pixel_input", "controls.parquet")
    for seed, source_digest in sorted(index["scores"].items()):
        source, _ = find_stage(revision, "prospective-score", source_digest)
        collect_stage(source, output / f"original_{seed}", "scores.parquet")
    jpeg_receipts = sorted((revision / "prospective-jpeg-score").glob("*/run_manifest.json"))
    if sorted(read_json(path)["inputs"]["seed"] for path in jpeg_receipts) != [17, 43, 101]:
        raise ValueError("Expected exactly one JPEG receipt per fitted seed")
    for receipt in jpeg_receipts:
        item = verify(receipt.parent)
        collect_stage(receipt.parent, output / f'jpeg_{item["inputs"]["seed"]}', "jpeg_scores.parquet")
    catalog = root / "artifacts/holdout-followup/gz_decals_volunteers_5.parquet"
    if digest(catalog) != inputs["catalog"]["sha256"]:
        raise ValueError("GZD-5 catalogue differs from the locked plan")
    ids = {row["catalog_id"] for row in read_table(plan / "acquisition_order.parquet", ("catalog_id",))}
    vote_table = pq.read_table(catalog, columns=["iauname", *VOTE_COLUMNS], filters=[("iauname", "in", sorted(ids))])
    votes = [{"catalog_id": r.pop("iauname")} | r for r in vote_table.to_pylist()]
    write_table(output / "gzd5_votes.parquet", sorted(votes, key=lambda r: r["catalog_id"]), ("catalog_id",))
    inference = {r["object_id"]: r for r in read_table(freeze / "inference.parquet", ("object_id",))}
    labels_free = read_table(prepared / "controls.parquet", ("object_id",))
    pixels = np.load(prepared / "original.npy", mmap_mode="r", allow_pickle=False)
    display = []
    for image, row in zip(pixels, labels_free, strict=True):
        identity = row["object_id"]
        if sha256(image.tobytes()).hexdigest() != inference[identity]["pixel_sha256"]:
            raise ValueError(f"Frozen display pixels differ for {identity}")
        display.append(dict(object_id=identity, display_mean_rgb=float(np.mean(image) / 255.0)))
    write_table(output / "gzd5_display.parquet", display, ("object_id",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.root, args.output)


if __name__ == "__main__":
    main()
