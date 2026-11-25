"""Fetch and verify a small, reproducible DR8 image sample before freezing a pool."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import sleep
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from PIL import Image

from lossy_universe.artifacts import digest, read_json, read_table, save_json
from lossy_universe.data import CLASS_NAMES


ENDPOINT = "https://www.legacysurvey.org/viewer/jpeg-cutout"
SOURCE_SIZE = 512
SAMPLE_SEED = 1205
MAX_BYTES = 2 * 1024 * 1024


def sample_rows(rows, per_class):
    selected = []
    for class_id in range(len(CLASS_NAMES)):
        candidates = [row for row in rows if row["class_id"] == class_id]
        if len(candidates) < per_class:
            raise ValueError(f"Too few metadata candidates for {CLASS_NAMES[class_id]}")
        candidates.sort(key=lambda row: sha256(f'{SAMPLE_SEED}:{row["catalog_id"]}'.encode()).digest())
        selected.extend(candidates[:per_class])
    return selected


def cutout_url(row):
    query = urlencode({
        "ra": f'{row["ra"]:.6f}', "dec": f'{row["dec"]:.6f}', "layer": "dr8",
        "bands": "grz", "pixscale": "0.262", "width": SOURCE_SIZE, "height": SOURCE_SIZE,
    })
    return f"{ENDPOINT}?{query}"


def decode_preview(raw):
    if not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("Unexpected cutout byte count")
    with Image.open(BytesIO(raw)) as image:
        if (image.format, image.mode, image.size) != ("JPEG", "RGB", (SOURCE_SIZE, SOURCE_SIZE)):
            raise ValueError("Expected a 512 by 512 RGB JPEG from DR8")
        return np.asarray(image)


def read_image(raw):
    crop = decode_preview(raw)[128:384, 128:384]
    if np.max(crop) == np.min(crop):
        raise ValueError("Uniform center crop")
    return {
        "source_bytes": len(raw), "source_sha256": sha256(raw).hexdigest(),
        "center_crop_rgb_sha256": sha256(crop.tobytes()).hexdigest(),
        "center_crop_zero_rgb_fraction": float(np.mean(np.all(crop == 0, axis=2))),
    }


def fetch(row, output):
    url = cutout_url(row)
    key = sha256(url.encode()).hexdigest()
    path = output / f"{key}.jpg"
    if path.exists():
        raw = path.read_bytes()
    else:
        for attempt in range(3):
            try:
                with urlopen(url, timeout=20) as reply:
                    raw = reply.read(MAX_BYTES + 1)
                break
            except (URLError, TimeoutError):
                if attempt == 2:
                    raise
                sleep(attempt + 1)
        sleep(0.25)
    image = read_image(raw)
    if not path.exists():
        pending = path.with_suffix(".partial")
        pending.write_bytes(raw)
        pending.replace(path)
    return row | {"url": url, "file": path.name, "status": "verified"} | image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=2)
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error("Choose a positive sample size per class")
    audit = read_json(args.audit)
    metadata = args.audit.with_name("candidate_metadata.parquet")
    if digest(metadata) != audit["candidate_metadata_sha256"]:
        raise ValueError("Candidate metadata digest mismatch")
    rows = sample_rows(read_table(metadata, ("catalog_id",)), args.per_class)
    args.output.mkdir(parents=True, exist_ok=True)
    receipts = []
    for row in rows:
        try:
            receipts.append(fetch(row, args.output))
        except (OSError, ValueError) as error:
            receipts.append(row | {"status": "failed", "error": str(error)})
    path = args.output / "cutout_pilot.json"
    save_json(path, {
        "designation": "image format feasibility pilot",
        "study_id": audit["study_id"], "catalog": audit["catalog"],
        "candidate_metadata_sha256": audit["candidate_metadata_sha256"],
        "sample_seed": SAMPLE_SEED, "per_class": args.per_class,
        "image_profile": "DR8 grz 512x512 RGB JPEG at 0.262 arcsec/pixel with decoded center crop",
        "confirmation_exclusions": [row["catalog_id"] for row in rows],
        "cutouts": receipts,
    })
    completed = sum(row["status"] == "verified" for row in receipts)
    print(f"Verified {completed}/{len(rows)} cutouts in {path.resolve()}")
    return 0 if completed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
