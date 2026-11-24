"""Screen volunteer metadata against Galaxy10's published campaign-C vote rules."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from package_course_handoff import stage_files
from lossy_universe.artifacts import digest, fingerprint, read_json, read_table, save_json, write_table
from lossy_universe.data import CLASS_NAMES, _position_pairs


CATALOGS = {
    "364d0b598b7d2958553350c5ce0ffc14": (
        "Galaxy Zoo DECaLS GZD-5 volunteer catalogue", "4573248", "iauname", "wrong_size_warning",
    ),
    "ba79d9d9b56bb81608fbaa4c48d4f465": (
        "Galaxy Zoo DESI GZD-8 volunteer core catalogue", "8360385", "dr8_id", "flag_possible_artifact",
    ),
}
VOTE_COLUMNS = (
    "smooth-or-featured_total-votes", "smooth-or-featured_smooth_fraction",
    "smooth-or-featured_featured-or-disk_fraction",
    "merging_total-votes", "merging_major-disturbance_fraction",
    "merging_minor-disturbance_fraction", "merging_merger_fraction", "merging_none_fraction",
    "how-rounded_round_fraction", "how-rounded_total-votes", "how-rounded_in-between_fraction",
    "how-rounded_cigar-shaped_fraction", "has-spiral-arms_yes_fraction",
    "spiral-winding_total-votes", "spiral-winding_tight_fraction",
    "bar_total-votes", "bar_no_fraction", "edge-on-bulge_none_fraction", "edge-on-bulge_total-votes",
)


def gzd5_vote_masks(columns):
    """Return ten masks in Galaxy10 class order, before image quality screening."""
    votes = columns.__getitem__
    basic = votes("smooth-or-featured_total-votes") > 10
    merger_votes = votes("merging_total-votes") > 10
    merger = votes("merging_merger_fraction")
    familiar = basic & merger_votes & (votes("merging_none_fraction") > 0.6)
    featured = votes("smooth-or-featured_featured-or-disk_fraction")
    smooth = votes("smooth-or-featured_smooth_fraction")
    round_votes = votes("how-rounded_total-votes")
    winding_votes = votes("spiral-winding_total-votes")
    tight = votes("spiral-winding_tight_fraction")
    spiral = votes("has-spiral-arms_yes_fraction") > 0.8
    bar_votes = votes("bar_total-votes")
    unbarred = votes("bar_no_fraction")
    bulge_votes = votes("edge-on-bulge_total-votes")
    no_bulge = votes("edge-on-bulge_none_fraction")
    disturbed = ((votes("merging_major-disturbance_fraction") > 0.5)
                 | (votes("merging_minor-disturbance_fraction") > 0.7))
    return np.column_stack((
        basic & merger_votes & disturbed & (merger < 0.2),
        basic & merger_votes & (merger > 0.7),
        familiar & (votes("how-rounded_round_fraction") == 1) & (round_votes > 20),
        familiar & (smooth > 0.9) & (votes("how-rounded_in-between_fraction") > 0.8) & (round_votes > 20),
        familiar & (smooth > 0.9) & (votes("how-rounded_cigar-shaped_fraction") > 0.5) & (round_votes > 10),
        familiar & spiral & (winding_votes > 5) & (bar_votes > 5) & (unbarred < 0.2),
        familiar & (featured > 0.5) & (tight > 0.65) & (winding_votes > 10) & (bar_votes > 10) & (unbarred > 0.8),
        familiar & (featured > 0.6) & (tight < 0.5) & spiral & (bar_votes > 5) & (unbarred > 0.8),
        familiar & (featured > 0.5) & (no_bulge > 0.6) & (bulge_votes > 10),
        familiar & (featured > 0.6) & (no_bulge < 0.1) & (bulge_votes > 10),
    ))


def audit(root, catalog):
    checksum = digest(catalog, "md5")
    if checksum not in CATALOGS:
        raise ValueError("Expected a pinned volunteer catalogue")
    source, record, key, warning = CATALOGS[checksum]
    frozen = stage_files(root, "freeze", ("protocol.json", "pool.parquet"))
    protocol = read_json(frozen["protocol.json"])
    study_id = protocol.pop("study_id")
    if (fingerprint(protocol) != study_id or protocol["audit"] != read_json(root / "index" / "audit.json")
        or digest(frozen["pool.parquet"]) != protocol["custody_sha256"]):
        raise ValueError("Galaxy10 audit and pools must belong to the frozen study")
    profile = protocol["config"]
    pool = f'p{profile["primary_percentage"]:02d}'
    target = Counter(row["class_id"] for row in read_table(frozen["pool.parquet"], ("pool", "object_id"))
                     if row["pool"] == pool)
    old_path = stage_files(root, "audit", ("images.parquet",))["images.parquet"]
    old_rows = pq.read_table(old_path, columns=["sample_id", "ra", "dec", "class_id"]).to_pylist()
    old_labels = {f'galaxy10:{row["sample_id"]}': row["class_id"] for row in old_rows}
    positions = [row | {"sample_id": f'galaxy10:{row["sample_id"]}'} for row in old_rows]

    table = pq.read_table(catalog, columns=[key, "ra", "dec", warning, *VOTE_COLUMNS])
    ids = table[key].to_pylist()
    if any(not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("Volunteer catalogue identities must be unique")
    ra, dec = (table[field].to_numpy() for field in ("ra", "dec"))
    valid = (ra >= 0) & (ra < 360) & (dec >= -90) & (dec <= 90)
    positions.extend({"sample_id": f"volunteer:{index}", "ra": ra[index], "dec": dec[index]}
                     for index in np.flatnonzero(valid))
    crosses, internal = {}, set()
    for first, second in _position_pairs(positions):
        if not second.startswith("volunteer:"):
            continue
        index = int(second.split(":")[1])
        if first.startswith("volunteer:"):
            internal.update((int(first.split(":")[1]), index))
        else:
            crosses.setdefault(index, set()).add(first)

    masks = gzd5_vote_masks({field: table[field].to_numpy() for field in VOTE_COLUMNS})
    vote_count = masks.sum(axis=1)
    labels = masks.argmax(axis=1)
    metadata_ok = np.array([value is False for value in table[warning].to_pylist()])
    disjoint = valid.copy()
    disjoint[list(set(crosses) | internal)] = False
    eligible = disjoint & metadata_ok & (vote_count == 1)
    assigned = [{
        "catalog_id": ids[i], "ra": float(ra[i]), "dec": float(dec[i]), "class_id": int(labels[i]),
    } for i in np.flatnonzero(eligible)]

    comparable = [(labels[i], old_labels[next(iter(matches))]) for i, matches in crosses.items()
                  if len(matches) == 1 and vote_count[i] == 1]
    available = Counter(row["class_id"] for row in assigned)
    result = {
        "study_id": study_id, "designation": "catalogue feasibility screen before image quality checks",
        "catalog": {"source": source, "zenodo_record": record, "md5": checksum, "sha256": digest(catalog)},
        "rows": len(ids), "valid_coordinates": int(valid.sum()), "match_radius_arcsec": 1,
        "within_radius_of_galaxy10": len(crosses), "within_radius_of_another_catalog_object": len(internal),
        "disjoint_with_warning": int(np.count_nonzero(disjoint & ~metadata_ok)),
        "disjoint_screened_ambiguous_votes": int(np.count_nonzero(disjoint & metadata_ok & (vote_count > 1))),
        "crossmatch_label_check": {
            "unique_vote_and_sky_matches": len(comparable),
            "same_class": int(sum(external == original for external, original in comparable)),
        },
        "warning_column_excluded": warning,
        "counts": [{
            "class_id": i, "class_name": name, "eligible": available[i], "original_pool_target": target[i],
        } for i, name in enumerate(CLASS_NAMES)],
    }
    return result, assigned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result, candidates = audit(args.study.resolve(), args.catalog)
    args.output.mkdir(parents=True, exist_ok=True)
    if candidates:
        path = args.output / "candidate_metadata.parquet"
        write_table(path, candidates, ("catalog_id",))
        result["candidate_metadata_sha256"] = digest(path)
    save_json(args.output / "catalog_audit.json", result)
    print(args.output.resolve() / "catalog_audit.json")


if __name__ == "__main__":
    main()
