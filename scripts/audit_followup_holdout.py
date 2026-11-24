"""Count Galaxy10 objects available for a follow-up holdout without reading pixels."""

import argparse
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from package_course_handoff import stage_files
from lossy_universe.artifacts import digest, fingerprint, read_json, read_table, save_json, unique_keys
from lossy_universe.data import CLASS_NAMES, FAMILIAR, WITHHELD, _position_pairs


GZD8_MD5 = "ba79d9d9b56bb81608fbaa4c48d4f465"
VOTE_COLUMNS = ("merging_none", "merging_major-disturbance", "merging_merger")


def screen_external(root, protocol, path):
    if digest(path, "md5") != GZD8_MD5:
        raise ValueError("Expected the Galaxy Zoo DESI GZD-8 volunteer core release")
    if protocol["audit"] != read_json(root / "index" / "audit.json"):
        raise ValueError("The coordinate ledger does not match the frozen audit")
    image_rows = stage_files(root, "audit", ("images.parquet",))["images.parquet"]
    galaxy10 = pq.read_table(image_rows, columns=["sample_id", "ra", "dec"]).to_pylist()
    candidates = pq.read_table(path, columns=["dr8_id", "ra", "dec", "merging_total-votes", *VOTE_COLUMNS]).to_pylist()
    unique_keys(candidates, ("dr8_id",))
    positioned = [
        row | {"sample_id": f"gzd8:{row['dr8_id']}"}
        for row in candidates
        if row["ra"] is not None and row["dec"] is not None and 0 <= row["ra"] < 360 and -90 <= row["dec"] <= 90
    ]
    seed_positions = [row | {"sample_id": f"galaxy10:{row['sample_id']}"} for row in galaxy10]
    cross_matches, internal_matches = set(), set()
    for first, second in _position_pairs(seed_positions + positioned):
        if first.startswith("gzd8:"):
            internal_matches.update((first, second))
        elif second.startswith("gzd8:"):
            cross_matches.add(second)
    excluded = cross_matches | internal_matches
    eligible = [row for row in positioned if row["sample_id"] not in excluded]
    votes = {}
    for column in VOTE_COLUMNS:
        votes[column] = sum(row["merging_total-votes"] >= 20 and 5 * row[column] >= 4 * row["merging_total-votes"]
                            for row in eligible)
    return {
        "zenodo_record": "8360385", "md5": GZD8_MD5, "sha256": digest(path),
        "catalog_rows": len(candidates), "valid_coordinates": len(positioned),
        "galaxy10_rows_with_coordinates": sum(row["ra"] is not None and row["dec"] is not None for row in galaxy10),
        "within_one_arcsecond_of_galaxy10": len(cross_matches),
        "within_one_arcsecond_of_another_catalog_object": len(internal_matches),
        "eligible_after_position_screen": len(eligible), "consensus_counts": votes,
        "minimum_merging_votes": 20, "minimum_vote_fraction": 0.8,
        "designation": "catalogue feasibility screen without image or detector evaluation",
    }


def inventory(root, catalog=None):
    freeze = stage_files(root, "freeze", ("protocol.json", "pool.parquet", "scoring_union.parquet"))
    protocol = read_json(freeze["protocol.json"])
    study_id = protocol.pop("study_id")
    if fingerprint(protocol) != study_id or protocol["split"] != read_json(root / "index" / "split.json"):
        raise ValueError("The split does not match the frozen study")
    for filename, reference in (("pool.parquet", "custody_sha256"), ("scoring_union.parquet", "union_sha256")):
        if digest(freeze[filename]) != protocol[reference]:
            raise ValueError(f"Frozen {filename} digest mismatch")
    split = stage_files(root, "split", ("custody.parquet",))["custody.parquet"]
    ledger = {row["object_id"]: row for row in read_table(split, ("object_id",))}
    scored = {row["object_id"] for row in read_table(freeze["scoring_union.parquet"], ("object_id",))}
    pools = read_table(freeze["pool.parquet"], ("pool", "object_id"))
    if {row["object_id"] for row in pools} != scored or any(
        ledger[row["object_id"]]["class_id"] != row["class_id"] for row in pools
    ):
        raise ValueError("Frozen score coverage differs from the split ledger")
    if any(row["role"] not in {"test", "withheld"} for key, row in ledger.items() if key in scored):
        raise ValueError("Fitting or validation objects overlap the final score union")
    available = Counter((row["role"], row["class_id"]) for key, row in ledger.items() if key not in scored)
    result = {
        "study_id": study_id, "designation": "follow-up holdout inventory",
        "ledger_objects": len(ledger), "frozen_scored_objects": len(scored),
        "unscored_holdout_withheld": {CLASS_NAMES[label]: available["withheld", label] for label in WITHHELD},
        "unscored_familiar_test": {CLASS_NAMES[label]: available["test", label] for label in FAMILIAR},
        "available_familiar_development": {
            role: sum(available[role, label] for label in FAMILIAR) for role in ("train", "validation")
        },
        "inputs": {"custody_sha256": digest(split), "frozen_union_sha256": protocol["union_sha256"]},
    }
    if catalog is not None:
        result["external_catalog"] = screen_external(root, protocol, catalog)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--external-catalog", type=Path)
    args = parser.parse_args()
    result = inventory(args.study.resolve(), args.external_catalog)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, result)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
