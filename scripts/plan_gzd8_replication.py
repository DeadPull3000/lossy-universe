"""Lock a fresh GZD-8 volunteer cohort before acquisition or inference."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import pyarrow.parquet as pq
import yaml

from audit_volunteer_pool import VOTE_COLUMNS, gzd5_vote_masks
from evaluate_volunteer_transfer import hash_script
from lossy_universe.artifacts import Store, digest, fingerprint, read_json, read_table, save_json, verify, write_table
from lossy_universe.data import CLASS_NAMES, _position_pairs
from package_course_handoff import stage_files
from plan_prospective_utility import plan_rows


EXTENDED_MD5 = "d632e4830af7eae2e9bb0a3f88b26992"
PROBE = {"ra": 190.1086, "dec": 1.2005}


def verified_json(path):
    item = verify(path.parent)
    if item["outputs"].get(path.name) != digest(path):
        raise ValueError(f"Uncommitted input {path.name}")
    return read_json(path), item


def journal_decisions(path, expected):
    if digest(path) != expected:
        raise ValueError("Previous image qualification journal differs from its committed hash")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        rows = {key: json.loads(row) for key, row in db.execute("SELECT id, result FROM images")}
    if any(row["status"] not in ("qualified", "rejected") for row in rows.values()):
        raise ValueError("Expected terminal prior image records")
    return rows


def extended_candidates(core, extended, prior):
    if digest(core) != prior["catalog_sha256"] or digest(extended, "md5") != EXTENDED_MD5:
        raise ValueError("Use the exact pinned GZD-8 volunteer core and extended tables")
    core_ids = set(pq.read_table(core, columns=["dr8_id"])["dr8_id"].to_pylist())
    fields = ("dr8_id", "ra", "dec", "flag_possible_artifact")
    table = pq.read_table(extended, columns=[*fields, *VOTE_COLUMNS])
    metadata = table.select(fields).to_pylist()
    ids = {row["dr8_id"] for row in metadata}
    if len(ids) != len(metadata) or not ids.isdisjoint(core_ids):
        raise ValueError("Expected disjoint GZD-8 public core and extended table IDs")
    masks = gzd5_vote_masks({key: table[key].to_numpy() for key in VOTE_COLUMNS})
    candidates = []
    for row, mask in zip(metadata, masks, strict=True):
        ra, dec = row["ra"], row["dec"]
        if (row["flag_possible_artifact"] is False and mask.sum() == 1
            and ra is not None and dec is not None and 0 <= ra < 360 and -90 <= dec <= 90):
            candidates.append(dict(catalog_id=row["dr8_id"], ra=ra, dec=dec,
                                   class_id=int(mask.argmax()), source="gzd8_extended"))
    return candidates, dict(rows=len(metadata), artifact_unflagged=sum(row["flag_possible_artifact"] is False for row in metadata),
                            uniquely_mapped_unflagged=len(candidates), core_table_id_overlap=0)


def screen(candidates, prior):
    if len({row["catalog_id"] for row in candidates}) != len(candidates):
        raise ValueError("Duplicate candidate catalogue ID")
    rows = [{"sample_id": f'new:{row["catalog_id"]}', "ra": row["ra"], "dec": row["dec"]} for row in candidates]
    rows.extend({"sample_id": f"old:{i}", "ra": row["ra"], "dec": row["dec"]} for i, row in enumerate(prior))
    pairs = [pair for pair in _position_pairs(rows) if any(token.startswith("new:") for token in pair)]
    removed = {token[4:] for pair in pairs for token in pair if token.startswith("new:")}
    return [row for row in candidates if row["catalog_id"] not in removed], sorted(removed), pairs


def counts(rows):
    by_class = Counter(row["class_id"] for row in rows)
    return {str(i): by_class[i] for i in range(len(CLASS_NAMES))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "core", "extended", "prior-cohort", "prior-gzd5-plan", "prior-gzd5-verdict",
                 "prior-gzd5-journal", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--design", type=Path, default=Path("configs/extensions/gzd8-fresh-replication.yaml"))
    args = parser.parse_args()
    design = yaml.safe_load(args.design.read_text(encoding="utf-8"))
    study = args.study.resolve()
    baseline_paths = stage_files(study, "freeze", ("protocol.json",))
    baseline_path = baseline_paths["protocol.json"]
    baseline = read_json(baseline_path)
    old_gzd8, _ = verified_json(args.prior_cohort / "cohort_provenance.json")
    gzd5_plan, _ = verified_json(args.prior_gzd5_plan)
    gzd5_verdict, verdict_receipt = verified_json(args.prior_gzd5_verdict)
    if (design["baseline_study_id"] != baseline["study_id"] or design["catalog_record"] != "8360385"
        or old_gzd8["baseline_study_id"] != baseline["study_id"] or gzd5_verdict["baseline_study_id"] != baseline["study_id"]
        or digest(args.prior_gzd5_plan) != verdict_receipt["inputs"]["plan"]
        or gzd5_plan["inputs"]["previous_cohort"] != digest(args.prior_cohort / "run_manifest.json")
        or sum(gzd5_verdict["locked_mixture"].values()) != design["familiar_total"] + 2 * design["withheld_per_class"]
        or design["review_budget"] != 50):
        raise ValueError("The replication workload or prior exclusions differ from the verified study")
    earlier = read_table(args.prior_cohort / "cohort_ledger.parquet", ("catalog_id",))
    used_ids = {r["catalog_id"] for r in earlier if r["decision_recorded"] or r["pilot_excluded"] or r["frozen"]}
    gzd8_unused = [dict(catalog_id=r["catalog_id"], ra=r["ra"], dec=r["dec"],
                       class_id=r["class_id"], source="gzd8_core") for r in earlier if r["catalog_id"] not in used_ids]
    previous_journal = verdict_receipt["inputs"]["qualification_db"]
    gzd5_rows = read_table(args.prior_gzd5_plan.with_name("acquisition_order.parquet"), ("catalog_id",))
    used_gzd5_ids = set(journal_decisions(args.prior_gzd5_journal, previous_journal))
    if not used_gzd5_ids <= {row["catalog_id"] for row in gzd5_rows}:
        raise ValueError("Earlier GZD-5 decisions must be linked to their acquisition order")
    gzd5_used = [row for row in gzd5_rows if row["catalog_id"] in used_gzd5_ids]
    extended, extended_info = extended_candidates(args.core, args.extended, old_gzd8)
    audit_path = stage_files(study, "audit", ("images.parquet",))["images.parquet"]
    audited = read_table(audit_path, ("sample_id",))
    old_gzd8_used = [row for row in earlier if row["catalog_id"] in used_ids]
    screened, removed, pairs = screen(gzd8_unused + extended, audited + old_gzd8_used + gzd5_used + [PROBE])
    historic = {int(key): value for key, value in gzd5_verdict["locked_mixture"].items()}
    ordered, strata = plan_rows(screened, historic, design)
    catalogs = {"source": "GZD-8 direct volunteer votes from core and unflagged extended rows",
                "zenodo_record": design["catalog_record"],
                "files": {path.name: {"sha256": digest(path), "md5": digest(path, "md5")} for path in (args.core, args.extended)}}
    inputs = {"study_id": baseline["study_id"], "baseline": digest(baseline_path),
              "catalog": catalogs, "previous_cohort": digest(args.prior_cohort / "run_manifest.json"),
              "prior_exclusion_journal_sha256": previous_journal, "prior_gzd5_plan": digest(args.prior_gzd5_plan),
              "prior_gzd5_verdict": digest(args.prior_gzd5_verdict), "galaxy10_audit": digest(audit_path),
              "review_budget": design["review_budget"], "design": design,
              "scripts": {name: hash_script(name) for name in (Path(__file__).name, "audit_volunteer_pool.py",
                                                               "plan_prospective_utility.py", "plan_volunteer_holdout.py")}}

    def build(out):
        order = out / "acquisition_order.parquet"
        write_table(order, ordered, ("catalog_id",))
        save_json(out / "pool_plan.json", dict(
            inputs=inputs, plan_id=fingerprint(inputs), acquisition_order_sha256=digest(order),
            target_total=sum(row["planned_count"] for row in strata), strata=strata,
            excluded_cutout_pilot_ids=sorted(old_gzd8["pilot_exclusions"]), positionally_excluded=removed,
            candidate_position_pairs=pairs, radius_arcsec=1,
            prior_populations={"galaxy10": len(audited), "gzd8": len(old_gzd8_used), "gzd5": len(gzd5_used), "probe": 1},
            unused_gzd5=counts([row for row in gzd5_rows if row["catalog_id"] not in used_gzd5_ids]),
            unused_gzd8_core_before_position_screen=counts(gzd8_unused), extended=extended_info,
            screened_by_source={name: counts([r for r in screened if r["source"] == name])
                                for name in ("gzd8_core", "gzd8_extended")},
        ))

    out = Store(args.output, "fresh GZD-8 replication allocation before image or detector scoring").run(
        "replication-plan", inputs, build,
    )
    print(out / "pool_plan.json")


if __name__ == "__main__":
    main()
