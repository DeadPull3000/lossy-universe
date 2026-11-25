"""Replay the follow-up review from frozen evidence and hash-linked supplemental inputs."""

import argparse
from collections import Counter
from contextlib import closing
import csv
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.stats import hypergeom
import yaml

from audit_volunteer_pool import VOTE_COLUMNS, gzd5_vote_masks
from lossy_universe.artifacts import digest, fingerprint, read_json, read_table, save_json, write_table
from lossy_universe.data import CLASS_NAMES
from lossy_universe.detection import rank
from lossy_universe.evaluation import occurrence_hits, random_reference
from replay_queue import resample_counts
from verify_research_completion import verify_decision


SEEDS = (17, 43, 101)
GZD5_POOL = "gzd5_amended"
GZD8_POOL = "gzd8_external"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sorted_ids(values):
    ids = sorted(values)
    return [ids[i] for i in rank(np.array([values[key] for key in ids]), ids)]


def queue_membership(left, right, labels, k):
    """Compare complete paired score maps, using full precision and the frozen tie rule."""
    require(left.keys() == right.keys() == labels.keys() and 0 < k <= len(labels),
            "Incomplete paired queue or invalid budget")
    a, b = sorted_ids(left)[:k], sorted_ids(right)[:k]
    rows = []
    for class_id in (None, 0, 1):
        ids = {key for key, label in labels.items() if class_id is None or label == class_id}
        original, encoded = set(a) & ids, set(b) & ids
        kept, lost, gained = original & encoded, original - encoded, encoded - original
        require(len(original) == len(kept) + len(lost) and len(encoded) == len(kept) + len(gained)
                and len(kept) <= min(len(original), len(encoded)), "Queue counts do not reconcile")
        rows.append(dict(class_id=class_id, population=len(ids), original_hits=len(original),
                         jpeg_hits=len(encoded), kept=len(kept), lost=len(lost), gained=len(gained),
                         union=len(original | encoded), kept_ids=sorted(kept),
                         lost_ids=sorted(lost), gained_ids=sorted(gained)))
    return a, b, rows


def receipt(directory, files):
    item = read_json(directory / "run_manifest.json")
    require(item["status"] == "complete" and all(
        item["outputs"].get(name) == digest(directory / name) for name in files
    ), f"Receipt output failed verification in {directory.name}")
    return item


def event(name, item):
    return dict(event=name, stage=item["stage"], run_id=item["run_id"],
                started=item["started"], ended=item["ended"], inputs=item["inputs"], outputs=item["outputs"])


def before(earlier, later):
    return datetime.fromisoformat(earlier["ended"]) <= datetime.fromisoformat(later["started"])


def read_journal(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        key, = db.execute("SELECT id FROM run").fetchall()
        return key[0], {key: json.loads(row) for key, row in db.execute("SELECT id, result FROM images")}


def design_hashes(path, expected):
    text = path.read_text(encoding="utf-8")
    design = yaml.safe_load(text)
    require(design == expected, f"Archived configuration differs from {path.name}")
    return dict(lf_normalized_yaml_sha256=sha256(text.encode("utf-8")).hexdigest(),
                canonical_design_sha256=fingerprint(design))


def chronology(root, extra, configs):
    initial = extra / "initial"
    amendment, cohort, verdict, policy = (root / name for name in ("plan", "cohort", "prospective", "policy"))
    plan = read_json(amendment / "pool_plan.json")
    lock = read_json(cohort / "external_protocol.json")
    old_plan = read_json(initial / "pool_plan.json")
    history = plan["inputs"]["image_only_amendment"]
    designs = {}
    stages = []
    for folder, config, name, report in (
        (initial, "r5-prospective-gzd5.yaml", "initial plan", old_plan),
        (amendment, "r5-prospective-gzd5-amended.yaml", "image-only amendment", plan),
    ):
        designs[config] = design_hashes(configs / config, report["inputs"]["design"])
        signed = receipt(folder, ("pool_plan.json", "acquisition_order.parquet"))
        require(signed["inputs"] == report["inputs"] and fingerprint(signed["inputs"]) == report["plan_id"],
                f"Plan identity differs for {name}")
        stages.append(event(name, signed))
    require(history["initial_plan_sha256"] == digest(initial / "pool_plan.json")
            and history["qualification_db_sha256"] == digest(extra / "initial_qualification.sqlite"),
            "Amendment does not bind the initial acquisition journal")
    old_id, old_rows = read_journal(extra / "initial_qualification.sqlite")
    acquired_id, acquired = read_journal(extra / "amended_qualification.sqlite")
    require(len(old_rows) == history["attempted"] and all(acquired.get(key) == row for key, row in old_rows.items()),
            "The initial terminal outcomes were not preserved")

    stages.append(event("amended cohort frozen", receipt(cohort, ("external_protocol.json", "custody.parquet", "inference.parquet"))))
    bound_inputs = {k: lock[k] for k in ("baseline_study_id", "plan_id", "plan_sha256", "previous_cohort",
                                        "image_rules", "image_rules_sha256", "scripts")}
    require(acquired_id == fingerprint(bound_inputs) and lock["plan_sha256"] == digest(amendment / "pool_plan.json")
            and lock["custody_sha256"] == digest(cohort / "custody.parquet")
            and lock["inference_sha256"] == digest(cohort / "inference.parquet"),
            "Amended journal, custody or image-only inference does not bind to the frozen protocol")
    index_path = extra / "score_index/prospective_scores.json"
    index = read_json(index_path)
    require(index["plan"] == lock["plan_sha256"] and index["external"] == digest(cohort / "external_protocol.json")
            and index["external_study_id"] == lock["study_id"], "The scoring index uses a different cohort")
    pixel_input = receipt(extra / "pixel_input", ("controls.parquet",))
    require(pixel_input["inputs"]["external"] == index["external"]
            and digest(extra / "pixel_input/run_manifest.json") == index["pixels"]
            and digest(extra / "pixel_input/controls.parquet") == digest(verdict / "png_controls.parquet"),
            "The score input or PNG controls differ from the committed input")
    stages.append(event("label-free pixel input committed", pixel_input))

    original = read_table(verdict / "query_scores.parquet", ("seed", "object_id"))
    for seed in SEEDS:
        folder = extra / f"original_{seed}"
        item = receipt(folder, ("scores.parquet",))
        require(index["scores"][str(seed)] == digest(folder / "run_manifest.json")
                and item["inputs"]["seed"] == seed
                and all(item["inputs"][key] == index[key] for key in ("plan", "external", "pixels"))
                and read_table(folder / "scores.parquet", ("object_id",))
                == [{k: v for k, v in row.items() if k != "seed"} for row in original if row["seed"] == seed],
                f"Original score receipt is disconnected for seed {seed}")
        stages.append(event(f"original scores seed {seed}", item))
    item = receipt(index_path.parent, (index_path.name,))
    require(item["inputs"] == index, "The archived score index does not match its receipt")
    stages.append(event("original score index committed", item))
    item = receipt(verdict, ("prospective_utility.json", "qualification_decisions.parquet"))
    require(item["inputs"]["scores"] == digest(index_path)
            and item["inputs"]["qualification_db"] == digest(extra / "amended_qualification.sqlite"),
            "The evaluator does not consume the committed score index and terminal journal")
    stages.append(event("evaluator opens custody and commits utility verdict", item))
    paired = read_table(policy / "jpeg_scores.parquet", ("seed", "object_id"))
    policy_receipt = receipt(policy, ("prospective_policy.json", "jpeg_scores.parquet"))
    jpeg_events = []
    for seed in SEEDS:
        folder = extra / f"jpeg_{seed}"
        item = receipt(folder, ("jpeg_scores.parquet",))
        require(item["inputs"]["seed"] == seed and all(
            item["inputs"][key] == policy_receipt["inputs"][key] for key in ("cohort", "plan", "scores", "verdict")
        ) and read_table(folder / "jpeg_scores.parquet", ("object_id",))
            == [{k: v for k, v in row.items() if k != "seed"} for row in paired if row["seed"] == seed],
                f"JPEG score receipt is disconnected for seed {seed}")
        jpeg_events.append(event(f"JPEG 95 scores seed {seed}", item))
    require(all(before(a, b) for a, b in zip(stages, stages[1:]))
            and policy_receipt["inputs"]["verdict"] == digest(verdict / "prospective_utility.json")
            and before(stages[-1], policy_receipt)
            and all(policy_receipt["started"] <= item["started"] <= item["ended"] <= policy_receipt["ended"]
                    for item in jpeg_events), "Prospective decision chronology is out of order")
    return dict(
        events=stages + jpeg_events + [event("JPEG policy decision committed", policy_receipt)],
        configuration_hashes=designs, frozen_inference_sha256=lock["inference_sha256"],
        frozen_custody_sha256=lock["custody_sha256"],
        qualification_journals={
            "initial": {"run_id": old_id, "terminal": len(old_rows), "sha256": history["qualification_db_sha256"],
                        "bound_by": "initial plan and amendment receipts"},
            "amended": {"run_id": acquired_id, "terminal": len(acquired),
                        "sha256": digest(extra / "amended_qualification.sqlite"),
                        "bound_by": "amendment, cohort freeze and evaluator receipts"}},
        acquisition_clock_scope="Original SQLite journals record run identity and terminal dispositions without wall-clock timestamps. "
                                "Adjacent committed stages bound acquisition in the recorded sequence.",
        cross_use={"previous_gzd8_cohort_receipt": plan["inputs"]["previous_cohort"],
                   "old_gzd8_objects_and_probe_screened": plan["old_objects_screened"],
                   "positionally_excluded": plan["positionally_excluded_from_gzd5"],
                   "catalogue_audit": plan["catalogue_audit"]},
    ), acquired


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def prospective(root, output):
    verify_decision(root)
    cohort = read_json(root / "cohort/external_protocol.json")
    verdict = read_json(root / "prospective/prospective_utility.json")
    policy = read_json(root / "policy/prospective_policy.json")
    design, k = verdict["design"], verdict["review_budget"]
    require(verdict["png_verified"] == cohort["n"] and policy["quality"] == 95 and design["primary_detector"] == "msp",
            "PNG parity or the locked JPEG/MSP comparison is missing")
    labels = {r["object_id"]: r["class_id"] for r in read_table(root / "cohort/custody.parquet", ("object_id",))}
    png = {r["object_id"]: r["png_bytes"] for r in read_table(root / "prospective/png_controls.parquet", ("object_id",))}
    rgb = read_table(root / "prospective/query_scores.parquet", ("seed", "object_id"))
    jpg = read_table(root / "policy/jpeg_scores.parquet", ("seed", "object_id"))
    ids = sorted(labels)
    metrics, pairs, payload = [], [], []
    jpeg_payload = {}
    for seed in SEEDS:
        a = {r["object_id"]: r["msp"] for r in rgb if r["seed"] == seed}
        compressed = {r["object_id"]: r for r in jpg if r["seed"] == seed}
        b = {key: r["msp"] for key, r in compressed.items()}
        original, encoded, rows = queue_membership(a, b, labels, k)
        row, = (r for r in policy["queue_metrics"] if r["seed"] == seed)
        require(encoded == row["jpeg_queue_ids"] and sum(r["original_hits"] for r in rows[1:]) == row["original_hits"]
                and sum(r["jpeg_hits"] for r in rows[1:]) == row["jpeg_hits"], "Archived policy counts differ")
        metrics.extend(dict(study_id=cohort["study_id"], pool_id=GZD5_POOL, seed=seed, scorer="msp",
                            original_condition="original", encoded_condition="jpeg_mild", k=k,
                            class_name="all candidates" if r["class_id"] is None else CLASS_NAMES[r["class_id"]], **r)
                       for r in rows)
        for key in ids:
            result = compressed[key]
            identity = (result["jpeg_bytes"], result["jpeg_sha256"])
            require(jpeg_payload.setdefault(key, identity) == identity and identity[0] > 0
                    and png[key] > 0, "Paired payload bytes or digests differ")
            common = dict(study_id=cohort["study_id"], pool_id=GZD5_POOL, seed=seed, scorer="msp",
                          object_id=key, class_id=labels[key], height=cohort["image_rules"]["model_size"],
                          width=cohort["image_rules"]["model_size"], channels=3)
            pairs.extend((common | dict(condition_id=condition, score=score)
                          for condition, score in (("original", a[key]), ("jpeg_mild", b[key]))))
        require(len(original) == len(encoded) == k, "Incomplete prospective queue")
    for key in ids:
        nbytes, sha = jpeg_payload[key]
        payload.extend((dict(object_id=key, condition_id="png", encoded_bytes=png[key], encoded_sha256=None),
                        dict(object_id=key, condition_id="jpeg_mild", encoded_bytes=nbytes, encoded_sha256=sha)))
    require(len(payload) == 2 * cohort["n"] and sum(png.values()) == policy["png_bytes"]
            and sum(n for n, _ in jpeg_payload.values()) == policy["jpeg_bytes"], "Payload totals differ")
    write_table(output / "paired_msp_scores.parquet", pairs,
                ("study_id", "pool_id", "seed", "scorer", "condition_id", "object_id"))
    write_csv(output / "gzd5_hit_membership.csv", metrics)
    write_csv(output / "gzd5_payloads.csv", payload)
    labels_array = np.array([labels[key] for key in ids])
    hidden = labels_array < 2
    counts = resample_counts(labels_array, design["bootstrap_draws"], design["bootstrap_seed"])
    gains = []
    for seed in SEEDS:
        part = {r["object_id"]: r for r in rgb if r["seed"] == seed}
        left, right = (rank(np.array([part[key][method] for key in ids]), ids) for method in ("msp", "knn"))
        gains.append(occurrence_hits(left, counts, hidden, k) - occurrence_hits(right, counts, hidden, k))
    observed = {m: [r["hits"] for r in verdict["queue_metrics"] if r["method"] == m] for m in ("msp", "knn")}
    return metrics, dict(
        study_id=cohort["study_id"], pool_id=GZD5_POOL, candidates=cohort["n"], withheld=cohort["withheld"],
        k=k, random=verdict["uniform_review"],
        uniform_probability_at_eight=float(hypergeom.sf(7, cohort["n"], cohort["withheld"], k)),
        original_queue_metrics=verdict["queue_metrics"], utility_gate=verdict["utility_gate"],
        jpeg_policy={key: value for key, value in policy.items() if key != "queue_metrics"},
        png_scoring="Original scores serve as PNG reference through exact pixel parity; independent PNG scoring was not run.",
        retrospective_msp_minus_knn={"observed_mean_gain": float(np.mean(np.subtract(observed["msp"], observed["knn"]))),
                                     "paired_central_95": np.quantile(np.mean(gains, axis=0), [0.025, 0.975]).tolist()},
    )


def nearest_budget(k, reference_n, target_n):
    """Round to the nearest integer, breaking halfway cases upward."""
    value = Fraction(k * target_n, reference_n) + Fraction(1, 2)
    return value.numerator // value.denominator


def matched_budgets(evidence, output):
    core = read_json(evidence / "historical/frozen_protocol.json")
    ext = read_json(evidence / "external-transfer/external_protocol.json")
    prospective_root = evidence / "completion"
    fresh = read_json(prospective_root / "cohort/external_protocol.json")
    histories = read_table(evidence / "evaluation/ranks.parquet", ("pool", "seed", "condition", "method", "rank"))
    external = read_table(evidence / "matched-bank/paired_scores.parquet", ("pool", "seed", "object_id"))
    fresh_ranks = read_table(prospective_root / "prospective/review_ranks.parquet", ("seed", "method", "rank"))
    core_pool = f'p{core["config"]["primary_percentage"]:02d}'
    sources = {}
    for study, pool, records, score_field, methods in (
        (core["study_id"], core_pool, [r for r in histories if r["pool"] == core_pool and r["condition"] == "original"],
         "score", ("knn", "msp")),
        (ext["study_id"], GZD8_POOL, [r for r in external if r["pool"] == "external"], "rgb_original_bank", ("knn",)),
        (fresh["study_id"], GZD5_POOL, fresh_ranks, "score", ("knn", "msp", "shape_knn")),
    ):
        sources[pool] = (study, records, score_field, methods)
    results, missing = [], []
    full_n = ext["n"]
    for pool, (study, records, field, methods) in sources.items():
        n = len({r["object_id"] for r in records})
        require(n == (fresh["n"] if pool == GZD5_POOL else full_n), f"Unexpected cohort size for {pool}")
        matched = nearest_budget(50, full_n, n) if pool == GZD5_POOL else nearest_budget(50, fresh["n"], n)
        for method in methods:
            for seed in SEEDS:
                part = [r for r in records if r["seed"] == seed and r.get("method", "knn") == method]
                values = {r["object_id"]: r[field] for r in part}
                labels = {r["object_id"]: r["class_id"] for r in part}
                require(len(part) == len(values) == n, f"Partial or duplicate score partition for {pool}/{method}/{seed}")
                ordering = sorted_ids(values)
                m = sum(label < 2 for label in labels.values())
                for k in sorted({50, matched}):
                    chance = random_reference(n, m, k)
                    selected = Counter(labels[key] for key in ordering[:k])
                    hits = selected[0] + selected[1]
                    results.append(dict(study_id=study, pool_id=pool, scorer=method, condition="original", seed=seed,
                                        candidates=n, withheld=m, k=k, review_fraction=k / n, hits=hits,
                                        disturbed_hits=selected[0], merging_hits=selected[1],
                                        precision=hits / k, recall=hits / m, uniform_expected_hits=k * m / n,
                                        uniform_central_lower=chance["lower_hits"], uniform_central_upper=chance["upper_hits"],
                                        uniform_tail_at_observed=float(hypergeom.sf(hits - 1, n, m, k))))
        for method in ("knn", "msp", "shape_knn"):
            if method not in methods:
                missing.append(dict(pool_id=pool, scorer=method, condition="original",
                                    reason="No cached scores for this scorer on this cohort."))
    write_csv(output / "matched_budget_replay.csv", results)
    return results, missing


def cohort_comparison(evidence, extra, acquired, output):
    historical_path = evidence / "revision/cohort"
    fresh_path = evidence / "completion"
    history = read_json(historical_path / "cohort_provenance.json")
    given = read_json(fresh_path / "plan/pool_plan.json")
    historic = read_table(historical_path / "cohort_ledger.parquet", ("catalog_id",))
    acquisition_order = read_table(fresh_path / "plan/acquisition_order.parquet", ("catalog_id",))
    decisions = read_table(fresh_path / "prospective/qualification_decisions.parquet", ("catalog_id",))
    custody = read_table(fresh_path / "cohort/custody.parquet", ("catalog_id",))
    live_ids = {r["catalog_id"]: r["object_id"] for r in custody}
    features = {row["object_id"]: row for row in read_table(extra / "gzd5_display.parquet", ("object_id",))}
    votes = read_table(extra / "gzd5_votes.parquet", ("catalog_id",))
    order_map = {row["catalog_id"]: row for row in acquisition_order}
    require(set(features) == set(live_ids.values()) and {r["catalog_id"] for r in votes} == set(order_map)
            and {r["catalog_id"] for r in decisions} == set(acquired), "Prospective cohort audit is missing identities")
    masks = gzd5_vote_masks({key: np.array([row[key] for row in votes], dtype=float) for key in VOTE_COLUMNS})
    require(np.all(masks.sum(axis=1) == 1) and all(
        order_map[row["catalog_id"]]["class_id"] == int(mask.argmax()) for row, mask in zip(votes, masks, strict=True)
    ), "Archived GZD-5 votes do not reproduce the class mapping")
    for row in decisions:
        result = acquired[row["catalog_id"]]
        require(all(row[key] == result.get(key) for key in ("status", "reason", "source_sha256", "pixel_sha256",
                                                            "historical_size_pass")),
                f"Terminal journal differs for {row['catalog_id']}")
    require(given["plan_id"] == read_json(fresh_path / "cohort/external_protocol.json")["plan_id"],
            "Prospective attrition inputs use a different plan")
    previously_used = [r for r in historic if r["decision_recorded"] or r["pilot_excluded"] or r["frozen"]]
    overlap = {}
    for field in ("source_sha256", "pixel_sha256"):
        old_hashes = {r[field] for r in previously_used if r[field]}
        kept_hashes = {r[field] for r in decisions if r["selected"]}
        require(None not in kept_hashes and not old_hashes.intersection(kept_hashes),
                f"Selected GZD-5 cutouts overlap recorded GZD-8 {field}")
        overlap[field] = dict(previous_unique_hashes=len(old_hashes), new_unique_hashes=len(kept_hashes), matches=0)
    strata, dispositions, image_stats = [], [], []
    for cohort in ("GZD-8", "GZD-5"):
        is_fresh = cohort == "GZD-5"
        for label, name in enumerate(CLASS_NAMES):
            pool = [r for r in (acquisition_order if is_fresh else historic) if r["class_id"] == label]
            inspected = [r for r in decisions if r["class_id"] == label] if is_fresh else [r for r in pool if r["decision_recorded"]]
            qualified = [r for r in inspected if (r["status"] == "qualified" if is_fresh else r["image_qualified"])]
            selected = [r for r in qualified if r["selected" if is_fresh else "frozen"]]
            reasons = Counter((r["reason"] if is_fresh else r["rejection_reason"]) or "qualified"
                              for r in inspected)
            strata.append(dict(cohort=cohort, class_id=label, morphology=name, eligible=len(pool),
                               pre_acquisition_quota=sum(r["first_pass" if is_fresh else "planned"] for r in pool),
                               pilot_excluded=0 if is_fresh else sum(r["pilot_excluded"] for r in pool),
                               terminal=len(inspected), qualified=len(qualified), selected=len(selected),
                               historical_size_pass=sum(r["historical_size_pass"] for r in selected)))
            for outcome, count in sorted(reasons.items()):
                dispositions.append(dict(cohort=cohort, class_id=label, morphology=name, outcome=outcome,
                                         terminal_count=count, terminal_denominator=len(inspected)))
            properties = []
            for row in selected:
                if is_fresh:
                    catalog_id = row["catalog_id"]
                    journal, display = acquired[catalog_id], features[live_ids[catalog_id]]
                    properties.append((journal["image_size_pixels"], 0.524 if journal["transform"] == "bicubic_resize" else 0.262,
                                       display["display_mean_rgb"]))
                else:
                    properties.append((row["image_size_pixels"], row["model_arcsec_per_pixel"], row["display_mean_rgb"]))
            for column, values in zip(("native_foreground_pixels", "model_arcsec_per_pixel", "display_mean_rgb"),
                                      zip(*properties, strict=True), strict=True):
                low, median, high = np.quantile(values, [0.25, 0.5, 0.75])
                image_stats.append(dict(cohort=cohort, class_id=label, morphology=name, feature=column,
                                        selected=len(values), q25=float(low), median=float(median), q75=float(high)))
    write_csv(output / "cohort_attrition.csv", strata)
    write_csv(output / "terminal_dispositions.csv", dispositions)
    write_csv(output / "image_feature_quantiles.csv", image_stats)
    return dict(gzd8=dict(label_file=history["catalog_filename"], record="8360385", release="1.0.1",
                          catalogue_audit=history["catalog_audit"], image_rules=history["image_rules"],
                          pilot_ids=history["pilot_exclusions"]),
                gzd5=dict(label_file="gz_decals_volunteers_5.parquet", record="4573248", release="0.0.2",
                          catalogue_audit=given["catalogue_audit"], image_rules=read_json(
                              fresh_path / "cohort/external_protocol.json")["image_rules"]),
                vote_fields=list(VOTE_COLUMNS), stratum_counts=strata, recorded_gzd8_digest_overlap=overlap,
                image_scope="The native foreground count is a display-image proxy; model pixel scale is the nominal sampling, not angular size.")


def systems(evidence, output):
    assessment = read_json(evidence / "completion/search/exact_search_assessment.json")
    embedded, pipeline = assessment["embedding_only"], assessment["whole_pipeline"]
    count = len(pipeline["sample_ids"])
    timings = []
    for batch in ("1", "32"):
        part = embedded["batch_results"][batch]
        other = pipeline["batch_timings"][batch]["median_ns"]
        for mode, selected, full, scope in (
            ("saved_embedding_search", part["cached_partial"]["median_ns"], part["full_sort"]["median_ns"], embedded["timed_scope"]),
            ("whole_kNN_pass", other["cached_partial"]["whole"], other["full_sort"]["whole"], pipeline["workload"]),
        ):
            timings.append(dict(workload=mode, boundary=scope, candidates=count, bank_rows=pipeline["bank_size"],
                                seed=pipeline["model_seed"], numerical_threads=4, batch=int(batch),
                                full_sort_s=full / 1e9, prepared_s=selected / 1e9, speed_ratio=full / selected))
    write_csv(output / "exact_search_timings.csv", timings)
    network = read_json(evidence / "completion/transport/transport_traces.json")
    deltas = [dict(mode=mode, pair=i, jpeg95_minus_refetch_s=value, candidates=len(network["sample_ids"]),
                   shortlist=network["refetch_count"], k=network["queue_budget"], mbps=network["link"]["mbps"],
                   rtt_ms=network["link"]["rtt_ms"])
              for mode, group in sorted(network["summary"].items())
              for i, value in enumerate(group["jpeg95_minus_refetch_paired_s"], 1)]
    write_csv(output / "transport_paired_differences.csv", deltas)
    return dict(search=timings, transport=deltas,
                memory=dict(full_sort_traced_bytes=embedded["batch_results"]["32"]["full_sort"]["traced_peak_bytes"],
                            prepared_additional_traced_bytes=embedded["batch_results"]["32"]["cached_partial"]["traced_peak_bytes"],
                            prepared_resident_bytes=embedded["prepared_array_bytes"], scope=embedded["memory_scope"]))


def alarm_yield(evidence, output):
    source = read_table(evidence / "calibration/alarm_matrix.parquet",
                        ("pool", "seed", "bank", "validation_encoding"))
    external = [r for r in source if r["pool"] == "external"]
    rows = []
    for bank, encoding in sorted({(r["bank"], r["validation_encoding"]) for r in external}):
        cell = [r for r in external if (r["bank"], r["validation_encoding"]) == (bank, encoding)]
        require(sorted(r["seed"] for r in cell) == list(SEEDS), "Incomplete alarm yield comparison")
        alarms = sum(r["alert_count"] for r in cell)
        hits = sum(r["withheld_alarms"] for r in cell)
        finite_precisions = [r["alert_precision"] for r in cell if r["alert_precision"] is not None]
        rows.append(dict(bank=bank, validation_encoding=encoding, mean_alerts=alarms / len(cell),
                         mean_withheld_alerts=hits / len(cell),
                         pooled_alert_precision=hits / alarms if alarms else None,
                         mean_seed_alert_precision=float(np.mean(finite_precisions)) if finite_precisions else None,
                         mean_familiar_alarm_rate=float(np.mean([r["familiar_rate"] for r in cell]))))
    write_csv(output / "gzd8_alarm_yield.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("evidence"))
    parser.add_argument("--inputs", type=Path, default=Path("evidence/followup/inputs"))
    parser.add_argument("--configs", type=Path, default=Path("configs/extensions"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    completion = args.evidence / "completion"
    clock, decisions = chronology(completion, args.inputs, args.configs)
    membership, fresh = prospective(completion, args.output)
    cohorts = cohort_comparison(args.evidence, args.inputs, decisions, args.output)
    budgets, missing = matched_budgets(args.evidence, args.output)
    measurement = systems(args.evidence, args.output)
    alarm_yield(args.evidence, args.output)
    save_json(args.output / "prospective_chronology.json", clock)
    save_json(args.output / "cohort_provenance.json", cohorts)
    save_json(args.output / "followup_review.json", dict(prospective=fresh, membership=membership,
              budget_rows=len(budgets), missing_score_combinations=missing, systems=measurement))
    print(f"Replayed {len(membership)} GZD-5 membership rows, {len(budgets)} budget rows and {len(measurement['transport'])} timing pairs.")
    print(f"Verified the amended score chronology through {len(clock['events'])} committed events.")


if __name__ == "__main__":
    main()
