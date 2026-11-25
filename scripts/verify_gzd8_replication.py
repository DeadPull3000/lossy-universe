"""Recount the fresh GZD-8 journal, opening order and prospective decision."""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

from lossy_universe.artifacts import digest, fingerprint, read_json, read_table, save_json, verify
from plan_gzd8_replication import journal_decisions
from verify_research_completion import verify_decision


def check(condition, message):
    if not condition:
        raise ValueError(message)


def precedes(earlier, later):
    return datetime.fromisoformat(earlier["ended"]) <= datetime.fromisoformat(later["started"])


def recount(root, config):
    manifests = {name: verify(root / name) for name in ("plan", "cohort", "scores", "prospective", "policy")}
    plan_path = root / "plan/pool_plan.json"
    cohort_path = root / "cohort/external_protocol.json"
    scores_path = root / "scores/prospective_scores.json"
    verdict_path = root / "prospective/prospective_utility.json"
    policy_path = root / "policy/prospective_policy.json"
    plan, cohort, scores, verdict, policy = [read_json(path) for path in (
        plan_path, cohort_path, scores_path, verdict_path, policy_path,
    )]
    design = plan["inputs"]["design"]
    check(yaml.safe_load(config.read_text(encoding="utf-8")) == design
          and plan["plan_id"] == fingerprint(plan["inputs"]) == cohort["plan_id"]
          and cohort["plan_sha256"] == digest(plan_path)
          and cohort["study_id"] == fingerprint({k: v for k, v in cohort.items() if k != "study_id"}),
          "The design, allocation and frozen cohort differ")
    check(scores["external"] == digest(cohort_path) and scores["plan"] == digest(plan_path)
          and manifests["prospective"]["inputs"]["scores"] == digest(scores_path)
          and manifests["policy"]["inputs"]["verdict"] == digest(verdict_path)
          and all(precedes(manifests[a], manifests[b]) for a, b in zip(
              ("plan", "cohort", "scores", "prospective"), ("cohort", "scores", "prospective", "policy"), strict=True)),
          "Qualification, score commit, evaluator and policy order differ")
    baseline_scores = read_table(root / "prospective/query_scores.parquet", ("seed", "object_id"))
    seed_stages = []
    for seed, expected in sorted(scores["scores"].items(), key=lambda entry: int(entry[0])):
        directory = root / f"seed-{seed}"
        fresh = verify(directory)
        seed_stages.append((seed, fresh))
        check(digest(directory / "run_manifest.json") == expected and fresh["inputs"]["seed"] == int(seed)
              and fresh["inputs"]["external"] == digest(cohort_path) and fresh["inputs"]["plan"] == digest(plan_path)
              and precedes(manifests["cohort"], fresh) and precedes(fresh, manifests["scores"])
              and read_table(directory / "scores.parquet", ("object_id",)) == [
                  {k: v for k, v in r.items() if k != "seed"} for r in baseline_scores if r["seed"] == int(seed)
              ], f"Score commitment for seed {seed} does not reproduce")
    check(set(scores["scores"]) == {"17", "43", "101"}, "Unexpected fitted-seed coverage")
    journal_sha = manifests["prospective"]["inputs"]["qualification_db"]
    terminal = journal_decisions(root / "qualification.sqlite", journal_sha)
    history = read_table(root / "prospective/qualification_decisions.parquet", ("catalog_id",))
    order = read_table(root / "plan/acquisition_order.parquet", ("catalog_id",))
    candidates = {r["catalog_id"]: r for r in order}
    check(set(terminal) == {r["catalog_id"] for r in history} <= set(candidates)
          and digest(root / "plan/acquisition_order.parquet") == plan["acquisition_order_sha256"],
          "Terminal qualification IDs differ from the planned reserve")
    counts = Counter()
    for r in history:
        key = r["catalog_id"]
        check(r["class_id"] == candidates[key]["class_id"] and all(
            r[field] == terminal[key].get(field) for field in ("status", "reason", "source_sha256", "pixel_sha256")
        ), f"Image disposition differs for {key}")
        source = candidates[key]["source"]
        counts[source, "inspected"] += 1
        counts[source, "qualified"] += r["status"] == "qualified"
        counts[source, "selected"] += r["selected"]
    frozen = read_table(root / "cohort/custody.parquet", ("object_id",))
    inference = {r["object_id"]: r for r in read_table(root / "cohort/inference.parquet", ("object_id",))}
    check(set(inference) == {r["object_id"] for r in frozen}
          and {r["catalog_id"] for r in frozen} == {r["catalog_id"] for r in history if r["selected"]}
          and digest(root / "cohort/inference.parquet") == cohort["inference_sha256"]
          and digest(root / "cohort/custody.parquet") == cohort["custody_sha256"]
          and all(r["class_id"] == candidates[r["catalog_id"]]["class_id"]
                  and r["object_id"] == fingerprint({"plan_id": plan["plan_id"], "catalog_id": r["catalog_id"]})
                  and all(inference[r["object_id"]][field] == terminal[r["catalog_id"]][field]
                          for field in ("source_sha256", "pixel_sha256"))
                  for r in frozen), "Cohort custody and inference do not trace to selected image records")
    queues, draws, passed = verify_decision(root)
    check(policy["study_id"] == cohort["study_id"] and policy["original_gate_passed"] == passed,
          "Recorded branch disagrees with the independently replayed original gate")
    if passed:
        check(policy["status"] == "evaluated" and "jpeg_scores.parquet" in manifests["policy"]["outputs"],
              "Passing original-image gate lacks the locked policy result")
    else:
        check(policy["status"] == "closed_by_preregistered_stop" and policy["compressed_partitions_scored"] == 0
              and "jpeg_scores.parquet" not in manifests["policy"]["outputs"],
              "JPEG branch ran despite a missed original-image gate")
    ranks = read_table(root / "prospective/review_ranks.parquet", ("seed", "method", "rank"))
    membership = []
    for row in verdict["queue_metrics"]:
        seed, method = row["seed"], row["method"]
        for cls in (0, 1):
            selected = sorted(r["object_id"] for r in ranks if r["seed"] == seed and r["method"] == method
                              and r["class_id"] == cls and r["rank"] <= design["review_budget"])
            item = dict(seed=seed, method=method, condition="original", class_id=cls,
                        population=cohort["class_counts"][str(cls)], object_ids=selected)
            if passed and method == design["primary_detector"]:
                queue = next(r["jpeg_queue_ids"] for r in policy["queue_metrics"] if r["seed"] == seed)
                keys = {r["object_id"] for r in frozen if r["class_id"] == cls}
                encoded = keys.intersection(queue)
                item.update(jpeg_ids=sorted(encoded), retained=sorted(encoded.intersection(selected)),
                            lost=sorted(set(selected) - encoded), gained=sorted(encoded - set(selected)))
            membership.append(item)
    return dict(study_id=cohort["study_id"], candidate_count=cohort["n"], verified_queue_count=queues,
                paired_draws=draws, original_gate_passed=passed, original_gate=verdict["utility_gate"],
                policy=policy, terminal_decisions=len(terminal),
                acquisition_sources={source: {key: counts[source, key] for key in ("inspected", "qualified", "selected")}
                                     for source in ("gzd8_core", "gzd8_extended")},
                membership=membership, config_fingerprint=fingerprint(design),
                stage_utc={key: {"started": item["started"], "ended": item["ended"]}
                           for key, item in [*manifests.items(), *seed_stages]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("evidence/replication"))
    parser.add_argument("--config", type=Path, default=Path("configs/extensions/gzd8-fresh-replication.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = recount(args.evidence, args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, result)
    print(f"Recounted {result['verified_queue_count']} original queues and {result['paired_draws']} class-stratified draws.")
    print(f"Verified {result['terminal_decisions']} terminal image decisions and the {result['policy']['status']} JPEG branch.")


if __name__ == "__main__":
    main()
