"""Publish a new course archive with the verified historical evidence bytes."""

import argparse
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import subprocess
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from lossy_universe.artifacts import fingerprint
from verify_course_evidence import INDEX, member_digests, sha256_file, verify_members


def read_member(bundle, key):
    return json.loads(bundle.read(key))


def indexed_claims(bundle, revision):
    base = "evidence/completion/"
    follow = "evidence/followup/tables/"
    frozen = read_member(bundle, "evidence/historical/frozen_protocol.json")
    transfer = read_member(bundle, "evidence/external-transfer/external_protocol.json")
    fresh = read_member(bundle, base + "cohort/external_protocol.json")
    design = read_member(bundle, base + "plan/pool_plan.json")["inputs"]["design"]
    trace = read_member(bundle, base + "transport/transport_traces.json")
    transfer_manifest = "evidence/external-transfer/evaluation_manifest.json"
    replay = "python scripts/audit_followup_review.py --output artifacts/replay"
    verify = "python scripts/verify_research_completion.py"
    summaries = (
        ("GZD-5 original MSP utility", fresh, "gzd5_amended", "400 candidates, 20 withheld, MSP, 50 slots",
         design, base + "prospective/run_manifest.json",
         [base + "prospective/prospective_utility.json", follow + "prospective_chronology.json",
          follow + "matched_budget_replay.csv"], replay),
        ("GZD-5 JPEG 95 payload and withheld membership", fresh, "gzd5_amended",
         "same 400 candidates, JPEG 95 and original MSP, exact PNG pixel reference, 50 slots",
         design, base + "policy/run_manifest.json",
         [base + "policy/prospective_policy.json", follow + "gzd5_hit_membership.csv",
          follow + "gzd5_payloads.csv", follow + "paired_msp_scores.parquet"], replay),
        ("Historical GZD-8 JPEG 15 recall loss", transfer, "gzd8_external",
         "2,327 candidates, 116 withheld, pooled kNN, 50 slots",
         read_member(bundle, transfer_manifest)["inputs"]["design"], transfer_manifest,
         ["evidence/external-transfer/external_transfer.json", "evidence/external-transfer/independent_recount.json"],
         "Inspect the archived independent recount. The original scoring commands are in README.md."),
        ("Galaxy10 prepared exact-search equivalence", frozen, "p05",
         "all 36,855 frozen rows for equivalence, 256-query seed-17 kNN timing workloads",
         frozen["config"], base + "search/run_manifest.json",
         [base + "search/exact_search_assessment.json", follow + "exact_search_timings.csv"], verify),
        ("100 Mbps online refetch latency ordering unresolved", transfer, "gzd8_transport_256",
         "loopback, 256 candidates, pooled kNN, 22 refetches, 6 slots, 30 ms RTT",
         trace["link"], base + "transport/run_manifest.json",
         [base + "transport/transport_traces.json", follow + "transport_paired_differences.csv"], verify),
    )
    out = []
    for name, study, pool, scope, config, manifest, members, command in summaries:
        receipt = read_member(bundle, manifest)
        out.append(dict(claim=name, study_id=study["study_id"], pool_id=pool, scope=scope,
                        evaluation_source_sha256=receipt["source_sha256"], evaluation_run_id=receipt["run_id"],
                        analysis_revision=revision, configuration_sha256=fingerprint(config),
                        stage_inputs_sha256=fingerprint(receipt["inputs"]),
                        configuration_digest_scope="canonical JSON of the stated claim configuration",
                        configuration=config, command=command, members=[manifest, *members]))
    return out


def package(base, evidence, output, revision):
    if base.resolve() == output.resolve():
        raise ValueError("Follow-up archive needs a separate output path")
    source = subprocess.check_output(["git", "archive", "--format=zip", revision])
    full_revision = subprocess.check_output(["git", "rev-parse", revision], text=True).strip()
    parent_sha = sha256_file(base)
    published = base.with_suffix(base.suffix + ".sha256")
    if published.read_text(encoding="ascii").split() != [parent_sha, base.name]:
        raise ValueError("Parent archive does not match its published digest")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid4().hex}.tmp")
    try:
        with (ZipFile(base) as parent, ZipFile(BytesIO(source)) as tracked,
              ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=3) as bundle):
            index = verify_members(parent)
            for name in tracked.namelist():
                if not name.endswith("/"):
                    if PurePosixPath(name).parts[0] in ("evidence", "atlas") or name == "PACKAGE.md":
                        raise ValueError(f"Tracked source overlaps packaged artifacts at {name}")
                    bundle.writestr(name, tracked.read(name))
            for name in index["members_sha256"]:
                if PurePosixPath(name).parts[0] in ("evidence", "atlas"):
                    bundle.writestr(name, parent.read(name))
            for group in ("inputs", "tables", "figures"):
                directory = evidence / group
                files = sorted(p for p in directory.rglob("*") if p.is_file())
                if not files:
                    raise ValueError(f"No supplemental {group} to package")
                for path in files:
                    name = f"evidence/followup/{path.relative_to(evidence).as_posix()}"
                    bundle.writestr(name, path.read_bytes())
            bundle.writestr("PACKAGE.md", "# Lossy Universe course submission\n\n"
                            "Start with the [follow-up report](FOLLOWUP_REVIEW.md), then open the "
                            "[atlas](atlas/index.html) and [evidence index](evidence/index.json). "
                            "The [course report](COURSE_REPORT.md) describes the frozen studies.\n")
            index["parent_archive"] = dict(name=base.name, sha256=parent_sha, source_revision=index["archive_revision"])
            index["archive_revision"] = full_revision
            index["claims"].extend(indexed_claims(bundle, full_revision))
            index["members_sha256"] = member_digests(bundle)
            for claim in index["claims"]:
                if "analysis_revision" in claim:
                    claim["member_sha256"] = {name: index["members_sha256"][name] for name in claim["members"]}
            bundle.writestr(INDEX, json.dumps(index, indent=2, sort_keys=True) + "\n")
        with ZipFile(temporary) as bundle:
            verify_members(bundle)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    sidecar = output.with_suffix(output.suffix + ".sha256")
    sidecar.write_text(f"{sha256_file(output)}  {output.name}\n", encoding="ascii")
    print(f"Published {len(index['members_sha256'])} indexed members in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default="HEAD")
    args = parser.parse_args()
    package(args.base, args.evidence, args.output, args.revision)


if __name__ == "__main__":
    main()
