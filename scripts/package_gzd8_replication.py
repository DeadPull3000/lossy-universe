"""Package the fresh GZD-8 study with queue and gate replay evidence."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from lossy_universe.artifacts import read_json, save_json
from collect_followup_inputs import one
from score_volunteer_rates import find_stage
from verify_course_evidence import INDEX, member_digests, sha256_file, verify_members
from verify_gzd8_replication import recount


PREFIX = "evidence/replication/"
CONFIG = "configs/extensions/gzd8-fresh-replication.yaml"


def stage_inputs(runs, frozen, journal, destination):
    score_index = one(runs, "prospective-score-index")
    stages = {
        "plan": one(runs, "replication-plan"),
        "cohort": frozen,
        "scores": score_index,
        "prospective": one(runs, "prospective-verdict"),
        "policy": one(runs, "prospective-policy"),
    }
    score_receipt = read_json(score_index / "prospective_scores.json")
    for seed, reference in score_receipt["scores"].items():
        stages[f"seed-{seed}"], _ = find_stage(runs, "prospective-score", reference)
    for name, source in stages.items():
        copytree(source, destination / name)
    copy2(journal, destination / "qualification.sqlite")


def publish(runs, frozen, journal, output):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    source = subprocess.check_output(["git", "archive", "--format=zip", revision])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid4().hex}.tmp")
    try:
        with TemporaryDirectory(prefix="replication-pack-", dir=output.parent) as directory:
            root = Path(directory)
            stage_inputs(runs, frozen, journal, root)
            proof = recount(root, Path(CONFIG))
            save_json(root / "verification.json", proof)
            with ZipFile(BytesIO(source)) as tracked, ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=3) as bundle:
                for name in tracked.namelist():
                    if not name.endswith("/"):
                        bundle.writestr(name, tracked.read(name))
                for path in sorted(root.rglob("*")):
                    if path.is_file():
                        bundle.writestr(PREFIX + path.relative_to(root).as_posix(), path.read_bytes())
                bundle.writestr("PACKAGE.md", "# Fresh GZD-8 replication\n\n"
                                "Start with the [replication report](GZD8_REPLICATION_REPORT.md). "
                                "The [evidence index](evidence/index.json) lists verified members and their SHA-256 digests.\n")
                hashes = member_digests(bundle)
                index = {"archive_revision": revision, "members_sha256": hashes, "claims": [{
                    "claim": "Frozen GZD-8 replication and locked MSP decision",
                    "study_id": proof["study_id"], "configuration_sha256": proof["config_fingerprint"],
                    "members": [PREFIX + name for name in (
                        "plan/pool_plan.json", "cohort/external_protocol.json", "prospective/prospective_utility.json",
                        "policy/prospective_policy.json", "verification.json",
                    )],
                }]}
                bundle.writestr(INDEX, json.dumps(index, indent=2, sort_keys=True) + "\n")
            with ZipFile(temporary) as bundle:
                verify_members(bundle)
            temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    output.with_suffix(output.suffix + ".sha256").write_text(
        f"{sha256_file(output)}  {output.name}\n", encoding="ascii",
    )
    print(f"Published {len(hashes)} members from {revision[:7]}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "frozen", "journal", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    publish(args.runs, args.frozen, args.journal, args.output)


if __name__ == "__main__":
    main()
