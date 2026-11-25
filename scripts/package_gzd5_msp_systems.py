"""Package the GZD-5 MSP report and independent replay inputs from a signed run."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from verify_course_evidence import INDEX, member_digests, sha256_file, verify_members


SOURCE = (
    "MSP_SYSTEMS_REPORT.md",
    "configs/extensions/gzd5-msp-transport.yaml",
    "scripts/benchmark_gzd5_msp_transport.py",
    "scripts/benchmark_preview_transport.py",
    "scripts/trace_preview_transport.py",
    "scripts/verify_course_evidence.py",
    "scripts/verify_gzd5_msp_transport.py",
)
EVIDENCE = "evidence/msp-transport/"


def package(timing, proof, output, revision):
    result = json.loads(proof.read_text(encoding="utf-8"))
    manifest = timing.with_name("run_manifest.json")
    receipt = json.loads(manifest.read_text(encoding="utf-8"))
    if result["timing_sha256"] != sha256_file(timing) or result["timing_run_id"] != receipt["run_id"]:
        raise ValueError("The independent proof belongs to a different measurement")
    revision = subprocess.check_output(["git", "rev-parse", revision], text=True).strip()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid4().hex}.tmp")
    try:
        with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=3) as bundle:
            for member in SOURCE:
                contents = subprocess.check_output(["git", "show", f"{revision}:{member}"])
                source_hash = receipt["inputs"]["scripts"].get(Path(member).name)
                if source_hash and sha256(contents.replace(b"\r\n", b"\n")).hexdigest() != source_hash:
                    raise ValueError(f"Packaged {member} differs from the benchmark source")
                bundle.writestr(member, contents)
            files = {EVIDENCE + name: path for name, path in (
                ("msp_transport.json", timing), ("run_manifest.json", manifest), ("verification.json", proof),
            )}
            for member, path in files.items():
                bundle.writestr(member, path.read_bytes())
            hashes = member_digests(bundle)
            index = {"archive_revision": revision, "source_archive_sha256": result["source_archive_sha256"],
                     "members_sha256": hashes, "claims": [{
                         "claim": "Matched GZD-5 MSP delivery on the locked loopback workload",
                         "study_id": result["study_id"], "run_id": result["timing_run_id"],
                         "configuration_sha256": result["config_fingerprint"], "members": list(files),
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
    print(f"Published {len(hashes)} indexed members in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("timing", "proof", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", default="HEAD")
    args = parser.parse_args()
    package(args.timing, args.proof, args.output, args.revision)


if __name__ == "__main__":
    main()
