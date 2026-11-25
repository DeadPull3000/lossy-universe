"""Verify the course archive against its published digest and member index."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from zipfile import ZipFile


INDEX = "evidence/index.json"


def sha256_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def member_digests(bundle):
    hashes = {}
    for entry in bundle.infolist():
        if entry.is_dir() or entry.filename == INDEX:
            continue
        if entry.filename in hashes:
            raise ValueError(f"Duplicate archive member {entry.filename}")
        with bundle.open(entry) as stream:
            hashes[entry.filename] = file_digest(stream, "sha256").hexdigest()
    return hashes


def verify_members(bundle):
    if bundle.namelist().count(INDEX) != 1:
        raise ValueError("Expected exactly one course evidence index")
    index = json.loads(bundle.read(INDEX))
    if index["members_sha256"] != member_digests(bundle):
        raise ValueError("Archive members differ from the evidence index")
    for claim in index["claims"]:
        if any(name not in index["members_sha256"] for name in claim["members"]):
            raise ValueError(f"Missing evidence for {claim['claim']}")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--digest-file", type=Path, help="Defaults to the .zip.sha256 sidecar")
    args = parser.parse_args()
    sidecar = args.digest_file or args.archive.with_suffix(args.archive.suffix + ".sha256")
    expected, name = sidecar.read_text(encoding="ascii").strip().split(maxsplit=1)
    if name != args.archive.name or sha256_file(args.archive) != expected:
        raise ValueError("Course archive does not match its published SHA-256")
    with ZipFile(args.archive) as bundle:
        index = verify_members(bundle)
    print(f"{expected} {name}")
    print(f"{len(index['members_sha256'])} indexed members at source revision {index['archive_revision']}")


if __name__ == "__main__":
    main()
