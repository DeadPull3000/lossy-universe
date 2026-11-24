from datetime import datetime, timezone
from hashlib import file_digest, sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import sys
from time import sleep
from uuid import uuid4

from PIL import features


def digest(path, algorithm="sha256"):
    with Path(path).open("rb") as stream:
        return file_digest(stream, algorithm).hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return sha256(_json(value).encode("utf-8")).hexdigest()


def save_json(path, value):
    Path(path).write_text(_json(value) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_table(path, rows, keys):
    import pyarrow as pa
    import pyarrow.parquet as pq

    unique_keys(rows, keys)
    if not rows:
        raise ValueError(f"Empty table {path}")
    pq.write_table(pa.Table.from_pylist(rows), path)


def read_table(path, keys):
    import pyarrow.parquet as pq

    rows = pq.read_table(path).to_pylist()
    unique_keys(rows, keys)
    return rows


def unique_keys(rows, keys):
    values = set()
    for row in rows:
        key = tuple(row[name] for name in keys)
        if any(value is None for value in key) or key in values:
            raise ValueError(f"Null or duplicate key {key} in {keys}")
        values.add(key)
    return values


def environment():
    versions = {}
    for name in ("numpy", "h5py", "Pillow", "torch", "PyYAML", "scipy", "scikit-image", "scikit-learn", "pyarrow", "matplotlib"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return {
        "python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
        "packages": versions, "jpeg": features.version_codec("jpg"), "zlib": features.version_codec("zlib"),
    }


def source_digest():
    root = Path(__file__).parent
    return fingerprint({path.relative_to(root).as_posix(): digest(path) for path in sorted(root.rglob("*.py"))})


def _now():
    return datetime.now(timezone.utc).isoformat()


def _files(directory):
    return {
        path.relative_to(directory).as_posix(): digest(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path != directory / "run_manifest.json"
    }


def verify(directory):
    directory = Path(directory)
    receipt = read_json(directory / "run_manifest.json")
    if receipt["status"] != "complete" or receipt["outputs"] != _files(directory):
        raise ValueError(f"Incomplete or modified stage {directory}")
    return receipt


def publish_directory(staging, final, run_id):
    for retry_delay in (0.1, 0.2, 0.4, 0.8, 1.6, None):
        try:
            staging.rename(final)
            return
        except OSError as error:
            if final.is_dir() and verify(final)["run_id"] == run_id:
                return
            if retry_delay is None or getattr(error, "winerror", None) not in {5, 32, 33}:
                raise
            sleep(retry_delay)


class StagePaused(Exception):
    def __init__(self, progress):
        super().__init__("Requested epoch boundary reached")
        self.progress = progress
        self.receipt = None


class Store:
    def __init__(self, root, provenance):
        self.root = Path(root).resolve()
        self.provenance = provenance
        self.code = source_digest()
        self.env = environment()

    def run(self, stage, inputs, build):
        """Commit one immutable directory. A retry may use a verified prior commit."""
        identity = {
            "schema_version": 1, "stage": stage, "provenance": self.provenance,
            "inputs": inputs, "source_sha256": self.code, "environment": self.env,
        }
        run_id = fingerprint(identity)
        parent = self.root / stage
        parent.mkdir(parents=True, exist_ok=True)
        final = parent / run_id
        if final.exists():
            receipt = verify(final)
            if receipt["run_id"] != run_id:
                raise ValueError(f"Wrong receipt next to {final}")
            return final
        attempt = uuid4().hex
        staging = parent / f".{run_id}.{attempt}.partial"
        staging.mkdir()
        started = _now()
        try:
            build(staging)
            outputs = _files(staging)
            if not outputs:
                raise ValueError(f"Stage {stage} produced no outputs")
            save_json(staging / "run_manifest.json", identity | {
                "run_id": run_id, "status": "complete", "outputs": outputs,
                "started": started, "ended": _now(),
            })
            publish_directory(staging, final, run_id)
        except StagePaused as pause:
            pause.receipt = parent / f"{run_id}.{attempt}.paused.json"
            save_json(pause.receipt, identity | {
                "run_id": run_id, "status": "paused", "progress": pause.progress,
                "started": started, "ended": _now(),
            })
            raise
        except BaseException as error:
            save_json(parent / f"{run_id}.{attempt}.failed.json", identity | {
                "run_id": run_id, "status": "failed", "error": str(error),
                "started": started, "ended": _now(),
            })
            raise
        return final
