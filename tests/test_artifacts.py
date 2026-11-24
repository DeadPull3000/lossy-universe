from pathlib import Path

import pytest

from lossy_universe.artifacts import Store, verify


@pytest.mark.parametrize("winerror", (5, 32, 33))
def test_stage_retries_transient_windows_file_locks(tmp_path, monkeypatch, winerror):
    rename = Path.rename
    attempts = 0

    def temporarily_locked(path, destination):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            error = PermissionError("simulated sharing conflict")
            error.winerror = winerror
            raise error
        return rename(path, destination)

    monkeypatch.setattr(Path, "rename", temporarily_locked)
    committed = Store(tmp_path, "synthetic").run(
        "publish", {}, lambda out: (out / "value").write_bytes(b"verified")
    )

    assert attempts == 2
    assert verify(committed)["status"] == "complete"
