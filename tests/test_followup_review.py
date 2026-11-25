from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_followup_review import design_hashes, nearest_budget, queue_membership


def test_identical_queues_and_boundary_ties():
    scores = {"b": 1.1, "a": 1.1, "c": 0.5}
    labels = {"a": 0, "b": 1, "c": 2}
    left, right, rows = queue_membership(scores, scores, labels, 1)
    assert left == right == ["a"]
    assert rows[0]["kept"] == rows[1]["kept"] == 1
    assert rows[2]["population"] == 1 and rows[2]["kept_ids"] == []


def test_equal_hits_with_different_withheld_members():
    original = {"a": 2, "b": 1, "c": 3}
    jpeg = {"a": 1, "b": 2, "c": 3}
    labels = {"a": 0, "b": 0, "c": 2}
    _, _, rows = queue_membership(original, jpeg, labels, 2)
    assert rows[0]["kept_ids"] == ["c"]
    assert rows[1]["original_hits"] == rows[1]["jpeg_hits"] == 1
    assert rows[1]["lost_ids"] == ["a"] and rows[1]["gained_ids"] == ["b"]


def test_missing_pair_or_nonfinite_score_fails():
    with pytest.raises(ValueError, match="Incomplete paired"):
        queue_membership({"a": 1.0}, {}, {"a": 0}, 1)
    with pytest.raises(ValueError, match="finite"):
        queue_membership({"a": 1.0}, {"a": float("nan")}, {"a": 0}, 1)


def test_nearest_budget_is_deterministic_at_match_and_halfway():
    assert nearest_budget(50, 2327, 400) == 9
    assert nearest_budget(50, 400, 2327) == 291
    assert nearest_budget(1, 2, 5) == 3


def test_config_hashes_survive_windows_line_endings(tmp_path):
    linux, windows = tmp_path / "linux.yaml", tmp_path / "windows.yaml"
    linux.write_bytes(b"review_budget: 50\nscorer: msp\n")
    windows.write_bytes(b"review_budget: 50\r\nscorer: msp\r\n")
    design = {"review_budget": 50, "scorer": "msp"}
    assert design_hashes(linux, design) == design_hashes(windows, design)
    with pytest.raises(ValueError, match="Archived configuration"):
        design_hashes(windows, design | {"review_budget": 40})
