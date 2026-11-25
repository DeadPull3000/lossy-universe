from pathlib import Path


def test_replication_excludes_prior_sky_matches_and_candidate_duplicates(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from plan_gzd8_replication import screen

    candidates = [
        {"catalog_id": "used-in-other-campaign", "ra": 207.0001, "dec": 0},
        {"catalog_id": "duplicate-a", "ra": 190, "dec": 0},
        {"catalog_id": "duplicate-b", "ra": 190.0001, "dec": 0},
        {"catalog_id": "unused", "ra": 201, "dec": 0},
    ]
    kept, excluded, pairs = screen(candidates, [{"ra": 207, "dec": 0}])
    assert kept == [candidates[-1]]
    assert excluded == ["duplicate-a", "duplicate-b", "used-in-other-campaign"]
    assert len(pairs) == 2
