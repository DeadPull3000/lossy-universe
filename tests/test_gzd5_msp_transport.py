from pathlib import Path

import pytest


def test_msp_transport_requires_balanced_pairs_and_locked_gain(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from benchmark_gzd5_msp_transport import STAGE_FIELDS, pass_order, summarize

    config = dict(seeds=[17, 43, 101], measured_pairs_per_seed=4, conditions=["png", "jpeg_mild"],
                  practical_advantage_ns=500, minimum_faster_jpeg_pairs=9)
    rows = []
    for i, seed in enumerate(config["seeds"]):
        for pair in range(1, 5):
            for order, condition in enumerate(pass_order(i, pair), 1):
                rows.append(dict.fromkeys(STAGE_FIELDS, 0) |
                            dict(seed=seed, pair=pair, order=order, condition=condition,
                                 whole_ns=1500 if condition == "png" else 900))
    result = summarize(rows, config)
    assert result["practical_advantage"] and result["faster_jpeg_pairs"] == 12 and result["median_gain_ns"] == 600
    assert not summarize(rows, config | {"practical_advantage_ns": 601})["practical_advantage"]
    with pytest.raises(ValueError, match="Incomplete measured pairs"):
        summarize(rows[:-1], config)
    rows[0]["order"] = rows[1]["order"]
    with pytest.raises(ValueError, match="policy order"):
        summarize(rows, config)
