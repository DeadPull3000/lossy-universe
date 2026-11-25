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


def test_independent_msp_verifier_rejects_wire_and_queue_mismatches(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from verify_gzd5_msp_transport import TIMED_FIELDS, verify_row

    ids, labels = ["a", "b"], {"a": 0, "b": 5}
    scores, sizes = {"a": 0.7, "b": 0.1}, {"a": 32, "b": 29}
    config = dict(review_budget=1, score_max_absolute_error=1e-6, link={"mbps": 100, "rtt_ms": 30})
    trace = dict(ids=ids, scores=[0.7, 0.1], encoding="png", request_started_ns=0, scores_ready_ns=10,
                 ranking_complete_ns=11, payload_bytes=61, request_bytes=67, response_framing_bytes=8,
                 request_to_last_byte_ns=1, decode_infer_score_ns=9)
    row = dict.fromkeys(TIMED_FIELDS, 1) | dict(
        whole_ns=32_000_000, condition="png", requests=1, queue_ids=["a"], image_bytes=[32, 29],
        image_payload_sha256=["p", "q"], wire_application_bytes=136, link_floor_ns=30_010_880,
        max_absolute_msp_error=0, **{key: trace[key] for key in (
            "payload_bytes", "request_bytes", "response_framing_bytes", "request_to_last_byte_ns",
            "decode_infer_score_ns",
        )}, requests_trace=[trace])
    args = (config, ids, labels, scores, sizes, ["p", "q"], ["a"], 1)
    verify_row(row, *args)
    with pytest.raises(ValueError, match="byte accounting"):
        verify_row(row | {"wire_application_bytes": 135}, *args)
    with pytest.raises(ValueError, match="Timed queue"):
        verify_row(row | {"queue_ids": ["b"]}, *args)
