from pathlib import Path

import pytest


class PartialPeer:
    def __init__(self, payload):
        self.payload = bytearray(payload)

    def recv_into(self, target):
        count = min(len(target), len(self.payload), 3)
        target[:count] = self.payload[:count]
        del self.payload[:count]
        return count


def test_request_preserves_order_across_partial_socket_reads(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from benchmark_preview_transport import read_request, request_message

    first, second = b"a" * 32, b"b" * 32
    message = request_message("jpeg_medium", [second, first])
    assert len(message) == 67
    assert read_request(PartialPeer(message), {first: 3, second: 9}) == ("jpeg_medium", [9, 3])
    with pytest.raises(EOFError):
        read_request(PartialPeer(message[:-1]), {first: 3, second: 9})
    with pytest.raises(ValueError, match="repeated"):
        read_request(PartialPeer(message[:3] + first + first), {first: 3, second: 9})


def test_wire_pacing_tracks_cumulative_application_bytes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_preview_transport as transport

    now, sent = [0], []

    def advance(seconds):
        now[0] += round(seconds * 1e9)

    class Recorder:
        def sendall(self, data):
            sent.append((now[0], bytes(data)))

    monkeypatch.setattr(transport, "CHUNK", 4)
    monkeypatch.setattr(transport, "perf_counter_ns", lambda: now[0])
    monkeypatch.setattr(transport, "sleep", advance)
    transport.send_paced(Recorder(), b"0123456789", mbps=2)
    assert sent == [(16000, b"0123"), (32000, b"4567"), (40000, b"89")]


def test_streaming_preserves_group_order_and_only_looks_one_ahead(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from benchmark_streamed_preview import one_ahead

    submitted = []

    class Completed:
        def __init__(self, value):
            self.value = value

        def result(self):
            return self.value

    class Executor:
        def submit(self, work, group):
            submitted.append(group)
            return Completed(work(group))

    stream = one_ahead(Executor(), [4, 8, 12], lambda group: group + 1)
    assert not submitted
    assert next(stream) == 5 and submitted == [4, 8]
    assert next(stream) == 9 and submitted == [4, 8, 12]
    assert list(stream) == [13] and submitted == [4, 8, 12]


def test_trace_rejects_a_shortlist_detached_from_online_scores(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from trace_preview_transport import replay_trace

    first = {"encoding": "jpeg_medium", "ids": ["c", "a", "b"], "scores": [0.5, 1.0, 1.0],
             "request_started_ns": 1, "scores_ready_ns": 5, "ranking_complete_ns": 7,
             "payload_bytes": 12, "response_framing_bytes": 3, "request_bytes": 4}
    second = {"encoding": "png", "ids": ["a", "b"], "scores": [0.1, 0.2],
              "request_started_ns": 8, "scores_ready_ns": 10, "ranking_complete_ns": 12,
              "payload_bytes": 20, "response_framing_bytes": 2, "request_bytes": 3}
    result = {"requests_trace": [first, second], "requests": 2, "whole_ns": 13, "queue_ids": ["b"],
              "payload_bytes": 32, "response_framing_bytes": 5, "request_bytes": 7}
    replay_trace(result, ["c", "a", "b"], "jpeg_medium", 2, 1)
    second["ids"] = ["b", "c"]
    with pytest.raises(ValueError, match="online PNG shortlist"):
        replay_trace(result, ["c", "a", "b"], "jpeg_medium", 2, 1)
