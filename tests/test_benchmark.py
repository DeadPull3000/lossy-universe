from types import SimpleNamespace

from lossy_universe.artifacts import read_json
from lossy_universe.benchmark import benchmark
from lossy_universe.data import write_fixture


def test_accelerator_peak_is_scoped_to_measured_scoring_passes(tmp_path):
    class Accelerator:
        def __init__(self):
            self.resets = 0
            self.reads = 0

        def reset_peak_memory_stats(self, device):
            assert device == "xpu"
            self.resets += 1

        def max_memory_allocated(self, device):
            assert device == "xpu"
            self.reads += 1
            return self.resets * 1024

        def get_device_name(self, device):
            assert device == "xpu"
            return "Test accelerator"

    fixture = tmp_path / "fixture.h5"
    write_fixture(fixture)
    samples = [{"object_id": "a", "source_row": 1}, {"object_id": "b", "source_row": 2}]
    recipes = {"original": {"format": "original"}, "png": {"format": "PNG"}}
    config = SimpleNamespace(device="xpu", batch_size=2, size=32, benchmark_repeats=2, threads=1)
    accelerator = Accelerator()

    benchmark(fixture, samples, recipes, config, tmp_path, lambda images, measure: [0.] * len(images),
              lambda scores: scores, accelerator=accelerator)

    result = read_json(tmp_path / "benchmark.json")
    assert result["scoring_accelerator_name"] == "Test accelerator"
    assert accelerator.resets == accelerator.reads == 12
    assert "accelerator_peak_allocated_bytes" not in result["profiles"]["codec"]["png"]
    # Condition order reverses on the second measured pass.
    assert result["profiles"]["immediate"]["original"]["accelerator_peak_allocated_bytes_by_repeat"] == [1024, 4096]
    for profile in ("immediate", "stored", "batched"):
        for condition in recipes:
            run = result["profiles"][profile][condition]
            per_pass = run["accelerator_peak_allocated_bytes_by_repeat"]
            assert len(per_pass) == config.benchmark_repeats
            assert run["accelerator_peak_allocated_bytes"] == max(per_pass)
