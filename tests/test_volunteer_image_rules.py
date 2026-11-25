from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


def jpeg(pixels):
    stream = BytesIO()
    Image.fromarray(pixels).save(stream, format="JPEG", quality=100)
    return stream.getvalue()


def test_small_nonuniform_cutout_is_kept_and_historical_shortfall_is_recorded(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from volunteer_image_rules import qualifying_pixels

    source = np.full((512, 512, 3), 20, dtype=np.uint8)
    source[249:263, 249:263] = 117
    pixels, meta = qualifying_pixels(jpeg(source))
    assert pixels.shape == (256, 256, 3) and pixels.dtype == np.uint8
    assert meta["transform"] == "center_crop"
    assert not meta["historical_size_pass"]


def test_uniform_input_and_strong_vertical_discontinuity_are_excluded(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from volunteer_image_rules import qualifying_pixels

    source = np.full((512, 512, 3), 20, dtype=np.uint8)
    assert qualifying_pixels(jpeg(source))[1]["reason"] == "uniform_model_input"
    source[256:] = 255
    pixels, meta = qualifying_pixels(jpeg(source))
    assert pixels is None and meta["reason"] == "strong_ccd_edges"
