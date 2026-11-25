"""Apply the Galaxy10 C-campaign size, crop and CCD-edge rules to DR8 previews."""

import numpy as np
from PIL import Image
from scipy.ndimage import correlate, correlate1d
from skimage.filters import threshold_otsu

from pilot_volunteer_cutouts import decode_preview


IMAGE_RULES = {
    "layer": "dr8", "pixel_scale": 0.262, "bands": "grz", "source_size": 512, "model_size": 256,
    "smoothing_sigma": 10, "historical_minimum_size_exclusive": 3000, "resize_size_threshold_exclusive": 17500,
    "vertical_sobel_threshold": 2.2, "maximum_sobel_channels_exclusive": 3,
    "eligibility": "nonuniform model input with fewer than 3 strong vertical Sobel channels",
}
OFFSETS = np.arange(-19, 21)
GAUSSIAN = np.exp(-0.5 * (OFFSETS / IMAGE_RULES["smoothing_sigma"])**2).astype(np.float32)
GAUSSIAN /= GAUSSIAN.sum()
VERTICAL = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)[:, :, None]


def image_size(rgb):
    # The authors apply the same spatial filter to each channel and sum the channels.
    summed = (rgb.astype(np.float32) / 255).sum(axis=2)
    smoothed = correlate1d(correlate1d(summed, GAUSSIAN, axis=0), GAUSSIAN, axis=1)[20:-19, 20:-19]
    bins = smoothed.astype(np.int32)
    if bins.max() == bins.min():
        return 0
    return int(np.count_nonzero(bins > threshold_otsu(bins)))


def qualifying_pixels(raw):
    rgb = decode_preview(raw)
    size = image_size(rgb)
    large = size > IMAGE_RULES["resize_size_threshold_exclusive"]
    native = rgb if large else rgb[128:384, 128:384]
    gradient = correlate(rgb.astype(np.float32) / 255, VERTICAL, mode="mirror")
    edges = gradient if large else gradient[128:384, 128:384]
    count = int(np.count_nonzero(edges > IMAGE_RULES["vertical_sobel_threshold"]))
    result = {"image_size_pixels": size, "historical_size_pass": size > IMAGE_RULES["historical_minimum_size_exclusive"],
              "strong_vertical_sobel_channels": count,
              "transform": "bicubic_resize" if large else "center_crop"}
    if count >= IMAGE_RULES["maximum_sobel_channels_exclusive"]:
        return None, result | {"reason": "strong_ccd_edges"}
    pixels = np.asarray(Image.fromarray(native).resize((256, 256), Image.Resampling.BICUBIC)) if large else native
    if pixels.min() == pixels.max():
        return None, result | {"reason": "uniform_model_input"}
    return np.ascontiguousarray(pixels), result
