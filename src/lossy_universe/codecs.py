from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, JpegImagePlugin
from skimage.metrics import structural_similarity

from .artifacts import save_json, write_table
from .data import CLASS_NAMES, FAMILIAR, PixelStore


def encode(rgb, recipe):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected native HWC uint8 RGB pixels")
    if recipe["format"] == "original":
        return rgb.tobytes(order="C")
    buffer = BytesIO()
    args = {"compress_level": 6} if recipe["format"] == "PNG" else {
        "quality": recipe["quality"], "subsampling": 0, "optimize": False, "progressive": False,
    }
    Image.fromarray(rgb).save(buffer, format=recipe["format"], **args)
    return buffer.getvalue()


def decode(payload, recipe, size):
    if recipe["format"] == "original":
        return np.frombuffer(payload, dtype=np.uint8).reshape(size, size, 3)
    with Image.open(BytesIO(payload)) as image:
        if image.format != recipe["format"] or image.size != (size, size):
            raise ValueError("Invalid codec output format or dimensions")
        if image.format == "JPEG" and JpegImagePlugin.get_sampling(image) != 0:
            raise ValueError("JPEG lost the required 4:4:4 sampling")
        return np.asarray(image.convert("RGB"))


def compare_pixels(original, decoded):
    if decoded.shape != original.shape or decoded.dtype != original.dtype:
        raise ValueError("Decoded pixels violate the shared representation")
    difference = original.astype(np.float64) - decoded
    mse = float(np.square(difference).mean())
    return {
        "mse": mse,
        "psnr_db": float(10 * np.log10(255**2 / mse)) if mse else None,
        "ssim": float(structural_similarity(
            original, decoded, channel_axis=-1, data_range=255, win_size=7,
            gaussian_weights=False, use_sample_covariance=True,
        )),
        "exact_match": mse == 0,
    }


def choose_recipes(medians, gap):
    first, *interior, last = medians
    if first[1] >= last[1]:
        raise ValueError("JPEG endpoint median bytes are out of order")
    middle_target = np.sqrt(first[1] * last[1])
    eligible = [pair for pair in interior if first[1] < pair[1] < last[1]]
    if not eligible:
        raise ValueError("No intermediate JPEG rate")
    middle = min(eligible, key=lambda pair: (abs(pair[1] - middle_target), pair[0]))
    if min((middle[1] - first[1]) / middle[1], (last[1] - middle[1]) / last[1]) < gap:
        raise ValueError("Adjacent selected median JPEG rates are too close")
    return {
        "original": {"format": "original"}, "png": {"format": "PNG"},
        "jpeg_strong": {"format": "JPEG", "quality": first[0]},
        "jpeg_medium": {"format": "JPEG", "quality": middle[0]},
        "jpeg_mild": {"format": "JPEG", "quality": last[0]},
    }


def pilot_codec(source, familiar, config, out):
    selected = []
    for label in FAMILIAR:
        rows = [row for row in familiar if row["role"] == "validation" and row["class_id"] == label]
        rows.sort(key=lambda row: row["object_id"])
        rng = np.random.default_rng(np.random.SeedSequence([config.pilot_seed, label]))
        selected.extend(rows[i] for i in rng.permutation(len(rows))[:16])
    if not selected:
        raise ValueError("Codec pilot requires familiar validation images")
    sweep = []
    size = config.size
    sheet = Image.new("RGB", (4 * 176, 2 * 171), "#131820")
    draw = ImageDraw.Draw(sheet)
    displayed = set()
    with PixelStore(source) as pixels:
        for row in selected:
            rgb = pixels.read_rgb(row["source_row"])
            png_recipe = {"format": "PNG"}
            if not np.array_equal(rgb, decode(encode(rgb, png_recipe), png_recipe, size)):
                raise ValueError("PNG pixel control failed during codec pilot")
            if row["class_id"] not in displayed:
                index = len(displayed)
                x, y = 176 * (index % 4), 171 * (index // 4)
                tile = Image.fromarray(rgb)
                tile.thumbnail((140, 140))
                sheet.paste(tile, (x + 4, y + 4))
                draw.text((x + 4, y + 143), CLASS_NAMES[row["class_id"]], fill="white")
                draw.text((x + 4, y + 156), row["object_id"][:12], fill="white")
                displayed.add(row["class_id"])
            for quality in config.quality_grid:
                recipe = {"format": "JPEG", "quality": quality}
                payload = encode(rgb, recipe)
                reconstructed = decode(payload, recipe, size)
                sweep.append({
                    "object_id": row["object_id"], "quality": quality, "bytes": len(payload),
                    "mse": float(np.square(rgb.astype(np.float64) - reconstructed).mean()),
                })
    medians = [(quality, float(np.median([row["bytes"] for row in sweep if row["quality"] == quality])))
               for quality in config.quality_grid]
    write_table(out / "jpeg_sweep.parquet", sweep, ("object_id", "quality"))
    sheet.save(out / "familiar_contact.png")
    save_json(out / "recipes.json", {
        "recipes": choose_recipes(medians, config.rate_gap), "median_bytes": medians,
        "validation_objects": [row["object_id"] for row in selected],
        "exact_png_count": len(selected),
    })


def encode_condition(source, union, condition, recipe, size, out):
    rows = []
    if condition != "original":
        (out / "payload").mkdir()
    with PixelStore(source) as pixels:
        for item in union:
            rgb = pixels.read_rgb(item["source_row"])
            payload = encode(rgb, recipe)
            decoded = decode(payload, recipe, size)
            quality = compare_pixels(rgb, decoded)
            if condition in {"original", "png"} and not quality["exact_match"]:
                raise ValueError(f"Lossless control failed for {item['object_id']}")
            relative = None
            if condition != "original":
                relative = f"payload/{item['object_id']}.{recipe['format'].lower()}"
                (out / relative).write_bytes(payload)
            rows.append({
                "object_id": item["object_id"], "sample_id": item["sample_id"], "condition": condition,
                "bytes": len(payload), "sha256": sha256(payload).hexdigest(), "payload": relative,
                "width": size, "height": size, "channels": 3, "status": "complete",
            } | quality)
    write_table(out / "encodings.parquet", rows, ("object_id",))


def load_encoded(row, directory, recipe, size, pixels, source_row):
    if row["payload"] is None:
        rgb = pixels.read_rgb(source_row)
        payload = rgb.tobytes(order="C")
    else:
        payload = (Path(directory) / row["payload"]).read_bytes()
        rgb = decode(payload, recipe, size)
    if sha256(payload).hexdigest() != row["sha256"] or len(payload) != row["bytes"]:
        raise ValueError(f"Payload changed for {row['object_id']}")
    return rgb
