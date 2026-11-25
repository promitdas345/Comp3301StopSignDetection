"""Compare traditional low-light enhancement methods on full colour images.

OpenCV loads BGR images. Baseline enhancement operates on the Lab L channel.
Optional red enhancement uses HSV masking and floating-point alpha blending.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def validate(config):
    for gamma in [*config["gammas"], config["combined_gamma"]]:
        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("Gamma values must be finite and positive.")
    if config["gaussian_kernel"] < 1 or config["gaussian_kernel"] % 2 != 1:
        raise ValueError("gaussian_kernel must be a positive odd integer.")
    if len(config["clahe_tile_grid"]) != 2 or any(
        not isinstance(v, int) or v < 1 for v in config["clahe_tile_grid"]
    ):
        raise ValueError("clahe_tile_grid must contain two positive integers.")
    for key in ["clahe_clip_limit", "gaussian_sigma", "sharpen_sigma"]:
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be finite and positive.")
    if not np.isfinite(config["sharpen_amount"]) or config["sharpen_amount"] < 0:
        raise ValueError("sharpen_amount must be finite and nonnegative.")
    if config["preview_width"] < 160:
        raise ValueError("preview_width must be at least 160.")


def read_image(path):
    # Pillow applies phone EXIF orientation before conversion. No resizing of outputs.
    with Image.open(path) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def write_image(path, bgr):
    # imencode/tofile also supports Windows paths containing non-ASCII characters.
    success, encoded = cv2.imencode(".png", bgr)
    if not success:
        raise ValueError(f"Cannot encode image: {path}")
    encoded.tofile(str(path))


def gamma_correct(lightness, gamma):
    lut = np.rint(255 * (np.arange(256, dtype=np.float32) / 255) ** gamma)
    return cv2.LUT(lightness, lut.astype(np.uint8))


def sharpen(lightness, sigma, amount):
    source = lightness.astype(np.float32)
    blurred = cv2.GaussianBlur(source, (0, 0), sigma,
                               borderType=cv2.BORDER_REFLECT_101)
    return np.rint(np.clip(source + amount * (source - blurred), 0, 255)).astype(np.uint8)


RED_DEFAULTS = {"hue_width": 10, "min_saturation": 60, "min_value": 20,
                "saturation_gain": 1.15, "value_gain": 1.25,
                "strength": 0.6, "feather_sigma": 1.0}


def red_settings(config):
    settings = {**RED_DEFAULTS, **config.get("red_boost", {})}
    for key, maximum in [("hue_width", 89), ("min_saturation", 255), ("min_value", 255)]:
        value = settings[key]
        if not isinstance(value, int) or not 0 <= value <= maximum:
            raise ValueError(f"red_boost.{key} must be an integer from 0 to {maximum}.")
    for key in ["saturation_gain", "value_gain", "strength", "feather_sigma"]:
        if not np.isfinite(settings[key]) or settings[key] < 0:
            raise ValueError(f"red_boost.{key} must be finite and nonnegative.")
    if settings["strength"] > 1:
        raise ValueError("red_boost.strength must be between 0 and 1.")
    return settings


def boost_red(bgr, settings, sign_roi=None):
    """Return enhanced BGR and effective 0..255 blend mask (not image alpha).

    Masking uses this input's HSV values. Blur feathers inward only, so pixels
    failing the red threshold and pixels outside sign_roi remain exactly intact.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    width = settings["hue_width"]
    red = ((h <= width) | (h >= 180 - width))
    red &= (s >= settings["min_saturation"]) & (v >= settings["min_value"])
    if sign_roi is not None:
        x, y, w, height = sign_roi
        if min(x, y) < 0 or min(w, height) <= 0 or x+w > bgr.shape[1] or y+height > bgr.shape[0]:
            raise ValueError("sign_roi is outside image bounds.")
        region = np.zeros(red.shape, dtype=bool)
        region[y:y+height, x:x+w] = True
        red &= region
    weight = red.astype(np.float32)
    if settings["feather_sigma"] > 0:
        weight = cv2.GaussianBlur(weight, (0, 0), settings["feather_sigma"],
                                  borderType=cv2.BORDER_REFLECT_101)
        weight *= red  # Protect white lettering and unrelated pixels.
    weight *= settings["strength"]
    if not np.any(weight):
        return bgr.copy(), np.zeros(red.shape, dtype=np.uint8)
    modified = hsv.copy()
    modified[:, :, 1] = np.rint(np.clip(s.astype(np.float32) * settings["saturation_gain"], 0, 255)).astype(np.uint8)
    modified[:, :, 2] = np.rint(np.clip(v.astype(np.float32) * settings["value_gain"], 0, 255)).astype(np.uint8)
    enhanced = cv2.cvtColor(modified, cv2.COLOR_HSV2BGR)
    alpha = weight[:, :, None]
    result = np.rint((1-alpha)*bgr.astype(np.float32) + alpha*enhanced.astype(np.float32)).astype(np.uint8)
    # Preserve exact input at zero weight, including HSV round-trip rounding.
    return result, np.rint(weight*255).astype(np.uint8)


def variants(bgr, config, red_boost=False, sign_roi=None):
    """Yield (name, image, processing_ms), excluding decoding and output I/O."""
    yield "original", bgr.copy(), 0.0
    if red_boost:
        started = time.perf_counter()
        red_result, _ = boost_red(bgr, red_settings(config), sign_roi)
        yield "red_boost", red_result, (time.perf_counter() - started) * 1000
    gammas = list(dict.fromkeys([*config["gammas"], config["combined_gamma"]]))
    operations = [(f"gamma_{g:g}", ("gamma", g)) for g in gammas]
    operations += [("clahe", ("clahe",)),
                   ("gaussian_clahe", ("smooth", "clahe")),
                   ("gamma_clahe", ("combined",)),
                   ("gaussian_gamma_clahe", ("smooth", "combined")),
                   ("gaussian_gamma_clahe_unsharp", ("smooth", "combined", "sharp"))]
    for name, operation in operations:
        started = time.perf_counter()
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        lightness, a, b = cv2.split(lab)
        if "smooth" in operation:
            k = config["gaussian_kernel"]
            lightness = cv2.GaussianBlur(lightness, (k, k), config["gaussian_sigma"],
                                       borderType=cv2.BORDER_REFLECT_101)
        if operation[0] == "gamma":
            lightness = gamma_correct(lightness, operation[1])
        if "combined" in operation:
            lightness = gamma_correct(lightness, config["combined_gamma"])
        if "clahe" in operation or "combined" in operation:
            clahe = cv2.createCLAHE(config["clahe_clip_limit"],
                                   tuple(config["clahe_tile_grid"]))
            lightness = clahe.apply(lightness)
        if "sharp" in operation:
            lightness = sharpen(lightness, config["sharpen_sigma"],
                                config["sharpen_amount"])
        output = cv2.cvtColor(cv2.merge((lightness, a, b)), cv2.COLOR_LAB2BGR)
        yield name, output, (time.perf_counter() - started) * 1000
        if red_boost and name == "gamma_clahe":
            # Include global enhancement time in the combined variant's timing.
            red_result, _ = boost_red(output, red_settings(config), sign_roi)
            yield "gamma_clahe_red_boost", red_result, (time.perf_counter() - started) * 1000


def measures(bgr):
    """Descriptive only: larger values do not automatically mean better quality."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    probabilities = hist[hist > 0] / gray.size
    return {
        "mean_gray": float(gray.mean()),
        "std_gray": float(gray.std()),
        "p05_gray": float(np.percentile(gray, 5)),
        "p95_gray": float(np.percentile(gray, 95)),
        "entropy_bits": float(-(probabilities * np.log2(probabilities)).sum()),
        "near_black_pct": float(100 * np.mean(gray <= 5)),
        "near_white_pct": float(100 * np.mean(gray >= 250)),
    }


def comparison(images, destination, width, roi=None):
    columns = 3
    tiles = []
    tile_height = int(width * 0.72)
    for name, bgr in images:
        if roi:
            x, y, w, h = roi
            bgr = bgr[y:y+h, x:x+w]
        rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        rgb.thumbnail((width - 16, tile_height - 44))
        tile = Image.new("RGB", (width, tile_height), "#141c28")
        draw = ImageDraw.Draw(tile)
        draw.text((10, 10), name.replace("_", " "), fill="white")
        tile.paste(rgb, ((width-rgb.width)//2, 38 + (tile_height-44-rgb.height)//2))
        tiles.append(tile)
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (width*columns, tile_height*rows), "#0d121c")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % columns)*width, (i//columns)*tile_height))
    sheet.save(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Image or folder (recursive)")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="Optional evaluation crop after EXIF orientation; single image only")
    parser.add_argument("--red-boost", action="store_true",
                        help="Add red-selective HSV enhancement variants and their blend masks")
    parser.add_argument("--sign-roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="Restrict red enhancement to a known sign box; single image only")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    validate(config)
    if args.red_boost:
        red_settings(config)
    if args.sign_roi and not args.red_boost:
        parser.error("--sign-roi requires --red-boost.")
    source, output = args.input.resolve(), args.output.resolve()
    if not source.exists():
        parser.error(f"Input does not exist: {source}")
    if source == output or (source.is_file() and output == source.parent):
        parser.error("Use a separate results directory.")
    if source.is_file():
        files = [source]
    else:
        files = sorted(p for p in source.rglob("*")
                       if p.is_file() and p.suffix.lower() in EXTENSIONS
                       and not p.is_relative_to(output))
    if not files:
        parser.error("No supported images found. Put photographs in the input folder.")
    if args.roi and len(files) != 1:
        parser.error("--roi requires exactly one input image.")
    if args.sign_roi and len(files) != 1:
        parser.error("--sign-roi requires exactly one input image.")
    output.mkdir(parents=True, exist_ok=True)
    records, review, manifest, cards = [], [], [], []
    for path in files:
        bgr = read_image(path)
        height, width = bgr.shape[:2]
        if args.roi:
            x, y, w, h = args.roi
            if min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height:
                parser.error(f"ROI outside oriented image bounds {width}x{height}.")
        if args.sign_roi:
            x, y, w, h = args.sign_roi
            if min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height:
                parser.error(f"Sign ROI outside oriented image bounds {width}x{height}.")
        key = path.stem + "_" + hashlib.sha256(str(path).encode()).hexdigest()[:8]
        destination = output / key
        destination.mkdir(exist_ok=True)
        images = []
        for name, result, elapsed in variants(bgr, config, args.red_boost, args.sign_roi):
            write_image(destination / f"{name}.png", result)
            images.append((name, result))
            row = {"source": str(path), "variant": name, "processing_ms": round(elapsed, 3),
                   "width": width, "height": height, "region": "full"}
            records.append({**row, **measures(result)})
            if args.roi:
                x, y, w, h = args.roi
                records.append({**row, "region": "roi", **measures(result[y:y+h, x:x+w])})
            review.append({"source": str(path), "variant": name,
                           "letters_readability_1_to_5": "", "border_visibility_1_to_5": "",
                           "red_color_preservation_1_to_5": "", "noise_severity_1_to_5": "",
                           "halo_severity_1_to_5": "", "notes": ""})
        if args.red_boost:
            for name, base in images:
                if name in ("original", "gamma_clahe"):
                    _, mask = boost_red(base, red_settings(config), args.sign_roi)
                    write_image(destination / f"{name}_red_blend_mask.png", mask)
        comparison(images, destination / "comparison.jpg", config["preview_width"])
        roi_link = ""
        if args.roi:
            comparison(images, destination / "roi_comparison.jpg", config["preview_width"], args.roi)
            roi_link = f'<p><a href="{key}/roi_comparison.jpg">Sign crop comparison</a></p>'
        cards.append(f'<section><h2>{html.escape(path.name)}</h2><a href="{key}/comparison.jpg">'
                     f'<img src="{key}/comparison.jpg" alt="Enhancement comparison"></a>{roi_link}</section>')
        manifest.append({"source": str(path), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "results_folder": key, "roi": args.roi, "sign_roi": args.sign_roi})
        print(f"Processed {path.name}: {len(images)} variants -> {destination}")
    for filename, rows in [("metrics.csv", records), ("review_template.csv", review)]:
        with (output / filename).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output / "run.json").write_text(json.dumps({"config": config, "images": manifest,
        "red_boost_enabled": args.red_boost,
        "effective_red_settings": red_settings(config) if args.red_boost else None,
        "opencv_version": cv2.__version__, "numpy_version": np.__version__,
        "note": "Timings are one-pass exploratory measurements; not a runtime benchmark."}, indent=2), encoding="utf-8")
    (output / "index.html").write_text('''<!doctype html><meta charset="utf-8">
<title>Stop sign enhancement comparisons</title><style>
body{font:16px system-ui;background:#101722;color:#edf2fa;max-width:1500px;margin:36px auto;padding:0 24px}
img{width:100%;height:auto}section{margin:32px 0}a{color:#90caff}p{max-width:900px;line-height:1.6}</style>
<h1>Low-light stop sign enhancement</h1><p>Compare readability, border visibility, colour, noise, and halos.
No method is automatically selected as best. Metrics describe intensity distributions, not detection accuracy.
Full-resolution PNGs are stored next to each comparison. Record observations in a copy of review_template.csv.</p>
''' + "\n".join(cards), encoding="utf-8")
    print(f"Open {output / 'index.html'}")


if __name__ == "__main__":
    main()
