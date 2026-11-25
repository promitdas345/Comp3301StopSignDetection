"""Classical computer-vision preprocessing for stop-sign detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

Weather = Literal["auto", "clear", "rain", "fog", "snow", "low_light", "overcast"]


@dataclass(frozen=True)
class PreprocessConfig:
    """Parameters for the preprocessing pipeline."""

    max_side: int = 900
    gaussian_kernel: int = 3
    median_kernel: int = 3
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8
    gamma: float | None = None
    weather: Weather = "auto"
    white_balance: bool = True


@dataclass(frozen=True)
class PreprocessedImage:
    """Preprocessed image and metadata needed by downstream detection."""

    bgr: np.ndarray
    hsv: np.ndarray
    lab: np.ndarray
    ycrcb: np.ndarray
    scale: float
    original_size: tuple[int, int]
    weather: str

    def restore_box(self, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """Map an (x, y, width, height) box to original image coordinates."""
        if self.scale <= 0:
            raise ValueError("scale must be positive")
        x, y, width, height = box
        return tuple(
            max(0, int(round(value / self.scale)))
            for value in (x, y, width, height)
        )


def _validate_config(config: PreprocessConfig) -> None:
    if config.max_side <= 0:
        raise ValueError("max_side must be positive")
    if config.gaussian_kernel < 0 or config.median_kernel < 0:
        raise ValueError("filter kernels cannot be negative")
    for name, kernel in (
        ("gaussian_kernel", config.gaussian_kernel),
        ("median_kernel", config.median_kernel),
    ):
        if kernel and (kernel % 2 == 0):
            raise ValueError(f"{name} must be odd")
    if config.gamma is not None and config.gamma <= 0:
        raise ValueError("gamma must be positive")
    if config.weather not in {
        "auto", "clear", "rain", "fog", "snow", "low_light", "overcast"
    }:
        raise ValueError(f"unsupported weather: {config.weather}")


def _resize(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return image.copy(), scale
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


def _gray_world(image: np.ndarray) -> np.ndarray:
    means = image.reshape(-1, 3).mean(axis=0)
    target = float(means.mean())
    if np.any(means <= 0):
        return image
    balanced = image.astype(np.float32) * (target / means)
    return np.clip(balanced, 0, 255).astype(np.uint8)


def _estimate_weather(image: np.ndarray) -> str:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    brightness = float(np.mean(hsv[..., 2]))
    contrast = float(np.std(hsv[..., 2]))
    saturation = float(np.mean(hsv[..., 1]))
    if brightness < 65:
        return "low_light"
    if contrast < 28 and saturation < 75:
        return "fog"
    if saturation < 55:
        return "overcast"
    return "clear"


def _gamma_correct(image: np.ndarray, gamma: float) -> np.ndarray:
    lookup = np.array(
        [((index / 255.0) ** gamma) * 255 for index in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(image, lookup)


def _clahe_on_lightness(image: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=config.clahe_clip_limit,
        tileGridSize=(config.clahe_grid_size, config.clahe_grid_size),
    )
    lightness = clahe.apply(lightness)
    return cv2.cvtColor(cv2.merge((lightness, a_channel, b_channel)), cv2.COLOR_LAB2BGR)


def _fog_contrast_stretch(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness = lab[..., 0]
    low, high = np.percentile(lightness, (2, 98))
    if high <= low:
        return image
    lab[..., 0] = np.clip((lightness.astype(np.float32) - low) * 255 / (high - low), 0, 255)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def preprocess(image: np.ndarray, config: PreprocessConfig | None = None) -> PreprocessedImage:
    """Normalize one BGR image for classical stop-sign detection."""
    config = config or PreprocessConfig()
    _validate_config(config)
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a three-channel BGR numpy array")
    if image.dtype != np.uint8:
        raise ValueError("image must have dtype uint8")

    original_size = (image.shape[1], image.shape[0])
    output, scale = _resize(image, config.max_side)
    weather = _estimate_weather(output) if config.weather == "auto" else config.weather

    if config.white_balance:
        output = _gray_world(output)
    if config.gaussian_kernel:
        output = cv2.GaussianBlur(output, (config.gaussian_kernel,) * 2, 0)
    if weather in {"rain", "snow"} and config.median_kernel:
        output = cv2.medianBlur(output, config.median_kernel)
    if weather == "fog":
        output = _fog_contrast_stretch(output)
    if config.gamma is not None:
        output = _gamma_correct(output, config.gamma)
    elif weather == "low_light":
        output = _gamma_correct(output, 0.75)
    output = _clahe_on_lightness(output, config)

    hsv = cv2.cvtColor(output, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(output, cv2.COLOR_BGR2LAB)
    ycrcb = cv2.cvtColor(output, cv2.COLOR_BGR2YCrCb)
    return PreprocessedImage(output, hsv, lab, ycrcb, scale, original_size, weather)


def preprocess_file(
    input_path: str | Path,
    output_path: str | Path,
    config: PreprocessConfig | None = None,
) -> PreprocessedImage:
    """Read, preprocess, and write an image, raising clear I/O errors."""
    image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read image: {input_path}")
    result = preprocess(image, config)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), result.bgr):
        raise OSError(f"could not write image: {output_path}")
    return result
