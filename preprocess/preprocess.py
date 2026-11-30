import os

import cv2
import numpy as np

from darkChannelPrior import dcp
from enhancement import apply_CLAHE, apply_Gamma, auto_gamma, denoise, grey_world, redBoost
from utilities import load_image, resize_image, save_image

NIGHT_BRIGHTNESS_THRESHOLD = 60
LOW_LIGHT_BRIGHTNESS_THRESHOLD = 80
HAZE_MIN_BRIGHTNESS = 60
HAZE_MAX_CONTRAST = 45
HAZE_MAX_SATURATION = 100
WEAK_RED_RATIO = 0.85


class PreprocessedImage:
    def __init__(self, source_path, output_path, image):
        self.source_path = source_path
        self.output_path = output_path
        self.image = image


def analyze_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    saturation = float(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
    blue, green, red = np.mean(image, axis=(0, 1))
    other_channels_mean = (blue + green) / 2
    return {
        "brightness": brightness,
        "contrast": contrast,
        "saturation": saturation,
        "weak_red": red < WEAK_RED_RATIO * other_channels_mean,
    }


def classify_day_night(image):
    features = analyze_image(image)
    if features["brightness"] < NIGHT_BRIGHTNESS_THRESHOLD:
        return "Night"
    return "Day"


def enhance_image(image):
    features = analyze_image(image)
    enhanced = denoise(image, method="nlmeans")
    is_hazy = (
        features["brightness"] >= HAZE_MIN_BRIGHTNESS
        and features["contrast"] < HAZE_MAX_CONTRAST
        and features["saturation"] < HAZE_MAX_SATURATION
    )
    if is_hazy:
        enhanced, _, _ = dcp(enhanced)
    if features["brightness"] < LOW_LIGHT_BRIGHTNESS_THRESHOLD:
        enhanced = apply_Gamma(enhanced, auto_gamma(enhanced))
    if features["weak_red"]:
        enhanced = grey_world(enhanced)
    enhanced = apply_CLAHE(enhanced, clipLimit=1.5)
    enhanced = redBoost(enhanced)
    return enhanced


class PreprocessPipeline:
    def __init__(self,project_dir):
        self.project_dir = os.fspath(project_dir)

    def process(self, input_folder):
        preprocessed_dir = os.path.join(self.project_dir, "preprocessed")
        results = []
        for image_name in sorted(os.listdir(input_folder), key=str.lower):
            source_path = os.path.join(input_folder, image_name)
            if not os.path.isfile(source_path):
                continue

            image = resize_image(load_image(source_path))
            category = classify_day_night(image)
            enhanced = enhance_image(image)
            output_path = save_image(
                enhanced,
                outp=os.path.join(preprocessed_dir, category),
                out_name=os.path.splitext(image_name)[0] + "_preprocessed",
                out_format="png",
            )
            results.append(
                PreprocessedImage(
                    source_path=str(source_path),
                    output_path=output_path,
                    image=enhanced,
                )
            )
        return results
