from darkChannelPrior import dcp
from enhancement import (
    apply_CLAHE,
    apply_Gamma,
    auto_gamma,
    denoise,
    sharpen,
)


def baseline(image):
    return image.copy()


def low_light(image):
    enhanced = apply_Gamma(image, auto_gamma(image))
    return apply_CLAHE(enhanced, clipLimit=1.5)


def dehaze(image):
    enhanced, _, _ = dcp(image)
    return enhanced


def denoised(image):
    return denoise(image, method="bilateral")


def contrast_enhanced(image):
    return apply_CLAHE(image, clipLimit=1.5)


def sharpened(image):
    return sharpen(image, strength=0.5)


PIPELINES = {
    "baseline": baseline,
    "low_light": low_light,
    "dehaze": dehaze,
    "denoised": denoised,
    "contrast": contrast_enhanced,
    "sharpened": sharpened,
}
