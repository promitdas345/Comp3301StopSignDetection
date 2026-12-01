import os

import cv2
import numpy as np
from darkChannelPrior import dcp
#inp: bgr 
#outp: bgr clahe applied img
def apply_CLAHE(image, clipLimit=0.5, tile=8):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=(tile,tile))
    claheMerge = cv2.merge((clahe.apply(l), a,b))     
    return cv2.cvtColor(claheMerge, cv2.COLOR_LAB2BGR)
    
def apply_Gamma(image, gamma):
    lut = np.clip(255.0 * (np.arange(256, dtype=np.float32) / 255.0) ** gamma,0,255).astype(np.uint8)
    return cv2.LUT(image,lut)

def auto_gamma(image, target=0.5, low=0.1, high=10.0):
    mean_luminance = float(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).mean(dtype=np.float64) / 255.0)
    mean_luminance = float(np.clip(mean_luminance, 1 / 255, 254 / 255))
    gamma = np.log(target) / np.log(mean_luminance)
    return float(np.clip(gamma, low, high))

def denoise(image, method="median"):
    if method == "median":
        return cv2.medianBlur(image,3)
    if method == "bilateral":
        return cv2.bilateralFilter(image, d=7,sigmaColor=40,sigmaSpace=7)
    if method == "nlmeans":
        return cv2.fastNlMeansDenoisingColored(image,None,10,10,7,19) 
    if method is None:
        return image
    raise ValueError(f"Unsupported denoising method: {method}")

def sharpen(image, strength=1.0, sigma=1.0):
     blurred = cv2.GaussianBlur(image, (3, 3), sigma)
     return cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)


def test():
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    read = os.path.join(project_dir, "converted", "image_converted_138_0.png")
    image = cv2.imread(read)
    if image is None:
        raise FileNotFoundError(f"Could not read test image: {read}")
    g = apply_Gamma(image, auto_gamma(image))
    r = denoise(g,"bilateral")
    x = sharpen(r)
    z,_,__ = dcp(x,sourcePatch=10, topPercent=0.1,omega = 0.85, refinedPatch=40, eps=0.001, t=0.15, exSaturated=False)
    cv2.imshow("1",image)
    # cv2.imshow("image",g)
    cv2.imshow("dcp",z)
    cv2.imshow("g+r",r)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test()
