import cv2
import numpy as np

#inp: bgr 
#outp: bgr clahe applied img
def apply_CLAHE(image, clipLimit=0.5, tile=8):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=(tile,tile))
    claheMerge = cv2.merge((clahe.apply(l), a,b))     
    return cv2.cvtColor(claheMerge, cv2.COLOR_LAB2BGR)
    
def apply_Gamma(image, gamma):
    lut = np.clip(255.0 * (np.arange(256)/255.0) ** gamma,0,255).astype(np.uint8)
    return cv2.LUT(image,lut)

def auto_gamma(image, target=0.45,low=0.4,high=1.0):
    l_mean = cv2.cvtColor(image,cv2.COLOR_BGR2LAB)[:,:,0].mean()/255.0
    l_mean = float(np.clip(l_mean, 1e-3, 0.999))
    return float(np.clip(np.log(target)/np.log(l_mean), low, high))

def denoise(image, method="median"):

    if method == "median":
        return cv2.medianBlur(image,3)
    if method == "bilateral":
        return cv2.bilateralFilter(image, d=7,sigmaColor=40,sigmaSpace=7)
    if method == "nlmeans":
        return cv2.fastNlMeansDenoisingColored(image,None,10,10,7,21) 
    if method == None:
        return image
    else: 
        print("enter either medain or bilateral")

def grey_world(image, epsilon=1e-6):
    image32 = image.astype(np.float32)/255.0
    means = np.mean(image, axis=(0,1))
    overall = np.mean(means)

    if overall < epsilon:
        return image
    gains = overall/np.maximum(means, epsilon)
    whiteBalanced = image32* gains.reshape(1,1,3)
    return np.clip(whiteBalanced*255.0,0.0,255.0).round().astype(np.uint8)

def redBoost(image, factor=1.25, minSat=50):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h,s,v = cv2.split(hsv)
    red = ((h<=10) | (h>=160)) & (s>= minSat)
    s = s.astype(np.float32)
    s[red] = np.clip(s[red] * factor, 0,255)
    return cv2.cvtColor(cv2.merge((h,s.astype(np.uint8),v)), cv2.COLOR_HSV2BGR)
