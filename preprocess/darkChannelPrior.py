import cv2
import numpy as np



def box(image, radius):
    kernel = 2 * radius + 1
    return cv2.boxFilter(image,ddepth=-1,ksize=(kernel,kernel), borderType= cv2.BORDER_DEFAULT)

def guidedFilter(guide,source,radius,eps):
    guide = guide.astype(np.float32)
    source = source.astype(np.float32)

    mean_g = box(guide, radius)
    mean_p = box(source,radius)
    mean_gp = box(guide * source, radius)
    corr_g = box(guide * guide, radius)

    var_g = np.maximum(corr_g - mean_g * mean_g, 0.0)
    cov_gp = mean_gp - mean_g * mean_p

    a = cov_gp / (var_g + eps)
    b = mean_p - a * mean_g

    mean_a = box(a, radius)
    mean_b = box(b, radius)

    return mean_a * guide + mean_b

def calcDarkChannel(imgNorm, radius):
    channel_min = np.min(imgNorm, axis=2)
    ksize = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(ksize,ksize))
    return cv2.erode(channel_min,kernel, borderType=cv2.BORDER_DEFAULT)

def ambientLightEst(bgrImage, bgrNorm, darkChannel,percent=0.1,excludeSaturatoed=False):
    h,w = darkChannel.shape
    pixels = h*w
    num_top = min(pixels, max(1,int(np.floor((percent/100.0)* pixels))))

    flat_dark = darkChannel.ravel()
    flat_norm = bgrNorm.reshape(-1,3)
    flat_int8 = bgrImage.reshape(-1,3)

    topIndex = np.argpartition(flat_dark,-num_top,)[-num_top:]
    topIndex = topIndex[np.argsort(-flat_dark[topIndex])]

    if excludeSaturatoed:
        non_sat_mask = np.all(flat_int8[topIndex] < 255, axis=1)
        selected = flat_norm[topIndex[non_sat_mask]]
        if len(selected) > 0:
            return np.maximum(np.mean(selected, axis=0), 1e-6)

    return np.maximum(np.mean(flat_norm[topIndex], axis=0), 1e-6)

def roughTransmissionEst(bgrNorm, ambient, radius, omega):
    ksize= 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize,ksize))

    a = bgrNorm / ambient.reshape(1,1,3)

    minChannel = np.min(a,axis=2)
    minPatch = cv2.erode(minChannel, kernel, borderType=cv2.BORDER_DEFAULT)
    return np.clip(1.0 - omega * minPatch, 0.0,1.0)

def recoverRadiance(bgrNorm, ambient,transmission,t=0.1):
    t_clamped = np.maximum(transmission, t)[:,:,np.newaxis]
    a_reshaped = ambient.reshape(1,1,3)
    radiance = ((bgrNorm - a_reshaped) / t_clamped) + a_reshaped
    return np.clip(radiance, 0.0, 1.0)

def dcp(image, sourcePatch=5, topPercent=0.1,omega = 0.85, refinedPatch=40, eps=0.001, t=0.15, exSaturated=False):

    image8 = image.astype(np.uint8)
    imageNorm = image8.astype(np.float32)/255.0

    darkChannel = calcDarkChannel(imageNorm, sourcePatch)

    ambient = ambientLightEst(image8, imageNorm, darkChannel,topPercent,exSaturated)

    transmission = roughTransmissionEst(imageNorm, ambient, sourcePatch,omega)

    guided = cv2.cvtColor(imageNorm, cv2.COLOR_BGR2GRAY)
    t_refined =  guidedFilter(guide=guided, source=transmission,radius=refinedPatch, eps=eps)
    t_refined=  np.clip(t_refined, 0.0,1.0)

    radiance = recoverRadiance(imageNorm, ambient=ambient,transmission=t_refined, t=t )

    dehaze = np.round(radiance * 255.0).astype(np.uint8)
    return dehaze, t_refined, darkChannel



def test():
    image = cv2.imread("A:/Projects/CS Stuff/3301/Project/Comp3301StopSignDetection/images/DSC07509.jpg")
    dehazed, refined, darkChannel = dcp(image)
    # dehazed, refined, darkChannel = dcp(dehazed)

    cv2.imshow("hazed", image)
    cv2.imshow("dehazed", dehazed)
    print("Dehazed", dehazed.shape)
    print("Original Shape: ",image.shape)
    cv2.imshow("refined transmission: ", refined)
    cv2.imshow("darkChannel: ", darkChannel)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test()