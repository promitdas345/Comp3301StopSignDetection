import cv2
import numpy as np
import BatchConvert


def clahe(image):
        lab = cv2.cvtColor(image,cv2.COLOR_BGR2LAB)
        l,a,b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3, tileGridSize=(8,8))
        clahe_img = clahe.apply(l)
        merge = cv2.merge((clahe_img,a,b))
        bgr = cv2.cvtColor(merge, cv2.COLOR_LAB2BGR)
        return bgr
# 1. Load image in grayscale and apply light blur to reduce noise

img = cv2.imread('C:/Users/Coffee/Downloads/3301---cfd/Main/test_images/rboost.jpg')

img = cv2.resize(img, (1000,1000))
img = clahe(img)

height, width = img.shape[:2]
b,g,r = cv2.split(img)

M_b = np.float32([[1, 0, -5], [0, 1, 0]])

# Green: keep centered (or shift slightly)
M_g = np.float32([[1, 0, 0], [0, 1, 0]])

# Red: shift right by 15px
M_r = np.float32([[1, 0, 5], [0, 1, 0]])

# 3. Apply translation to each channel independently
b_shifted = cv2.warpAffine(b, M_b, (width, height))
g_shifted = cv2.warpAffine(g, M_g, (width, height))
r_shifted = cv2.warpAffine(r, M_r, (width, height))

# 4. Merge the shifted channels back into a single BGR image
shifted_img = cv2.merge([b_shifted, g_shifted, r_shifted])

cv2.imshow('RGB Shift Effect', shifted_img)
# cv2.imshow("d",b)

# blurred = cv2.GaussianBlur(b, (3,3), 0)
# thresh = cv2.adaptiveThreshold(blurred,255,adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,thresholdType=cv2.THRESH_BINARY,blockSize=11,C=2)
# kernel = np.array([
#     [ 0, -1,  0],
#     [-1,  5, -1],
#     [ 0, -1,  0]
# ], dtype=np.float32)

# sharpened = cv2.filter2D(thresh, -1, kernel)
# # 2. Compute gradients along X and Y axes using a higher bit-depth (CV_64F)
# grad_x = cv2.Sobel(thresh, cv2.CV_64F, 1, 0, ksize=3)  # Vertical edges
# grad_y = cv2.Sobel(thresh, cv2.CV_64F, 0, 1, ksize=3)  # Horizontal edges

# # 3. Compute overall gradient magnitude and convert back to 8-bit
# magnitude = cv2.magnitude(grad_x, grad_y)
# sobel_edges = cv2.convertScaleAbs(magnitude)
# sobel_inv = cv2.bitwise_not(sobel_edges)

# y = cv2.erode(sobel_edges,kernel = np.ones((5,5),np.uint8),iterations=1)
# s = cv2.dilate(sobel_edges, kernel = np.ones((5, 5), np.uint8),iterations=1)

# y = cv2.add(y,s)
# cv2.imshow('Sobel Edges', y)
cv2.waitKey(0)
cv2.destroyAllWindows()


