import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt




#Picking  two ranges for red.
LOW = (np.array([0, 80, 70]), np.array([10, 255, 255]))
HIGH = (np.array([160, 80, 70]), np.array([179, 255, 255]))




def colorMask(bgr):
    hsv = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)
    low = cv.inRange(hsv, *LOW)
    high = cv.inRange(hsv, *HIGH)
    return cv.bitwise_or(low, high)

if __name__ =='__main__':
    img = cv.imread('images/DSC07381.JPG')
    

    mask = colorMask(img)
    plt.imshow(mask, cmap = 'gray')
    plt.axis('off');
    plt.show()