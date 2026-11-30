import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np

from colorMask import colorMask


# morphological cleanup
def cleanMask(mask):
    kernel = np.ones((3,3), np.uint8)
    cleaned = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    return cv.morphologyEx(cleaned, cv.MORPH_CLOSE, kernel)

#Checking octagon or not
def isOctagon(contour):
    perimeter = cv.arcLength(contour, True)
    approx = cv.approxPolyDP(contour, 0.02 * perimeter, True)
    return len(approx) == 8



#Detecting shape
def detector(bgr):
    cleaned = cleanMask(colorMask(bgr))
    contours, _ = cv.findContours(cleaned, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    
    boxes = []
    for contour in contours:
        if cv.contourArea(contour) >= 700 and isOctagon(contour):
            boxes.append(cv.boundingRect(contour))
    return boxes


if __name__ == '__main__':
    img = cv.imread('images/DSC07381.JPG')
    boxes = detector(img)
    print(boxes)

    rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    for x, y, w, h in boxes:
        cv.rectangle(rgb, (x, y), (x + w, y + h), (0, 255, 0), 10)
    plt.imshow(rgb)
    plt.axis('off')
    plt.show()