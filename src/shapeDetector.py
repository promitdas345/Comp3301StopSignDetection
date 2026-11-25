import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np

img = cv.imread('images/sample.jpg')

#Converting to HSV format
hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)

rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)

low = cv.inRange(hsv, np.array([0, 80, 70]), np.array([10, 255, 255]))
high = cv.inRange(hsv, np.array([160, 80, 70]), np.array([179, 255, 255]))

mask = cv.bitwise_or(low, high)

plt.imshow(mask, cmap ='gray')
plt.axis('off')
plt.show()



# morphological cleanup
kernel = np.ones((3,3), np.uint8)
cleaned = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
cleaned = cv.morphologyEx(cleaned, cv.MORPH_CLOSE, kernel)
contours, _ = cv.findContours(cleaned, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
plt.imshow(cleaned, cmap='gray')
plt.show()

#remove bounding boxes that are too small to be a stop sign and adding shape detection
for contour in contours:
    area = cv.contourArea(contour)
    if(area < 700):
        continue
    perimeter = cv.arcLength(contour,True)
    approx = cv.approxPolyDP(contour, 0.02*perimeter,True)
    if(len(approx)!= 8):
        continue
    x,y,w,h = cv.boundingRect(contour)
    
    cv.rectangle(rgb, (x,y), (x+w,y+h), (0, 255,0), 2)

plt.imshow(rgb)
plt.show()

