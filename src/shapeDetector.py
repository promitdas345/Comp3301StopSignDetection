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


contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

for contour in contours:
    x,y, w, h = cv.boundingRect(contour)
    cv.rectangle(rgb, (x,y), (x+w, y+h), (0,255,0), 2)


plt.imshow(rgb)
plt.show()