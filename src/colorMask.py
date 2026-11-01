import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt


img = cv.imread('images/sample.jpg')

#Converting to HSV format
hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)



rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)


#getting readings of different areas on the image
plt.imshow(rgb)
plt.axis('off')
plt.show()


#picked two ranges based on the image and usually used values for red
low = cv.inRange(hsv, np.array([0, 80, 70]), np.array([10, 255, 255]))
high = cv.inRange(hsv, np.array([160, 80, 70]), np.array([179, 255, 255]))


plt.imshow(low,cmap='gray')
plt.axis('off')
plt.show()

plt.imshow(high,cmap='gray')
plt.axis('off')
plt.show()


#White if pixel is red in either range otherwise black
mask = cv.bitwise_or(low, high)


#Seeing the mask
plt.imshow(mask, cmap ='gray')
plt.axis('off')
plt.show()
