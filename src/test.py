import cv2 as cv
import matplotlib.pyplot as plt
import math
import glob

from shapeDetector import detector

files = glob.glob ('images/*jpg')
rows = math.ceil(len(files)/3)

for i, path in enumerate(files):
    img = cv.imread(path)
    boxes = detector(img)

    rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    for x, y, w, h in boxes:
        cv.rectangle(rgb, (x,y), (x+w, y+h), (0,255, 0), 10)
    plt.subplot(rows, 3, i+1)
    plt.imshow(rgb)
    plt.title(f"{path}\n{len(boxes)} detections", fontsize=8)

    
    plt.axis('off')

plt.show()