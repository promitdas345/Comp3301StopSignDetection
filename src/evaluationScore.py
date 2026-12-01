import glob, time, sys, os
import cv2 as cv
import pandas as pd
from shapeDetector import detector
sys.path.append('preprocess')
from enhancement import apply_CLAHE, apply_Gamma, auto_gamma, denoise, sharpen
from preprocess import enhance_image


from darkChannelPrior import dcp

#python src/evaluationScore.py small -> runs on the shrunk copies in images/DatasetSmall
if 'small' in sys.argv:
    ROOT = 'images/DatasetSmall'
    OUT = 'detectionsSmall.csv'
else:
    ROOT = 'images/Dataset'
    OUT = 'detections.csv'

Groups = ['Day/Clear', 'Day/Windy', 'Day/Rainy', 'Night/Clear', 'Night/Hazy', 'Multi Sign']


#no enhancement
def none(img):
    return img

# 3 x 3 median filer
def median(img):
    return cv.medianBlur(img, 3)

def clahe(img):
    return apply_CLAHE(img, clipLimit=2.0)

def dcpM(img):
    return dcp(img)[0]
def preprocess(img):
    return enhance_image(img, useDcp = True)
def gamma(img):
    return apply_Gamma(img, auto_gamma(img))

def bilateral(img):
    return denoise(img, method='bilateral')

def sharpened(img):
    return sharpen(img)
Methods = [none, median,clahe, dcpM,  preprocess, gamma, bilateral, sharpened]
rows = []
for group in Groups:
    for path in glob.glob(f'{ROOT}/{group}/*'):
        img = cv.imread(path)
        for enhancement in Methods:

        #stop watch start
            t0 = time.perf_counter()
            #apply the method
            enhanced = enhancement(img)
            t1 = time.perf_counter()
            boxes = detector(enhanced)
            #stop watch stop
            t2 = time.perf_counter()
            print(group, path, enhancement.__name__, len(boxes), 'boxes',round((t1 - t0) * 1000), 'ms enhance', round((t2 - t1) * 1000), 'ms detect')
            rows.append([group, os.path.basename(path), enhancement.__name__, boxes, round((t1 - t0)*1000), round((t2-t1)*1000)])

pd.DataFrame(rows, columns=['group', 'file', 'method', 'boxes', 'enhance_ms', 'detect_ms']).to_csv(OUT, index=False)