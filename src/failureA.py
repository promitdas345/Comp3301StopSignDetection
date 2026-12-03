import cv2 as cv
import pandas as pd

lab = pd.read_csv('labels/labels.csv')
rows = []

for i in range(len(lab)):
    group = lab['group'][i]
    x, y, w, h = lab['x'][i], lab['y'][i], lab['w'][i], lab['h'][i]

    #cutting out the labelled sign and turning it into hsv
    img  = cv.imread(f'images/Dataset/{group}/{lab['file'][i]}')
    hsv = cv.cvtColor(img[y:y+h, x:x+w], cv.COLOR_BGR2HSV)
    H, S, V = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]

    #percent of the sign's pixels that pass each rule of the red mask
    hue = ((H<=10)|(H>=160)).mean()*100
    sat = (S>=80).mean() * 100
    val = (V>=50).mean()* 100
    rows.append([group, round(hue), round(sat), round(val)])


signs = pd.DataFrame(rows, columns = ['group', 'hueOk', 'satOk', 'valOk'])
print(signs.groupby('group').median())
signs.to_csv('signColours.csv', index = False)