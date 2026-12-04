import cv2 as cv
import pandas as pd
import matplotlib.pyplot as plt
from evaluate import prf


#1. F1 for every group and method, one bar per method
res = pd.read_csv('resultsSmall.csv')
res.pivot(index='group', columns = 'method', values='f1').plot.bar(figsize=(14,5), ylim=(0,1), rot=0, title='F1 score by weather group')
plt.tight_layout()
plt.savefig('figures/f1.png',dpi = 200)

#1b. F1 over all groups, one bar per method
total = res.groupby('method')[['tp', 'fp', 'fn']].sum()
total['f1'] = [prf(r.tp, r.fp, r.fn)[2] for r in total.itertuples()]
total[['f1']].plot.bar(figsize=(10,5), ylim=(0,1), rot=0, legend=False, title='F1 score, all groups')
plt.tight_layout()
plt.savefig('figures/f1All.png', dpi=200)

#2. Failure analysis, % of each sign's pixels that pass each rule of the red mask
signs = pd.read_csv('signColours.csv')
signs.groupby('group').median().plot.bar(figsize=(10,5), ylim=(0, 130), rot=0, title="% of the sign's pixels passing each rule")
plt.tight_layout()
plt.savefig('figures/failure.png',dpi =200)

#3: example photos, green = label, red = detector box
det  = pd.read_csv('detectionsSmall.csv')                     
lab = pd.read_csv('labels/labelsSmall.csv')                   

for group, file, method in [('Night/Clear', 'DSC07378.png', 'dcpOnly'), ('Night/Clear', 'DSC07379.png', 'dcpOnly'), ('Night/Hazy', 'DSC07506.png', 'none')]: 
    img = cv.imread(f'images/DatasetSmall/{group}/{file}')
    for _, r in lab[lab['file']== file].iterrows():
        cv.rectangle(img, (r['x'], r['y']), (r['x']+ r['w'], r['y']+r['h']), (0, 200, 0), 15)
    boxes = eval(det[(det['file'] == file) & (det['method']==method)]['boxes'].item())
    for(x,y, w,h) in boxes:
        cv.rectangle(img, (x,y), (x+w, y+h), (0, 0, 255), 15)
    cv.imwrite(f'figures/{file[:-4]}_{method}.jpg',img)