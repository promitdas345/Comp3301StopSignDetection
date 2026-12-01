import sys
import pandas as pd
from evaluate import match, prf

if 'small' in sys.argv:
    DET = 'detectionsSmall.csv'
    LAB = 'labels/labelsSmall.csv'
    OUT = 'resultsSmall.csv'
    PHOTO = 'photoScoresSmall.csv'
else:
    DET = 'detections.csv'
    LAB = 'labels/labels.csv'
    OUT = 'results.csv'
    PHOTO = 'photoScores.csv'
det = pd.read_csv(DET)
lab = pd.read_csv(LAB)

#scoring every photo
rows = []

for i in range(len(det)):
    #reading row i of detections.csv
    group = det['group'][i]
    method = det['method'][i]
    file = det['file'][i]
    boxes = eval(det['boxes'][i])

    #collecting the label boxes for this photo
    labels = []
    for j in range(len(lab)):
        if lab['file'][j] == file:
            labels.append((lab['x'][j], lab['y'][j], lab['w'][j], lab['h'][j]))

    #comparing and saving the counts
    tp, fp, fn = match(labels, boxes)
    rows.append([group, method, tp, fp, fn])

#adding up the counts for each group and method
scores = pd.DataFrame(rows, columns = ['group', 'method', 'tp', 'fp', 'fn'])
scores.to_csv(PHOTO, index = False)
table = scores.groupby(['group', 'method']).sum().reset_index()


#precision, recall and F1 for each group and method
precision = []
recall = []
f1 = []

for i in range(len(table)):
    p, r, f = prf(table['tp'][i], table['fp'][i], table['fn'][i])
    precision.append(round(p,3))
    recall.append(round(r, 3))
    f1.append(round(f,3))


table['precision'] = precision
table['recall'] = recall
table['f1'] = f1


#median time per photo for each group and method
times = det.groupby(['group', 'method'])[['enhance_ms', 'detect_ms']].median().reset_index()
table['enhance_ms'] = times['enhance_ms']
table['detect_ms'] = times['detect_ms']

print(table)
table.to_csv(OUT, index = False)