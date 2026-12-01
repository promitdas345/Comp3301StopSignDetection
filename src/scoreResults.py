import pandas as pd
from evaluate import match, prf

det = pd.read_csv('detections.csv')
lab = pd.read_csv('labels/labels.csv')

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

print(table)
table.to_csv('results.csv', index = False)