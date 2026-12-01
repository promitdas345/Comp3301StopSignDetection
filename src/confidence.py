import sys
import pandas as pd
from evaluate import prf

#python src/confidence.py small -> intervals for the downscalled run

if 'small' in sys.argv:
    IN = 'photoScoresSmall.csv'
    OUT = 'confidenceSmall.csv'

else:
    IN = 'photoScores.csv'
    OUT = 'confidence.csv'

scores = pd.read_csv(IN)
rows = []

for (group, method), part in scores.groupby(['group', 'method']):
    f1s = []
    for k in range(1000):
        #picking the same number of photos again, at random, repeats allowed.
        sample = part.sample(len(part), replace=True, random_state=k)
        f1s.append(prf(sample['tp'].sum(), sample['fp'].sum(), sample['fn'].sum())[2])

    #the middle 95% of the 1000 F1 values
    f1s = sorted(f1s)
    rows.append([group, method, round(f1s[25],3), round(f1s[974], 3)])

table = pd.DataFrame(rows, columns = ['group', 'method', 'f1_low', 'f1_high'])

print(table)
table.to_csv(OUT, index=False)