#Resource used
# https://pyimagesearch.com/2016/11/07/intersection-over-union-iou-for-object-detection/
#a function for intersection over union of two boxes
def iou(a, b):

    #unpack the four numbers
    boxA = (a[0], a[1], a[0]+a[2], a[1] + a[3])
    boxB = (b[0], b[1], b[0]+b[2], b[1] + b[3])

    #corners of the overlap rectangle
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    #overlap area, 0 if the boxes don't touch
    interArea = max(0, xB - xA) * max(0, yB - yA)

    #area of each box
    boxAArea = (boxA[2]- boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    #overlap divided by union
    iou = interArea / float(boxAArea + boxBArea - interArea)

    return iou


#a detection is correct if IoU >= 0.5 (Temel et al., IEEE T-ITS 2020, Sec. IV-A)

#takes one photo and returns TP, FP, FN
def match(label, detection):
    left = list(detection)

    for l in label:
        for d in left:
            if iou(l, d) >= 0.5:
                left.remove(d)  #a box can only count for one sign
                break

    tp = len(detection) - len(left)
    return tp, len(left), len(label) - tp
            
#uses the total TP, FP, FN to calculate precision, recall, F1
def prf(tp, fp, fn):
    precision  = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * tp / max( 2 * tp + fp + fn, 1)

    return precision, recall, f1    