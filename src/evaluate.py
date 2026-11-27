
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

