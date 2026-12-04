import cv2 as cv


from colorMask import colorMask

#Checking octagon or not
def isOctagon(hull):
    perimeter = cv.arcLength(hull, True)
    approx = cv.approxPolyDP(hull, 0.02 * perimeter, True)

    fill = cv.contourArea(approx)/cv.contourArea(hull)
    return len(approx) == 8 and fill >= 0.95

#Detecting shape
def detector(bgr):
    h,w = bgr.shape[:2]
    minA = 0.00045 * h * w

    mask = colorMask(bgr)
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    
    boxes = []
    for contour in contours:
        #strecthing a tight outer boundary around the contour so inward edge dents are ignored
        hull = cv.convexHull(contour)
        if cv.contourArea(contour) >= minA and isOctagon(hull):
            boxes.append(cv.boundingRect(hull))

    return boxes

