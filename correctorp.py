
import cv2
import numpy as np
import pytesseract
from numpy import random



def preprocess_for_ocr(gray):
    # CLAHE for contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray_clahe = clahe.apply(gray)

    # Median blur to reduce noise
    gray_med = cv2.medianBlur(gray_clahe, 3)

    # Use Otsu threshold (invert so digits black on white)
    _, thresh = cv2.threshold(gray_med, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return thresh

def preprocess_gray(gray,
                     clahe_clip=2.0,
                     median_ksize=5,
                     adaptive_blocksize=21,
                     adaptive_C=9):
    # 1) Contrast normalize with CLAHE
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray)

    # 2) Denoise a bit (median preserves edges)
    gray_med = cv2.medianBlur(gray_clahe, median_ksize)

    # 3) Adaptive threshold on the gray image (not on an existing binary)
    th = cv2.adaptiveThreshold(
        gray_med,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        adaptive_blocksize,   # must be odd, try 15-51
        adaptive_C            # tune e.g. 5..15
    )

    # 4) Morphological closing to fill small holes in filled bubbles
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)

    # 5) Remove tiny specks (opening)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)

    return opened

image = cv2.imread("prova.jpeg")

image_copy = image.copy()


gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5,5), 0)
thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

choosed = []

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

for c in contours:
    x, y, w, h = cv2.boundingRect(c)
    if h > 1000:
        choosed.append(c)

bubble_contours = []
image_bubbles = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)  


for i, rect_contour in enumerate(choosed):
    x, y, w, h = cv2.boundingRect(rect_contour)
    roi_gray = gray[y:y+h, x:x+w]

    roi_binary = preprocess_gray(
        roi_gray,
        clahe_clip=2.0,
        median_ksize=5,
        adaptive_blocksize=21,
        adaptive_C=9
    )
    
    print(f"Block {i+1} binary ROI shape: {roi_binary.shape}")
    cv2.imshow(f"Binary ROI {i+1}", roi_binary)
    cv2.waitKey(0)

    roi_ocr = gray[y:y+h, x:x+w]
    height, width = roi_ocr.shape

    roi_ocr = roi_ocr[0:height, 0:int(width*0.35)]

    roi_bin = preprocess_for_ocr(roi_ocr)
    cv2.imshow(f"ROI {i+1} thresholded", roi_bin)
    cv2.waitKey(0)

    # Use pytesseract with better config
    custom_config = r'--oem 3 --psm 6 outputbase digits'

    data = pytesseract.image_to_data(roi_bin, config=custom_config, output_type=pytesseract.Output.DICT)

    print(data, "logi")

    n_boxes = len(data['text'])
    for i in range(n_boxes):
        text = data['text'][i]
        if text.strip().isdigit():
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            print(f"Digit: {text} at position x={x}, y={y}, w={w}, h={h}")
            # Optionally draw rectangle
            cv2.rectangle(roi_bin, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("Digitswithboundingboxes", roi_bin)
    cv2.imwrite(f"digit_{random.randint(1000)}.png", roi_bin)

# Run OCR for digits only

    contours_roi, _ = cv2.findContours(roi_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bubbles = []
    for cnt in contours_roi:
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * (area / (perimeter * perimeter))
        print(area, circularity, "logue")
        if 50 < area < 2000 and circularity > 0.15:
            bubbles.append(cnt)

    print(f"Block {i+1}: found {len(bubbles)} bubbles")

    # Draw bubbles on a copy for visualization
    roi_vis = cv2.cvtColor(roi_binary, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(roi_vis, bubbles, -1, (0, 0, 255), 2)
    cv2.imshow(f"Bubbles in ROI {i+1}", roi_vis)
    cv2.waitKey(0)

cv2.destroyAllWindows()