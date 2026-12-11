# License Plate Recognition - robust version
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import numpy as np
import easyocr
import re

ALLOW = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'


def order_points(pts):
    """4 points ko order karta hai: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def warp_plate(image, approx):
    """Tedhi plate ko seedha karta hai (perspective transform)."""
    rect = order_points(approx.reshape(4, 2))
    (tl, tr, br, bl) = rect
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width < 20 or height < 10:
        return None
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1],
                    [0, height - 1]], dtype="float32")
    m = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, m, (width, height))


def find_plate(image):
    """Photo me number plate ka rectangle dhoondhta hai.
    Mil jaye to plate ka seedha kiya hua hissa deta hai, na mile to None."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    filtered = cv2.bilateralFilter(gray, 11, 17, 17)
    edged = cv2.Canny(filtered, 30, 200)
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_TREE,
                                   cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    for contour in contours:
        approx = cv2.approxPolyDP(contour, 10, True)
        if len(approx) == 4:
            # Tedhi plate ka bhi sahi ratio nikalne ke liye uske apne
            # kinaro ki lambai use karte hain (bounding box tedha ho jata hai)
            rect = order_points(approx.reshape(4, 2))
            (tl, tr, br, bl) = rect
            width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
            height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
            ratio = width / height if height > 0 else 0
            # Plate chaudi hoti hai (width height se 2-5 guna)
            if 2.0 < ratio < 5.5 and width > 80:
                warped = warp_plate(image, approx)
                if warped is not None:
                    return warped
                x, y, w, h = cv2.boundingRect(approx)
                return image[y:y + h, x:x + w]

    return None


def clean_plate_text(text):
    """OCR text ko saaf karta hai: capital, space/symbol hatata hai.
    Plate par chhapa 'IND' (country code) bhi hatata hai, kyunki wo
    plate number ka hissa nahi hota."""
    text = text.upper()
    text = re.sub(r'[^A-Z0-9]', '', text)
    if text.startswith('IND'):
        text = text[3:]
    return text


def fix_plate_chars(text):
    """Indian plate format ke hisab se galat padhe akshar theek karta hai.
    Do format: normal (LLDDLLDDDD, 9 ya 10 akshar) aur BH series
    (DDBHDDDD L, jaise 22BH6517A — 9 akshar, pehle 2 digit).
    Letter wali jagah digit aaye to letter banao, digit wali jagah
    letter aaye to digit banao."""
    letter_fix = {'0': 'O', '1': 'I', '5': 'S', '8': 'B', '4': 'A', '2': 'Z'}
    digit_fix = {'O': '0', 'I': '1', 'L': '1', 'S': '5', 'B': '8',
                 'A': '4', 'Z': '2', 'G': '6', 'Q': '0'}
    n = len(text)
    if n == 9 and text[0].isdigit() and text[1].isdigit():
        letters = {2, 3, 8}  
    elif n == 10:
        letters = {0, 1, 4, 5}
    elif n == 9:
        letters = {0, 1, 4}
    else:
        letters = {0, 1}
    chars = list(text)
    for i, ch in enumerate(chars):
        if i in letters:
            if ch in letter_fix:
                chars[i] = letter_fix[ch]
        else:
            if ch in digit_fix:
                chars[i] = digit_fix[ch]
    return ''.join(chars)


def is_indian_plate(text):
    """Indian plate format check karta hai: MH12AB1234 (AA00AA0000)
    ya BH series 22BH6517A (00BH0000A)."""
    pattern = r'^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$'
    bh_pattern = r'^[0-9]{2}BH[0-9]{4}[A-Z]$'
    return (re.match(pattern, text) is not None or
            re.match(bh_pattern, text) is not None)


def ocr_once(reader, img):
    """Ek image par OCR chalata hai, text aur average confidence deta hai."""
    results = reader.readtext(img, allowlist=ALLOW)
    text = ''
    confs = []
    for (box, t, conf) in results:
        text = text + t
        confs.append(conf)
    conf = sum(confs) / len(confs) if confs else 0
    return text, conf


def read_plate_text(plate_image):
    """Plate ko 3 tarike se padhne ki koshish karta hai aur sabse
    behtar result deta hai: pehle wo jo valid Indian format ho."""
    reader = easyocr.Reader(['en'], gpu=False)
    gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
    big = cv2.resize(plate_image, None, fx=2, fy=2,
                     interpolation=cv2.INTER_CUBIC)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th_bgr = cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)

    attempts = [plate_image, big, th_bgr]
    best_text = ''
    best_conf = 0
    for img in attempts:
        text, conf = ocr_once(reader, img)
        plate_number = fix_plate_chars(clean_plate_text(text))
        print('OCR ne padha:', text, '| Confidence:', round(conf, 2),
              '| Saaf:', plate_number)
        if is_indian_plate(plate_number):
            return plate_number, conf
        if conf > best_conf:
            best_text = plate_number
            best_conf = conf
    return best_text, best_conf


# ---------- Main program ----------

print('=== License Plate Recognition ===')
print('Photo ka naam likho (Enter dabao to sample_plate.jpg use hogi):')
image_path = input('Image: ').strip()
if image_path == '':
    image_path = 'sample_plate.jpg'

if not os.path.exists(image_path):
    print('Ye file nahi mili:', image_path)
else:
    image = cv2.imread(image_path)
    print('Photo load ho gayi:', image_path)

    plate = find_plate(image)

    if plate is None:
        print('Plate ka rectangle nahi mila, poori photo par OCR chala raha hu...')
        plate = image
    else:
        print('Plate mil gayi! Cropped plate save ho rahi hai...')
        cv2.imwrite('plate_cropped.jpg', plate)

    plate_number, confidence = read_plate_text(plate)

    print()
    print('Plate Number:', plate_number)
    print('Confidence:', round(confidence, 2))

    if is_indian_plate(plate_number):
        print('Ye valid Indian number plate format hai.')
    else:
        print('Ye Indian plate format se match nahi hua — photo clear honi chahiye.')

    with open('result.txt', 'w') as f:
        f.write('Image: ' + image_path + '\n')
        f.write('Plate Number: ' + plate_number + '\n')
        f.write('Confidence: ' + str(round(confidence, 2)) + '\n')
    print('Result save ho gaya: result.txt')