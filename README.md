# License Plate Recognition — Task 6 (Slash Mark Python Internship)

## What this project does
- Takes a photo of a car (or a number plate) as input.
- Finds the number plate in the photo using OpenCV (edge detection + contours).
- Reads the plate number from the cropped plate using EasyOCR.
- Checks the result against the Indian number plate format (e.g. MH12AB1234).
- Saves the cropped plate photo and the result in a text file.

## How it works
1. **Find the plate:** Photo -> grayscale -> bilateral filter (noise kam karta hai, edges safe rehte hain) -> Canny edge detection -> contours me se 4-point rectangle dhoondhta hai. Rectangle ko aspect-ratio filter (2.0–5.5) se check karta hai, taaki grille jaise galat rectangle na chune.
2. **Straighten the plate:** Mile hue rectangle ko perspective warp se seedha karta hai, taaki tedhi plate bhi padhi ja sake.
3. **Read the text:** Cropped plate ko EasyOCR (`Reader(['en'])`) 3 tareekon se padhta hai — original, 2x bada, aur Otsu threshold — aur sabse achha result chunta hai. Sirf A–Z aur 0–9 padhne ki allowlist lagi hai.
4. **Fix + check the format:** Text ko clean karke (spaces/symbols aur 'IND' prefix hatake) Indian plate pattern `AA00AA0000` ya BH series `00BH0000A` se match karta hai; letter/digit jagah ke hisaab se aam OCR galtiyan sudharta hai (jaise O → 0). Agar plate rectangle na mile, to poori photo par OCR chala deta hai (fallback), taaki test atak na jaye.

## Requirements
- Python 3.14 (Anaconda)
- torch 2.15.0+cpu, torchvision 0.29.2+cpu (CPU wale — CUDA download se bachne ke liye pehle CPU torch install karo)
- opencv-python 5.1.0.95, easyocr 1.7.2
- Note: torch aur OpenCV dono ek saath import karne par OMP Error #15 aata hai — code ke bilkul upar `os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"` likha hai, isliye ye problem nahi aati.

## How to run
1. Install the libraries (ek baar — pehli baar EasyOCR models download karega, internet chahiye):
   ```
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install opencv-python easyocr
   ```
2. Test image ke saath run karo:
   ```
   python plate_recognition.py
   ```
   (Default image: `sample_plate.jpg` — is folder me hai. Apni photo use karni ho to naam likho, jaise `car.jpg`.)
3. Output terminal par dikhega: plate number + confidence. `plate_cropped.jpg` (kati hui plate) aur `result.txt` (result) isi folder me save honge.

## Test results (verified)
- `sample_plate.jpg` — **MH12AB1234** (confidence 1.0) ✓
- 20° tedhi sample plate — **MH12AB1234** (confidence 1.0) ✓
- Chhoti + andheri sample plate — **MH12AB1234** (confidence 1.0) ✓
- Real photo `car.jpg` (asli BH plate 22BH6517A) — pehle **IND228H65174** (confidence 1.0, 9/11 sahi); IND-strip + BH-format fix ke baad **22BH6517A** (confidence 0.67) — bilkul sahi
- Fictional ad plate (TY12MH5766, stylized font) — 1 akshar galat (M) — us font ki limit hai, code ki galti nahi; 11 Dec re-run (naya code): TY12OH5766 (confidence 0.42), sirf M galat (O padha; fix ne OCR wale 0 ko sahi O bana diya)

## Files
- `plate_recognition.py` — poora code
- `sample_plate.jpg` — test ke liye banayi hui plate image (MH 12 AB 1234)
- `car.jpg` — real BH plate photo (test ke liye)
- `README.md` — ye file