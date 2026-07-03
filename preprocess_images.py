import cv2
import os
from pathlib import Path

# ===== CONFIGURATION =====
INPUT_FOLDER = r"original_images"
OUTPUT_FOLDER = r"enhanced_images"
# =========================

# Supported image extensions
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

input_path = Path(INPUT_FOLDER)
output_path = Path(OUTPUT_FOLDER)

# Create output folder if it doesn't exist
output_path.mkdir(parents=True, exist_ok=True)

# Gather all supported image files from input folder
image_files = [f for f in input_path.iterdir() if f.suffix.lower() in EXTENSIONS]
total = len(image_files)

print(f"Found {total} image(s) in '{INPUT_FOLDER}'")
print(f"Output folder: '{OUTPUT_FOLDER}'\n")

for idx, img_path in enumerate(image_files, start=1):
    # Load the image using OpenCV
    img = cv2.imread(str(img_path))

    if img is None:
        print(f"  Skipping {img_path.name} (failed to load)")
        continue

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Apply median blur (kernel size 3) to remove salt-and-pepper noise
    blurred = cv2.medianBlur(gray, 3)

    # Apply CLAHE (clipLimit=2.0, tileGridSize=(8,8)) for contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blurred)

    # Apply adaptive Gaussian thresholding
    processed = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    # Save the processed image to the output folder (same filename)
    out_path = output_path / img_path.name
    cv2.imwrite(str(out_path), processed)

    print(f"Processed {idx}/{total} images")

print("\nDone!")
