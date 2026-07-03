import cv2
import os
from pathlib import Path

# ===== CONFIGURATION =====
INPUT_FOLDER = r"original_images"
OUTPUT_FOLDER = r"output"
# =========================

# Supported image extensions
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

input_path = Path(INPUT_FOLDER)
output_path = Path(OUTPUT_FOLDER)

if not input_path.exists():
    print(f"Input folder not found: {INPUT_FOLDER}")
    exit(1)

# Gather all supported image files
image_files = [f for f in input_path.iterdir() if f.suffix.lower() in EXTENSIONS]
total = len(image_files)

print(f"Found {total} image(s) in '{INPUT_FOLDER}'")

# Define the 6 output variant folders
variant_names = ["variant1", "variant2", "variant3", "variant4", "variant5", "variant6"]

# Create all variant folders upfront
for vname in variant_names:
    (output_path / vname).mkdir(parents=True, exist_ok=True)

for idx, img_path in enumerate(image_files, start=1):
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"  Skipping {img_path.name} (failed to load)")
        continue

    name = img_path.name

    # --- Common first step for all variants: convert to grayscale ---
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- Variant 1: Grayscale only ---
    v1 = gray

    # --- Variant 2: Grayscale + CLAHE ---
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    v2 = clahe.apply(gray)

    # --- Variant 3: Grayscale + Median Blur + CLAHE ---
    blurred = cv2.medianBlur(gray, 3)
    v3 = clahe.apply(blurred)

    # --- Variant 4: Grayscale + Adaptive Gaussian Threshold ---
    v4 = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    # --- Variant 5: Grayscale + CLAHE + Adaptive Gaussian Threshold ---
    clahe_applied = clahe.apply(gray)
    v5 = cv2.adaptiveThreshold(
        clahe_applied, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    # --- Variant 6: Grayscale + Bilateral Filter + CLAHE ---
    bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
    v6 = clahe.apply(bilateral)

    # Save each variant
    cv2.imwrite(str(output_path / "variant1" / name), v1)
    cv2.imwrite(str(output_path / "variant2" / name), v2)
    cv2.imwrite(str(output_path / "variant3" / name), v3)
    cv2.imwrite(str(output_path / "variant4" / name), v4)
    cv2.imwrite(str(output_path / "variant5" / name), v5)
    cv2.imwrite(str(output_path / "variant6" / name), v6)

    print(f"Processed {idx}/{total} images")

print("\nDone! Variants saved to:")
for vname in variant_names:
    count = len(list((output_path / vname).iterdir()))
    print(f"  output/{vname}/  ({count} files)")
