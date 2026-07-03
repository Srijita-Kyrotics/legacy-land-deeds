import os
from pathlib import Path
from dotenv import load_dotenv

from google.cloud import vision

load_dotenv()

# ===== CONFIGURATION =====
INPUT_FOLDER = r"enhanced_images"
OUTPUT_TEXT_FOLDER = r"ocr_enhanced"
OVERWRITE = False
# =========================
# Override via command-line args: python ocr_images.py <input_folder> <output_folder> [overwrite]
import sys
if len(sys.argv) >= 3:
    INPUT_FOLDER = sys.argv[1]
    OUTPUT_TEXT_FOLDER = sys.argv[2]
    if len(sys.argv) >= 4:
        OVERWRITE = sys.argv[3].lower() == "true"

# Supported image extensions
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

input_path = Path(INPUT_FOLDER)
output_path = Path(OUTPUT_TEXT_FOLDER)

if not input_path.exists():
    print(f"Input folder not found: {INPUT_FOLDER}")
    exit(1)

# Create output folder
output_path.mkdir(parents=True, exist_ok=True)

# Gather all supported image files
image_files = [f for f in input_path.iterdir() if f.suffix.lower() in EXTENSIONS]
total = len(image_files)

# Init Vision client
client = vision.ImageAnnotatorClient()

print(f"Found {total} image(s) in '{INPUT_FOLDER}'")
print(f"Output folder: '{OUTPUT_TEXT_FOLDER}'")
print(f"Overwrite existing: {OVERWRITE}\n")

failed_images = []

for idx, img_path in enumerate(image_files, start=1):
    txt_path = output_path / f"{img_path.stem}.txt"

    # Skip if output exists and OVERWRITE is False
    if txt_path.exists() and not OVERWRITE:
        print(f"Skipped {idx}/{total} ({img_path.name}) — already exists")
        continue

    print(f"Processing {idx}/{total} ({img_path.name})...")

    try:
        with open(img_path, "rb") as f:
            content = f.read()

        image = vision.Image(content=content)
        response = client.text_detection(image=image)
        texts = response.text_annotations

        extracted_text = texts[0].description if texts else ""

        if response.error.message:
            raise Exception(response.error.message)

        # Save extracted text as .txt file (UTF-8)
        txt_path.write_text(extracted_text, encoding="utf-8")

        print(f"  -> Saved {txt_path.name}")

    except Exception as e:
        print(f"  -> FAILED: {e}")
        failed_images.append(img_path.name)

# Log any OCR failures into failed_images.txt
if failed_images:
    failed_path = output_path / "failed_images.txt"
    failed_path.write_text("\n".join(failed_images), encoding="utf-8")
    print(f"\nLogged {len(failed_images)} failure(s) to {failed_path}")

print(f"\nDone! Processed {total - len(failed_images)}/{total} successfully.")
