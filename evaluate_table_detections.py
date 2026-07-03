"""
evaluate_table_detections.py — Visual inspection toolkit for Table Transformer
table detections on historical document images.

For each image:
  - Annotated image with table bounding boxes overlaid
  - Cropped image for every detected table
  - Contact sheet (original + annotated + crops) for side-by-side review

Output: layout_evaluation/
  annotated/
  table_crops/
  contact_sheets/
  evaluation.csv
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from layout_pipeline.models.table_transformer import TableTransformerModel

# ===== CONFIGURATION =====
INPUT_FOLDER = "original_images"
OUTPUT_FOLDER = "layout_evaluation"
OUTPUT_CSV = "layout_evaluation/evaluation.csv"
# =========================

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
CONTACT_WIDTH = 1200  # width of each column in contact sheet
BORDER = 4
COLOUR_TABLE = (255, 0, 0)
COLOUR_CONF = (0, 255, 255)


def _clamp_bbox(x, y, w, h, img_w, img_h):
    x = max(0, int(x))
    y = max(0, int(y))
    w = min(int(w), img_w - x)
    h = min(int(h), img_h - y)
    return x, y, w, h


def _draw_annotated(image, elements):
    vis = image.copy()
    for elem in elements:
        x, y, w, h = elem.bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), COLOUR_TABLE, 2)
        label = f"table {elem.confidence:.2f}"
        cv2.putText(vis, label, (x, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOUR_CONF, 1)
    cv2.putText(vis, f"Tables: {len(elements)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return vis


def _make_contact_sheet(original, annotated, crops, output_path):
    """Build a side-by-side collage: original | annotated | crops stacked."""
    h_orig, w_orig = original.shape[:2]
    scale = CONTACT_WIDTH / w_orig
    new_w = CONTACT_WIDTH
    new_h = int(h_orig * scale)

    def _resize(img, w=new_w, h=new_h):
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    left = _resize(original)
    mid = _resize(annotated)

    # Build right column: stack all crops vertically
    right_parts = []
    if crops:
        for crop in crops:
            ch, cw = crop.shape[:2]
            cr = min(CONTACT_WIDTH / cw, 0.5)
            crop_small = cv2.resize(crop, (int(cw * cr), int(ch * cr)),
                                     interpolation=cv2.INTER_AREA)
            right_parts.append(crop_small)

    if not right_parts:
        right = np.zeros((new_h, new_w, 3), dtype=np.uint8)
        cv2.putText(right, "No tables detected", (20, new_h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)
    else:
        # Stack crops with borders
        gap = 4
        total_h = sum(p.shape[0] for p in right_parts) + gap * (len(right_parts) - 1)
        total_h = max(total_h, 1)
        right = np.zeros((total_h, new_w, 3), dtype=np.uint8)
        y_off = 0
        for part in right_parts:
            ph, pw = part.shape[:2]
            right[y_off:y_off + ph, :pw] = part
            y_off += ph + gap

    # Stack columns side by side
    col_h = max(left.shape[0], mid.shape[0], right.shape[0])
    def _pad(img):
        h, w = img.shape[:2]
        if h < col_h:
            pad = np.zeros((col_h - h, w, 3), dtype=np.uint8)
            return np.vstack([img, pad])
        return img

    left = _pad(left)
    mid = _pad(mid)
    right = _pad(right)

    sheet = np.hstack([left, mid, right])

    # Column labels
    for i, label in enumerate(["Original", "Annotated", "Table Crops"]):
        x = i * CONTACT_WIDTH + 10
        cv2.putText(sheet, label, (x, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imwrite(str(output_path), sheet)


def main():
    input_path = Path(INPUT_FOLDER)
    out_path = Path(OUTPUT_FOLDER)

    if not input_path.is_dir():
        print(f"Input folder not found: {INPUT_FOLDER}")
        return

    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "annotated").mkdir(exist_ok=True)
    (out_path / "table_crops").mkdir(exist_ok=True)
    (out_path / "contact_sheets").mkdir(exist_ok=True)

    image_files = sorted(
        f for f in input_path.iterdir() if f.suffix.lower() in EXTENSIONS
    )
    total = len(image_files)
    if total == 0:
        print(f"No images found in {INPUT_FOLDER}")
        return

    print(f"Loading Table Transformer model...")
    model = TableTransformerModel()
    print(f"Processing {total} image(s)\n")

    rows = []

    for idx, img_path in enumerate(image_files, start=1):
        stem = img_path.stem
        print(f"[{idx}/{total}] {img_path.name}")

        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  -> Failed to load, skipping")
            continue

        img_h, img_w = image.shape[:2]

        # Run Table Transformer
        result = model.detect(img_path)
        tables = [e for e in result.elements if e.label == "table"]

        # 1. Save annotated image
        annotated = _draw_annotated(image, tables)
        annot_path = out_path / "annotated" / img_path.name
        cv2.imwrite(str(annot_path), annotated)

        # 2. Crop each detected table + save
        crop_filenames = []
        crop_images = []
        for ti, elem in enumerate(tables):
            x, y, w, h = _clamp_bbox(*elem.bbox, img_w, img_h)
            crop = image[y:y + h, x:x + w]
            if crop.size == 0:
                continue
            crop_name = f"{stem}__table_{ti:02d}.png"
            crop_path = out_path / "table_crops" / crop_name
            cv2.imwrite(str(crop_path), crop)
            crop_filenames.append(crop_name)
            crop_images.append(crop)

        # 3. Create contact sheet
        sheet_path = out_path / "contact_sheets" / f"{stem}.png"
        _make_contact_sheet(image, annotated, crop_images, sheet_path)

        # 4. Build CSV row
        row = {
            "filename": img_path.name,
            "num_tables": len(tables),
            "image_width": img_w,
            "image_height": img_h,
        }
        for ti, elem in enumerate(tables):
            x, y, w, h = _clamp_bbox(*elem.bbox, img_w, img_h)
            row[f"table_{ti}_confidence"] = round(elem.confidence, 4)
            row[f"table_{ti}_bbox_x"] = x
            row[f"table_{ti}_bbox_y"] = y
            row[f"table_{ti}_bbox_w"] = w
            row[f"table_{ti}_bbox_h"] = h
            row[f"table_{ti}_crop"] = crop_filenames[ti] if ti < len(crop_filenames) else ""

        rows.append(row)
        print(f"  -> {len(tables)} table(s), contact sheet saved")

    # Write CSV
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    print(f"\nResults saved to '{OUTPUT_FOLDER}/':")
    print(f"  annotated/       ({len([p for p in (out_path/'annotated').iterdir()])} files)")
    print(f"  table_crops/     ({len([p for p in (out_path/'table_crops').iterdir()])} files)")
    print(f"  contact_sheets/  ({len([p for p in (out_path/'contact_sheets').iterdir()])} files)")
    print(f"  evaluation.csv")


if __name__ == "__main__":
    main()
