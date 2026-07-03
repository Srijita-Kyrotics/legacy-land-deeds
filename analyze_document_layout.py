"""
analyze_document_layout.py — Physical layout analysis of scanned historical documents.

Architecture:
  LayoutDetector (ABC)  ←  OpenCVLayoutDetector
                           (swap in a DL-based detector later by subclassing LayoutDetector)

Output per image:
  - Annotated visualization (overlaid bounding boxes, lines, labels)
  - JSON summary with coordinate data
  - CSV row appended to a per-run report
"""

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np

from table_detector import MorphologyTableDetector, TableResult

# ===== CONFIGURATION =====
INPUT_FOLDER = r"original_images"
OUTPUT_FOLDER = r"layout_analysis"
# =========================

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class LayoutResult:
    image_width: int
    image_height: int
    page_boundary: tuple[int, int, int, int] | None = None
    horizontal_lines: list = field(default_factory=list)
    vertical_lines: list = field(default_factory=list)
    tables: list = field(default_factory=list)
    table_cells: list = field(default_factory=list)
    text_regions: list = field(default_factory=list)
    handwritten_annotations: list = field(default_factory=list)
    skew_angle: float = 0.0
    text_blocks_count: int = 0

    @property
    def num_horizontal_lines(self) -> int:
        return len(self.horizontal_lines)

    @property
    def num_vertical_lines(self) -> int:
        return len(self.vertical_lines)

    @property
    def num_tables(self) -> int:
        return len(self.tables)

    @property
    def num_text_regions(self) -> int:
        return len(self.text_regions)

    @property
    def num_handwritten(self) -> int:
        return len(self.handwritten_annotations)

    @property
    def page_area(self) -> int:
        if self.page_boundary:
            _, _, w, h = self.page_boundary
            return w * h
        return 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["num_horizontal_lines"] = self.num_horizontal_lines
        d["num_vertical_lines"] = self.num_vertical_lines
        d["num_tables"] = self.num_tables
        d["num_text_regions"] = self.num_text_regions
        d["num_handwritten"] = self.num_handwritten
        d["page_area"] = self.page_area
        return d


# ---------------------------------------------------------------------------
# Abstract detector interface
# ---------------------------------------------------------------------------

class LayoutDetector(ABC):
    @abstractmethod
    def detect(self, image: np.ndarray) -> LayoutResult:
        ...


# ---------------------------------------------------------------------------
# OpenCV-based implementation
# ---------------------------------------------------------------------------

class OpenCVLayoutDetector(LayoutDetector):
    def __init__(self):
        self.table_detector = MorphologyTableDetector()

    def detect(self, image: np.ndarray) -> LayoutResult:
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        result = LayoutResult(image_width=w, image_height=h)

        # Binarize
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # 1. Page boundary — largest contour
        result.page_boundary = self._find_page_boundary(binary, w, h)

        # 2. Table structure detection via MorphologyTableDetector
        table_result: TableResult = self.table_detector.detect(image)
        result.horizontal_lines = table_result.horizontal_lines
        result.vertical_lines = table_result.vertical_lines
        result.tables = [c.bbox for c in table_result.cells]
        result.table_cells = table_result.cells

        # 3. Text regions
        result.text_regions = self._detect_text_regions(binary)

        # 4. Handwritten annotations — large irregular blobs
        result.handwritten_annotations = self._detect_handwritten(binary, result.text_regions)

        # 5. Skew angle
        result.skew_angle = self._estimate_skew(gray)

        # 6. Text blocks count
        result.text_blocks_count = len(result.text_regions)

        return result

    # ------------------------------------------------------------------
    # Page boundary
    # ------------------------------------------------------------------
    def _find_page_boundary(self, binary, w, h):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (w // 30, h // 30))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return (0, 0, w, h)
        largest = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest)
        return (int(x), int(y), int(bw), int(bh))

    # (line and table detection delegated to MorphologyTableDetector)

    # ------------------------------------------------------------------
    # Text regions — morphological close + contour detection
    # ------------------------------------------------------------------
    def _detect_text_regions(self, binary):
        h, w = binary.shape
        kx, ky = max(1, w // 80), max(1, h // 80)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
        dilated = cv2.dilate(binary, kernel, iterations=2)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            area = bw * bh
            img_area = w * h
            if area > img_area * 0.0005 and bw < w * 0.95 and bh < h * 0.95:
                regions.append((int(x), int(y), int(bw), int(bh)))
        return regions

    # ------------------------------------------------------------------
    # Handwritten annotations — large blobs outside main text flow
    # ------------------------------------------------------------------
    def _detect_handwritten(self, binary, text_regions):
        h, w = binary.shape
        mask = np.zeros_like(binary)
        for tx, ty, tw, th in text_regions:
            cv2.rectangle(mask, (tx, ty), (tx + tw, ty + th), 255, -1)
        outside = cv2.bitwise_and(binary, cv2.bitwise_not(mask))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        dilated = cv2.dilate(outside, kernel, iterations=3)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        annotations = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            area = bw * bh
            if area > (w * h) * 0.002 and area < (w * h) * 0.3:
                annotations.append((int(x), int(y), int(bw), int(bh)))
        return annotations

    # ------------------------------------------------------------------
    # Skew angle estimation — Hough-based
    # ------------------------------------------------------------------
    def _estimate_skew(self, gray):
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=gray.shape[1] // 4)
        if lines is None:
            return 0.0
        angles = []
        for rho, theta in lines[:, 0]:
            angle = np.degrees(theta) - 90
            if -45 <= angle <= 45:
                angles.append(angle)
        if not angles:
            return 0.0
        return float(np.median(angles))


# ---------------------------------------------------------------------------
# Annotation / visualisation
# ---------------------------------------------------------------------------

COLOR_TABLE = (255, 0, 0)        # blue
COLOR_TEXT = (0, 255, 0)         # green
COLOR_HAND = (0, 0, 255)         # red
COLOR_HLINE = (255, 255, 0)      # cyan
COLOR_VLINE = (255, 0, 255)      # magenta
COLOR_BOUNDARY = (0, 255, 255)   # yellow
LABEL_OFFSET = 2


def draw_result(image: np.ndarray, result: LayoutResult) -> np.ndarray:
    vis = image.copy()
    h, w = image.shape[:2]

    # Page boundary
    if result.page_boundary:
        x, y, bw, bh = result.page_boundary
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), COLOR_BOUNDARY, 2)
        cv2.putText(vis, "Page", (x, y - LABEL_OFFSET),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_BOUNDARY, 1)

    # Horizontal lines
    for x1, y1, x2, y2 in result.horizontal_lines:
        cv2.line(vis, (x1, y1), (x2, y2), COLOR_HLINE, 1)

    # Vertical lines
    for x1, y1, x2, y2 in result.vertical_lines:
        cv2.line(vis, (x1, y1), (x2, y2), COLOR_VLINE, 1)

    # Tables
    for tx, ty, tw, th in result.tables:
        cv2.rectangle(vis, (tx, ty), (tx + tw, ty + th), COLOR_TABLE, 1)
        cv2.putText(vis, "Table", (tx, ty - LABEL_OFFSET),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_TABLE, 1)

    # Text regions
    for tx, ty, tw, th in result.text_regions:
        cv2.rectangle(vis, (tx, ty), (tx + tw, ty + th), COLOR_TEXT, 1)

    # Handwritten annotations
    for hx, hy, hw, hh in result.handwritten_annotations:
        cv2.rectangle(vis, (hx, hy), (hx + hw, hy + hh), COLOR_HAND, 2)
        cv2.putText(vis, "Handwritten", (hx, hy - LABEL_OFFSET),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_HAND, 1)

    # Skew info
    cv2.putText(vis, f"Skew: {result.skew_angle:.2f} deg", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return vis


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    input_path = Path(INPUT_FOLDER)
    output_path = Path(OUTPUT_FOLDER)

    if not input_path.is_dir():
        print(f"Input folder not found: {INPUT_FOLDER}")
        return

    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "annotated").mkdir(exist_ok=True)
    (output_path / "json").mkdir(exist_ok=True)

    image_files = sorted(
        f for f in input_path.iterdir() if f.suffix.lower() in EXTENSIONS
    )
    total = len(image_files)
    if total == 0:
        print(f"No images found in {INPUT_FOLDER}")
        return

    detector = OpenCVLayoutDetector()
    csv_rows = []
    csv_headers = [
        "Filename",
        "Image_Width", "Image_Height",
        "Page_X", "Page_Y", "Page_W", "Page_H",
        "Page_Area",
        "Number_Of_Tables",
        "Number_Of_Text_Regions",
        "Number_Of_Horizontal_Lines",
        "Number_Of_Vertical_Lines",
        "Number_Of_Handwritten",
        "Estimated_Skew",
    ]

    print(f"Analyzing {total} image(s) from '{INPUT_FOLDER}'\n")

    for idx, img_path in enumerate(image_files, 1):
        print(f"[{idx}/{total}] {img_path.name}")

        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  -> Failed to load, skipping")
            continue

        result = detector.detect(image)

        # Save annotated image
        vis = draw_result(image, result)
        annot_path = output_path / "annotated" / img_path.name
        cv2.imwrite(str(annot_path), vis)

        # Save JSON summary
        data = result.to_dict()
        data["filename"] = img_path.name
        json_path = output_path / "json" / f"{img_path.stem}.json"
        json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        # Build CSV row
        x, y, pw, ph = result.page_boundary or (0, 0, 0, 0)
        row = [
            img_path.name,
            result.image_width,
            result.image_height,
            x, y, pw, ph,
            result.page_area,
            result.num_tables,
            result.num_text_regions,
            result.num_horizontal_lines,
            result.num_vertical_lines,
            result.num_handwritten,
            round(result.skew_angle, 4),
        ]
        csv_rows.append(row)

        print(f"  Tables: {result.num_tables}, Text regions: {result.num_text_regions}, "
              f"Lines: {result.num_horizontal_lines}H/{result.num_vertical_lines}V, "
              f"Handwritten: {result.num_handwritten}, Skew: {result.skew_angle:.2f} deg")

    # Write CSV
    csv_path = output_path / "layout_report.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(",".join(csv_headers) + "\n")
        for row in csv_rows:
            f.write(",".join(str(v) for v in row) + "\n")

    print(f"\nResults saved to '{OUTPUT_FOLDER}/':")
    print(f"  annotated/  ({len(csv_rows)} images)")
    print(f"  json/       ({len(csv_rows)} files)")
    print(f"  layout_report.csv")


if __name__ == "__main__":
    main()
