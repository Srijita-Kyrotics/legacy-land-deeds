"""
table_detector.py — Robust table/structure detection for historical document layouts.

Architecture:
  TableDetector (ABC)  ←  MorphologyTableDetector
  (swap in TableTransformer, CascadeTabNet etc. later by subclassing TableDetector)

Output per page:
  - cells.json  (row, column, bbox for every cell)
  - annotated image (rows, columns, cells overlaid)
"""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TableCell:
    row: int
    column: int
    bbox: tuple[int, int, int, int]  # x, y, w, h


@dataclass
class TableResult:
    num_rows: int = 0
    num_columns: int = 0
    cells: list[TableCell] = field(default_factory=list)
    horizontal_lines: list = field(default_factory=list)
    vertical_lines: list = field(default_factory=list)
    intersections: list[tuple[int, int]] = field(default_factory=list)
    image_width: int = 0
    image_height: int = 0

    def to_dict(self) -> dict:
        return {
            "num_rows": self.num_rows,
            "num_columns": self.num_columns,
            "cells": [asdict(c) for c in self.cells],
            "horizontal_lines": self.horizontal_lines,
            "vertical_lines": self.vertical_lines,
            "intersections": self.intersections,
            "image_width": self.image_width,
            "image_height": self.image_height,
        }


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class TableDetector(ABC):
    @abstractmethod
    def detect(self, image: np.ndarray) -> TableResult:
        ...


# ---------------------------------------------------------------------------
# OpenCV morphology-based implementation
# ---------------------------------------------------------------------------

class MorphologyTableDetector(TableDetector):
    def __init__(self, line_kernel_size: int = 100,
                 min_line_length: int = 80,
                 close_gap_ratio: float = 0.025,
                 noise_min_area: int = 100):
        self.line_kernel_size = line_kernel_size
        self.min_line_length = min_line_length
        self.close_gap_ratio = close_gap_ratio
        self.noise_min_area = noise_min_area

    def detect(self, image: np.ndarray) -> TableResult:
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Binarize (inverted so ink is white on black background)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        result = TableResult(image_width=w, image_height=h)

        # 1. Detect horizontal ruling lines using adaptive morphology
        h_lines_mask = self._detect_horizontal_lines(binary, w, h)

        # 2. Detect vertical ruling lines separately
        v_lines_mask = self._detect_vertical_lines(binary, w, h)

        # 3. Merge broken lines using morphological closing
        h_lines_mask = self._merge_broken_lines(h_lines_mask, axis="horizontal", w=w)
        v_lines_mask = self._merge_broken_lines(v_lines_mask, axis="vertical", h=h)

        # 4. Remove small noisy components
        h_lines_mask = self._remove_noise(h_lines_mask)
        v_lines_mask = self._remove_noise(v_lines_mask)

        # Extract line coordinates from masks
        h_lines = self._mask_to_lines(h_lines_mask, axis="horizontal")
        v_lines = self._mask_to_lines(v_lines_mask, axis="vertical")
        result.horizontal_lines = h_lines
        result.vertical_lines = v_lines

        # 5. Detect table intersections (where H and V lines cross)
        intersections = self._detect_intersections(h_lines_mask, v_lines_mask)
        result.intersections = intersections

        # 6. Estimate rows and columns from line positions
        if len(h_lines) >= 2 and len(v_lines) >= 2:
            rows, cols = self._estimate_grid(h_lines, v_lines, w, h)
            result.num_rows = len(rows) - 1
            result.num_columns = len(cols) - 1

            # 7. Produce every cell as independent bounding box
            cells = self._build_cells(rows, cols)
            result.cells = cells

        return result

    # ------------------------------------------------------------------
    # Horizontal lines — adaptive morphology
    # ------------------------------------------------------------------
    def _detect_horizontal_lines(self, binary: np.ndarray,
                                  w: int, h: int) -> np.ndarray:
        ksize = max(3, min(self.line_kernel_size, w // 2))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, 1))
        eroded = cv2.erode(binary, kernel, iterations=1)
        dilated = cv2.dilate(eroded, kernel, iterations=1)
        return dilated

    # ------------------------------------------------------------------
    # Vertical lines — adaptive morphology
    # ------------------------------------------------------------------
    def _detect_vertical_lines(self, binary: np.ndarray,
                                w: int, h: int) -> np.ndarray:
        ksize = max(3, min(self.line_kernel_size, h // 2))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, ksize))
        eroded = cv2.erode(binary, kernel, iterations=1)
        dilated = cv2.dilate(eroded, kernel, iterations=1)
        return dilated

    # ------------------------------------------------------------------
    # Merge broken lines using morphological closing
    # ------------------------------------------------------------------
    def _merge_broken_lines(self, mask: np.ndarray, axis: str = "horizontal",
                            w: int = 0, h: int = 0) -> np.ndarray:
        gap = max(5, int(min(w, h) * self.close_gap_ratio))
        if axis == "horizontal":
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (gap, 1))
        else:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, gap))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # ------------------------------------------------------------------
    # Remove small noisy components (area-based + line-length filter)
    # ------------------------------------------------------------------
    def _remove_noise(self, mask: np.ndarray, min_area: float = 50) -> np.ndarray:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        clean = np.zeros_like(mask)
        for c in contours:
            if cv2.contourArea(c) >= self.noise_min_area:
                cv2.drawContours(clean, [c], -1, 255, -1)
        return clean

    # ------------------------------------------------------------------
    # Convert a line mask to a list of (x1, y1, x2, y2) segments
    # ------------------------------------------------------------------
    def _mask_to_lines(self, mask: np.ndarray,
                       axis: str = "horizontal") -> list:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        lines = []
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            if axis == "horizontal":
                lines.append((x, y + ch // 2, x + cw, y + ch // 2))
            else:
                lines.append((x + cw // 2, y, x + cw // 2, y + ch))
        return lines

    # ------------------------------------------------------------------
    # Table intersections — bitwise AND of thickened H and V masks
    # ------------------------------------------------------------------
    def _detect_intersections(self, h_mask: np.ndarray,
                               v_mask: np.ndarray) -> list[tuple[int, int]]:
        # Thicken both masks slightly so they overlap at crossing points
        thick_h = cv2.dilate(h_mask, np.ones((1, 3), np.uint8), iterations=2)
        thick_v = cv2.dilate(v_mask, np.ones((3, 1), np.uint8), iterations=2)
        intersections = cv2.bitwise_and(thick_h, thick_v)

        # Find connected components of intersection regions
        contours, _ = cv2.findContours(intersections, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        pts = []
        for c in contours:
            M = cv2.moments(c)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                pts.append((cx, cy))
        return pts

    # ------------------------------------------------------------------
    # Estimate grid rows/cols from line positions
    # ------------------------------------------------------------------
    def _estimate_grid(self, h_lines: list, v_lines: list,
                       w: int, h: int):
        # Collect unique Y positions of horizontal lines
        ys = sorted(set(y for _, y, _, _ in h_lines))
        # Filter out lines that are too close together
        ys = self._cluster_positions(ys, min_gap=h * 0.02)
        # If we have few lines, add page top/bottom as boundaries
        if len(ys) < 2:
            ys = [0, h]

        # Collect unique X positions of vertical lines
        xs = sorted(set(x for x, _, _, _ in v_lines))
        xs = self._cluster_positions(xs, min_gap=w * 0.02)
        if len(xs) < 2:
            xs = [0, w]

        return ys, xs

    @staticmethod
    def _cluster_positions(values: list[int],
                           min_gap: float = 10) -> list[int]:
        if not values:
            return values
        clustered = [values[0]]
        for v in values[1:]:
            if v - clustered[-1] >= min_gap:
                clustered.append(v)
        return clustered

    # ------------------------------------------------------------------
    # Build cell bounding boxes from row/col boundaries
    # ------------------------------------------------------------------
    def _build_cells(self, rows: list[int],
                     cols: list[int]) -> list[TableCell]:
        cells = []
        for r in range(len(rows) - 1):
            y1, y2 = rows[r], rows[r + 1]
            for c in range(len(cols) - 1):
                x1, x2 = cols[c], cols[c + 1]
                cell = TableCell(
                    row=r,
                    column=c,
                    bbox=(x1, y1, x2 - x1, y2 - y1),
                )
                cells.append(cell)
        return cells


# ---------------------------------------------------------------------------
# Annotation helpers
# ---------------------------------------------------------------------------

COLOR_ROW = (0, 200, 0)       # green
COLOR_COL = (200, 0, 0)       # blue
COLOR_CELL = (0, 255, 255)    # yellow
COLOR_INTERSECTION = (0, 0, 255)  # red


def draw_table_result(image: np.ndarray, result: TableResult) -> np.ndarray:
    vis = image.copy()

    # Draw rows (horizontal lines)
    for x1, y1, x2, y2 in result.horizontal_lines:
        cv2.line(vis, (x1, y1), (x2, y2), COLOR_ROW, 2)

    # Draw columns (vertical lines)
    for x1, y1, x2, y2 in result.vertical_lines:
        cv2.line(vis, (x1, y1), (x2, y2), COLOR_COL, 2)

    # Draw intersections
    for cx, cy in result.intersections:
        cv2.circle(vis, (cx, cy), 4, COLOR_INTERSECTION, -1)

    # Draw every cell
    for cell in result.cells:
        x, y, w, h = cell.bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), COLOR_CELL, 1)
        label = f"R{cell.row}C{cell.column}"
        cv2.putText(vis, label, (x + 2, y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_CELL, 1)

    # Info overlay
    info = f"Rows: {result.num_rows}, Cols: {result.num_columns}, Cells: {len(result.cells)}"
    cv2.putText(vis, info, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return vis


# ---------------------------------------------------------------------------
# Standalone CLI
# ---------------------------------------------------------------------------

def main():
    import os
    input_folder = r"original_images"
    output_folder = r"table_analysis"

    input_path = Path(input_folder)
    output_path = Path(output_folder)

    if not input_path.is_dir():
        print(f"Input folder not found: {input_folder}")
        return

    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "annotated").mkdir(exist_ok=True)

    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    image_files = sorted(
        f for f in input_path.iterdir() if f.suffix.lower() in extensions
    )
    total = len(image_files)
    if total == 0:
        print(f"No images found in {input_folder}")
        return

    detector = MorphologyTableDetector()
    all_results = {}

    print(f"Analyzing {total} image(s) for table structures\n")

    for idx, img_path in enumerate(image_files, 1):
        print(f"[{idx}/{total}] {img_path.name}")

        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  -> Failed to load, skipping")
            continue

        result = detector.detect(image)

        # Save annotated image
        vis = draw_table_result(image, result)
        cv2.imwrite(str(output_path / "annotated" / img_path.name), vis)

        # Save cells.json per page
        cells_data = {
            "filename": img_path.name,
            "num_rows": result.num_rows,
            "num_columns": result.num_columns,
            "cells": [
                {"row": c.row, "column": c.column, "bbox": list(c.bbox)}
                for c in result.cells
            ],
        }
        json_path = output_path / f"{img_path.stem}_cells.json"
        json_path.write_text(json.dumps(cells_data, indent=2), encoding="utf-8")

        all_results[img_path.name] = result

        print(f"  Rows: {result.num_rows}, Columns: {result.num_columns}, "
              f"Cells: {len(result.cells)}, Intersections: {len(result.intersections)}")

    # Write aggregated report
    summary = []
    summary.append("=" * 70)
    summary.append("TABLE DETECTION REPORT")
    summary.append("=" * 70)
    for fname, r in all_results.items():
        summary.append(f"  {fname[:60]:<62s} Rows={r.num_rows}  Cols={r.num_columns}  Cells={len(r.cells)}")
    summary.append("")
    report_path = output_path / "table_report.txt"
    report_path.write_text("\n".join(summary), encoding="utf-8")

    print(f"\nResults saved to '{output_folder}/':")
    print(f"  annotated/  ({len(all_results)} images)")
    print(f"  *_cells.json  ({len(all_results)} files)")
    print(f"  table_report.txt")


if __name__ == "__main__":
    main()
