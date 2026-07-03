"""
layout_pipeline/benchmark.py — Run all enabled layout models and compare results.

Usage:
    python -m layout_pipeline.benchmark

Output per model per image:
    - annotated image in layout_benchmark/annotated/<model_name>/
    - JSON with all detected elements in layout_benchmark/json/
Aggregated:
    - layout_benchmark_report.csv  (one row per image, one column per metric per model)
"""

import importlib
import json
from pathlib import Path

import cv2
import pandas as pd

from .config import (
    ENABLE_PUBLAYNET,
    ENABLE_PADDLE_LAYOUT,
    ENABLE_TABLE_TRANSFORMER,
    INPUT_FOLDER,
    OUTPUT_FOLDER,
    REPORT_CSV,
)

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

# Colour palette for annotation (BGR)
COLOUR_MAP = {
    "table": (255, 0, 0),       # blue
    "text": (0, 255, 0),        # green
    "title": (0, 255, 255),     # yellow
    "list": (255, 255, 0),      # cyan
    "figure": (0, 0, 255),      # red
    "handwritten": (255, 0, 255),  # magenta
    "background": (128, 128, 128),
}


def _load_model(name: str):
    """Dynamically import and instantiate a layout model by its module name."""
    module_path = f"layout_pipeline.models.{name}"
    module = importlib.import_module(module_path)

    # Determine class name from module name
    parts = name.split("_")
    class_name = "".join(p.capitalize() for p in parts) + "Model"

    cls = getattr(module, class_name)
    return cls()


def _draw_elements(image: cv2.Mat, elements: list, model_name: str) -> cv2.Mat:
    vis = image.copy()
    for elem in elements:
        x, y, w, h = elem.bbox
        colour = COLOUR_MAP.get(elem.label, (200, 200, 200))
        cv2.rectangle(vis, (x, y), (x + w, y + h), colour, 2)
        label = f"{elem.label} {elem.confidence:.2f}"
        cv2.putText(vis, label, (x, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1)
    cv2.putText(vis, model_name, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return vis


def main():
    if not INPUT_FOLDER.is_dir():
        print(f"Input folder not found: {INPUT_FOLDER}")
        return

    image_files = sorted(
        f for f in INPUT_FOLDER.iterdir() if f.suffix.lower() in EXTENSIONS
    )
    total = len(image_files)
    if total == 0:
        print(f"No images found in {INPUT_FOLDER}")
        return

    # Determine which models to run
    model_flags = {
        "table_transformer": ENABLE_TABLE_TRANSFORMER,
        "paddle_layout": ENABLE_PADDLE_LAYOUT,
        "publaynet": ENABLE_PUBLAYNET,
    }
    enabled = [name for name, flag in model_flags.items() if flag]

    if not enabled:
        print("No models enabled in config.py")
        return

    print(f"Found {total} image(s) in '{INPUT_FOLDER}'")
    print(f"Enabled models: {', '.join(enabled)}\n")

    # Create output directories
    annot_root = OUTPUT_FOLDER / "annotated"
    json_root = OUTPUT_FOLDER / "json"
    annot_root.mkdir(parents=True, exist_ok=True)
    json_root.mkdir(parents=True, exist_ok=True)

    # Load models (skip those with missing dependencies)
    models = []
    for name in enabled:
        try:
            m = _load_model(name)
            models.append(m)
            print(f"  Loaded: {m.name}")
        except ImportError as e:
            print(f"  SKIPPED {name}: {e}")
        except Exception as e:
            print(f"  SKIPPED {name}: {e}")

    if not models:
        print("\nNo models could be loaded. Install missing dependencies and try again.")
        return

    print()

    # Collect rows for CSV
    csv_rows = []

    for idx, img_path in enumerate(image_files, start=1):
        print(f"[{idx}/{total}] {img_path.name}")

        row = {"filename": img_path.stem}

        for model in models:
            result = model.detect(img_path)

            # Save annotated image
            if result.image_width > 0 and result.elements:
                image = cv2.imread(str(img_path))
                if image is not None:
                    vis = _draw_elements(image, result.elements, model.name)
                    model_annot_dir = annot_root / model.name
                    model_annot_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(model_annot_dir / img_path.name), vis)

            # Save JSON
            json_data = {
                "image": result.image_path,
                "image_width": result.image_width,
                "image_height": result.image_height,
                "model": result.model_name,
                "processing_time_ms": result.processing_time_ms,
                "error": result.error,
                "elements": [
                    {"label": e.label, "confidence": e.confidence,
                     "bbox": list(e.bbox)}
                    for e in result.elements
                ],
            }
            json_path = json_root / f"{img_path.stem}__{model.name}.json"
            json_path.write_text(json.dumps(json_data, indent=2), encoding="utf-8")

            # Populate CSV row columns
            prefix = model.name
            row[f"{prefix}_error"] = result.error if result.error else ""
            row[f"{prefix}_time_ms"] = result.processing_time_ms
            row[f"{prefix}_elements"] = len(result.elements)

            # Count by label
            labels = {}
            for e in result.elements:
                labels[e.label] = labels.get(e.label, 0) + 1
            for label in ["table", "text", "title", "list", "figure", "handwritten"]:
                row[f"{prefix}_{label}"] = labels.get(label, 0)

            status = "OK" if not result.error else f"ERR: {result.error}"
            print(f"  {model.name:20s} {status}  ({result.processing_time_ms:.0f}ms, "
                  f"{len(result.elements)} elements)")

        csv_rows.append(row)

    # Write CSV report
    if csv_rows:
        df = pd.DataFrame(csv_rows)
        REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(REPORT_CSV, index=False, encoding="utf-8")
        print(f"\nReport saved to {REPORT_CSV}")

    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for model in models:
        col = f"{model.name}_elements"
        vals = [r.get(col, 0) for r in csv_rows]
        total_elems = sum(vals)
        total_time = sum(r.get(f"{model.name}_time_ms", 0) for r in csv_rows)
        errors = sum(1 for r in csv_rows if r.get(f"{model.name}_error", ""))
        print(f"  {model.name:20s}: {total_elems} elements "
              f"across {len(csv_rows) - errors}/{len(csv_rows)} images "
              f"({total_time / 1000:.1f}s total)")


if __name__ == "__main__":
    main()
