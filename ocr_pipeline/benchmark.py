import importlib
from pathlib import Path

import pandas as pd

from .config import ACTIVE_ENGINES, INPUT_FOLDER, REPORT_PATH, TEXT_OUTPUT_FOLDER
from .engines import OCREngine

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def _load_engine(name: str) -> OCREngine:
    module = importlib.import_module(f"ocr_pipeline.engines.{name}")
    class_name = "".join(part.capitalize() for part in name.split("_")) + "Engine"
    cls = getattr(module, class_name)
    return cls()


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

    engines = [_load_engine(name) for name in ACTIVE_ENGINES]
    TEXT_OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    print(f"Found {total} image(s) in '{INPUT_FOLDER}'")
    print(f"Engines: {', '.join(e.name for e in engines)}\n")

    rows = []

    for idx, img_path in enumerate(image_files, start=1):
        base = img_path.stem
        print(f"[{idx}/{total}] {img_path.name}")

        row = {"filename": base}

        for engine in engines:
            result = engine.process(img_path)

            # Save OCR text output
            txt_out = TEXT_OUTPUT_FOLDER / f"{base}__{engine.name}.txt"
            txt_out.write_text(result.text, encoding="utf-8")

            # Populate report columns
            row[f"{engine.name}_text"] = result.text
            row[f"{engine.name}_confidence"] = result.confidence
            row[f"{engine.name}_time_ms"] = result.processing_time_ms
            row[f"{engine.name}_error"] = result.error if result.error else ""

        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(REPORT_PATH, index=False, encoding="utf-8")
    print(f"\nReport saved to {REPORT_PATH}")
    print(f"Text outputs saved to {TEXT_OUTPUT_FOLDER}/")

    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for engine in engines:
        times = df[f"{engine.name}_time_ms"]
        errors = (df[f"{engine.name}_error"] != "").sum()
        successes = total - errors
        print(f"  {engine.name}:")
        print(f"    Success      : {successes}/{total}")
        print(f"    Avg time     : {times.mean():.0f} ms")
        print(f"    Total time   : {times.sum() / 1000:.1f} s")
        if errors:
            print(f"    Errors       : {errors}")


if __name__ == "__main__":
    main()
