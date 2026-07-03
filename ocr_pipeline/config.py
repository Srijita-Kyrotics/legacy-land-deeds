from pathlib import Path

# ===== PATHS =====
INPUT_FOLDER = Path("output/variant1")
TEXT_OUTPUT_FOLDER = Path("ocr_benchmark_texts")
REPORT_PATH = Path("ocr_benchmark_report.csv")

# ===== ENGINES =====
# List of engine names (must match class names in engines/ folder)
# Order determines column order in the report.
ACTIVE_ENGINES = [
    "google_vision",
    # "paddleocr",   # uncomment when implemented
    # "bbocr",       # uncomment when implemented
]
