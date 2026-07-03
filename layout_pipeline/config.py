from pathlib import Path

# ===== INPUT =====
INPUT_FOLDER = Path("original_images")

# ===== OUTPUT =====
OUTPUT_FOLDER = Path("layout_benchmark")
REPORT_CSV = OUTPUT_FOLDER / "layout_benchmark_report.csv"

# ===== ENABLED MODELS =====
# Set to True to include the model in the benchmark run.
# Models with missing dependencies will gracefully skip with a warning.
ENABLE_TABLE_TRANSFORMER = True
ENABLE_PADDLE_LAYOUT = True
ENABLE_PUBLAYNET = True

# ===== MODEL-SPECIFIC SETTINGS =====
TABLE_TRANSFORMER_MODEL = "microsoft/table-transformer-detection"
PADDLE_LAYOUT_LANG = "ch"  # PP-Structure language
LAYOUTPARSER_CONFIG = "lp://PubLayNet/faster_rcnn_r50_fpn_inference"
LAYOUTPARSER_LABEL_MAP = {
    0: "background",
    1: "text",
    2: "title",
    3: "list",
    4: "table",
    5: "figure",
}
