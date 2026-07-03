from pathlib import Path

import jiwer
import pandas as pd

# ===== CONFIGURATION =====
GROUND_TRUTH_FOLDER = r"ground_truth"
OCR_ORIGINAL_FOLDER = r"ocr_original"
OCR_ENHANCED_FOLDER = r"ocr_enhanced"
OUTPUT_CSV = r"ocr_evaluation.csv"
# =========================
# Override via command-line args: python evaluate_ocr.py <gt_folder> <orig_folder> <enh_folder> [output_csv]
import sys
if len(sys.argv) >= 4:
    GROUND_TRUTH_FOLDER = sys.argv[1]
    OCR_ORIGINAL_FOLDER = sys.argv[2]
    OCR_ENHANCED_FOLDER = sys.argv[3]
    if len(sys.argv) >= 5:
        OUTPUT_CSV = sys.argv[4]

gt_path = Path(GROUND_TRUTH_FOLDER)
orig_path = Path(OCR_ORIGINAL_FOLDER)
enh_path = Path(OCR_ENHANCED_FOLDER)

results = []

gt_files = {f.stem: f for f in gt_path.iterdir() if f.suffix == ".txt"}
orig_files = {f.stem: f for f in orig_path.iterdir() if f.suffix == ".txt"}
enh_files = {f.stem: f for f in enh_path.iterdir() if f.suffix == ".txt"}

common = gt_files.keys() & orig_files.keys() & enh_files.keys()
print(f"Found {len(common)} file(s) common across all three folders\n")

for stem in sorted(common):
    gt_text = gt_files[stem].read_text(encoding="utf-8")
    orig_text = orig_files[stem].read_text(encoding="utf-8")
    enh_text = enh_files[stem].read_text(encoding="utf-8")

    # Character-level metrics
    cer_orig = jiwer.cer(gt_text, orig_text)
    cer_enh = jiwer.cer(gt_text, enh_text)
    char_acc_orig = max(0, (1 - cer_orig) * 100)
    char_acc_enh = max(0, (1 - cer_enh) * 100)

    # Word-level metrics
    wer_orig = jiwer.wer(gt_text, orig_text)
    wer_enh = jiwer.wer(gt_text, enh_text)

    # Improvement in CER (positive means enhanced is better)
    if cer_orig > 0:
        improvement = ((cer_orig - cer_enh) / cer_orig) * 100
    else:
        improvement = 0.0 if cer_enh == 0 else -100.0

    results.append({
        "Filename": stem,
        "CER (Original)": round(cer_orig, 4),
        "CER (Enhanced)": round(cer_enh, 4),
        "WER (Original)": round(wer_orig, 4),
        "WER (Enhanced)": round(wer_enh, 4),
        "Character Accuracy (Original)": round(char_acc_orig, 2),
        "Character Accuracy (Enhanced)": round(char_acc_enh, 2),
        "Improvement (%)": round(improvement, 2),
    })

df = pd.DataFrame(results)
df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
print(f"Saved report to {OUTPUT_CSV}\n")

# Print overall averages
print("=" * 60)
print("OVERALL AVERAGES")
print("=" * 60)
for col in ["CER (Original)", "CER (Enhanced)", "WER (Original)", "WER (Enhanced)",
            "Character Accuracy (Original)", "Character Accuracy (Enhanced)", "Improvement (%)"]:
    avg = df[col].mean()
    print(f"  {col:<35s} {avg:.4f}")

# Highlight improvements and regressions
print("\n" + "=" * 60)
print("PER-FILE COMPARISON")
print("=" * 60)
improved = 0
worsened = 0
unchanged = 0
for _, row in df.iterrows():
    imp = row["Improvement (%)"]
    tag = "BETTER" if imp > 0 else ("WORSE" if imp < 0 else "SAME")
    if imp > 0:
        improved += 1
    elif imp < 0:
        worsened += 1
    else:
        unchanged += 1
    print(f"  {row['Filename'][:60]:<62s} CER: {row['CER (Original)']:.4f} -> {row['CER (Enhanced)']:.4f}  [{tag}]")

print(f"\nSummary: {improved} improved, {worsened} worsened, {unchanged} unchanged")
