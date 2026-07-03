import re
from pathlib import Path

# ===== CONFIGURATION =====
INPUT_FOLDER = r"ocr_original"
OUTPUT_CSV = r"ocr_error_report.csv"
SUMMARY_FILE = r"summary.txt"
# =========================

# Bengali Unicode block: U+0980 – U+09FF
BENGALI_RANGE = range(0x0980, 0x0A00)

# Suspicious replacement characters
REPLACEMENT_CHARS = {"\ufffd", "�", "□", "?"}

# Bengali script detection for "mixed scripts" heuristic
BENGALI_PATTERN = re.compile(r"[\u0980-\u09FF]")


def is_bengali_char(c: str) -> bool:
    return ord(c) in BENGALI_RANGE


def is_english_char(c: str) -> bool:
    return c.isascii() and c.isalpha()


def is_numeric(c: str) -> bool:
    return c.isdigit()


def count_repeated_chars(text: str, threshold: int = 5) -> int:
    """Count occurrences of any single character repeated `threshold`+ times in a row."""
    count = 0
    for match in re.finditer(rf"(.)\1{{{threshold - 1},}}", text):
        count += len(match.group())
    return count


def count_excessive_punctuation(text: str, threshold: int = 3) -> int:
    """Count runs of punctuation marks (non-alphanumeric, non-space) that exceed threshold."""
    count = 0
    for match in re.finditer(r"[^\w\s]{" + str(threshold + 1) + r",}", text):
        count += len(match.group())
    return count


def count_replacement_chars(text: str) -> int:
    """Count occurrences of problematic replacement characters."""
    return sum(1 for c in text if c in REPLACEMENT_CHARS)


def mixed_script_ratio(text: str) -> float:
    """Ratio of Bengali-to-non-Bengali characters. Values near 1 are expected for Bengali docs."""
    bengali = len(BENGALI_PATTERN.findall(text))
    non_bengali = max(1, len(text) - bengali)
    return round(bengali / non_bengali, 4)


def quality_score(metrics: dict) -> float:
    """Compute a composite quality score (higher = better OCR)."""
    score = 0.0

    # More total characters is generally better
    score += min(metrics["total_chars"] / 500, 20)

    # More lines = richer document
    score += min(metrics["num_lines"] * 2, 20)

    # Penalize replacement characters (�, ?, etc.)
    if metrics["total_chars"] > 0:
        rep_ratio = metrics["replacement_chars"] / metrics["total_chars"]
        score -= rep_ratio * 50

        # Penalize repeated characters
        rep_ratio2 = metrics["repeated_chars"] / metrics["total_chars"]
        score -= rep_ratio2 * 30

        # Penalize excessive punctuation
        punct_ratio = metrics["excessive_punct"] / metrics["total_chars"]
        score -= punct_ratio * 20

    # Empty lines penalty
    if metrics["num_lines"] > 0:
        empty_ratio = metrics["empty_lines"] / metrics["num_lines"]
        score -= empty_ratio * 15

    return max(score, 0)


def analyze_file(filepath: Path) -> dict:
    text = filepath.read_text(encoding="utf-8")
    lines = text.splitlines()

    num_lines = len(lines)
    empty_lines = sum(1 for line in lines if line.strip() == "")
    total_chars = len(text)

    bengali_chars = sum(1 for c in text if is_bengali_char(c))
    english_chars = sum(1 for c in text if is_english_char(c))
    numeric_count = sum(1 for c in text if is_numeric(c))

    repeated = count_repeated_chars(text)
    excess_punct = count_excessive_punctuation(text)
    repl_chars = count_replacement_chars(text)
    mixed_ratio = mixed_script_ratio(text)

    return {
        "filename": filepath.name,
        "total_chars": total_chars,
        "num_lines": num_lines,
        "bengali_chars": bengali_chars,
        "english_chars": english_chars,
        "numeric_count": numeric_count,
        "empty_lines": empty_lines,
        "repeated_chars": repeated,
        "excessive_punct": excess_punct,
        "replacement_chars": repl_chars,
        "mixed_script_ratio": mixed_ratio,
    }


def main():
    input_path = Path(INPUT_FOLDER)
    if not input_path.is_dir():
        print(f"Folder not found: {INPUT_FOLDER}")
        return

    txt_files = sorted(
        f for f in input_path.iterdir() if f.suffix.lower() == ".txt"
    )
    if not txt_files:
        print(f"No .txt files found in {INPUT_FOLDER}")
        return

    print(f"Analyzing {len(txt_files)} file(s) from '{INPUT_FOLDER}'\n")

    results = []
    for fp in txt_files:
        m = analyze_file(fp)
        m["quality_score"] = round(quality_score(m), 2)
        results.append(m)

    # Sort by quality score descending (best first)
    results.sort(key=lambda r: r["quality_score"], reverse=True)

    # --- Write CSV ---
    headers = [
        "Filename", "Total Chars", "Lines", "Bengali Chars", "English Chars",
        "Numeric Count", "Empty Lines", "Repeated Chars", "Excessive Punct",
        "Replacement Chars", "Mixed Script Ratio", "Quality Score",
    ]
    csv_lines = [",".join(headers)]
    for r in results:
        row = [
            r["filename"],
            str(r["total_chars"]),
            str(r["num_lines"]),
            str(r["bengali_chars"]),
            str(r["english_chars"]),
            str(r["numeric_count"]),
            str(r["empty_lines"]),
            str(r["repeated_chars"]),
            str(r["excessive_punct"]),
            str(r["replacement_chars"]),
            str(r["mixed_script_ratio"]),
            str(r["quality_score"]),
        ]
        csv_lines.append(",".join(row))

    Path(OUTPUT_CSV).write_text("\n".join(csv_lines), encoding="utf-8")
    print(f"Report saved to {OUTPUT_CSV}")

    # --- Write summary.txt ---
    summary = []
    summary.append("=" * 70)
    summary.append("OCR ERROR ANALYSIS — SUMMARY")
    summary.append("=" * 70)
    summary.append(f"Source: {INPUT_FOLDER}")
    summary.append(f"Files analyzed: {len(results)}")
    summary.append("")

    # Averages
    summary.append("--- AVERAGES ---")
    for key, label in [
        ("total_chars", "Total chars"),
        ("num_lines", "Lines"),
        ("bengali_chars", "Bengali chars"),
        ("english_chars", "English chars"),
        ("numeric_count", "Numeric values"),
        ("empty_lines", "Empty lines"),
        ("repeated_chars", "Repeated chars"),
        ("excessive_punct", "Excessive punct"),
        ("replacement_chars", "Replacement chars"),
    ]:
        avg = sum(r[key] for r in results) / len(results)
        summary.append(f"  {label:<25s} {avg:.1f}")

    avg_mixed = sum(r["mixed_script_ratio"] for r in results) / len(results)
    summary.append(f"  {'Mixed script ratio':<25s} {avg_mixed:.4f}")

    # Ranking
    summary.append("")
    summary.append("--- RANKING (Best to Worst) ---")
    summary.append(f"  {'Rank':<6s} {'Quality':<10s} {'Filename'}")
    summary.append(f"  {'-'*6} {'-'*10} {'-'*60}")
    for rank, r in enumerate(results, start=1):
        summary.append(f"  {rank:<6d} {r['quality_score']:<10.2f} {r['filename']}")

    # Suspicious file highlights
    summary.append("")
    summary.append("--- SUSPICIOUS FILES ---")
    flags = 0
    for r in results:
        reasons = []
        if r["total_chars"] < 50:
            reasons.append("very short")
        if r["repeated_chars"] > r["total_chars"] * 0.3:
            reasons.append("high repeat ratio")
        if r["replacement_chars"] > 10:
            reasons.append(f"{r['replacement_chars']} replacement chars")
        if r["excessive_punct"] > r["total_chars"] * 0.2:
            reasons.append("excessive punctuation")
        if r["empty_lines"] > r["num_lines"] * 0.5:
            reasons.append(f"{r['empty_lines']}/{r['num_lines']} lines empty")
        if r["mixed_script_ratio"] < 0.01 and r["total_chars"] > 100:
            reasons.append("very low Bengali content")
        if reasons:
            flags += 1
            summary.append(f"  {r['filename']}")
            summary.append(f"    Score: {r['quality_score']}  Issues: {', '.join(reasons)}")

    if flags == 0:
        summary.append("  No suspicious files detected.")

    summary.append("")
    summary.append("--- METRIC DESCRIPTIONS ---")
    summary.append("  Total Chars        : Overall character count in OCR output.")
    summary.append("  Lines              : Number of newline-separated lines.")
    summary.append("  Bengali Chars      : Characters in Bengali Unicode block (U+0980–U+09FF).")
    summary.append("  English Chars      : ASCII alphabetic characters (a-z, A-Z).")
    summary.append("  Numeric Count      : Digit characters (0-9).")
    summary.append("  Empty Lines        : Lines with only whitespace.")
    summary.append("  Repeated Chars     : Runs of the same character 5+ times.")
    summary.append("  Excessive Punct    : Runs of 4+ consecutive punctuation marks.")
    summary.append("  Replacement Chars  : Count of �, ?, □, and U+FFFD.")
    summary.append("  Mixed Script Ratio : Bengali chars / non-Bengali chars.")
    summary.append("  Quality Score      : Composite 0-100 (higher = better OCR).")
    summary.append("")
    summary.append(f"Report generated: ocr_error_report.csv")
    summary.append(f"Full details in: {OUTPUT_CSV}")

    Path(SUMMARY_FILE).write_text("\n".join(summary), encoding="utf-8")
    print(f"Summary saved to {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
