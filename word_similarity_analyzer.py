"""
word_similarity_analyzer.py — OCR Consistency & Correction Pipeline.

Pipeline:
  Image → OCR → Extract All Words → Find Similar Words
  → Cluster Similar Words → Correct Low-confidence Words → Final Text

Usage:
    python word_similarity_analyzer.py

Configurable via constants at the top of the file.

Outputs (in OUTPUT_DIR):
    word_frequency.csv   — Every unique word with count and pages
    word_clusters.csv    — Similar-word pairs grouped by cluster
    word_summary.txt     — Human-readable report
    corrections_applied.csv  — Every correction made
    corrected/              — Corrected text files (one per input file)
"""

import csv
import re
import os
from pathlib import Path
from collections import defaultdict

from rapidfuzz import fuzz, distance

# ═══════════════════════════════════════════════════════════════════════
#  Config
# ═══════════════════════════════════════════════════════════════════════

INPUT_FOLDER = Path("ocr_original")
SIMILARITY_THRESHOLD = 85  # 0-100, pairs must exceed this to cluster
MIN_WORD_LENGTH = 2        # skip single-char fragments (noise from poor OCR)
MIN_FREQUENCY = 1          # minimum occurrences to include in analysis
OVERWRITE = False
OUTPUT_DIR = Path("output")
PRINT_SAMPLE_LINES = 3     # how many context lines per variant to show in summary

# ── Correction config ──────────────────────────────────────────────────
CORRECT_TEXT = True              # apply corrections & produce final text
CORRECTION_MIN_RATIO = 0.5       # max freq_ratio (variant/canonical) to correct
CORRECTION_MIN_SIMILARITY = 85   # min similarity_fuzz to correct
OUTPUT_CORRECTED_DIR = OUTPUT_DIR / "corrected"

# ═══════════════════════════════════════════════════════════════════════

BENGALI_RE = re.compile(r"[\u0980-\u09FF]+")


# ── Helpers ─────────────────────────────────────────────────────────────


def is_bengali_char(ch: str) -> bool:
    """Check if a single character is in the Bengali Unicode block."""
    return "\u0980" <= ch <= "\u09FF"


def extract_bengali_words(text: str) -> list[tuple[str, int, int]]:
    """Return list of (word, line_number, page_number).

    Only tokens containing at least MIN_WORD_LENGTH Bengali characters
    are kept.
    """
    hits: list[tuple[str, int, int]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        raw_tokens = line.strip().split()
        for token in raw_tokens:
            bengali_chars = [ch for ch in token if is_bengali_char(ch)]
            if len(bengali_chars) < MIN_WORD_LENGTH:
                continue
            # Reconstruct token from only Bengali characters
            clean = "".join(bengali_chars)
            hits.append((clean, lineno, 1))  # page=1 for single-file
    return hits


def build_frequency(
    words: list[tuple[str, int, int]],
) -> tuple[dict[str, int], dict[str, set[int]]]:
    """Return (word->count, word->{page_numbers})."""
    counts: dict[str, int] = defaultdict(int)
    pages: dict[str, set[int]] = defaultdict(set)
    for w, _lineno, page in words:
        counts[w] += 1
        pages[w].add(page)
    return dict(counts), dict(pages)


def build_line_index(
    words: list[tuple[str, int, int]],
) -> dict[str, list[int]]:
    """Return word->[line_numbers] for context display."""
    idx: dict[str, list[int]] = defaultdict(list)
    for w, lineno, _page in words:
        idx[w].append(lineno)
    return dict(idx)


# ── Clustering ──────────────────────────────────────────────────────────


def find_clusters(
    unique_words: list[str],
    threshold: int = SIMILARITY_THRESHOLD,
) -> list[set[str]]:
    """Greedy single-linkage clustering by max(fuzz_ratio, lev_similarity)."""
    used: set[int] = set()
    clusters: list[set[str]] = []

    for i, a in enumerate(unique_words):
        if i in used:
            continue
        cluster: set[str] = {a}
        used.add(i)
        for j, b in enumerate(unique_words):
            if j in used or a == b:
                continue
            fuzz_score = fuzz.ratio(a, b)
            lev_score = distance.Levenshtein.normalized_similarity(a, b) * 100
            if max(fuzz_score, lev_score) >= threshold:
                cluster.add(b)
                used.add(j)

        if len(cluster) > 1:
            clusters.append(cluster)
        else:
            used.discard(i)  # singleton — release for future inspection
    return clusters


# ── Ranking ─────────────────────────────────────────────────────────────


def rank_cluster(
    cluster: set[str],
    counts: dict[str, int],
    pages: dict[str, set[int]],
) -> list[dict]:
    """Return ranked variant rows for one cluster.

    The most frequent word is designated *canonical*; every other word
    in the cluster is a variant.
    """
    sorted_words = sorted(cluster, key=lambda w: counts.get(w, 0), reverse=True)
    canonical = sorted_words[0]
    rows: list[dict] = []
    for w in sorted_words:
        if w == canonical:
            continue
        fuzz_ratio = fuzz.ratio(canonical, w)
        lev_norm = distance.Levenshtein.normalized_similarity(canonical, w) * 100
        lev_dist = distance.Levenshtein.distance(canonical, w)

        # Levenshtein-normalized: 1 - dist / max(len1, len2)
        rows.append({
            "canonical": canonical,
            "variant": w,
            "similarity_fuzz": round(fuzz_ratio, 2),
            "similarity_lev": round(lev_norm, 2),
            "lev_distance": lev_dist,
            "freq_canonical": counts.get(canonical, 0),
            "freq_variant": counts.get(w, 0),
            "freq_ratio": round(counts.get(w, 0) / max(counts.get(canonical, 0), 1), 4),
            "pages": ";".join(str(p) for p in sorted(pages.get(w, set()))),
        })
    return rows


# ── Context extraction ─────────────────────────────────────────────────


def get_sample_lines(
    text: str,
    word: str,
    line_index: dict[str, list[int]],
    n: int = PRINT_SAMPLE_LINES,
) -> list[str]:
    """Return up to *n* sample lines where *word* appears."""
    lines = text.splitlines()
    sample = []
    for line_no in line_index.get(word, [])[:n]:
        if 1 <= line_no <= len(lines):
            sample.append(f"    L{line_no:>4d} | {lines[line_no - 1].strip()}")
    return sample


# ── Correction ──────────────────────────────────────────────────────────


def build_correction_map(
    cluster_rows: list[dict],
) -> dict[str, str]:
    """Build {variant: canonical} map for low-confidence variants.

    Only correct when:
      - similarity_fuzz >= CORRECTION_MIN_SIMILARITY
      - freq_ratio <= CORRECTION_MIN_RATIO  (variant is meaningfully rarer)
      - freq_variant < freq_canonical
    """
    mapping: dict[str, str] = {}
    for r in cluster_rows:
        if r["similarity_fuzz"] >= CORRECTION_MIN_SIMILARITY:
            if r["freq_variant"] < r["freq_canonical"]:
                if r["freq_ratio"] <= CORRECTION_MIN_RATIO:
                    mapping[r["variant"]] = r["canonical"]
    return mapping


def apply_corrections(text: str, correction_map: dict[str, str]) -> str:
    """Replace variant Bengali words with their canonical forms in text.

    Operates token-by-token within each line: for every whitespace-delimited
    token, if its Bengali-only content matches a variant, the whole token is
    replaced with the canonical word.
    """
    out_lines: list[str] = []
    for line in text.splitlines():
        tokens = line.split()
        new_tokens: list[str] = []
        for token in tokens:
            bengali_part = "".join(ch for ch in token if is_bengali_char(ch))
            if bengali_part in correction_map:
                new_tokens.append(correction_map[bengali_part])
            else:
                new_tokens.append(token)
        out_lines.append(" ".join(new_tokens))
    return "\n".join(out_lines)


# ═══════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Collect all txt files
    txt_files = sorted(INPUT_FOLDER.glob("*.txt"))
    if not txt_files:
        print(f"No .txt files found in {INPUT_FOLDER}")
        return

    # ── Process the first file ──────────────────────────────────────────
    file_path = txt_files[0]
    print(f"Processing: {file_path.name}")
    text = file_path.read_text(encoding="utf-8")
    words = extract_bengali_words(text)
    counts, pages = build_frequency(words)
    line_index = build_line_index(words)

    # Frequency filter
    counts = {w: c for w, c in counts.items() if c >= MIN_FREQUENCY}
    pages = {w: pages[w] for w in counts}
    line_index = {w: line_index[w] for w in counts}

    print(f"  Unique Bengali words: {len(counts)}")

    # ── 1. Word frequency CSV ──────────────────────────────────────────
    freq_path = OUTPUT_DIR / "word_frequency.csv"
    if not freq_path.exists() or OVERWRITE:
        with open(freq_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["word", "frequency", "pages_appearing"])
            sorted_words = sorted(counts.items(), key=lambda x: -x[1])
            for w, c in sorted_words:
                writer.writerow([w, c, ";".join(str(p) for p in sorted(pages[w]))])
        print(f"  Wrote {freq_path}  ({len(counts)} words)")
    else:
        print(f"  Skipped {freq_path} (exists, OVERWRITE=False)")

    # ── 2. Clustering ──────────────────────────────────────────────────
    unique_words = list(counts.keys())
    clusters = find_clusters(unique_words, threshold=SIMILARITY_THRESHOLD)
    print(f"  Clusters found: {len(clusters)}  (threshold={SIMILARITY_THRESHOLD}%)")

    # ── 3. Clusters CSV ────────────────────────────────────────────────
    cluster_rows: list[dict] = []
    for cl in clusters:
        cluster_rows.extend(rank_cluster(cl, counts, pages))

    # Sort by descending fuzz similarity
    cluster_rows.sort(key=lambda r: -r["similarity_fuzz"])

    clust_path = OUTPUT_DIR / "word_clusters.csv"
    with open(clust_path, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "canonical", "variant",
            "similarity_fuzz", "similarity_lev", "lev_distance",
            "freq_canonical", "freq_variant", "freq_ratio",
            "pages",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cluster_rows)
    print(f"  Wrote {clust_path}  ({len(cluster_rows)} variant pairs)")

    # ── 4. Summary ─────────────────────────────────────────────────────
    summary_path = OUTPUT_DIR / "word_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"{'='*60}\n")
        f.write(f"  Word Similarity & OCR Consistency Analysis\n")
        f.write(f"{'='*60}\n\n")
        f.write(f"File                : {file_path.name}\n")
        f.write(f"Unique Bengali words: {len(counts)}\n")
        f.write(f"Clusters found      : {len(clusters)}\n")
        f.write(f"Variant pairs       : {len(cluster_rows)}\n")
        f.write(f"Similarity threshold: {SIMILARITY_THRESHOLD}%\n")
        f.write(f"Min word length     : {MIN_WORD_LENGTH}\n")
        f.write(f"Min frequency       : {MIN_FREQUENCY}\n\n")

        # Top-20 most frequent
        f.write(f"{'─'*40}\n")
        f.write("Top 20 most frequent words\n")
        f.write(f"{'─'*40}\n")
        top20 = sorted(counts.items(), key=lambda x: -x[1])[:20]
        for w, c in top20:
            f.write(f"  {c:>5}  {w}\n")
        f.write("\n")

        # All clusters with context
        f.write(f"{'─'*60}\n")
        f.write(f"All variant clusters ({len(clusters)})\n")
        f.write(f"{'─'*60}\n\n")

        # Re-group rows by canonical for cluster-level display
        from itertools import groupby
        key_fn = lambda r: r["canonical"]
        for canon, group in groupby(sorted(cluster_rows, key=key_fn), key=key_fn):
            rows = list(group)
            freq_c = rows[0]["freq_canonical"]
            f.write(f"  [{canon}]  (frequency={freq_c})\n")
            for r in rows:
                f.write(
                    f"    ~ {r['variant']:<15s}"
                    f"  fuzz={r['similarity_fuzz']:5.1f}%"
                    f"  lev={r['similarity_lev']:5.1f}%"
                    f"  dist={r['lev_distance']}"
                    f"  freq={r['freq_variant']}\n"
                )
                samples = get_sample_lines(text, r["variant"], line_index)
                for s in samples[:PRINT_SAMPLE_LINES]:
                    f.write(f"{s}\n")
                if samples:
                    f.write("\n")
            f.write("\n")

        f.write(f"{'='*60}\n")
        f.write("  End of report\n")
        f.write(f"{'='*60}\n")

    print(f"  Wrote {summary_path}")

    # ── 5. Correction ───────────────────────────────────────────────────
    if CORRECT_TEXT and cluster_rows:
        correction_map = build_correction_map(cluster_rows)
        corrected_text = apply_corrections(text, correction_map)

        # Write corrections log
        corr_log_path = OUTPUT_DIR / "corrections_applied.csv"
        with open(corr_log_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["original", "corrected", "count"])
            # Aggregate corrections by (original → corrected)
            agg: dict[tuple[str, str], int] = defaultdict(int)
            # Re-scan corrected text to count actual replacements
            for orig_line, corr_line in zip(text.splitlines(), corrected_text.splitlines()):
                orig_tokens = orig_line.split()
                corr_tokens = corr_line.split()
                for ot, ct in zip(orig_tokens, corr_tokens):
                    bengali_ot = "".join(ch for ch in ot if is_bengali_char(ch))
                    if bengali_ot in correction_map and ot != ct:
                        agg[(bengali_ot, correction_map[bengali_ot])] += 1
            for (orig, corr), cnt in sorted(agg.items(), key=lambda x: -x[1]):
                writer.writerow([orig, corr, cnt])
        print(f"  Wrote {corr_log_path}  ({len(agg)} unique corrections)")

        # Write corrected text file
        os.makedirs(OUTPUT_CORRECTED_DIR, exist_ok=True)
        corr_file_path = OUTPUT_CORRECTED_DIR / file_path.name
        if not corr_file_path.exists() or OVERWRITE:
            corr_file_path.write_text(corrected_text, encoding="utf-8")
            print(f"  Wrote {corr_file_path}")
        else:
            print(f"  Skipped {corr_file_path} (exists, OVERWRITE=False)")

        # Show corrections in summary
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(f"\n{'─'*60}\n")
            f.write(f"Corrections applied ({len(agg)} unique)\n")
            f.write(f"{'─'*60}\n\n")
            for (orig, corr), cnt in sorted(agg.items(), key=lambda x: -x[1]):
                f.write(f"  {orig:<12s} → {corr:<12s}  (×{cnt})\n")
            f.write("\n")

    print("Done.")


if __name__ == "__main__":
    main()
