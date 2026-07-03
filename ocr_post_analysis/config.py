"""
config.py — All configurable constants for the post-OCR analysis framework.
"""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────
INPUT_FOLDER = Path("ocr_original")
OUTPUT_DIR = Path("output")
DICTIONARY_PATH = Path("land_terms.txt")
OVERWRITE = False

# ── Normalisation ──────────────────────────────────────────────────────
NORMALIZE_UNICODE = True        # NFC normalise Bengali
STRIP_PUNCTUATION = True        # remove Bengali/ASCII punctuation
COLLAPSE_WHITESPACE = True      # multiple spaces → single space
STRIP_LINE_NUMBERS = True       # remove leading line-number patterns

# ── Tokenisation ───────────────────────────────────────────────────────
MIN_WORD_LENGTH = 2             # skip single-char fragments
BENGALI_ONLY = True             # extract only Bengali-script words
INCLUDE_ENGLISH = False         # include English words (mixed-script docs)

# ── Similarity ─────────────────────────────────────────────────────────
SIMILARITY_THRESHOLD = 80       # 0-100; pairs below this are ignored
USE_FUZZ_RATIO = True           # RapidFuzz token_sort_ratio
USE_LEVENSHTEIN = True          # normalised Levenshtein distance

# ── Frequency / Vocabulary ─────────────────────────────────────────────
MIN_FREQUENCY = 1               # minimum occurrences for vocab inclusion

# ── Clustering ─────────────────────────────────────────────────────────
CLUSTER_MIN_SIZE = 2            # minimum words per cluster
CLUSTER_METHOD = "greedy"       # greedy single-linkage

# ── Context (n-gram) ───────────────────────────────────────────────────
CONTEXT_N = 3                   # max n-gram size (bigram=2, trigram=3)
CONTEXT_MIN_COUNT = 1           # min occurrences to record an n-gram
CONTEXT_WINDOW = 5              # words left/right for local context

# ── Confidence Scoring ─────────────────────────────────────────────────
SCORE_WEIGHT_FREQUENCY = 0.30
SCORE_WEIGHT_SIMILARITY = 0.25
SCORE_WEIGHT_CONTEXT = 0.20
SCORE_WEIGHT_DICTIONARY = 0.25
SCORE_MIN_FOR_REPORT = 50       # only report candidates ≥ this score

# ── Output files ───────────────────────────────────────────────────────
VOCABULARY_FILE = "vocabulary.csv"
SIMILARITY_FILE = "similarity_pairs.csv"
CANDIDATES_FILE = "correction_candidates.csv"
SUMMARY_FILE = "analysis_summary.txt"
