"""
pipeline.py — Orchestrator for the full post-OCR analysis pipeline.

Pipeline:
  1. Normalise OCR text
  2. Tokenise into words
  3. Build frequency vocabulary
  4. Compute pairwise similarity
  5. Cluster similar words
  6. Analyse n-gram context
  7. Load land-record dictionary
  8. Score correction candidates
  9. Generate reports (vocabulary, pairs, candidates, summary)
"""

import os
import sys
from pathlib import Path

from . import config
from .normalizer import Normalizer
from .tokenizer import Tokenizer
from .vocabulary import Vocabulary
from .similarity import SimilarityEngine
from .clusterer import ClusterEngine
from .context import ContextAnalyzer
from .dictionary import LandDictionary
from .scorer import ConfidenceScorer
from .reporter import ReportGenerator


def run(cfg=None):
    if cfg is None:
        cfg = config
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    # ── Input files ────────────────────────────────────────────────────
    txt_files = sorted(Path(cfg.INPUT_FOLDER).glob("*.txt"))
    if not txt_files:
        print(f"No .txt files found in {cfg.INPUT_FOLDER}")
        sys.exit(1)
    print(f"Found {len(txt_files)} OCR text file(s)")

    # ── Initialise components ──────────────────────────────────────────
    normalizer = Normalizer(cfg)
    tokenizer = Tokenizer(cfg)
    vocab = Vocabulary(cfg)
    sim_engine = SimilarityEngine(cfg)
    clusterer = ClusterEngine(cfg)
    context = ContextAnalyzer(cfg)
    dictionary = LandDictionary(cfg=cfg)
    reporter = ReportGenerator(cfg=cfg)

    # ── Process all files ──────────────────────────────────────────────
    all_tokens = []
    for fp in txt_files:
        print(f"  Reading {fp.name}")
        raw_text = fp.read_text(encoding="utf-8")
        cleaned = normalizer.normalize(raw_text)
        page_num = _extract_page(fp.name)
        tokens = tokenizer.tokenize(cleaned, page=page_num)
        all_tokens.extend(tokens)

    print(f"  Total tokens extracted: {len(all_tokens)}")

    # ── 1. Vocabulary ──────────────────────────────────────────────────
    vocab.build(all_tokens)
    print(f"  Unique words: {vocab.total_words}")

    # ── 2. Similarity ──────────────────────────────────────────────────
    pairs = sim_engine.compare(vocab.words)
    print(f"  Similar pairs (>={cfg.SIMILARITY_THRESHOLD}%): {len(pairs)}")

    # ── 3. Clustering ──────────────────────────────────────────────────
    clusters = clusterer.cluster(pairs)
    print(f"  Word clusters: {len(clusters)}")

    # ── 4. Context ─────────────────────────────────────────────────────
    context.build(all_tokens)
    print(f"  N-grams recorded: {len(context._ngrams)}")

    # ── 5. Dictionary ──────────────────────────────────────────────────
    dictionary.load()
    print(f"  Dictionary terms: {dictionary.count}")

    # ── 6. Scoring ─────────────────────────────────────────────────────
    scorer = ConfidenceScorer(vocab, pairs, context, dictionary, all_tokens, cfg)
    candidates = scorer.score_all()
    print(f"  Correction candidates: {len(candidates)}")

    # ── 7. Reports ─────────────────────────────────────────────────────
    reporter.write_vocabulary(vocab)
    reporter.write_similarity_pairs(pairs)
    reporter.write_candidates(candidates)
    reporter.write_summary(vocab, pairs, clusters, candidates, txt_files)

    print("Pipeline complete.")


def _extract_page(filename: str) -> int:
    """Try to extract page number from filename e.g. '..._page_1.txt'."""
    import re
    m = re.search(r"_page_(\d+)", filename)
    return int(m.group(1)) if m else 1


if __name__ == "__main__":
    run()
