"""
reporter.py — Generate CSV and text reports from analysis results.
"""

import csv
import os
from pathlib import Path

from . import config
from .vocabulary import Vocabulary
from .similarity import SimilarityPair
from .clusterer import WordCluster
from .scorer import CorrectionCandidate


class ReportGenerator:
    """Write vocabulary, similarity, and correction-candidate CSVs."""

    def __init__(self, output_dir: Path | None = None, cfg=None):
        self.cfg = cfg or config
        self.output_dir = output_dir or self.cfg.OUTPUT_DIR

    def _path(self, filename: str) -> Path:
        return self.output_dir / filename

    def write_vocabulary(self, vocab: Vocabulary, overwrite: bool | None = None):
        path = self._path(self.cfg.VOCABULARY_FILE)
        if path.exists() and not (overwrite if overwrite is not None else self.cfg.OVERWRITE):
            print(f"  Skipped {path.name} (exists)")
            return
        os.makedirs(self.output_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["word", "frequency", "pages"])
            for entry in vocab.iter_by_freq():
                pages_str = ";".join(str(p) for p in sorted(entry.pages))
                writer.writerow([entry.word, entry.frequency, pages_str])
        print(f"  Wrote {path.name}  ({vocab.total_words} words)")

    def write_similarity_pairs(
        self, pairs: list[SimilarityPair], overwrite: bool | None = None,
    ):
        path = self._path(self.cfg.SIMILARITY_FILE)
        if path.exists() and not (overwrite if overwrite is not None else self.cfg.OVERWRITE):
            print(f"  Skipped {path.name} (exists)")
            return
        os.makedirs(self.output_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["word_a", "word_b", "fuzz_ratio", "lev_similarity", "lev_distance"])
            for p in pairs:
                writer.writerow([p.word_a, p.word_b, p.fuzz_ratio, p.lev_similarity, p.lev_distance])
        print(f"  Wrote {path.name}  ({len(pairs)} pairs)")

    def write_candidates(
        self, candidates: list[CorrectionCandidate], overwrite: bool | None = None,
    ):
        path = self._path(self.cfg.CANDIDATES_FILE)
        if path.exists() and not (overwrite if overwrite is not None else self.cfg.OVERWRITE):
            print(f"  Skipped {path.name} (exists)")
            return
        os.makedirs(self.output_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "word", "frequency", "suggested_canonical",
                "similarity_score", "context_score",
                "dictionary_score", "frequency_score",
                "overall_confidence", "reason",
            ])
            for c in candidates:
                writer.writerow([
                    c.word, c.frequency, c.suggested_canonical or "",
                    c.similarity_score, c.context_score,
                    c.dictionary_score, c.frequency_score,
                    c.overall_confidence, c.reason,
                ])
        print(f"  Wrote {path.name}  ({len(candidates)} candidates)")

    def write_summary(
        self,
        vocab: Vocabulary,
        pairs: list[SimilarityPair],
        clusters: list[WordCluster],
        candidates: list[CorrectionCandidate],
        input_files: list[Path],
        overwrite: bool | None = None,
    ):
        path = self._path(self.cfg.SUMMARY_FILE)
        os.makedirs(self.output_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("=" * 60 + "\n")
            f.write("  Context-Aware Post-OCR Analysis — Summary\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Input files: {len(input_files)}\n")
            f.write(f"Total vocab words: {vocab.total_words}\n")
            f.write(f"Total tokens: {vocab.total_tokens}\n")
            f.write(f"Similarity pairs: {len(pairs)}\n")
            f.write(f"Word clusters: {len(clusters)}\n")
            f.write(f"Correction candidates: {len(candidates)}\n\n")

            f.write("Top 20 most frequent words:\n")
            f.write("-" * 40 + "\n")
            for entry in vocab.top_n(20):
                f.write(f"  {entry.frequency:>5}  {entry.word}\n")
            f.write("\n")

            if clusters:
                f.write("Word clusters:\n")
                f.write("-" * 40 + "\n")
                for i, cl in enumerate(clusters, 1):
                    f.write(f"  Cluster {i}: {', '.join(sorted(cl.words))}\n")
                    for p in cl.pairs:
                        f.write(f"    {p.word_a} ~ {p.word_b}  (fuzz={p.fuzz_ratio}%, lev={p.lev_similarity}%)\n")
                f.write("\n")

            if candidates:
                f.write("Top 20 correction candidates (highest confidence):\n")
                f.write("-" * 60 + "\n")
                for c in candidates[:20]:
                    f.write(
                        f"  {c.word:<15s} freq={c.frequency:<3d}"
                        f" score={c.overall_confidence:5.1f}"
                        f" → {c.suggested_canonical or '—':<12s}"
                        f" [{c.reason}]\n"
                    )
                f.write("\n")

            f.write("=" * 60 + "\n")
            f.write("End of report\n")
        print(f"  Wrote {path.name}")
