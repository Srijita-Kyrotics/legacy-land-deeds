"""
similarity.py — Pairwise word similarity using Levenshtein and RapidFuzz.
"""

from dataclasses import dataclass, field

from rapidfuzz import distance as fuzz_dist
from rapidfuzz import fuzz

from . import config


@dataclass
class SimilarityPair:
    word_a: str
    word_b: str
    fuzz_ratio: float
    lev_similarity: float
    lev_distance: int


class SimilarityEngine:
    """Compute pairwise similarity between all unique words."""

    def __init__(self, cfg=None):
        self.cfg = cfg or config

    def compare(self, words: list[str]) -> list[SimilarityPair]:
        pairs: list[SimilarityPair] = []
        threshold = self.cfg.SIMILARITY_THRESHOLD
        n = len(words)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = words[i], words[j]
                fuzz_r = fuzz.ratio(a, b)
                lev_norm = fuzz_dist.Levenshtein.normalized_similarity(a, b) * 100
                lev_dist = fuzz_dist.Levenshtein.distance(a, b)

                best = fuzz_r if self.cfg.USE_FUZZ_RATIO else 0
                if self.cfg.USE_LEVENSHTEIN:
                    best = max(best, lev_norm)

                if best >= threshold:
                    pairs.append(SimilarityPair(
                        word_a=a, word_b=b,
                        fuzz_ratio=round(fuzz_r, 2),
                        lev_similarity=round(lev_norm, 2),
                        lev_distance=lev_dist,
                    ))
        return pairs
