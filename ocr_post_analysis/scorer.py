"""
scorer.py — Assign confidence scores to potential OCR errors.

Score components (each 0-1, weighted):
  - frequency:   rarer words → higher score (more likely error)
  - similarity:  higher similarity to a frequent word → higher score
  - context:     unusual n-gram context → higher score
  - dictionary:  unknown word → higher score

Final score = weighted sum × 100 → 0-100 range.
"""

from dataclasses import dataclass

from . import config
from .vocabulary import Vocabulary
from .similarity import SimilarityPair
from .context import ContextAnalyzer
from .dictionary import LandDictionary
from .tokenizer import WordToken


@dataclass
class CorrectionCandidate:
    word: str
    frequency: int
    suggested_canonical: str | None
    similarity_score: float
    context_score: float
    dictionary_score: float
    frequency_score: float
    overall_confidence: float
    reason: str


class ConfidenceScorer:
    """Score each low-frequency word as a potential OCR error."""

    def __init__(
        self,
        vocab: Vocabulary,
        pairs: list[SimilarityPair],
        context: ContextAnalyzer,
        dictionary: LandDictionary,
        tokens: list[WordToken],
        cfg=None,
    ):
        self.cfg = cfg or config
        self.vocab = vocab
        self.pairs = pairs
        self.context = context
        self.dictionary = dictionary
        self.tokens = tokens

    def _frequency_score(self, word: str) -> float:
        """Score based on frequency (rarer = higher score).

        Uses log-scaled score so that freq=1 maps to ~0.8, freq=2 → ~0.6,
        freq=4 → ~0.4, freq=10+ → near 0.
        """
        entry = self.vocab.get(word)
        if entry is None or entry.frequency == 0:
            return 1.0
        # log_2 based: freq=1 → ~0.8, freq=2 → ~0.6, freq=4 → ~0.4, freq=8 → ~0.2
        from math import log2
        score = 1.0 - (log2(entry.frequency) / max(log2(self.vocab.total_tokens + 1), 1))
        return max(0.0, min(1.0, score))

    def _best_similarity(self, word: str) -> tuple[float, str | None]:
        best_score = 0.0
        best_canonical: str | None = None
        for p in self.pairs:
            if p.word_a == word:
                score = max(p.fuzz_ratio, p.lev_similarity) / 100.0
                entry_b = self.vocab.get(p.word_b)
                freq_b = entry_b.frequency if entry_b else 0
                if score > best_score and freq_b > (self.vocab.get(word).frequency if self.vocab.get(word) else 0):
                    best_score = score
                    best_canonical = p.word_b
            elif p.word_b == word:
                score = max(p.fuzz_ratio, p.lev_similarity) / 100.0
                entry_a = self.vocab.get(p.word_a)
                freq_a = entry_a.frequency if entry_a else 0
                if score > best_score and freq_a > (self.vocab.get(word).frequency if self.vocab.get(word) else 0):
                    best_score = score
                    best_canonical = p.word_a
        return best_score, best_canonical

    def _dictionary_score(self, word: str) -> float:
        self.dictionary.load()
        return 1.0 - self.dictionary.match_ratio(word)

    def score_word(self, word: str) -> CorrectionCandidate | None:
        freq_score = self._frequency_score(word)
        sim_score, canonical = self._best_similarity(word)
        ctx_score = self.context.context_anomaly_score(word, self.tokens)
        dict_score = self._dictionary_score(word)

        overall = (
            self.cfg.SCORE_WEIGHT_FREQUENCY * freq_score
            + self.cfg.SCORE_WEIGHT_SIMILARITY * sim_score
            + self.cfg.SCORE_WEIGHT_CONTEXT * ctx_score
            + self.cfg.SCORE_WEIGHT_DICTIONARY * dict_score
        )
        overall_confidence = round(overall * 100, 2)

        if overall_confidence < self.cfg.SCORE_MIN_FOR_REPORT:
            return None

        parts = []
        if freq_score > 0.5:
            parts.append("low-frequency")
        if sim_score > 0.5 and canonical:
            parts.append(f"similar-to-{canonical}")
        if ctx_score > 0.5:
            parts.append("unusual-context")
        if dict_score > 0.5:
            parts.append("not-in-dictionary")

        entry = self.vocab.get(word)
        return CorrectionCandidate(
            word=word,
            frequency=entry.frequency if entry else 0,
            suggested_canonical=canonical,
            similarity_score=round(sim_score, 4),
            context_score=round(ctx_score, 4),
            dictionary_score=round(dict_score, 4),
            frequency_score=round(freq_score, 4),
            overall_confidence=overall_confidence,
            reason="; ".join(parts) if parts else "low-confidence",
        )

    def score_all(self) -> list[CorrectionCandidate]:
        candidates: list[CorrectionCandidate] = []
        for word in self.vocab.words:
            cand = self.score_word(word)
            if cand is not None:
                candidates.append(cand)
        candidates.sort(key=lambda c: -c.overall_confidence)
        return candidates
