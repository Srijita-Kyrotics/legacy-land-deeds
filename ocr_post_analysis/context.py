"""
context.py — N-gram context analysis for word usage patterns.
"""

from collections import defaultdict, Counter
from dataclasses import dataclass, field

from . import config
from .tokenizer import WordToken


@dataclass
class NGramRecord:
    ngram: tuple[str, ...]
    count: int
    pages: set[int] = field(default_factory=set)


@dataclass
class WordContext:
    word: str
    left_bigrams: list[tuple[str, str]]
    right_bigrams: list[tuple[str, str]]
    left_trigrams: list[tuple[str, str, str]]
    right_trigrams: list[tuple[str, str, str]]
    total_occurrences: int


class ContextAnalyzer:
    """Analyse word context using n-grams from token streams."""

    def __init__(self, cfg=None):
        self.cfg = cfg or config
        self._ngrams: dict[tuple[str, ...], NGramRecord] = {}

    def build(self, tokens: list[WordToken]):
        """Build n-gram index from a list of WordTokens."""
        self._ngrams = {}
        words = [t.word for t in tokens]

        max_n = self.cfg.CONTEXT_N
        counts: dict[tuple[str, ...], int] = defaultdict(int)
        pages: dict[tuple[str, ...], set[int]] = defaultdict(set)

        for n in range(2, max_n + 1):
            for i in range(len(words) - n + 1):
                ngram = tuple(words[i:i + n])
                counts[ngram] += 1
                pages[ngram].add(tokens[i].page)

        for ngram, cnt in counts.items():
            if cnt >= self.cfg.CONTEXT_MIN_COUNT:
                self._ngrams[ngram] = NGramRecord(
                    ngram=ngram,
                    count=cnt,
                    pages=pages[ngram],
                )

    @property
    def bigrams(self) -> list[NGramRecord]:
        return [r for r in self._ngrams.values() if len(r.ngram) == 2]

    @property
    def trigrams(self) -> list[NGramRecord]:
        return [r for r in self._ngrams.values() if len(r.ngram) == 3]

    def get_context(self, word: str, tokens: list[WordToken]) -> WordContext:
        """Collect local n-gram context for a specific word."""
        left_bigrams: list[tuple[str, str]] = []
        right_bigrams: list[tuple[str, str]] = []
        left_trigrams: list[tuple[str, str, str]] = []
        right_trigrams: list[tuple[str, str, str]] = []
        occurrences = 0

        words = [t.word for t in tokens]
        for i, w in enumerate(words):
            if w != word:
                continue
            occurrences += 1
            # Left bigram
            if i >= 1:
                left_bigrams.append((words[i - 1], w))
            # Right bigram
            if i < len(words) - 1:
                right_bigrams.append((w, words[i + 1]))
            # Left trigram
            if i >= 2:
                left_trigrams.append((words[i - 2], words[i - 1], w))
            # Right trigram
            if i < len(words) - 2:
                right_trigrams.append((w, words[i + 1], words[i + 2]))

        return WordContext(
            word=word,
            left_bigrams=left_bigrams,
            right_bigrams=right_bigrams,
            left_trigrams=left_trigrams,
            right_trigrams=right_trigrams,
            total_occurrences=occurrences,
        )

    def context_anomaly_score(self, word: str, tokens: list[WordToken]) -> float:
        """Score how anomalous a word's context is (0 = normal, 1 = anomalous).

        Computes the fraction of surrounding n-grams that are rare
        (below the median n-gram frequency in the corpus).
        """
        ctx = self.get_context(word, tokens)
        if ctx.total_occurrences == 0:
            return 1.0

        all_ngrams = (
            [bg for bg in ctx.left_bigrams + ctx.right_bigrams]
            + [tg for tg in ctx.left_trigrams + ctx.right_trigrams]
        )

        if not all_ngrams:
            return 0.5

        # Compute median n-gram frequency across the corpus
        freqs = [r.count for r in self._ngrams.values()]
        if not freqs:
            return 0.5
        median_freq = sorted(freqs)[len(freqs) // 2]

        rare_count = 0
        for ng in all_ngrams:
            record = self._ngrams.get(ng)
            count = record.count if record else 0
            if count < median_freq:
                rare_count += 1

        return rare_count / max(len(all_ngrams), 1)
