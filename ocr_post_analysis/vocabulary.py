"""
vocabulary.py — Build vocabulary with word frequencies from tokenized text.
"""

from collections import defaultdict
from dataclasses import dataclass, field

from . import config
from .tokenizer import WordToken


@dataclass
class VocabEntry:
    word: str
    frequency: int = 0
    pages: set[int] = field(default_factory=set)
    lines: list[int] = field(default_factory=list)


class Vocabulary:
    """Frequency-based vocabulary built from WordToken lists."""

    def __init__(self, cfg=None):
        self.cfg = cfg or config
        self._entries: dict[str, VocabEntry] = {}

    def build(self, tokens: list[WordToken]):
        self._entries = {}
        freq: dict[str, int] = defaultdict(int)
        pages: dict[str, set[int]] = defaultdict(set)
        lines: dict[str, list[int]] = defaultdict(list)

        for t in tokens:
            freq[t.word] += 1
            pages[t.word].add(t.page)
            lines[t.word].append(t.line)

        self._entries = {
            word: VocabEntry(
                word=word,
                frequency=freq[word],
                pages=pages[word],
                lines=sorted(set(lines[word])),
            )
            for word in freq
            if freq[word] >= self.cfg.MIN_FREQUENCY
        }

    @property
    def words(self) -> list[str]:
        return sorted(self._entries.keys())

    @property
    def total_words(self) -> int:
        return len(self._entries)

    @property
    def total_tokens(self) -> int:
        return sum(e.frequency for e in self._entries.values())

    def get(self, word: str) -> VocabEntry | None:
        return self._entries.get(word)

    def iter_by_freq(self, reverse: bool = True):
        items = sorted(
            self._entries.values(), key=lambda e: e.frequency, reverse=reverse
        )
        yield from items

    def top_n(self, n: int = 20):
        return list(self.iter_by_freq())[:n]

    def get_all_entries(self) -> dict[str, VocabEntry]:
        return dict(self._entries)
