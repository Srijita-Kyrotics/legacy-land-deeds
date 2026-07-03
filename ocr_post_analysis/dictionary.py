"""
dictionary.py — Load and match against a custom Bengali land-record dictionary.
"""

from pathlib import Path

from . import config


class LandDictionary:
    """Load terms from a line-delimited text file and match against words."""

    def __init__(self, path: Path | None = None, cfg=None):
        self.cfg = cfg or config
        self._terms: set[str] = set()
        self._path = path or self.cfg.DICTIONARY_PATH
        self._loaded = False

    def load(self):
        if self._loaded:
            return
        if self._path and self._path.exists():
            raw = self._path.read_text(encoding="utf-8")
            self._terms = {
                line.strip()
                for line in raw.splitlines()
                if line.strip() and not line.strip().startswith("#")
            }
        self._loaded = True

    @property
    def terms(self) -> set[str]:
        self.load()
        return self._terms

    @property
    def count(self) -> int:
        return len(self.terms)

    def is_known(self, word: str) -> bool:
        return word in self.terms

    def match_ratio(self, word: str) -> float:
        """Return 1.0 if exact match, else the max fuzzy ratio against all terms."""
        if self.is_known(word):
            return 1.0
        from rapidfuzz import fuzz as rfuzz
        best = 0.0
        for term in self.terms:
            score = rfuzz.ratio(word, term) / 100.0
            if score > best:
                best = score
        return best
