"""
tokenizer.py — Extract Bengali words with line/page tracking.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass

from . import config

BENGALI_RE = re.compile(r"[\u0980-\u09FF]")


@dataclass(frozen=True)
class WordToken:
    word: str
    line: int
    page: int
    col: int  # token position within the line


class Tokenizer:
    """Extract clean word tokens from normalised OCR text."""

    def __init__(self, cfg=None):
        self.cfg = cfg or config
        self._bengali_only = cfg.BENGALI_ONLY
        self._include_english = cfg.INCLUDE_ENGLISH
        self._min_len = cfg.MIN_WORD_LENGTH

    def tokenize(self, text: str, page: int = 1) -> list[WordToken]:
        tokens: list[WordToken] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            for col, raw in enumerate(line.split(), start=1):
                cleaned = self._clean(raw)
                if cleaned is not None:
                    tokens.append(WordToken(cleaned, lineno, page, col))
        return tokens

    def _clean(self, token: str) -> str | None:
        bengali_chars = [c for c in token if "\u0980" <= c <= "\u09FF"]

        if self._bengali_only:
            if len(bengali_chars) < self._min_len:
                return None
            return "".join(bengali_chars)

        # Mixed mode — keep token if it has enough Bengali OR is English
        english_chars = [c for c in token if c.isascii() and c.isalpha()]
        if len(bengali_chars) >= self._min_len:
            return "".join(bengali_chars)
        if self._include_english and len(english_chars) >= self._min_len:
            return "".join(english_chars).lower()
        return None
