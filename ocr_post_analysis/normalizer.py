"""
normalizer.py — Normalise OCR text (Unicode, whitespace, punctuation).
"""

import re
import unicodedata

from . import config


# Bengali punctuation to strip
BENGALI_PUNCTUATION = set(
    "।॥॥‌‍৲৳৴৵৶৸৹"  # danda, double danda, rupee, etc.
)
ASCII_PUNCTUATION = set(r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~""")


class Normalizer:
    """Configurable text normalizer for OCR output."""

    def __init__(self, cfg=None):
        self.cfg = cfg or config

    def normalize(self, text: str) -> str:
        if self.cfg.NORMALIZE_UNICODE:
            text = unicodedata.normalize("NFC", text)
        if self.cfg.STRIP_LINE_NUMBERS:
            text = self._strip_line_numbers(text)
        if self.cfg.STRIP_PUNCTUATION:
            text = self._strip_punctuation(text)
        if self.cfg.COLLAPSE_WHITESPACE:
            text = self._collapse_whitespace(text)
        return text.strip()

    @staticmethod
    def _strip_line_numbers(text: str) -> str:
        """Remove leading digit+period/dash patterns (e.g. '1. ', '2- ')."""
        return re.sub(r"^\d+[.\-)]\s*", "", text, flags=re.MULTILINE)

    @staticmethod
    def _strip_punctuation(text: str) -> str:
        chars = []
        for ch in text:
            if ch in BENGALI_PUNCTUATION or ch in ASCII_PUNCTUATION:
                if ch == "'":  # keep apostrophe within words
                    chars.append(ch)
                else:
                    chars.append(" ")
            else:
                chars.append(ch)
        return "".join(chars)

    @staticmethod
    def _collapse_whitespace(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()
