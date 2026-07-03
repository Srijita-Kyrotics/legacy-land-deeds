from pathlib import Path

from .base import OCREngine, OCRResult


class bbOCREngine(OCREngine):
    @property
    def name(self) -> str:
        return "bbocr"

    def process(self, image_path: Path) -> OCRResult:
        # TODO: Implement bbOCR integration
        # ...
        return OCRResult(
            text="",
            confidence=None,
            processing_time_ms=0.0,
            error="Not implemented yet",
        )
