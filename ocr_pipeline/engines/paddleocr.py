from pathlib import Path

from .base import OCREngine, OCRResult


class PaddleOCREngine(OCREngine):
    @property
    def name(self) -> str:
        return "paddleocr"

    def process(self, image_path: Path) -> OCRResult:
        # TODO: Implement PaddleOCR integration
        # from paddleocr import PaddleOCR
        # ocr = PaddleOCR(use_angle_cls=True, lang='en')
        # result = ocr.ocr(str(image_path))
        # ...
        return OCRResult(
            text="",
            confidence=None,
            processing_time_ms=0.0,
            error="Not implemented yet",
        )
