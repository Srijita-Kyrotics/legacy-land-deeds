import time
from pathlib import Path

from dotenv import load_dotenv
from google.cloud import vision

from .base import OCREngine, OCRResult

load_dotenv()


class GoogleVisionEngine(OCREngine):
    def __init__(self):
        self._client = vision.ImageAnnotatorClient()

    @property
    def name(self) -> str:
        return "google_vision"

    def process(self, image_path: Path) -> OCRResult:
        start = time.perf_counter()
        try:
            with open(image_path, "rb") as f:
                content = f.read()

            image = vision.Image(content=content)
            response = self._client.text_detection(image=image)

            elapsed = (time.perf_counter() - start) * 1000

            if response.error.message:
                return OCRResult(
                    text="",
                    confidence=None,
                    processing_time_ms=round(elapsed, 2),
                    error=response.error.message,
                )

            texts = response.text_annotations
            extracted = texts[0].description if texts else ""
            confidence = None
            if texts and texts[0].confidence:
                confidence = round(texts[0].confidence, 4)

            return OCRResult(
                text=extracted,
                confidence=confidence,
                processing_time_ms=round(elapsed, 2),
            )

        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            return OCRResult(
                text="",
                confidence=None,
                processing_time_ms=round(elapsed, 2),
                error=str(e),
            )
