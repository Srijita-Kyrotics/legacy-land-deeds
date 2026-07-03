"""
PaddleOCR Layout Detection (PP-StructureV3) — Document layout analysis
from the PaddleOCR ecosystem.

Uses PPStructure to detect tables, text blocks, and figures.
"""

import time
from pathlib import Path

import cv2

from .base import LayoutElement, LayoutModel, LayoutOutput

try:
    from paddleocr import PPStructure

    _PADDLE_AVAILABLE = True
except ImportError:
    _PADDLE_AVAILABLE = False


# Mapping from PP-Structure type strings to our canonical labels
_PADDLE_LABEL_MAP = {
    "table": "table",
    "text": "text",
    "figure": "figure",
    "equation": "figure",
    "header": "text",
    "footer": "text",
    "reference": "text",
    "title": "title",
    "list": "list",
}


class PaddleLayoutModel(LayoutModel):
    def __init__(self, lang: str = "ch", use_gpu: bool | None = None,
                 confidence_threshold: float = 0.3):
        if not _PADDLE_AVAILABLE:
            raise ImportError(
                "PaddleOCR is required. Install with: pip install paddleocr"
            )
        self.lang = lang
        self.confidence_threshold = confidence_threshold
        self.engine = PPStructure(
            lang=lang,
            use_gpu=use_gpu if use_gpu is not None else False,
            layout_model_dir=None,  # uses default
            table_model_dir=None,
            ocr_model_dir=None,
            show_log=False,
        )

    @property
    def name(self) -> str:
        return "paddle_layout"

    def detect(self, image_path: Path) -> LayoutOutput:
        start = time.perf_counter()
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                return LayoutOutput(
                    image_path=str(image_path), image_width=0, image_height=0,
                    model_name=self.name, error=f"Failed to load {image_path}",
                )
            h, w = image.shape[:2]

            # PPStructure expects a file path or numpy array
            result = self.engine(str(image_path))

            elements = []
            for item in result:
                label = item.get("type", "text")
                confidence = item.get("confidence", item.get("score", 1.0))
                if confidence < self.confidence_threshold:
                    continue

                canonical = _PADDLE_LABEL_MAP.get(label, "text")
                bbox_raw = item.get("bbox", None)

                if bbox_raw is not None and len(bbox_raw) == 4:
                    x1, y1, x2, y2 = bbox_raw
                    # Ensure we have ints
                    elements.append(LayoutElement(
                        bbox=(int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                        confidence=round(float(confidence), 4),
                        label=canonical,
                    ))

            elapsed = (time.perf_counter() - start) * 1000
            return LayoutOutput(
                image_path=str(image_path),
                image_width=w, image_height=h,
                elements=elements,
                processing_time_ms=round(elapsed, 2),
                model_name=self.name,
            )

        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            return LayoutOutput(
                image_path=str(image_path), image_width=0, image_height=0,
                model_name=self.name, processing_time_ms=round(elapsed, 2),
                error=str(e),
            )
