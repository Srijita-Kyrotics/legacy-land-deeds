"""
LayoutParser (Detectron2 PubLayNet) — Document layout detection using
a Detectron2 model trained on the PubLayNet dataset.

Detected labels: text, title, list, table, figure
"""

import time
from pathlib import Path

import cv2
import numpy as np

from .base import LayoutElement, LayoutModel, LayoutOutput

try:
    import layoutparser as lp

    _LP_AVAILABLE = True
except ImportError:
    _LP_AVAILABLE = False


# Default label map for PubLayNet
PUBLAYNET_LABELS = {
    0: "background",
    1: "text",
    2: "title",
    3: "list",
    4: "table",
    5: "figure",
}


class PublaynetModel(LayoutModel):
    def __init__(self, config_url: str = "lp://PubLayNet/faster_rcnn_r50_fpn_inference",
                 label_map: dict | None = None,
                 confidence_threshold: float = 0.5):
        if not _LP_AVAILABLE:
            raise ImportError(
                "layoutparser is required. Install with: pip install layoutparser"
            )
        self.confidence_threshold = confidence_threshold
        self.label_map = label_map or PUBLAYNET_LABELS
        self.model = lp.Detectron2LayoutModel(
            config_url,
            extra_config=["MODEL.ROI_HEADS.SCORE_THRESH_TEST", confidence_threshold],
            label_map=self.label_map,
        )

    @property
    def name(self) -> str:
        return "layoutparser"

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

            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            detected = self.model.detect(image_rgb)

            elements = []
            for block in detected:
                label = block.type or "text"
                score = getattr(block, "score", 1.0)
                x1 = int(block.block.x_1)
                y1 = int(block.block.y_1)
                x2 = int(block.block.x_2)
                y2 = int(block.block.y_2)
                elements.append(LayoutElement(
                    bbox=(x1, y1, x2 - x1, y2 - y1),
                    confidence=round(float(score), 4),
                    label=label,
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
