"""
Microsoft Table Transformer (TATR) — Detection model for table structures.

Uses the Hugging Face transformers implementation of DETR fine-tuned
on the PubTables-1M dataset for table detection.

Model: microsoft/table-transformer-detection
"""

import time
from pathlib import Path

import cv2
import numpy as np

from .base import LayoutElement, LayoutModel, LayoutOutput

try:
    import torch
    from transformers import TableTransformerForObjectDetection, DetrImageProcessor

    _TATR_AVAILABLE = True
except ImportError:
    _TATR_AVAILABLE = False


class TableTransformerModel(LayoutModel):
    def __init__(self, model_name: str = "microsoft/table-transformer-detection",
                 device: str | None = None,
                 confidence_threshold: float = 0.08):
        if not _TATR_AVAILABLE:
            raise ImportError(
                "table-transformer requires torch and transformers. "
                "Install with: pip install torch transformers"
            )
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.processor = DetrImageProcessor.from_pretrained(model_name)
        self.model = TableTransformerForObjectDetection.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()
        self._model_name = model_name

    @property
    def name(self) -> str:
        return "table_transformer"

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
            inputs = self.processor(images=image_rgb, return_tensors="pt").to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)

            target_sizes = torch.tensor([[h, w]])
            results = self.processor.post_process_object_detection(
                outputs, threshold=self.confidence_threshold, target_sizes=target_sizes
            )[0]

            elements = []
            for box, score, label_id in zip(results["boxes"], results["scores"], results["labels"]):
                x1, y1, x2, y2 = box.tolist()
                bx, by = int(x1), int(y1)
                bw, bh = int(x2 - x1), int(y2 - y1)
                label = self.model.config.id2label[label_id.item()]
                elements.append(LayoutElement(
                    bbox=(bx, by, bw, bh),
                    confidence=round(score.item(), 4),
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
