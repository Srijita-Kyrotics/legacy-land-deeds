from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class OCRResult:
    text: str
    confidence: float | None
    processing_time_ms: float
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None


class OCREngine(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def process(self, image_path: Path) -> OCRResult:
        ...
