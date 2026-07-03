from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class LayoutElement:
    bbox: tuple[int, int, int, int]  # (x, y, w, h) in pixels
    confidence: float
    label: str  # e.g. "table", "text", "figure", "title", "list", "handwritten", "page"


@dataclass
class LayoutOutput:
    image_path: str
    image_width: int
    image_height: int
    elements: list[LayoutElement] = field(default_factory=list)
    processing_time_ms: float = 0.0
    model_name: str = ""
    error: str | None = None


class LayoutModel(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def detect(self, image_path: Path) -> LayoutOutput:
        ...
