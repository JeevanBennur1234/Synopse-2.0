"""Common OCR engine interfaces and normalized evidence."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from PIL import Image


@dataclass
class OCRWord:
    text: str
    x: int
    y: int
    w: int
    h: int
    confidence: float | None = None
    page: int = 0
    source: str = "ocr"
    polygon: list[list[int]] | None = None
    granularity: str = "word"
    engine: str | None = None


@dataclass
class OCRResult:
    engine: str
    text: str
    words: list[OCRWord]
    page: int = 0
    processing_time: float = 0.0
    warnings: list[str] = field(default_factory=list)
    fields: dict[str, list[str]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseOCREngine(ABC):
    name = "base"

    @abstractmethod
    def extract(self, image: Image.Image, page_index: int = 0) -> OCRResult:
        raise NotImplementedError

    @abstractmethod
    def is_available(self) -> bool:
        raise NotImplementedError
