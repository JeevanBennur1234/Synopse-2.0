"""Optional normalized Tesseract adapter."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytesseract
from PIL import Image

from app.ocr.base import BaseOCREngine, OCRResult, OCRWord

if os.environ.get("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
elif Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe").exists():
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def _group_words_to_text(words: list[OCRWord]) -> str:
    if not words:
        return ""
    ordered = sorted(words, key=lambda item: (item.y, item.x))
    lines: list[list[OCRWord]] = []
    for word in ordered:
        center = word.y + word.h / 2.0
        target = next(
            (
                group
                for group in lines
                if abs(center - (group[0].y + group[0].h / 2.0)) <= max(4.0, min(word.h, group[0].h) * 0.6)
            ),
            None,
        )
        if target is None:
            lines.append([word])
        else:
            target.append(word)
    lines.sort(key=lambda group: (min(item.y for item in group), min(item.x for item in group)))
    return "\n".join(
        " ".join(word.text for word in sorted(group, key=lambda item: item.x))
        for group in lines
    )


class TesseractOCREngine(BaseOCREngine):
    name = "tesseract"

    def is_available(self) -> bool:
        try:
            pytesseract.get_tesseract_version()
            return True
        except Exception:
            return False

    def extract(self, image: Image.Image, page_index: int = 0, *, timeout: float = 8.0, config: str = "") -> OCRResult:
        started = time.perf_counter()
        warnings: list[str] = []
        words: list[OCRWord] = []
        if not self.is_available():
            return OCRResult(
                engine=self.name,
                text="",
                words=[],
                page=page_index,
                processing_time=time.perf_counter() - started,
                warnings=["Tesseract OCR is unavailable."],
                metadata={"source_size": list(image.size), "granularity": "word"},
            )
        try:
            data = pytesseract.image_to_data(
                image,
                output_type=pytesseract.Output.DICT,
                config=config,
                timeout=max(0.5, float(timeout)),
            )
            for index, raw_text in enumerate(data.get("text", [])):
                text = str(raw_text).strip()
                if not text:
                    continue
                try:
                    conf = float(data["conf"][index])
                except (IndexError, KeyError, TypeError, ValueError):
                    conf = -1.0
                words.append(
                    OCRWord(
                        text=text,
                        x=max(0, int(data["left"][index])),
                        y=max(0, int(data["top"][index])),
                        w=max(1, int(data["width"][index])),
                        h=max(1, int(data["height"][index])),
                        confidence=max(0.0, min(1.0, conf / 100.0)) if conf >= 0 else None,
                        page=page_index,
                        source="tesseract",
                        granularity="word",
                        engine=self.name,
                    )
                )
        except Exception as exc:
            warnings.append(f"Tesseract OCR failed: {type(exc).__name__}.")

        confidences = [w.confidence for w in words if w.confidence is not None]
        return OCRResult(
            engine=self.name,
            text=_group_words_to_text(words),
            words=sorted(words, key=lambda item: (item.y, item.x)),
            page=page_index,
            processing_time=time.perf_counter() - started,
            warnings=warnings,
            metadata={
                "source_size": list(image.size),
                "granularity": "word",
                "average_confidence": (sum(confidences) / len(confidences)) if confidences else None,
            },
        )
