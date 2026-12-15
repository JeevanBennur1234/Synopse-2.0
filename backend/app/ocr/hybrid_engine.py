"""Hybrid OCR routing with lazy optional PaddleOCR and safe fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable

from PIL import Image

from app.ocr.base import OCRResult, OCRWord
from app.ocr.candidate_resolution import merge_words, resolve_field_evidence
from app.ocr.config import OCRConfig, get_ocr_config
from app.ocr.paddle_engine import PaddleOCREngine
from app.ocr.quality import assess_image_quality, needs_secondary_ocr, secondary_ocr_reasons
from app.ocr.tesseract_engine import TesseractOCREngine
from app.preprocessing.fields import extract


@dataclass
class HybridPageOutcome:
    mode: str
    engines_used: list[str]
    text: str
    words: list[dict[str, Any]]
    fields: dict[str, list[str]]
    paddle_words: list[dict[str, Any]] = field(default_factory=list)
    supplemental: list[dict[str, Any]] = field(default_factory=list)
    targeted_fields: list[dict[str, Any]] = field(default_factory=list)
    field_resolution: dict[str, dict[str, Any]] = field(default_factory=dict)
    trigger_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _ocr_word_to_dict(word: OCRWord, page_index: int) -> dict[str, Any]:
    return {
        "text": word.text,
        "page": page_index,
        "x": word.x,
        "y": word.y,
        "w": word.w,
        "h": word.h,
        "confidence": word.confidence,
        "source": word.source,
        "polygon": word.polygon,
        "granularity": word.granularity,
    }


class HybridOCREngine:
    def __init__(self, config: OCRConfig | None = None) -> None:
        self.config = config or get_ocr_config()
        self.tesseract = TesseractOCREngine()
        self.paddle = PaddleOCREngine(self.config)

    def extract_tesseract(self, image: Image.Image, page_index: int = 0) -> OCRResult:
        return self.tesseract.extract(image, page_index)

    def extract_paddle(
        self,
        image: Image.Image,
        page_index: int = 0,
        *,
        deadline: float | None = None,
    ) -> OCRResult:
        return self.paddle.extract(image, page_index, deadline=deadline)

    def is_paddle_available(self) -> bool:
        return self.paddle.is_available()

    def mode(self) -> str:
        return self.config.mode

    def run_page(
        self,
        image: Image.Image,
        page_index: int,
        *,
        deadline: float,
        tesseract_runner: Callable[[Image.Image, int, float], tuple[dict[str, Any] | None, list[dict[str, Any]], list[str]]] | None = None,
        table_metadata: dict[str, Any] | None = None,
    ) -> HybridPageOutcome:
        mode = self.mode()
        warnings: list[str] = []
        engines_used: list[str] = []
        image_quality = assess_image_quality(image)
        tess_candidate: dict[str, Any] | None = None

        if mode == "paddle":
            if self.is_paddle_available():
                paddle_deadline = min(deadline, time.monotonic() + self.config.paddle_timeout_seconds)
                paddle_result = self.extract_paddle(image, page_index, deadline=paddle_deadline)
                warnings.extend(f"Page {page_index}: {w}" for w in paddle_result.warnings)
                if paddle_result.words:
                    engines_used.append("paddle")
                    paddle_dicts = [_ocr_word_to_dict(w, page_index) for w in paddle_result.words]
                    paddle_fields = extract(paddle_result.text)
                    return HybridPageOutcome(
                        mode=mode,
                        engines_used=engines_used,
                        text=paddle_result.text,
                        words=paddle_dicts,
                        fields=paddle_fields,
                        paddle_words=paddle_dicts,
                        warnings=warnings,
                        metadata={
                            "paddle": paddle_result.metadata,
                            "image_quality": image_quality,
                        },
                    )
                warnings.append(
                    f"Page {page_index}: PaddleOCR returned no usable text; falling back to Tesseract."
                )
            else:
                warnings.append(
                    f"Page {page_index}: PaddleOCR is unavailable; falling back to Tesseract."
                )
            mode = "tesseract"

        if tesseract_runner is not None:
            tess_candidate, _, tess_warnings = tesseract_runner(image, page_index, deadline)
            warnings.extend(tess_warnings)
        else:
            tess_res = self.extract_tesseract(image, page_index)
            warnings.extend(f"Page {page_index}: {w}" for w in tess_res.warnings)
            tess_dicts = [_ocr_word_to_dict(w, page_index) for w in tess_res.words]
            tess_candidate = {
                "text": tess_res.text,
                "words": tess_dicts,
                "fields": extract(tess_res.text),
                "primary_fields": extract(tess_res.text),
                "supplemental": [],
                "targeted_fields": [],
            }

        if tess_candidate is not None:
            engines_used.append("tesseract")

        if self.config.mode == "tesseract":
            if tess_candidate is None:
                return HybridPageOutcome(
                    mode="tesseract",
                    engines_used=engines_used,
                    text="",
                    words=[],
                    fields={},
                    warnings=warnings,
                    metadata={"image_quality": image_quality},
                )
            sup_text = "\n".join(item["text"] for item in tess_candidate.get("supplemental", []) if item.get("text"))
            combined_text = "\n".join(part for part in (tess_candidate["text"], sup_text) if part)
            combined_words = list(tess_candidate["words"])
            for item in tess_candidate.get("supplemental", []):
                combined_words.extend(dict(w) for w in item.get("words", []))
            return HybridPageOutcome(
                mode="tesseract",
                engines_used=engines_used,
                text=combined_text,
                words=combined_words,
                fields=dict(tess_candidate.get("fields", {})),
                supplemental=list(tess_candidate.get("supplemental", [])),
                targeted_fields=list(tess_candidate.get("targeted_fields", [])),
                warnings=warnings,
                metadata={"image_quality": image_quality},
            )

        # Hybrid mode
        tess_words = list(tess_candidate["words"]) if tess_candidate else []
        tess_text = tess_candidate["text"] if tess_candidate else ""
        tess_fields = dict(tess_candidate.get("fields", {})) if tess_candidate else {}
        tess_primary_fields = dict(tess_candidate.get("primary_fields", tess_fields)) if tess_candidate else {}
        tess_disagreements = list(tess_candidate.get("disagreements", [])) if tess_candidate else []

        trigger_reasons = secondary_ocr_reasons(
            tess_text,
            tess_words,
            tess_fields,
            table_metadata=table_metadata,
            disagreements=tess_disagreements,
            image_quality=image_quality,
        )

        if not trigger_reasons:
            sup_text = "\n".join(item["text"] for item in tess_candidate.get("supplemental", []) if item.get("text")) if tess_candidate else ""
            combined_text = "\n".join(part for part in (tess_text, sup_text) if part)
            combined_words = list(tess_words)
            if tess_candidate:
                for item in tess_candidate.get("supplemental", []):
                    combined_words.extend(dict(w) for w in item.get("words", []))
            return HybridPageOutcome(
                mode="hybrid",
                engines_used=engines_used,
                text=combined_text,
                words=combined_words,
                fields=tess_fields,
                supplemental=list(tess_candidate.get("supplemental", [])) if tess_candidate else [],
                targeted_fields=list(tess_candidate.get("targeted_fields", [])) if tess_candidate else [],
                trigger_reasons=[],
                warnings=warnings,
                metadata={"image_quality": image_quality, "secondary_invoked": False},
            )

        if not self.is_paddle_available():
            warnings.append(
                f"Page {page_index}: PaddleOCR is unavailable; preserving Tesseract/native evidence."
            )
            sup_text = "\n".join(item["text"] for item in tess_candidate.get("supplemental", []) if item.get("text")) if tess_candidate else ""
            combined_text = "\n".join(part for part in (tess_text, sup_text) if part)
            combined_words = list(tess_words)
            if tess_candidate:
                for item in tess_candidate.get("supplemental", []):
                    combined_words.extend(dict(w) for w in item.get("words", []))
            return HybridPageOutcome(
                mode="hybrid",
                engines_used=engines_used,
                text=combined_text,
                words=combined_words,
                fields=tess_fields,
                supplemental=list(tess_candidate.get("supplemental", [])) if tess_candidate else [],
                targeted_fields=list(tess_candidate.get("targeted_fields", [])) if tess_candidate else [],
                trigger_reasons=trigger_reasons,
                warnings=warnings,
                metadata={"image_quality": image_quality, "secondary_invoked": False},
            )

        paddle_deadline = min(deadline, time.monotonic() + self.config.paddle_timeout_seconds)
        paddle_result = self.extract_paddle(image, page_index, deadline=paddle_deadline)
        warnings.extend(f"Page {page_index}: {w}" for w in paddle_result.warnings)

        if not paddle_result.words:
            sup_text = "\n".join(item["text"] for item in tess_candidate.get("supplemental", []) if item.get("text")) if tess_candidate else ""
            combined_text = "\n".join(part for part in (tess_text, sup_text) if part)
            combined_words = list(tess_words)
            if tess_candidate:
                for item in tess_candidate.get("supplemental", []):
                    combined_words.extend(dict(w) for w in item.get("words", []))
            return HybridPageOutcome(
                mode="hybrid",
                engines_used=engines_used,
                text=combined_text,
                words=combined_words,
                fields=tess_fields,
                supplemental=list(tess_candidate.get("supplemental", [])) if tess_candidate else [],
                targeted_fields=list(tess_candidate.get("targeted_fields", [])) if tess_candidate else [],
                trigger_reasons=trigger_reasons,
                warnings=warnings,
                metadata={
                    "image_quality": image_quality,
                    "secondary_invoked": True,
                    "paddle": paddle_result.metadata,
                },
            )

        engines_used.append("paddle")
        paddle_dicts = [_ocr_word_to_dict(w, page_index) for w in paddle_result.words]
        paddle_fields = extract(paddle_result.text)

        merged_words, _ = merge_words(tess_words, paddle_result.words, page_index)
        if tess_candidate:
            for item in tess_candidate.get("supplemental", []):
                for w in item.get("words", []):
                    merged_words.append(dict(w))

        resolution = resolve_field_evidence(
            tesseract_best_fields=tess_primary_fields,
            tesseract_all_fields=tess_fields,
            paddle_fields=paddle_fields,
            tesseract_words=tess_words,
            paddle_words=paddle_result.words,
            page_index=page_index,
        )
        warnings.extend(resolution.warnings)
        warnings.append(
            f"Page {page_index}: PaddleOCR was used as a secondary evidence pass ({', '.join(trigger_reasons)})."
        )

        sup_text = "\n".join(item["text"] for item in tess_candidate.get("supplemental", []) if item.get("text")) if tess_candidate else ""
        combined_text = "\n".join(part for part in (tess_text, sup_text, paddle_result.text) if part)

        return HybridPageOutcome(
            mode="hybrid",
            engines_used=engines_used,
            text=combined_text,
            words=merged_words,
            fields=resolution.fields,
            paddle_words=paddle_dicts,
            supplemental=list(tess_candidate.get("supplemental", [])) if tess_candidate else [],
            targeted_fields=list(tess_candidate.get("targeted_fields", [])) if tess_candidate else [],
            field_resolution=resolution.audit,
            trigger_reasons=trigger_reasons,
            warnings=warnings,
            metadata={
                "image_quality": image_quality,
                "secondary_invoked": True,
                "paddle": paddle_result.metadata,
            },
        )
