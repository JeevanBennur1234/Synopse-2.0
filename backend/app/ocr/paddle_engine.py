"""Optional lazy PaddleOCR engine with CPU-safe resource limits."""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
from PIL import Image

from app.ocr.base import BaseOCREngine, OCRResult, OCRWord
from app.ocr.config import OCRConfig, get_ocr_config
from app.ocr.quality import map_box_inverse, map_polygon_inverse, prepare_photo_with_transform

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


def _group_paddle_words_to_text(words: list[OCRWord]) -> str:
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
                if abs(center - (group[0].y + group[0].h / 2.0)) <= max(6.0, min(word.h, group[0].h) * 0.6)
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


def _cached_paddle_models_present() -> bool:
    base = Path(os.environ.get("PADDLE_OCR_HOME", str(Path.home() / ".paddleocr")))
    whl_dir = base / "whl"
    if not whl_dir.exists():
        return False
    return any(whl_dir.rglob("inference.pdmodel"))


class PaddleOCREngine(BaseOCREngine):
    name = "paddle"
    _lock = threading.Lock()
    _model: Any = None
    _model_load_seconds: float | None = None

    def __init__(self, config: OCRConfig | None = None) -> None:
        self.config = config or get_ocr_config()

    @classmethod
    def reset_model(cls) -> None:
        with cls._lock:
            cls._model = None
            cls._model_load_seconds = None

    def is_available(self) -> bool:
        return importlib.util.find_spec("paddleocr") is not None and importlib.util.find_spec("paddle") is not None

    def _get_model(self):
        if PaddleOCREngine._model is not None:
            return PaddleOCREngine._model
        with PaddleOCREngine._lock:
            if PaddleOCREngine._model is not None:
                return PaddleOCREngine._model
            if self.config.paddle_offline_only and not _cached_paddle_models_present():
                raise FileNotFoundError("Offline PaddleOCR models are missing from local cache.")
            t0 = time.perf_counter()
            from paddleocr import PaddleOCR
            try:
                import importlib.metadata
                version = importlib.metadata.version("paddleocr")
            except Exception:
                version = ""
            if version.startswith("2.") or not version:
                PaddleOCREngine._model = PaddleOCR(
                    use_angle_cls=self.config.paddle_use_angle_cls,
                    lang="en",
                    show_log=False,
                    use_gpu=False,
                    enable_mkldnn=True,
                    cpu_threads=self.config.paddle_cpu_threads,
                )
            else:
                try:
                    PaddleOCREngine._model = PaddleOCR(
                        use_doc_orientation_classify=False,
                        use_doc_unwarping=False,
                        use_textline_orientation=self.config.paddle_use_angle_cls,
                        engine="paddle",
                    )
                except TypeError:
                    PaddleOCREngine._model = PaddleOCR(
                        use_angle_cls=self.config.paddle_use_angle_cls,
                        lang="en",
                        show_log=False,
                        use_gpu=False,
                    )
            PaddleOCREngine._model_load_seconds = time.perf_counter() - t0
        return PaddleOCREngine._model

    def _scale_for_limit(self, image: Image.Image) -> tuple[Image.Image, float]:
        pixels = image.width * image.height
        if pixels <= self.config.paddle_max_pixels:
            return image, 1.0
        scale = math.sqrt(self.config.paddle_max_pixels / max(1, pixels))
        new_w = max(1, round(image.width * scale))
        new_h = max(1, round(image.height * scale))
        resized = image.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
        return resized, new_w / max(1, image.width)

    def _run_raw_inference(
        self,
        model: Any,
        image: Image.Image,
        page_index: int,
        inverse_matrix: np.ndarray,
        source_size: tuple[int, int],
    ) -> tuple[list[OCRWord], bool]:
        scaled_img, scale = self._scale_for_limit(image)
        if scale != 1.0:
            scale_inv = np.array(
                [
                    [1.0 / scale, 0.0, 0.0],
                    [0.0, 1.0 / scale, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            full_inverse = inverse_matrix @ scale_inv
        else:
            full_inverse = inverse_matrix

        rgb = np.asarray(scaled_img.convert("RGB"))
        if hasattr(model, "predict"):
            predictions = model.predict(rgb)
            legacy_predictions = False
        else:
            predictions = model.ocr(rgb, cls=self.config.paddle_use_angle_cls)
            legacy_predictions = True

        words = self._parse_predictions(
            predictions,
            legacy_predictions=legacy_predictions,
            page_index=page_index,
            inverse_matrix=full_inverse,
            source_size=source_size,
        )
        return words, legacy_predictions

    def _parse_predictions(
        self,
        predictions: Any,
        *,
        legacy_predictions: bool,
        page_index: int,
        inverse_matrix: np.ndarray,
        source_size: tuple[int, int],
    ) -> list[OCRWord]:
        words: list[OCRWord] = []
        if legacy_predictions:
            for page_predictions in predictions or []:
                if not isinstance(page_predictions, list):
                    continue
                for item in page_predictions:
                    try:
                        polygon, reading = item
                        text, confidence = reading
                        text = str(text).strip()
                        if not text:
                            continue
                        points = np.asarray(polygon, dtype=np.float64)
                        mapped_poly = map_polygon_inverse(points, inverse_matrix, source_size)
                        if not mapped_poly:
                            continue
                        xs = [pt[0] for pt in mapped_poly]
                        ys = [pt[1] for pt in mapped_poly]
                        x, y = min(xs), min(ys)
                        w = max(1, max(xs) - x)
                        h = max(1, max(ys) - y)
                        words.append(
                            OCRWord(
                                text=text,
                                x=x,
                                y=y,
                                w=w,
                                h=h,
                                confidence=max(0.0, min(1.0, float(confidence))),
                                page=page_index,
                                source="paddle",
                                polygon=mapped_poly,
                                granularity="line" if " " in text else "word",
                                engine=self.name,
                            )
                        )
                    except (TypeError, ValueError, IndexError):
                        continue
            words.sort(key=lambda word: (word.y, word.x))
            return words

        for prediction in predictions or []:
            res = prediction.get("res", prediction) if isinstance(prediction, dict) else prediction
            if hasattr(res, "get"):
                rec_texts = res.get("rec_texts")
                rec_scores = res.get("rec_scores")
                rec_polys = res.get("rec_polys")
                rec_boxes = res.get("rec_boxes")
            else:
                rec_texts = rec_scores = rec_polys = rec_boxes = None

            if rec_texts is None and isinstance(res, list):
                for item in res:
                    try:
                        polygon, reading = item
                        text, score = reading
                        text = str(text).strip()
                        if not text:
                            continue
                        points = np.asarray(polygon, dtype=np.float64)
                        mapped_poly = map_polygon_inverse(points, inverse_matrix, source_size)
                        if not mapped_poly:
                            continue
                        xs = [pt[0] for pt in mapped_poly]
                        ys = [pt[1] for pt in mapped_poly]
                        x, y = min(xs), min(ys)
                        w, h = max(1, max(xs) - x), max(1, max(ys) - y)
                        words.append(
                            OCRWord(
                                text=text,
                                x=x,
                                y=y,
                                w=w,
                                h=h,
                                confidence=max(0.0, min(1.0, float(score))),
                                page=page_index,
                                source="paddle",
                                polygon=mapped_poly,
                                granularity="line" if " " in text else "word",
                                engine=self.name,
                            )
                        )
                    except (TypeError, ValueError, IndexError):
                        continue
                continue

            rec_texts = rec_texts or []
            rec_scores = rec_scores or []
            rec_polys = rec_polys or []
            rec_boxes = rec_boxes or []
            for index, raw_text in enumerate(rec_texts):
                text = str(raw_text).strip()
                if not text:
                    continue
                confidence = None
                if index < len(rec_scores):
                    try:
                        confidence = max(0.0, min(1.0, float(rec_scores[index])))
                    except (TypeError, ValueError):
                        confidence = None
                mapped_poly = None
                x = y = w = h = 0
                if index < len(rec_polys):
                    try:
                        mapped_poly = map_polygon_inverse(rec_polys[index], inverse_matrix, source_size)
                        if mapped_poly:
                            xs = [pt[0] for pt in mapped_poly]
                            ys = [pt[1] for pt in mapped_poly]
                            x, y = min(xs), min(ys)
                            w, h = max(1, max(xs) - x), max(1, max(ys) - y)
                    except (TypeError, ValueError, IndexError):
                        mapped_poly = None
                if (w == 0 or h == 0) and index < len(rec_boxes):
                    try:
                        x1, y1, x2, y2 = [int(value) for value in rec_boxes[index]]
                        x, y, w, h = map_box_inverse(
                            x1, y1, max(1, x2 - x1), max(1, y2 - y1), inverse_matrix, source_size
                        )
                    except (TypeError, ValueError):
                        continue
                if w == 0 or h == 0:
                    continue
                words.append(
                    OCRWord(
                        text=text,
                        x=x,
                        y=y,
                        w=w,
                        h=h,
                        confidence=confidence,
                        page=page_index,
                        source="paddle",
                        polygon=mapped_poly,
                        granularity="line" if " " in text else "word",
                        engine=self.name,
                    )
                )

        words.sort(key=lambda word: (word.y, word.x))
        return words

    def extract(
        self,
        image: Image.Image,
        page_index: int = 0,
        *,
        deadline: float | None = None,
        retry_on_degraded: bool = True,
    ) -> OCRResult:
        started = time.perf_counter()
        warnings: list[str] = []
        source_size = image.size
        effective_deadline = deadline if deadline is not None else (
            time.monotonic() + self.config.paddle_timeout_seconds
        )

        if not self.is_available():
            return OCRResult(
                engine=self.name,
                text="",
                words=[],
                page=page_index,
                processing_time=time.perf_counter() - started,
                warnings=["PaddleOCR or PaddlePaddle is not installed."],
                metadata={"source_size": list(source_size), "available": False},
            )

        if effective_deadline - time.monotonic() <= 0.05:
            return OCRResult(
                engine=self.name,
                text="",
                words=[],
                page=page_index,
                processing_time=time.perf_counter() - started,
                warnings=["PaddleOCR timeout budget exhausted before execution."],
                metadata={"source_size": list(source_size), "timed_out": True},
            )

        was_cold = PaddleOCREngine._model is None
        try:
            model = self._get_model()
        except Exception as exc:
            return OCRResult(
                engine=self.name,
                text="",
                words=[],
                page=page_index,
                processing_time=time.perf_counter() - started,
                warnings=[f"PaddleOCR model initialization failed: {type(exc).__name__}."],
                metadata={"source_size": list(source_size), "init_failed": True},
            )

        if effective_deadline - time.monotonic() <= 0.05:
            return OCRResult(
                engine=self.name,
                text="",
                words=[],
                page=page_index,
                processing_time=time.perf_counter() - started,
                warnings=["PaddleOCR timeout budget exhausted during model initialization."],
                metadata={
                    "source_size": list(source_size),
                    "timed_out": True,
                    "cold_start": was_cold,
                    "model_load_seconds": PaddleOCREngine._model_load_seconds,
                },
            )

        attempts = 0
        prepared_method = "original"
        words: list[OCRWord] = []
        try:
            attempts += 1
            words, _ = self._run_raw_inference(
                model,
                image,
                page_index,
                np.eye(3, dtype=np.float64),
                source_size,
            )
            if (
                retry_on_degraded
                and self.config.enable_photo_preprocessing
                and self.config.paddle_retry_limit >= 1
                and effective_deadline - time.monotonic() > 0.2
            ):
                confs = [w.confidence for w in words if w.confidence is not None]
                avg_conf = (sum(confs) / len(confs)) if confs else 0.0
                if len(words) < 3 or avg_conf < 0.72:
                    prepared = prepare_photo_with_transform(image, force_enhance=len(words) < 3)
                    if prepared.method != "original":
                        attempts += 1
                        retry_words, _ = self._run_raw_inference(
                            model,
                            prepared.image,
                            page_index,
                            prepared.inverse_matrix,
                            source_size,
                        )
                        retry_confs = [w.confidence for w in retry_words if w.confidence is not None]
                        retry_avg = (sum(retry_confs) / len(retry_confs)) if retry_confs else 0.0
                        if len(retry_words) > len(words) or (
                            len(retry_words) >= len(words) and retry_avg > avg_conf + 0.03
                        ):
                            words = retry_words
                            prepared_method = prepared.method
        except Exception as exc:
            return OCRResult(
                engine=self.name,
                text="",
                words=[],
                page=page_index,
                processing_time=time.perf_counter() - started,
                warnings=[f"PaddleOCR inference failed: {type(exc).__name__}."],
                metadata={
                    "source_size": list(source_size),
                    "cold_start": was_cold,
                    "model_load_seconds": PaddleOCREngine._model_load_seconds,
                    "attempts": attempts,
                },
            )

        if effective_deadline - time.monotonic() < 0.0:
            warnings.append("PaddleOCR exceeded its page timeout budget; results may be partial.")

        confidences = [w.confidence for w in words if w.confidence is not None]
        granularities = {w.granularity for w in words}
        return OCRResult(
            engine=self.name,
            text=_group_paddle_words_to_text(words),
            words=words,
            page=page_index,
            processing_time=time.perf_counter() - started,
            warnings=warnings,
            metadata={
                "source_size": list(source_size),
                "prepared_method": prepared_method,
                "cold_start": was_cold,
                "model_load_seconds": PaddleOCREngine._model_load_seconds,
                "attempts": attempts,
                "granularity": "mixed" if len(granularities) > 1 else (next(iter(granularities)) if granularities else "word"),
                "average_confidence": (sum(confidences) / len(confidences)) if confidences else None,
            },
        )
