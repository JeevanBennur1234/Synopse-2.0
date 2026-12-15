"""OCR mode and resource configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class OCRConfig:
    mode: str = "tesseract"
    paddle_timeout_seconds: float = 20.0
    paddle_max_pixels: int = 8_000_000
    paddle_retry_limit: int = 2
    paddle_cpu_threads: int = 4
    paddle_use_angle_cls: bool = True
    paddle_offline_only: bool = False
    enable_photo_preprocessing: bool = True


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None:
        return default
    norm = raw.strip().casefold()
    if norm in {"1", "true", "yes", "on"}:
        return True
    if norm in {"0", "false", "no", "off"}:
        return False
    return default


def get_ocr_config() -> OCRConfig:
    mode = os.environ.get("OCR_ENGINE", "tesseract").strip().casefold()
    if mode not in {"tesseract", "paddle", "hybrid"}:
        mode = "tesseract"
    try:
        timeout = float(os.environ.get("PADDLE_OCR_TIMEOUT_SECONDS", "20"))
    except ValueError:
        timeout = 20.0
    try:
        max_pixels = int(os.environ.get("PADDLE_OCR_MAX_PIXELS", "8000000"))
    except ValueError:
        max_pixels = 8_000_000
    try:
        retry_limit = int(os.environ.get("PADDLE_OCR_RETRY_LIMIT", "2"))
    except ValueError:
        retry_limit = 2
    try:
        cpu_threads = int(os.environ.get("PADDLE_OCR_CPU_THREADS", "4"))
    except ValueError:
        cpu_threads = 4
    return OCRConfig(
        mode=mode,
        paddle_timeout_seconds=max(0.1, timeout),
        paddle_max_pixels=max(1, max_pixels),
        paddle_retry_limit=max(0, min(retry_limit, 2)),
        paddle_cpu_threads=max(1, min(cpu_threads, 8)),
        paddle_use_angle_cls=_parse_bool(os.environ.get("PADDLE_OCR_USE_ANGLE_CLS"), True),
        paddle_offline_only=_parse_bool(os.environ.get("PADDLE_OCR_OFFLINE_ONLY"), False),
        enable_photo_preprocessing=_parse_bool(os.environ.get("KAVACH_PHOTO_PREPROCESS"), True),
    )
