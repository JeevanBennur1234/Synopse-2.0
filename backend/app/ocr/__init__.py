"""Optional modular OCR engines for Tesseract, PaddleOCR and hybrid routing."""

from app.ocr.base import BaseOCREngine, OCRResult, OCRWord
from app.ocr.config import OCRConfig, get_ocr_config
from app.ocr.hybrid_engine import HybridOCREngine, HybridPageOutcome
from app.ocr.paddle_engine import PaddleOCREngine
from app.ocr.tesseract_engine import TesseractOCREngine

__all__ = [
    "BaseOCREngine",
    "OCRResult",
    "OCRWord",
    "OCRConfig",
    "get_ocr_config",
    "TesseractOCREngine",
    "PaddleOCREngine",
    "HybridOCREngine",
    "HybridPageOutcome",
]
