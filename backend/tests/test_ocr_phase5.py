"""Phase 5 hybrid OCR, candidate resolution, photo preprocessing, and table fallback tests."""

from __future__ import annotations

from pathlib import Path
import time

import fitz
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from app.detectors.consistency import ConsistencyDetector
from app.job_worker import run_pipeline
from app.manual_review import calculate_manual_review
from app.ocr.base import OCRWord
from app.ocr.candidate_resolution import merge_words, resolve_field_evidence
from app.ocr.config import OCRConfig, get_ocr_config
from app.ocr.hybrid_engine import HybridOCREngine
from app.ocr.paddle_engine import PaddleOCREngine
from app.ocr.quality import (
    assess_image_quality,
    map_box_inverse,
    needs_secondary_ocr,
    prepare_photo_for_ocr,
    prepare_photo_with_transform,
)
from app.preprocessing import document
from app.preprocessing.fields import locate
from app.preprocessing.tables import extract_tables


def _mock_tess_dict(text: str, confidence: int = 85) -> dict:
    words = []
    for line_idx, line in enumerate(text.splitlines(), start=1):
        left = 30
        for token in line.split():
            width = max(18, len(token) * 10)
            words.append(
                {
                    "text": token,
                    "conf": str(confidence),
                    "left": str(left),
                    "top": str(30 + (line_idx - 1) * 45),
                    "width": str(width),
                    "height": "20",
                    "block_num": "1",
                    "par_num": "1",
                    "line_num": str(line_idx),
                }
            )
            left += width + 12
    return {k: [w[k] for w in words] for k in words[0]} if words else {
        k: [] for k in ("text", "conf", "left", "top", "width", "height", "block_num", "par_num", "line_num")
    }


def _fake_paddle_predictions(lines: list[tuple[list[list[int]], str, float]]):
    return [[(poly, (text, conf)) for poly, text, conf in lines]]


def test_ocr_config_defaults_to_tesseract(monkeypatch):
    monkeypatch.delenv("OCR_ENGINE", raising=False)
    assert get_ocr_config().mode == "tesseract"


def test_ocr_config_supports_safe_modes(monkeypatch):
    for mode in ("tesseract", "paddle", "hybrid"):
        monkeypatch.setenv("OCR_ENGINE", mode)
        assert get_ocr_config().mode == mode


def test_tesseract_only_mode_does_not_invoke_paddle(tmp_path, monkeypatch):
    monkeypatch.setenv("OCR_ENGINE", "tesseract")
    source = tmp_path / "tess_only.png"
    Image.new("RGB", (900, 1200), "white").save(source)

    called = {"paddle": 0}

    def fail_if_called(self, image, page_index=0, **kwargs):
        called["paddle"] += 1
        raise AssertionError("PaddleOCR should not run in tesseract mode")

    monkeypatch.setattr(PaddleOCREngine, "extract", fail_if_called)
    monkeypatch.setattr(
        document.pytesseract,
        "image_to_data",
        lambda *a, **kw: _mock_tess_dict("Invoice no: T-1\nSubtotal: 1000.00\nGrand total: 1000.00", 90),
    )
    pages, fields, _ = document.process(source)
    assert called["paddle"] == 0
    assert fields["invoice_number"] == ["T-1"]
    assert pages[0]["method"] == "ocr"


def test_paddle_only_mode_uses_paddle_without_tesseract(tmp_path, monkeypatch):
    monkeypatch.setenv("OCR_ENGINE", "paddle")
    source = tmp_path / "paddle_only.png"
    Image.new("RGB", (900, 1200), "white").save(source)

    monkeypatch.setattr(PaddleOCREngine, "is_available", lambda self: True)
    monkeypatch.setattr(
        PaddleOCREngine,
        "_get_model",
        lambda self: type(
            "FakePaddle",
            (),
            {
                "ocr": lambda _s, img, cls=True: _fake_paddle_predictions([
                    ([[40, 40], [260, 40], [260, 65], [40, 65]], "Invoice no: PAD-1", 0.96),
                    ([[40, 90], [260, 90], [260, 115], [40, 115]], "Subtotal: INR 1,000.00", 0.95),
                    ([[40, 140], [260, 140], [260, 165], [40, 165]], "Grand total: INR 1,180.00", 0.97),
                ])
            },
        )(),
    )

    def fail_tess(*a, **kw):
        raise AssertionError("Tesseract should not run when PaddleOCR succeeds in paddle mode")

    monkeypatch.setattr(document.pytesseract, "image_to_data", fail_tess)
    pages, fields, _ = document.process(source)
    assert fields["invoice_number"] == ["PAD-1"]
    assert fields["subtotal"] == ["1,000.00"]
    assert fields["total"] == ["1,180.00"]
    assert all(w["source"] == "paddle" for w in pages[0]["words"])


def test_missing_paddle_dependency_falls_back_safely_in_hybrid_and_paddle(tmp_path, monkeypatch):
    source = tmp_path / "fallback.png"
    Image.new("RGB", (900, 1200), "white").save(source)
    monkeypatch.setattr(PaddleOCREngine, "is_available", lambda self: False)
    monkeypatch.setattr(
        document.pytesseract,
        "image_to_data",
        lambda *a, **kw: _mock_tess_dict("Invoice no: FB-1\nGrand total: 1180.00", 88),
    )

    for mode in ("hybrid", "paddle"):
        monkeypatch.setenv("OCR_ENGINE", mode)
        pages, fields, warnings = document.process(source)
        assert fields["invoice_number"] == ["FB-1"]
        assert pages[0]["words"]
        assert any("PaddleOCR is unavailable" in w for w in warnings)


def test_missing_ocr_models_in_offline_mode_fails_gracefully(monkeypatch, tmp_path):
    monkeypatch.setenv("PADDLE_OCR_OFFLINE_ONLY", "1")
    monkeypatch.setenv("PADDLE_OCR_HOME", str(tmp_path / "empty_cache"))
    PaddleOCREngine.reset_model()
    try:
        engine = PaddleOCREngine(get_ocr_config())
        engine.is_available = lambda: True
        res = engine.extract(Image.new("RGB", (300, 200), "white"), page_index=0)
        assert res.words == []
        assert res.metadata.get("init_failed") is True
        assert any("initialization failed" in w for w in res.warnings)
    finally:
        PaddleOCREngine.reset_model()


def test_model_initialization_failure_falls_back_gracefully(monkeypatch, tmp_path):
    monkeypatch.setenv("OCR_ENGINE", "hybrid")
    source = tmp_path / "init_fail.png"
    Image.new("RGB", (900, 1200), "white").save(source)

    monkeypatch.setattr(PaddleOCREngine, "is_available", lambda self: True)

    def broken_init(self):
        raise RuntimeError("corrupt model weights")

    monkeypatch.setattr(PaddleOCREngine, "_get_model", broken_init)
    monkeypatch.setattr(
        document.pytesseract,
        "image_to_data",
        lambda *a, **kw: _mock_tess_dict("Invoice no: INIT-1\nSubtotal: 1000.00\nGrand total: 1180.00", 88),
    )
    pages, fields, warnings = document.process(source)
    assert fields["invoice_number"] == ["INIT-1"]
    assert any("initialization failed" in w for w in warnings)


def test_ocr_timeout_returns_warning_without_crashing():
    engine = PaddleOCREngine(OCRConfig(mode="paddle", paddle_timeout_seconds=1.0))
    engine.is_available = lambda: True
    res = engine.extract(
        Image.new("RGB", (400, 300), "white"),
        page_index=0,
        deadline=time.monotonic() - 1.0,
    )
    assert res.words == []
    assert res.metadata.get("timed_out") is True
    assert any("timeout" in w.lower() for w in res.warnings)


def test_hybrid_skips_paddle_when_tesseract_extraction_is_clean(tmp_path, monkeypatch):
    monkeypatch.setenv("OCR_ENGINE", "hybrid")
    source = tmp_path / "clean_tess.png"
    Image.new("RGB", (900, 1200), "white").save(source)
    clean_text = (
        "Tax Invoice\n"
        "Invoice no: CLN-1\n"
        "Date: 24/11/2026\n"
        "GSTIN: 29KAVCH1234F1Z4\n"
        "IFSC: SYNB0001234\n"
        "Subtotal: 10,000.00\n"
        "CGST: 900.00\n"
        "SGST: 900.00\n"
        "IGST: 0.00\n"
        "Grand total: 11,800.00"
    )
    monkeypatch.setattr(
        document.pytesseract,
        "image_to_data",
        lambda *a, **kw: _mock_tess_dict(clean_text, 92),
    )
    called = {"paddle": 0}
    monkeypatch.setattr(PaddleOCREngine, "is_available", lambda self: True)

    def count_paddle(self, image, page_index=0, **kwargs):
        called["paddle"] += 1
        raise AssertionError("Secondary OCR should not run when primary extraction is complete")

    monkeypatch.setattr(PaddleOCREngine, "extract", count_paddle)
    _, fields, _ = document.process(source)
    assert called["paddle"] == 0
    assert fields["total"] == ["11,800.00"]


def test_engine_disagreement_and_matching_resolution_preserve_raw_evidence():
    # Matching readings + comma-decimal artifact + genuine disagreement
    tess_words = [
        {"text": "900,00", "x": 100, "y": 100, "w": 60, "h": 20, "confidence": 0.85},
        {"text": "1000.00", "x": 100, "y": 140, "w": 60, "h": 20, "confidence": 0.88},
        {"text": "1180.00", "x": 100, "y": 180, "w": 60, "h": 20, "confidence": 0.90},
    ]
    paddle_words = [
        OCRWord(text="CGST: 900.00", x=40, y=98, w=130, h=24, confidence=0.95, page=0, source="paddle", granularity="line"),
        OCRWord(text="Subtotal: 1200.00", x=40, y=138, w=140, h=24, confidence=0.94, page=0, source="paddle", granularity="line"),
        OCRWord(text="Grand total: 1180.00", x=40, y=178, w=160, h=24, confidence=0.96, page=0, source="paddle", granularity="line"),
    ]
    res = resolve_field_evidence(
        tesseract_best_fields={"cgst": ["900,00"], "subtotal": ["1000.00"], "total": ["1180.00"]},
        tesseract_all_fields={"cgst": ["900,00"], "subtotal": ["1000.00"], "total": ["1180.00"]},
        paddle_fields={"cgst": ["900.00"], "subtotal": ["1200.00"], "total": ["1180.00"]},
        tesseract_words=tess_words,
        paddle_words=paddle_words,
        page_index=0,
    )
    assert res.fields["total"] == ["1180.00"]
    assert res.audit["total"]["agreement_status"] == "agreed"
    # Comma-decimal resolved only because PaddleOCR confirmed exact digits 900.00
    assert res.fields["cgst"] == ["900.00"]
    assert res.audit["cgst"]["agreement_status"] == "resolved_format_artifact"
    assert res.audit["cgst"]["tesseract_raw"] == ["900,00"]
    # Genuine numeric conflict is preserved (never picked by arithmetic!)
    assert set(res.fields["subtotal"]) == {"1000.00", "1200.00"}
    assert res.audit["subtotal"]["agreement_status"] == "unresolved_disagreement"
    assert res.audit["subtotal"]["selected_value"] is None


def test_duplicate_engine_words_and_multiword_spans_are_not_duplicated():
    tess = [
        {"text": "Synthetic", "page": 0, "x": 80, "y": 520, "w": 70, "h": 24, "confidence": 0.80},
        {"text": "Server", "page": 0, "x": 155, "y": 520, "w": 60, "h": 24, "confidence": 0.82},
        {"text": "900.00", "page": 0, "x": 400, "y": 520, "w": 60, "h": 24, "confidence": 0.70},
    ]
    paddle = [
        OCRWord(text="Synthetic Server", x=78, y=518, w=140, h=28, confidence=0.96, page=0, source="paddle", granularity="line"),
        OCRWord(text="900.00", x=401, y=521, w=58, h=22, confidence=0.95, page=0, source="paddle", granularity="word"),
    ]
    merged, added = merge_words(tess, paddle, 0)
    assert len(added) == 0
    assert len(merged) == 3
    assert all(word["engine_confirmations"][0]["engine"] == "paddle" for word in merged)


def test_gstin_and_ifsc_character_confusion_stay_inconclusive_while_native_stays_suspicious():
    # Regression test for clean photo/receipt IFSC confusion: ORIN0004321 vs ORINO004321
    pages = [
        {
            "page": 0,
            "method": "ocr",
            "text": "GSTIN: 29KAVCH1234F1Z4\nIFSC: ORIN0004321",
            "words": [
                {"text": "GSTIN:", "page": 0, "x": 20, "y": 20, "w": 60, "h": 20, "confidence": 0.90, "source": "ocr"},
                {"text": "29KAVCH1234F1Z4", "page": 0, "x": 90, "y": 20, "w": 180, "h": 20, "confidence": 0.95, "source": "paddle"},
                {"text": "29KAVCH1234F124", "page": 0, "x": 91, "y": 20, "w": 178, "h": 20, "confidence": 0.80, "source": "ocr"},
                {"text": "IFSC:", "page": 0, "x": 20, "y": 60, "w": 50, "h": 20, "confidence": 0.85, "source": "ocr"},
                {"text": "ORIN0004321", "page": 0, "x": 80, "y": 60, "w": 130, "h": 20, "confidence": 0.95, "source": "paddle"},
                {"text": "ORINO004321", "page": 0, "x": 81, "y": 60, "w": 128, "h": 20, "confidence": 0.80, "source": "ocr"},
            ],
        }
    ]
    fields = {"gstin": ["29KAVCH1234F1Z4", "29KAVCH1234F124"], "ifsc": ["ORIN0004321", "ORINO004321"]}
    locs = locate(pages, fields)
    assert all(item["status"] == "ambiguous" for item in locs["gstin"])
    assert all(item["status"] == "ambiguous" for item in locs["ifsc"])

    det = ConsistencyDetector()
    findings = det.analyze(Path("scan.png"), [], dict(fields, _pages=pages, _field_locations=locs))
    gst_finding = next(f for f in findings if f.name == "gstin_validation")
    ifsc_finding = next(f for f in findings if f.name == "ifsc_validation")
    assert gst_finding.status == "inconclusive"
    assert ifsc_finding.status == "inconclusive"

    # Native PDF with genuine invalid IFSC/GSTIN remains suspicious
    native_pages = [{"page": 0, "method": "native_pdf", "text": "GSTIN: 29KAVCH1234F124\nIFSC: HDFC1001234"}]
    native_findings = det.analyze(
        Path("native.pdf"),
        [],
        {"gstin": ["29KAVCH1234F124"], "ifsc": ["HDFC1001234"], "_pages": native_pages},
    )
    assert next(f for f in native_findings if f.name == "gstin_validation").status == "suspicious"
    assert next(f for f in native_findings if f.name == "ifsc_validation").status == "suspicious"


def test_date_recognition_triggers_secondary_ocr_and_preserves_ocr_uncertainty():
    assert needs_secondary_ocr(
        "Tax Invoice\nDate: 25/14/2028\nInvoice no: X-1\nSubtotal: 100\nGrand total: 118",
        [{"text": "25/14/2028", "x": 10, "y": 10, "w": 80, "h": 20, "confidence": 0.85}],
        {"invoice_number": ["X-1"], "dates": ["25/14/2028"], "subtotal": ["100"], "total": ["118"]},
    ) is True


def test_bounding_box_polygon_and_max_pixels_scaling_map_to_source():
    class FakeScaledPaddle:
        def ocr(self, img, cls=True):
            # img was scaled down by 0.5x from 400x200 to 200x100
            assert img.shape[1] == 200 and img.shape[0] == 100
            return [[
                ([[10, 20], [110, 20], [110, 40], [10, 40]], ("ORIN0004321", 0.96)),
            ]]

    engine = PaddleOCREngine(OCRConfig(mode="paddle", paddle_max_pixels=20_000, paddle_retry_limit=0))
    engine.is_available = lambda: True
    engine._get_model = lambda: FakeScaledPaddle()

    result = engine.extract(Image.new("RGB", (400, 200), "white"), page_index=1)
    assert result.words[0].page == 1
    assert result.words[0].x == 20
    assert result.words[0].y == 40
    assert result.words[0].w == 200
    assert result.words[0].h == 40


def test_perspective_and_rotation_inverse_mapping_and_original_preservation():
    plain = Image.new("RGB", (400, 600), "white")
    prepared, method = prepare_photo_for_ocr(plain)
    assert prepared.size == plain.size
    assert method == "original"

    # Tilted document copy preserves original and maps rotated boxes back near source coordinates
    img = Image.new("RGB", (800, 600), (220, 220, 220))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 32)
    for i in range(6):
        draw.text((80, 60 + i * 75), f"SAMPLE INVOICE LINE {i} 1000.00", font=font, fill="black")
    tilted = img.rotate(4, resample=Image.Resampling.BICUBIC, fillcolor=(220, 220, 220))
    before_bytes = tilted.tobytes()

    prep = prepare_photo_with_transform(tilted)
    assert tilted.tobytes() == before_bytes  # Original copy untouched
    assert prep.quality["is_photographed_or_degraded"] is True
    mx, my, mw, mh = map_box_inverse(100, 100, 200, 30, prep.inverse_matrix, tilted.size)
    assert 0 <= mx < tilted.width and 0 <= my < tilted.height and mw > 0 and mh > 0
    assert assess_image_quality(tilted)["skew_angle"] != 0.0


def test_table_fallback_from_paddle_and_line_level_regions_without_duplication():
    # Case 1: Tesseract missed table header, PaddleOCR has clean cell words
    page_with_paddle_fallback = {
        "page": 0,
        "method": "ocr",
        "text": "Tax Invoice\nSubtotal: 200.00",
        "words": [
            {"text": "Tax", "page": 0, "x": 20, "y": 20, "w": 30, "h": 20, "source": "ocr"},
            {"text": "Subtotal:", "page": 0, "x": 20, "y": 300, "w": 80, "h": 20, "source": "ocr"},
        ],
        "_paddle_words": [
            {"text": "Description", "page": 0, "x": 20, "y": 80, "w": 90, "h": 20, "confidence": 0.95, "source": "paddle"},
            {"text": "Qty", "page": 0, "x": 200, "y": 80, "w": 30, "h": 20, "confidence": 0.95, "source": "paddle"},
            {"text": "Rate", "page": 0, "x": 280, "y": 80, "w": 40, "h": 20, "confidence": 0.95, "source": "paddle"},
            {"text": "Amount", "page": 0, "x": 380, "y": 80, "w": 60, "h": 20, "confidence": 0.95, "source": "paddle"},
            {"text": "Widget A", "page": 0, "x": 20, "y": 120, "w": 90, "h": 20, "confidence": 0.95, "source": "paddle"},
            {"text": "2", "page": 0, "x": 200, "y": 120, "w": 20, "h": 20, "confidence": 0.95, "source": "paddle"},
            {"text": "100.00", "page": 0, "x": 280, "y": 120, "w": 60, "h": 20, "confidence": 0.95, "source": "paddle"},
            {"text": "200.00", "page": 0, "x": 380, "y": 120, "w": 60, "h": 20, "confidence": 0.95, "source": "paddle"},
        ],
    }
    tables, _ = extract_tables([page_with_paddle_fallback])
    assert len(tables["_line_items"]) == 1
    assert tables["_line_items"][0]["description"] == "Widget A"
    assert tables["_line_items"][0]["amount"] == "200.00"

    # Case 2: Line-level PaddleOCR regions preserve real line bbox without inventing word coordinates
    line_region_page = {
        "page": 0,
        "method": "ocr",
        "text": "Description HSN Qty Rate Amount\nWidget B 8537 3 100.00 300.00",
        "words": [],
        "_paddle_words": [
            {"text": "Description HSN Qty Rate Amount", "page": 0, "x": 20, "y": 80, "w": 420, "h": 24, "confidence": 0.94, "source": "paddle", "granularity": "line"},
            {"text": "Widget B 8537 3 100.00 300.00", "page": 0, "x": 20, "y": 120, "w": 420, "h": 24, "confidence": 0.93, "source": "paddle", "granularity": "line"},
        ],
    }
    line_tables, _ = extract_tables([line_region_page])
    assert len(line_tables["_line_items"]) == 1
    row = line_tables["_line_items"][0]
    assert row["granularity"] == "line"
    assert row["bbox"] == [20, 120, 420, 24]
    assert row["hsn_sac"] == "8537"
    assert row["quantity"] == "3"
    assert row["unit_price"] == "100.00"
    assert row["amount"] == "300.00"

    # Case 3: Duplicate row prevention when both Tesseract and Paddle recognize the same row
    both_engines_page = {
        "page": 0,
        "method": "ocr",
        "text": "Description Qty Rate Amount\nWidget A 2 100.00 200.00",
        "words": page_with_paddle_fallback["_paddle_words"],
        "_paddle_words": page_with_paddle_fallback["_paddle_words"],
    }
    dedup_tables, _ = extract_tables([both_engines_page])
    assert len(dedup_tables["_line_items"]) == 1


def test_critical_evidence_requires_manual_review_and_preserves_original_file(tmp_path, monkeypatch):
    monkeypatch.setenv("OCR_ENGINE", "hybrid")
    img = Image.new("RGB", (900, 1200), "white")
    source = tmp_path / "original_invoice.png"
    img.save(source)
    original_bytes = source.read_bytes()

    monkeypatch.setattr(PaddleOCREngine, "is_available", lambda self: False)
    monkeypatch.setattr(
        document.pytesseract,
        "image_to_data",
        lambda *a, **kw: _mock_tess_dict("Tax Invoice\nSubtotal: 1000.00\nSGST: unreadable\nGrand total: 1180.00", 72),
    )
    res = run_pipeline("testjob", source)
    assert source.read_bytes() == original_bytes
    assert res["review_required"] is True
    assert res["risk_level"] != "high"


def test_multipage_hybrid_ocr_keeps_page_attribution(tmp_path, monkeypatch):
    monkeypatch.setenv("OCR_ENGINE", "hybrid")
    pdf_path = tmp_path / "multipage_scan.pdf"
    p1 = Image.new("RGB", (400, 600), "white")
    p2 = Image.new("RGB", (400, 600), "white")
    p1.save(pdf_path, "PDF", save_all=True, append_images=[p2])

    call_idx = {"n": 0}

    def fake_tess(*a, **kw):
        call_idx["n"] += 1
        if call_idx["n"] <= 4:
            return _mock_tess_dict("Tax Invoice\nInvoice no: MP-1", 85)
        return _mock_tess_dict("Tax Invoice Summary\nSubtotal: 1,000.00\nCGST: unreadable\nGrand total: 1,180.00", 85)

    monkeypatch.setattr(document.pytesseract, "image_to_data", fake_tess)
    monkeypatch.setattr(PaddleOCREngine, "is_available", lambda self: True)
    monkeypatch.setattr(
        PaddleOCREngine,
        "extract",
        lambda self, image, page_index=0, **kw: type(
            "R",
            (),
            {
                "engine": "paddle",
                "text": "CGST: 90.00\nSGST: 90.00" if page_index == 1 else "Invoice no: MP-1",
                "words": [
                    OCRWord(
                        text="CGST: 90.00" if page_index == 1 else "Invoice no: MP-1",
                        x=30,
                        y=30,
                        w=150,
                        h=20,
                        confidence=0.95,
                        page=page_index,
                        source="paddle",
                        granularity="line",
                    )
                ],
                "page": page_index,
                "processing_time": 0.1,
                "warnings": [],
                "metadata": {},
            },
        )(),
    )
    pages, fields, _ = document.process(pdf_path)
    assert len(pages) == 2
    locs = locate(pages, fields)
    assert locs["invoice_number"][0]["page"] == 0
    assert locs["cgst"][0]["page"] == 1


@pytest.mark.skipif(
    not PaddleOCREngine().is_available(),
    reason="Optional PaddleOCR runtime not installed in this environment",
)
def test_genuine_paddleocr_integration_on_photographed_dataset_invoice(tmp_path, monkeypatch):
    import shutil

    monkeypatch.setenv("OCR_ENGINE", "hybrid")
    src = Path(__file__).resolve().parents[2] / "dataset" / "eval_extra" / "clean" / "extra_invoice_clean_photo.jpg"
    sample = tmp_path / src.name
    shutil.copy2(src, sample)
    res = run_pipeline("real-paddle-int", sample)
    assert res["status"] == "completed"
    assert "15,000.00" in res["fields"]["subtotal"]
    assert "ORIN0004321" in res["fields"]["ifsc"]
    assert res["risk_level"] == "low"
    assert all(f["name"] != "ifsc_validation" or f["status"] != "suspicious" for f in res["findings"])
