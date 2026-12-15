from app.manual_review import calculate_manual_review
from app.schemas import DetectorResult


def finding(name, status, score=0.0, confidence=0.0):
    return DetectorResult(
        name=name,
        status=status,
        score=score,
        confidence=confidence,
        evidence="test evidence",
        boxes=[],
    )


def test_low_risk_inconclusive_grand_total_requires_review():
    result = calculate_manual_review(
        pages=[{"page": 0, "method": "ocr", "text": "Tax Invoice\nSubtotal: 10000\nSGST: unreadable\nGrand Total: 11800"}],
        fields={
            "subtotal": ["10000"],
            "total": ["11800"],
            "_line_items": [],
            "_table_extraction": {"status": "unavailable", "coverage": 0.0},
            "_field_locations": {"sgst": [{"status": "ambiguous", "confidence": 0.55, "bbox": [1, 1, 10, 10]}]},
        },
        findings=[
            finding("invoice_arithmetic_consistency", "inconclusive"),
            finding("invoice_line_items_arithmetic", "passed", confidence=0.9),
        ],
        runs=[{"engine": "consistency", "status": "completed"}],
        warnings=[],
        risk={"risk_level": "low", "risk_score": 1.78},
    )
    assert result["review_required"] is True
    assert any("Grand total" in reason for reason in result["review_reasons"])
    assert 0.0 <= result["verification_coverage"] <= 1.0


def test_low_risk_conflicting_subtotal_requires_review():
    result = calculate_manual_review(
        pages=[{"page": 0, "method": "ocr", "text": "Tax Invoice\nSubtotal\nGrand Total"}],
        fields={
            "subtotal": ["15000.08", "15060.00"],
            "total": ["17700.00"],
            "_field_locations": {
                "subtotal": [
                    {"status": "ambiguous", "confidence": 0.68},
                ]
            },
        },
        findings=[finding("invoice_arithmetic_consistency", "inconclusive")],
        runs=[],
        warnings=[],
        risk={"risk_level": "low", "risk_score": 1.88},
    )
    assert result["review_required"] is True
    assert any("Conflicting" in reason for reason in result["review_reasons"])


def test_optional_missing_field_does_not_trigger_review():
    result = calculate_manual_review(
        pages=[{"page": 0, "method": "native_pdf", "text": "Tax Invoice\nSubtotal: 1000\nGrand Total: 1180"}],
        fields={"subtotal": ["1000"], "total": ["1180"], "round_off": []},
        findings=[finding("invoice_arithmetic_consistency", "passed", confidence=0.9)],
        runs=[],
        warnings=[],
        risk={"risk_level": "low", "risk_score": 1.5},
    )
    assert result["review_required"] is False


def test_required_missing_invoice_table_requires_review():
    result = calculate_manual_review(
        pages=[{"page": 0, "method": "ocr", "text": "Tax Invoice\nSubtotal: 15000\nGrand Total: 17700"}],
        fields={
            "subtotal": ["15000"],
            "total": ["17700"],
            "_table_extraction": {"status": "unavailable", "coverage": 0.0},
        },
        findings=[finding("invoice_arithmetic_consistency", "inconclusive")],
        runs=[],
        warnings=[],
        risk={"risk_level": "low", "risk_score": 1.88},
    )
    assert result["review_required"] is True
    assert any("table" in reason.lower() for reason in result["review_reasons"])


def test_fully_verified_invoice_does_not_require_review():
    result = calculate_manual_review(
        pages=[{"page": 0, "method": "native_pdf", "text": "Tax Invoice\nSubtotal: 1000\nCGST: 90\nSGST: 90\nGrand Total: 1180"}],
        fields={"subtotal": ["1000"], "cgst": ["90"], "sgst": ["90"], "total": ["1180"]},
        findings=[
            finding("invoice_arithmetic_consistency", "passed", confidence=0.9),
            finding("invoice_line_items_arithmetic", "passed", confidence=0.9),
            finding("gstin_validation", "passed", confidence=0.9),
        ],
        runs=[],
        warnings=[],
        risk={"risk_level": "low", "risk_score": 1.5},
    )
    assert result["review_required"] is False


def test_reliable_suspicious_invoice_requires_review():
    result = calculate_manual_review(
        pages=[{"page": 0, "method": "native_pdf", "text": "Tax Invoice"}],
        fields={"subtotal": ["1000"], "total": ["1500"]},
        findings=[
            finding("invoice_arithmetic_consistency", "suspicious", score=0.8, confidence=0.85),
        ],
        runs=[],
        warnings=[],
        risk={"risk_level": "medium", "risk_score": 41.5},
    )
    assert result["review_required"] is True
    assert "suspicious" in result["review_reasons"][0].lower()


def test_bank_statement_does_not_require_invoice_review_fields():
    result = calculate_manual_review(
        pages=[{"page": 0, "method": "native_pdf", "text": "Bank Statement\nOpening Balance: 1000\nClosing Balance: 1200"}],
        fields={"opening_balance": ["1000"], "closing_balance": ["1200"]},
        findings=[finding("bank_statement_balance_consistency", "passed", confidence=0.9)],
        runs=[],
        warnings=[],
        risk={"risk_level": "low", "risk_score": 1.5},
    )
    assert result["review_required"] is False


def test_reliable_ocr_identifier_is_not_classified_as_uncertain():
    from app.detectors.consistency import _ocr_evidence_is_uncertain

    fields = {
        "_field_locations": {
            "gstin": [
                {"status": "resolved", "confidence": 0.98},
            ]
        }
    }
    assert _ocr_evidence_is_uncertain(("gstin",), fields) is False


def test_low_confidence_or_conflicting_ocr_identifier_is_uncertain():
    from app.detectors.consistency import _ocr_evidence_is_uncertain

    low_confidence = {"_field_locations": {"gstin": [{"status": "resolved", "confidence": 0.42}]}}
    conflicting = {"_field_locations": {"gstin": [{"status": "ambiguous", "confidence": 0.98}]}}
    assert _ocr_evidence_is_uncertain(("gstin",), low_confidence) is True
    assert _ocr_evidence_is_uncertain(("gstin",), conflicting) is True


def test_critical_detector_timeout_requires_review():
    result = calculate_manual_review(
        pages=[{"page": 0, "method": "ocr", "text": "Tax Invoice"}],
        fields={"subtotal": ["1000"], "total": ["1180"]},
        findings=[finding("invoice_arithmetic_consistency", "inconclusive")],
        runs=[{"engine": "consistency", "status": "error"}],
        warnings=["consistency: detector execution timed out"],
        risk={"risk_level": "inconclusive", "risk_score": None},
    )
    assert result["review_required"] is True
    assert any("failed" in reason.lower() or "timed out" in reason.lower() for reason in result["review_reasons"])
