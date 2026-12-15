"""Tests for invoice arithmetic consistency detector."""

from decimal import Decimal
import pytest
from app.detectors.consistency.arithmetic import (
    parse_decimal_candidate,
    resolve_candidate_field,
    validate_invoice_arithmetic,
)


def test_parse_decimal_candidate():
    assert parse_decimal_candidate("1,000.50") == Decimal("1000.50")
    assert parse_decimal_candidate("₹ 50,000.00") == Decimal("50000.00")
    assert parse_decimal_candidate("1,25,000.00") == Decimal("125000.00")
    assert parse_decimal_candidate("12,34,567.89") == Decimal("1234567.89")
    assert parse_decimal_candidate("1,234,567.89") == Decimal("1234567.89")
    assert parse_decimal_candidate("INR 125000") == Decimal("125000")
    assert parse_decimal_candidate("Rs. 125000.00") == Decimal("125000.00")
    assert parse_decimal_candidate("0.00") == Decimal("0.00")
    assert parse_decimal_candidate("-120.00") == Decimal("-120.00")
    assert parse_decimal_candidate("invalid") is None
    assert parse_decimal_candidate("") is None
    assert parse_decimal_candidate(None) is None


@pytest.mark.parametrize(
    "raw",
    ["900,00", "1O,000.00", "90O.00", "12,34,56.78", "1,000..00"],
)
def test_unsafe_monetary_formats_remain_unresolved(raw):
    assert parse_decimal_candidate(raw) is None


def test_resolve_candidate_field():
    # Unambiguous
    val, cands, status = resolve_candidate_field("total", {"total": ["1,000.00", "1000.00"]})
    assert val == Decimal("1000.00")
    assert status == "resolved"

    # Conflicting
    val, cands, status = resolve_candidate_field("total", {"total": ["1,000.00", "1,200.00"]})
    assert val is None
    assert status == "conflicting"

    # Missing
    val, cands, status = resolve_candidate_field("total", {"total": []})
    assert val is None
    assert status == "missing"


def test_ambiguous_decimal_comma_is_not_resolved_as_thousands_separator():
    value, candidates, status = resolve_candidate_field("cgst", {"cgst": ["900,00"]})

    assert value is None
    assert candidates == ["900,00"]
    assert status == "ambiguous"


def test_low_confidence_field_evidence_is_not_confirmed_by_numeric_syntax():
    value, candidates, status = resolve_candidate_field(
        "cgst",
        {
            "cgst": ["900.00"],
            "_field_locations": {
                "cgst": [
                    {
                        "raw_value": "900.00",
                        "confidence": 0.42,
                        "status": "ambiguous",
                        "source": "ocr",
                    }
                ]
            },
        },
    )

    assert value is None
    assert candidates == ["900.00"]
    assert status == "ambiguous"


def test_ambiguous_tax_amount_makes_invoice_arithmetic_inconclusive():
    results = validate_invoice_arithmetic(
        {
            "subtotal": ["10000.00"],
            "cgst": ["900,00"],
            "sgst": ["900.00"],
            "total": ["11800.00"],
        }
    )

    result = next(r for r in results if r.name == "invoice_arithmetic_consistency")
    assert result.status == "inconclusive"
    assert result.score == 0.0


def test_validate_invoice_arithmetic_clean():
    fields = {
        "subtotal": ["1,000.00"],
        "cgst": ["90.00"],
        "sgst": ["90.00"],
        "total": ["1,180.00"],
        "discount": [],
    }
    results = validate_invoice_arithmetic(fields)
    assert len(results) == 2
    tot_res = next(r for r in results if r.name == "invoice_arithmetic_consistency")
    assert tot_res.status == "passed"
    assert tot_res.score == 0.0


def test_validate_invoice_arithmetic_with_discount():
    fields = {
        "subtotal": ["1,000.00"],
        "discount": ["100.00"],
        "cgst": ["81.00"],
        "sgst": ["81.00"],
        "total": ["1,062.00"],
    }
    results = validate_invoice_arithmetic(fields)
    tot_res = next(r for r in results if r.name == "invoice_arithmetic_consistency")
    assert tot_res.status == "passed"
    assert tot_res.score == 0.0


def test_validate_invoice_arithmetic_mismatch():
    fields = {
        "subtotal": ["1,000.00"],
        "cgst": ["90.00"],
        "sgst": ["90.00"],
        "total": ["1,500.00"],  # Expected 1,180.00
    }
    results = validate_invoice_arithmetic(fields)
    tot_res = next(r for r in results if r.name == "invoice_arithmetic_consistency")
    assert tot_res.status == "suspicious"
    assert tot_res.score >= 0.75
    assert "discrepancy" in tot_res.evidence


def test_tax_inclusive_grand_total_uses_printed_subtotal_without_taxes():
    fields = {
        "_pages": [{"page": 0, "method": "native_pdf", "text": "Tax Inclusive invoice\nSubtotal: 1000.00\nGrand Total: 1000.00"}],
        "subtotal": ["1000.00"],
        "cgst": ["100.00"],
        "sgst": ["100.00"],
        "total": ["1000.00"],
    }
    results = validate_invoice_arithmetic(fields)
    tot_res = next(r for r in results if r.name == "invoice_arithmetic_consistency")
    assert tot_res.status == "passed"
    assert "tax-inclusive" in tot_res.evidence


def test_explicit_zero_tax_remains_valid_evidence():
    fields = {
        "subtotal": ["1000.00"],
        "cgst": ["0.00"],
        "sgst": ["0.00"],
        "igst": ["0.00"],
        "total": ["1000.00"],
    }
    results = validate_invoice_arithmetic(fields)
    tot_res = next(r for r in results if r.name == "invoice_arithmetic_consistency")
    assert tot_res.status == "passed"


def test_missing_shipping_label_evidence_makes_grand_total_inconclusive():
    fields = {
        "_pages": [{"page": 0, "method": "native_pdf", "text": "Subtotal: 1000.00\nShipping Charges:\nGrand Total: 1180.00"}],
        "subtotal": ["1000.00"],
        "cgst": ["90.00"],
        "sgst": ["90.00"],
        "igst": ["0.00"],
        "total": ["1180.00"],
    }
    results = validate_invoice_arithmetic(fields)
    tot_res = next(r for r in results if r.name == "invoice_arithmetic_consistency")
    assert tot_res.status == "inconclusive"
    assert "shipping charges" in tot_res.evidence


def test_validate_invoice_arithmetic_missing_fields_inconclusive():
    fields = {
        "subtotal": [],
        "total": ["1,180.00"],
    }
    results = validate_invoice_arithmetic(fields)
    tot_res = next(r for r in results if r.name == "invoice_arithmetic_consistency")
    assert tot_res.status == "inconclusive"


def test_validate_invoice_arithmetic_multiple_financial_candidates_inconclusive():
    fields = {
        "subtotal": ["1,000.00", "1,500.00"],
        "total": ["1,180.00"],
    }
    results = validate_invoice_arithmetic(fields)
    tot_res = next(r for r in results if r.name == "invoice_arithmetic_consistency")
    assert tot_res.status == "inconclusive"
    assert tot_res.score == 0.0
    assert "Unresolved candidate ambiguity is treated as inconclusive" in tot_res.evidence


def test_validate_line_items_arithmetic_clean():
    fields = {
        "subtotal": ["1000.00"],
        "total": ["1000.00"],
        "_line_items": [
            {
                "description": "Item A",
                "quantity": "2",
                "unit_price": "300.00",
                "amount": "600.00",
                "page": 0,
            },
            {
                "description": "Item B",
                "quantity": "4",
                "unit_price": "100.00",
                "amount": "400.00",
                "page": 0,
            },
        ],
    }
    results = validate_invoice_arithmetic(fields)
    line_res = next(r for r in results if r.name == "invoice_line_items_arithmetic")
    assert line_res.status == "passed"
    assert line_res.score == 0.0


def test_validate_line_items_percentage_discount():
    fields = {
        "subtotal": ["180.00"],
        "_table_extraction": {"status": "resolved", "coverage": 1.0},
        "_line_items": [
            {
                "description": "Discounted item",
                "quantity": "2",
                "unit_price": "100.00",
                "discount": "10%",
                "amount": "180.00",
                "page": 0,
            }
        ],
    }
    results = validate_invoice_arithmetic(fields)
    line_res = next(r for r in results if r.name == "invoice_line_items_arithmetic")
    assert line_res.status == "passed"


def test_validate_line_items_partial_table_is_inconclusive_for_sum():
    fields = {
        "subtotal": ["1000.00"],
        "_table_extraction": {"status": "partial", "coverage": 0.5},
        "_line_items": [
            {
                "description": "Incomplete item",
                "quantity": None,
                "unit_price": "300.00",
                "amount": "600.00",
                "page": 0,
                "status": "partial",
            }
        ],
    }
    results = validate_invoice_arithmetic(fields)
    line_res = next(r for r in results if r.name == "invoice_line_items_arithmetic")
    assert line_res.status == "inconclusive"
    assert "row status is partial" in line_res.evidence


def test_validate_line_items_arithmetic_unit_price_mismatch():
    fields = {
        "subtotal": ["1000.00"],
        "_line_items": [
            {
                "description": "Bad item",
                "quantity": "2",
                "unit_price": "300.00",
                "amount": "999.00",  # Expected 600.00
                "page": 0,
            }
        ],
    }
    results = validate_invoice_arithmetic(fields)
    line_res = next(r for r in results if r.name == "invoice_line_items_arithmetic")
    assert line_res.status == "suspicious"
    assert "999.00" in line_res.evidence


def test_validate_line_items_sum_subtotal_mismatch():
    fields = {
        "subtotal": ["2000.00"],
        "_line_items": [
            {
                "description": "Item A",
                "quantity": "1",
                "unit_price": "500.00",
                "amount": "500.00",
                "page": 0,
            }
        ],
    }
    results = validate_invoice_arithmetic(fields)
    line_res = next(r for r in results if r.name == "invoice_line_items_arithmetic")
    assert line_res.status == "suspicious"
    assert "Sum of line items" in line_res.evidence


def test_validate_line_items_ambiguous_amount_is_inconclusive():
    results = validate_invoice_arithmetic(
        {
            "subtotal": ["900.00"],
            "total": ["900.00"],
            "_line_items": [
                {
                    "description": "Uncertain OCR amount",
                    "quantity": "1",
                    "unit_price": "900.00",
                    "amount": "90O.00",
                    "page": 0,
                }
            ],
        }
    )
    line_result = next(r for r in results if r.name == "invoice_line_items_arithmetic")
    assert line_result.status == "inconclusive"
    assert line_result.score == 0.0


def test_validate_invoice_arithmetic_utgst_and_cess():
    fields = {
        "subtotal": ["10,000.00"],
        "discount": ["500.00"],
        "cgst": ["900.00"],
        "utgst": ["900.00"],
        "cess": ["200.00"],
        "total": ["11,500.00"],  # 10000 - 500 + 900 + 900 + 200
    }
    results = validate_invoice_arithmetic(fields)
    tot_res = next(r for r in results if r.name == "invoice_arithmetic_consistency")
    assert tot_res.status == "passed"
    assert tot_res.score == 0.0


def test_validate_invoice_arithmetic_unreadable_tax_inconclusive():
    fields = {
        "subtotal": ["10,000.00"],
        "cgst": ["unreadable"],
        "total": ["11,800.00"],
    }
    results = validate_invoice_arithmetic(fields)
    tot_res = next(r for r in results if r.name == "invoice_arithmetic_consistency")
    assert tot_res.status == "inconclusive"
    assert tot_res.score == 0.0
