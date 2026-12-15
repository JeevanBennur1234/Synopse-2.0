"""Invoice financial arithmetic validation detector.

Validates:
1. Subtotal and grand total arithmetic consistency.
2. Discount calculations when explicitly available.
3. Tax components (CGST, SGST, IGST) aggregation.
4. Line-item arithmetic (quantity * unit_price == amount).
5. Aggregation of line items against subtotal.
6. Explicit rounding tolerance with Decimal arithmetic.
7. Ambiguous conflicting candidate lists and missing-field handling.
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

from app.preprocessing.monetary import parse_monetary_value
from app.schemas import BoundingBox, DetectorResult

# Rounding tolerance for financial currency comparisons (e.g. paisa or standard rupee rounding)
DEFAULT_ROUNDING_TOLERANCE = Decimal("1.00")
LINE_ITEM_TOLERANCE = Decimal("0.05")

def parse_decimal_candidate(raw: Any) -> Decimal | None:
    """Return a Decimal only when monetary syntax is unambiguous and valid."""
    parsed = parse_monetary_value(raw)
    return parsed.normalized_value if parsed.status == "resolved" else None


def resolve_candidate_field(
    field_key: str, fields: dict[str, Any]
) -> tuple[Decimal | None, list[str], str]:
    """Resolves a list of candidate strings for a financial field.

    Returns:
        (resolved_value, raw_candidates, status)
        where status is one of:
          - "resolved": candidate list unambiguously resolves to a single Decimal value
          - "missing": field is absent or contains no candidates
          - "conflicting": field contains multiple distinct, conflicting numeric candidates
          - "ambiguous": one or more candidates have unresolved OCR or separator ambiguity
          - "unresolved": non-empty candidates do not form valid monetary values
    """
    raw_val = fields.get(field_key)
    if raw_val is None:
        return None, [], "missing"

    if isinstance(raw_val, list):
        candidates = [str(c).strip() for c in raw_val if str(c).strip()]
    else:
        candidates = [str(raw_val).strip()]

    if not candidates:
        return None, [], "missing"

    locations = fields.get("_field_locations")
    evidence_ambiguous = False
    evidence_unresolved = False
    if isinstance(locations, dict):
        location_items = locations.get(field_key, [])
        if not isinstance(location_items, list):
            location_items = [location_items]
        for item in location_items:
            if not isinstance(item, dict):
                continue
            raw_value = str(item.get("raw_value", item.get("value", ""))).strip()
            if raw_value and raw_value not in candidates:
                continue
            evidence_status = item.get("status")
            if evidence_status == "ambiguous":
                evidence_ambiguous = True
            elif evidence_status == "unresolved":
                evidence_unresolved = True

    parsed_values: set[Decimal] = set()
    ambiguous = False
    invalid = False
    for c in candidates:
        parsed = parse_monetary_value(c)
        if parsed.normalized_value is not None:
            parsed_values.add(parsed.normalized_value)
        elif parsed.status == "ambiguous":
            ambiguous = True
        elif parsed.status == "invalid":
            invalid = True

    if len(parsed_values) > 1:
        return None, candidates, "conflicting"
    if ambiguous or evidence_ambiguous:
        return None, candidates, "ambiguous"
    if invalid or evidence_unresolved:
        return None, candidates, "unresolved"
    if not parsed_values:
        return None, candidates, "unresolved"

    return parsed_values.pop(), candidates, "resolved"


def _extract_boxes(field_key: str, fields: dict[str, Any]) -> list[BoundingBox]:
    boxes: list[BoundingBox] = []
    locations = fields.get("_field_locations")
    if isinstance(locations, dict) and field_key in locations:
        loc_data = locations[field_key]
        items = loc_data if isinstance(loc_data, list) else [loc_data]
        for item in items:
            if isinstance(item, dict):
                bbox = item.get("bbox") or item.get("box")
                page_idx = item.get("page", 0)
                if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                    try:
                        x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                        if w > 0 and h > 0 and x >= 0 and y >= 0 and page_idx >= 0:
                            boxes.append(BoundingBox(page=page_idx, x=x, y=y, w=w, h=h))
                    except (ValueError, TypeError):
                        pass
    return boxes


def has_low_field_confidence(fields: dict[str, Any], keys: tuple[str, ...]) -> bool:
    locations = fields.get("_field_locations") or {}
    for key in keys:
        if not fields.get(key):
            continue
        entries = locations.get(key, [])
        for entry in entries if isinstance(entries, list) else [entries]:
            confidence = entry.get("confidence") if isinstance(entry, dict) else None
            if isinstance(confidence, (int, float)) and 0 <= confidence < 0.65:
                return True
    return False


def validate_invoice_arithmetic(fields: dict[str, Any]) -> list[DetectorResult]:
    """Validates invoice financial arithmetic and line-item integrity."""
    results: list[DetectorResult] = []

    # 1. Resolve primary totals
    subtotal, sub_cands, sub_status = resolve_candidate_field("subtotal", fields)
    total, tot_cands, tot_status = resolve_candidate_field("total", fields)
    discount, disc_cands, disc_status = resolve_candidate_field("discount", fields)
    cgst, cgst_cands, cgst_status = resolve_candidate_field("cgst", fields)
    sgst, sgst_cands, sgst_status = resolve_candidate_field("sgst", fields)
    utgst, utgst_cands, utgst_status = resolve_candidate_field("utgst", fields)
    igst, igst_cands, igst_status = resolve_candidate_field("igst", fields)
    cess, cess_cands, cess_status = resolve_candidate_field("cess", fields)
    shipping, shipping_cands, shipping_status = resolve_candidate_field("shipping_charges", fields)
    round_off, round_off_cands, round_off_status = resolve_candidate_field("round_off", fields)

    all_boxes = (
        _extract_boxes("subtotal", fields)
        + _extract_boxes("total", fields)
        + _extract_boxes("discount", fields)
        + _extract_boxes("cgst", fields)
        + _extract_boxes("sgst", fields)
        + _extract_boxes("utgst", fields)
        + _extract_boxes("igst", fields)
        + _extract_boxes("cess", fields)
        + _extract_boxes("shipping_charges", fields)
        + _extract_boxes("round_off", fields)
    )

    # Check for ambiguous conflicting or unreadable non-empty candidates
    conflicting_fields = []
    ambiguous_fields = []
    unreadable_fields = []
    for fname, cands, fstatus in (
        ("subtotal", sub_cands, sub_status),
        ("total", tot_cands, tot_status),
        ("discount", disc_cands, disc_status),
        ("cgst", cgst_cands, cgst_status),
        ("sgst", sgst_cands, sgst_status),
        ("utgst", utgst_cands, utgst_status),
        ("igst", igst_cands, igst_status),
        ("cess", cess_cands, cess_status),
        ("shipping_charges", shipping_cands, shipping_status),
        ("round_off", round_off_cands, round_off_status),
    ):
        if fstatus == "conflicting":
            conflicting_fields.append(f"{fname}={cands}")
        elif fstatus == "ambiguous":
            ambiguous_fields.append(f"{fname}={cands}")
        elif fstatus == "missing" and cands:
            unreadable_fields.append(f"{fname}={cands}")
        elif fstatus == "unresolved":
            unreadable_fields.append(f"{fname}={cands}")

    if conflicting_fields or ambiguous_fields or unreadable_fields:
        detail_parts = []
        if conflicting_fields:
            detail_parts.append("conflicting candidates (" + ", ".join(conflicting_fields) + ")")
        if ambiguous_fields:
            detail_parts.append("ambiguous candidates (" + ", ".join(ambiguous_fields) + ")")
        if unreadable_fields:
            detail_parts.append("unreadable numeric values (" + ", ".join(unreadable_fields) + ")")
        results.append(
            DetectorResult(
                name="invoice_arithmetic_consistency",
                score=0.0,
                confidence=0.0,
                status="inconclusive",
                evidence=(
                    "Ambiguous or unreadable financial fields ("
                    + "; ".join(detail_parts)
                    + "). "
                    + (
                        "Unresolved candidate ambiguity is treated as inconclusive."
                        if conflicting_fields and not ambiguous_fields and not unreadable_fields
                        else "Unresolved candidate ambiguity and unreadable values are treated as inconclusive."
                    )
                ),
                boxes=all_boxes,
            )
        )
    elif sub_status == "missing" or tot_status == "missing":
        # Missing values are NOT automatically zero
        results.append(
            DetectorResult(
                name="invoice_arithmetic_consistency",
                score=0.0,
                confidence=0.0,
                status="inconclusive",
                evidence=(
                    f"Subtotal or grand total is missing (subtotal={sub_status}, total={tot_status}); "
                    "cannot verify invoice arithmetic."
                ),
                boxes=all_boxes,
            )
        )
    elif has_low_field_confidence(
        fields, ("subtotal", "total", "discount", "cgst", "sgst", "utgst", "igst", "cess")
    ):
        results.append(
            DetectorResult(
                name="invoice_arithmetic_consistency",
                score=0.0,
                confidence=0.0,
                status="inconclusive",
                evidence="A contributing invoice amount has OCR confidence below 0.65.",
                boxes=all_boxes,
            )
        )
    else:
        # Compute taxes (CGST, SGST, UTGST, IGST, and Cess)
        tax_sum = Decimal("0.00")
        has_taxes = False
        for tax_val, tax_status in (
            (cgst, cgst_status),
            (sgst, sgst_status),
            (utgst, utgst_status),
            (igst, igst_status),
            (cess, cess_status),
        ):
            if tax_status == "resolved" and tax_val is not None:
                tax_sum += tax_val
                has_taxes = True

        page_text = "\n".join(
            str(page.get("text", ""))
            for page in fields.get("_pages", [])
            if isinstance(page, dict)
        )
        missing_explicit_evidence: list[str] = []

        has_utgst_evidence = utgst_status == "resolved" and utgst is not None
        has_igst_evidence = igst_status == "resolved" and igst is not None
        if (
            cgst_status == "resolved"
            and cgst is not None
            and sgst_status == "missing"
            and not has_igst_evidence
            and not has_utgst_evidence
        ):
            missing_explicit_evidence.append("SGST")
        if (
            sgst_status == "resolved"
            and sgst is not None
            and cgst_status == "missing"
            and not has_igst_evidence
            and not has_utgst_evidence
        ):
            missing_explicit_evidence.append("CGST")
        if re.search(r"(?i)\b(?:cess|tax\s+inclusive|tax\s+exclusive)\b", page_text):
            if cess_status == "missing" and re.search(r"(?i)\bcess\b", page_text):
                missing_explicit_evidence.append("cess")

        if re.search(r"(?i)\b(?:discount|discount\s+amount)\b", page_text) and disc_status == "missing":
            missing_explicit_evidence.append("discount")
        if re.search(r"(?i)\b(?:shipping|freight|delivery)\s+(?:charges?|fee)\b", page_text) and shipping_status == "missing":
            missing_explicit_evidence.append("shipping charges")
        if re.search(r"(?i)\b(?:round[\s-]*off|rounding\s+adjustment)\b", page_text) and round_off_status == "missing":
            missing_explicit_evidence.append("round-off")

        explicit_zero_tax = any(
            status == "resolved" and value is not None and value == Decimal("0.00")
            for value, status in (
                (cgst, cgst_status),
                (sgst, sgst_status),
                (utgst, utgst_status),
                (igst, igst_status),
            )
        )
        if not has_taxes and not explicit_zero_tax:
            missing_explicit_evidence.append("tax amounts")

        if missing_explicit_evidence:
            results.append(
                DetectorResult(
                    name="invoice_arithmetic_consistency",
                    score=0.0,
                    confidence=0.0,
                    status="inconclusive",
                    evidence=(
                        "Grand-total calculation cannot be confirmed because required or explicitly labeled evidence is missing: "
                        + ", ".join(dict.fromkeys(missing_explicit_evidence))
                        + ". Missing values were not inferred or replaced with zero."
                    ),
                    boxes=all_boxes,
                )
            )
        else:
            disc_val = discount if (disc_status == "resolved" and discount is not None) else Decimal("0.00")
            shipping_val = shipping if (shipping_status == "resolved" and shipping is not None) else Decimal("0.00")
            round_off_val = round_off if (round_off_status == "resolved" and round_off is not None) else Decimal("0.00")

            tax_inclusive = bool(re.search(r"(?i)\btax[\s-]*inclusive\b", page_text))
            if tax_inclusive:
                expected_total = subtotal - disc_val + shipping_val + round_off_val
                basis = "tax-inclusive taxable subtotal"
            else:
                expected_total = subtotal - disc_val + tax_sum + shipping_val + round_off_val
                basis = "tax-exclusive subtotal plus applicable taxes"
            discrepancy = abs(total - expected_total)  # type: ignore[operator]

            if discrepancy <= DEFAULT_ROUNDING_TOLERANCE:
                evidence_msg = (
                    f"Invoice total arithmetic is consistent on a {basis}: subtotal ({subtotal})"
                    + (f" - discount ({disc_val})" if disc_status == "resolved" else "")
                    + (f" + taxes ({tax_sum})" if has_taxes and not tax_inclusive else "")
                    + (f" + shipping ({shipping_val})" if shipping_status == "resolved" else "")
                    + (f" + round-off ({round_off_val})" if round_off_status == "resolved" else "")
                    + f" = {expected_total}, matching grand total ({total}) within rounding tolerance {DEFAULT_ROUNDING_TOLERANCE}."
                )
                results.append(
                    DetectorResult(
                        name="invoice_arithmetic_consistency",
                        score=0.0,
                        confidence=0.90,
                        status="passed",
                        evidence=evidence_msg,
                        boxes=all_boxes,
                    )
                )
            else:
                results.append(
                    DetectorResult(
                        name="invoice_arithmetic_consistency",
                        score=0.80,
                        confidence=0.85,
                        status="suspicious",
                        evidence=(
                            f"Invoice grand total arithmetic discrepancy on a {basis}: subtotal ({subtotal})"
                            + (f" - discount ({disc_val})" if disc_status == "resolved" else "")
                            + (f" + taxes ({tax_sum})" if has_taxes and not tax_inclusive else "")
                            + (f" + shipping ({shipping_val})" if shipping_status == "resolved" else "")
                            + (f" + round-off ({round_off_val})" if round_off_status == "resolved" else "")
                            + f" yields expected {expected_total}, but extracted grand total is {total} "
                            f"(discrepancy: {discrepancy}, exceeds tolerance {DEFAULT_ROUNDING_TOLERANCE})."
                        ),
                        boxes=all_boxes,
                    )
                )

    # 2. Line items arithmetic check
    line_items = fields.get("_line_items")
    if not line_items or not isinstance(line_items, list):
        results.append(
            DetectorResult(
                name="invoice_line_items_arithmetic",
                score=0.0,
                confidence=0.0,
                status="inconclusive",
                evidence="Optional line items (_line_items) not present in extracted document fields.",
                boxes=[],
            )
        )
    else:
        line_boxes: list[BoundingBox] = []
        line_item_errors: list[str] = []
        line_item_unresolved: list[str] = []
        computed_subtotal = Decimal("0.00")
        table_metadata = fields.get("_table_extraction")
        table_complete = (
            table_metadata is None
            or (
                isinstance(table_metadata, dict)
                and table_metadata.get("status") == "resolved"
                and float(table_metadata.get("coverage", 0.0)) >= 1.0
            )
        )

        for idx, item in enumerate(line_items):
            if not isinstance(item, dict):
                continue
            desc = item.get("description", f"Item #{idx+1}")
            if item.get("status") in {"ambiguous", "partial"}:
                line_item_unresolved.append(
                    f"'{desc}': row status is {item.get('status')}; numeric evidence is incomplete or ambiguous"
                )
                continue
            cell_unresolved = False
            for cell_name, cell in (item.get("cells") or {}).items():
                if isinstance(cell, dict) and cell.get("status") in {"ambiguous", "unresolved", "invalid"}:
                    line_item_unresolved.append(
                        f"'{desc}': {cell_name} cell is {cell.get('status')}; arithmetic withheld"
                    )
                    cell_unresolved = True
                    break
            if cell_unresolved:
                continue
            qty = parse_decimal_candidate(item.get("quantity"))
            price = parse_decimal_candidate(item.get("unit_price"))
            amount = parse_decimal_candidate(item.get("amount"))
            page_idx = item.get("page", 0)

            # Extract box if item provides bbox
            bbox = item.get("bbox") or item.get("box")
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                try:
                    bx, by, bw, bh = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                    if bw > 0 and bh > 0 and bx >= 0 and by >= 0 and page_idx >= 0:
                        line_boxes.append(BoundingBox(page=page_idx, x=bx, y=by, w=bw, h=bh))
                except (ValueError, TypeError):
                    pass

            if qty is None or price is None or amount is None:
                line_item_unresolved.append(
                    f"'{desc}': missing or unparseable numeric fields (qty={item.get('quantity')}, price={item.get('unit_price')}, amount={item.get('amount')})"
                )
                continue

            expected_amt = qty * price
            discount_raw = item.get("discount")
            if isinstance(discount_raw, str) and discount_raw.strip():
                percent_match = re.search(r"(\d+(?:\.\d{1,2})?)\s*%", discount_raw)
                if percent_match:
                    discount_percent = Decimal(percent_match.group(1))
                    expected_amt = expected_amt * (Decimal("1") - discount_percent / Decimal("100"))
                else:
                    discount_value = parse_decimal_candidate(discount_raw)
                    if discount_value is not None:
                        expected_amt -= discount_value
            diff = abs(amount - expected_amt)
            if diff > LINE_ITEM_TOLERANCE:
                line_item_errors.append(
                    f"'{desc}': {qty} x {price} = {expected_amt}, but reported amount is {amount} (diff={diff})"
                )

            computed_subtotal += amount

        # Verify line items sum against subtotal
        if (
            table_complete
            and sub_status == "resolved"
            and subtotal is not None
            and not line_item_errors
            and not line_item_unresolved
        ):
            sub_diff = abs(computed_subtotal - subtotal)
            if sub_diff > DEFAULT_ROUNDING_TOLERANCE:
                line_item_errors.append(
                    f"Sum of line items ({computed_subtotal}) does not match invoice subtotal ({subtotal}) "
                    f"(difference: {sub_diff}, tolerance: {DEFAULT_ROUNDING_TOLERANCE})"
                )

        if any(
            isinstance(item.get("confidence"), (int, float)) and 0 <= item["confidence"] < 0.65
            for item in line_items if isinstance(item, dict)
        ) or (sub_status == "resolved" and has_low_field_confidence(fields, ("subtotal",))):
            results.append(
                DetectorResult(
                    name="invoice_line_items_arithmetic",
                    score=0.0,
                    confidence=0.0,
                    status="inconclusive",
                    evidence="A contributing line item or subtotal has OCR confidence below 0.65.",
                    boxes=line_boxes,
                )
            )
        elif line_item_errors:
            results.append(
                DetectorResult(
                    name="invoice_line_items_arithmetic",
                    score=0.75,
                    confidence=0.85,
                    status="suspicious",
                    evidence="Line-item arithmetic inconsistency detected: " + "; ".join(line_item_errors),
                    boxes=line_boxes,
                )
            )
        elif line_item_unresolved:
            results.append(
                DetectorResult(
                    name="invoice_line_items_arithmetic",
                    score=0.0,
                    confidence=0.0,
                    status="inconclusive",
                    evidence=(
                        "Line-item values could not be safely parsed; arithmetic validation was withheld: "
                        + "; ".join(line_item_unresolved)
                    ),
                    boxes=line_boxes,
                )
            )
        else:
            results.append(
                DetectorResult(
                    name="invoice_line_items_arithmetic",
                    score=0.0,
                    confidence=0.90,
                    status="passed",
                    evidence=(
                        f"Validated {len(line_items)} line items: quantity x unit_price matches line amount for all items, "
                        + (
                            f"and total sum ({computed_subtotal}) matches subtotal ({subtotal})."
                            if (table_complete and sub_status == "resolved" and subtotal is not None)
                            else f"and total sum is {computed_subtotal}."
                        )
                    ),
                    boxes=line_boxes,
                )
            )

    return results
