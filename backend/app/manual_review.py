"""Centralized evidence-aware manual review decisions."""

from __future__ import annotations

from typing import Any

CRITICAL_MONEY_FIELDS = (
    "subtotal",
    "cgst",
    "sgst",
    "igst",
    "utgst",
    "cess",
    "discount",
    "shipping_charges",
    "round_off",
    "amount_payable",
    "total",
)


def _invoice_document(pages: list[dict[str, Any]], fields: dict[str, Any]) -> bool:
    text = "\n".join(str(page.get("text", "")) for page in pages if isinstance(page, dict)).casefold()
    if any(marker in text for marker in ("tax invoice", "gst invoice", "invoice number", "tax invoice no")):
        return True
    if any(fields.get(key) for key in ("subtotal", "cgst", "sgst", "igst", "total", "invoice_number")):
        return True
    return False


def _is_bank_document(pages: list[dict[str, Any]], fields: dict[str, Any]) -> bool:
    text = "\n".join(str(page.get("text", "")) for page in pages if isinstance(page, dict)).casefold()
    return any(
        marker in text
        for marker in ("bank statement", "account statement", "opening balance", "closing balance", "debit (inr)")
    ) or bool(fields.get("opening_balance") or fields.get("closing_balance"))


def calculate_manual_review(
    *,
    pages: list[dict[str, Any]],
    fields: dict[str, Any],
    findings: list[Any],
    runs: list[dict[str, Any]],
    warnings: list[str],
    risk: dict[str, Any],
) -> dict[str, Any]:
    """Return review requirement, reasons and evidence coverage without increasing risk."""
    reasons: list[str] = []
    is_invoice = _invoice_document(pages, fields)
    is_bank = _is_bank_document(pages, fields)

    suspicious = [
        finding
        for finding in findings
        if getattr(finding, "status", None) == "suspicious"
    ]
    if suspicious:
        reasons.append("Reliable suspicious document evidence requires manual review.")

    if risk.get("risk_level") == "inconclusive":
        reasons.append("Overall risk could not be established because verification evidence is incomplete.")

    if is_invoice and not is_bank:
        grand_finding = next(
            (finding for finding in findings if getattr(finding, "name", "") == "invoice_arithmetic_consistency"),
            None,
        )
        if grand_finding is not None and getattr(grand_finding, "status", None) == "inconclusive":
            reasons.append("Grand total could not be verified because critical financial evidence was unresolved.")

        locations = fields.get("_field_locations")
        if isinstance(locations, dict):
            conflicting_money: list[str] = []
            unreadable_money: list[str] = []
            for key in CRITICAL_MONEY_FIELDS:
                candidates = fields.get(key)
                candidate_count = len(candidates) if isinstance(candidates, list) else (1 if candidates else 0)
                items = locations.get(key, [])
                items = items if isinstance(items, list) else [items]
                statuses = [
                    str(item.get("status"))
                    for item in items
                    if isinstance(item, dict) and item.get("status") in ("ambiguous", "unresolved")
                ]
                if candidate_count > 1:
                    conflicting_money.append(key)
                elif statuses:
                    unreadable_money.append(key)
            if conflicting_money:
                reasons.append(
                    "Conflicting critical monetary readings require manual verification: "
                    + ", ".join(dict.fromkeys(conflicting_money))
                    + "."
                )
            if unreadable_money:
                reasons.append(
                    "Important financial evidence was unreadable or unresolved: "
                    + ", ".join(dict.fromkeys(unreadable_money))
                    + "."
                )

        table = fields.get("_table_extraction")
        if not isinstance(table, dict):
            table = {}
        table_status = table.get("status")
        if table_status in ("partial", "ambiguous", "unavailable"):
            warning = table.get("warning")
            reasons.append(
                str(warning)
                if warning
                else "Invoice product table is incomplete or unavailable; manual verification is required."
            )

        seen_id_findings: set[str] = set()
        for key in ("gstin", "supplier_gstin", "buyer_gstin", "ifsc"):
            candidates = fields.get(key)
            if not candidates:
                continue
            finding_name = "gstin_validation" if "gstin" in key else "ifsc_validation"
            if finding_name in seen_id_findings:
                continue
            finding = next(
                (item for item in findings if getattr(item, "name", "") == finding_name),
                None,
            )
            if finding is not None and getattr(finding, "status", None) == "inconclusive":
                locations = fields.get("_field_locations")
                uncertain = False
                if isinstance(locations, dict):
                    items = locations.get(key, [])
                    items = items if isinstance(items, list) else [items]
                    uncertain = any(
                        isinstance(item, dict)
                        and (
                            item.get("status") in ("ambiguous", "unresolved")
                            or (
                                isinstance(item.get("confidence"), (int, float))
                                and float(item["confidence"]) < 0.65
                            )
                        )
                        for item in items
                    )
                if uncertain or finding_name == "gstin_validation":
                    reasons.append(
                        f"Required {key.replace('_', ' ')} verification is unreliable and needs human review."
                    )
                    seen_id_findings.add(finding_name)

    for run in runs:
        if run.get("status") in ("error", "timed_out", "timeout"):
            reasons.append(
                f"Critical detector engine '{run.get('engine', 'unknown')}' failed or timed out; verification is incomplete."
            )

    lower_warnings = "\n".join(str(warning) for warning in warnings).casefold()
    if any(token in lower_warnings for token in ("ocr time budget exhausted", "targeted ocr retry budget exhausted", "detector execution failed", "processing timed out")):
        reasons.append("OCR or detector execution limits prevented complete verification.")

    reasons = list(dict.fromkeys(reasons))
    relevant = []
    for finding in findings:
        status = getattr(finding, "status", None)
        name = getattr(finding, "name", "")
        if is_invoice and not is_bank:
            if name in (
                "invoice_arithmetic_consistency",
                "invoice_line_items_arithmetic",
                "tax_rate_arithmetic",
                "cgst_sgst_symmetry",
                "gst_jurisdiction_consistency",
                "gstin_validation",
                "ifsc_validation",
                "calendar_date_validity",
                "date_chronology",
            ):
                relevant.append(status)
        elif is_bank:
            if name in (
                "bank_statement_balance_consistency",
                "calendar_date_validity",
                "ifsc_validation",
            ):
                relevant.append(status)
    resolved = sum(status in ("passed", "suspicious") for status in relevant)
    denominator = sum(status in ("passed", "suspicious", "inconclusive") for status in relevant)
    coverage = round(resolved / denominator, 4) if denominator else 0.0

    return {
        "review_required": bool(reasons),
        "review_reasons": reasons,
        "verification_coverage": coverage,
    }
