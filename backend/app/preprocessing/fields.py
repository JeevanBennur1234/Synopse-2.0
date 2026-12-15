"""Conservative invoice field extraction and OCR evidence association."""

from __future__ import annotations

import re
from statistics import mean
from typing import Any

from app.preprocessing.monetary import parse_monetary_value

AMOUNT_NUMBER = (
    r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,2}(?:,[0-9]{2})+,[0-9]{3}|[0-9]+)"
    r"(?:[.,][0-9]{1,2})?"
)
AMOUNT = r"(?<![\d,])(?:(?:INR|Rs\.?|\u20b9)[ \t]*)?(" + AMOUNT_NUMBER + r")(?![\d,.%])"
AMOUNT_PREFIX = re.compile(
    r"^[ \t:=|()\[\]-]*(?:(?:INR|Rs\.?|\u20b9)[ \t]*)?"
    r"(?:[0-9]{1,2}(?:\.[0-9]{1,2})?[ \t]*%)?[ \t]*"
    r"(?:(?:INR|Rs\.?|\u20b9)[ \t]*)?[ \t:=|()\[\]-]*",
    re.IGNORECASE,
)

# Keep aliases centralized so deployments can extend label vocabulary without changing parsing logic.
FIELD_LABEL_ALIASES = {
    "invoice_number": (
        r"invoice\s*(?:no\.?|number|#)",
        r"inv(?:oice)?\s*(?:no\.?|number|#)",
        r"bill\s*(?:no\.?|number|#)",
        r"tax\s+invoice\s*(?:no\.?|number|#)",
    ),
    "invoice_date": (r"invoice\s+date", r"date\s+of\s+invoice"),
    "due_date": (r"due\s+date", r"payment\s+due\s+date"),
    "purchase_order_number": (
        r"purchase\s+order\s*(?:no\.?|number|#)",
        r"po\s*(?:no\.?|number|#)",
        r"order\s*(?:no\.?|number|#)",
    ),
    "invoice_type": (r"invoice\s+type", r"document\s+type"),
    "payment_terms": (r"payment\s+terms?", r"terms\s+of\s+payment"),
    "supplier_name": (
        r"supplier\s+name",
        r"seller\s+name",
        r"vendor\s+name",
        r"issued\s+by",
        r"supplier(?!\s+(?:gstin|pan|address|state))",
        r"seller(?!\s+(?:gstin|pan|address|state))",
        r"vendor(?!\s+(?:gstin|pan|address|state))",
    ),
    "supplier_address": (
        r"supplier\s+address",
        r"seller\s+address",
        r"vendor\s+address",
        r"from\s+address",
    ),
    "supplier_gstin": (
        r"supplier\s+gstin(?:/uin)?(?:\s*(?:no\.?|number))?",
        r"seller\s+gstin(?:/uin)?(?:\s*(?:no\.?|number))?",
        r"vendor\s+gstin(?:/uin)?(?:\s*(?:no\.?|number))?",
    ),
    "supplier_pan": (r"supplier\s+pan", r"seller\s+pan", r"vendor\s+pan"),
    "supplier_state": (r"supplier\s+state", r"seller\s+state", r"state\s+of\s+supplier"),
    "supplier_state_code": (r"supplier\s+state\s+code",),
    "buyer_name": (
        r"buyer(?!\s+(?:gstin|pan|address|state))",
        r"buyer\s+name",
        r"customer\s+name",
        r"recipient\s+name",
        r"sold\s+to",
        r"bill\s+to\s+name",
        r"billed\s+to",
        r"bill\s+to",
    ),
    "buyer_address": (r"buyer\s+address", r"recipient\s+address", r"customer\s+address"),
    "buyer_gstin": (
        r"buyer\s+gstin(?:/uin)?(?:\s*(?:no\.?|number))?",
        r"recipient\s+gstin(?:/uin)?(?:\s*(?:no\.?|number))?",
        r"customer\s+gstin(?:/uin)?(?:\s*(?:no\.?|number))?",
    ),
    "buyer_pan": (r"buyer\s+pan", r"recipient\s+pan", r"customer\s+pan"),
    "billing_address": (r"billing\s+address", r"bill\s+to\s+address"),
    "shipping_address": (r"shipping\s+address", r"ship\s+to", r"delivery\s+address"),
    "place_of_supply": (r"place\s+of\s+supply", r"pos"),
    "gstin": (r"gstin(?:/uin)?(?:\s*(?:no\.?|number))?", r"gst\s*(?:no\.?|number)"),
    "state_code": (r"state\s+code",),
    "tax_rate": (r"(?:gst|tax)\s+rate",),
    "bank_name": (r"bank\s+name", r"bank"),
    "account_number": (r"(?:bank\s+)?account\s*(?:no\.?|number)", r"a/c\s*(?:no\.?|number)"),
    "ifsc": (r"ifsc(?:\s*code)?",),
    "branch_name": (r"branch\s+name", r"bank\s+branch", r"branch"),
    "amount_in_words": (
        r"amount\s+in\s+words",
        r"amount\s*\(\s*in\s+words\s*\)",
        r"total\s+in\s+words",
    ),
}

AMOUNT_LABELS = {
    "total": (
        r"(?:grand[ \t]+total|invoice[ \t]+total|invoice[ \t]+amount|"
        r"total[ \t]+amount|net[ \t]+amount|total(?![ \t]+(?:before[ \t]+tax|payable)))"
    ),
    "subtotal": (
        r"(?:sub[\w-]*[ \t]*total|taxable[ \t]+value|total[ \t]+before[ \t]+tax|"
        r"basic[ \t]+amount|su[bpds]t[oa0u](?:t|[aou])?al)"
    ),
    "cgst": r"cgst(?:[ \t]+amount)?",
    "sgst": r"sgst(?:[ \t]+amount)?",
    "igst": r"igst(?:[ \t]+amount)?",
    "utgst": r"utgst(?:[ \t]+amount)?",
    "cess": r"cess(?:[ \t]+amount)?",
    "discount": r"discount(?:[ \t]+amount)?",
    "shipping_charges": r"(?:shipping|freight|delivery)[ \t]+charges?",
    "round_off": r"(?:round[ \t]*off|rounding[ \t]+adjustment)",
    "amount_payable": r"(?:amount[ \t]+payable|net[ \t]+payable|total[ \t]+payable)",
    "amount_due": r"(?:amount[ \t]+due|balance[ \t]+due)",
    "opening_balance": r"opening[ \t]+balance",
    "closing_balance": r"closing[ \t]+balance",
}

_TEXT_KEYS = tuple(FIELD_LABEL_ALIASES)
_AMOUNT_KEYS = tuple(AMOUNT_LABELS)
_MONEY_KEYS = frozenset(AMOUNT_LABELS) - {"opening_balance", "closing_balance"}
_OCR_FIELD_CONFIDENCE_FLOOR = 0.65
_CURRENCY_PREFIX = re.compile(r"^(?:INR|Rs\.?|\u20b9)\s*", re.IGNORECASE)


def _compile_labels(aliases: tuple[str, ...] | list[str]) -> re.Pattern[str]:
    return re.compile(r"(?<!\w)(?:" + "|".join(aliases) + r")(?!\w)", re.IGNORECASE)


def _all_label_patterns() -> list[tuple[str, re.Pattern[str]]]:
    patterns = [
        (key, _compile_labels((pattern,)))
        for key, pattern in AMOUNT_LABELS.items()
    ]
    patterns.extend(
        (key, _compile_labels(aliases))
        for key, aliases in FIELD_LABEL_ALIASES.items()
    )
    return patterns


_ALL_LABEL_PATTERNS = _all_label_patterns()


def _extract_labeled_amounts(text: str, key: str, label: str) -> list[str]:
    results = []
    labels = [
        (other_key, re.compile(r"(?<!\w)(?:" + other_label + r")(?!\w)", re.IGNORECASE))
        for other_key, other_label in AMOUNT_LABELS.items()
    ]
    current_label = re.compile(r"(?<!\w)(?:" + label + r")(?!\w)", re.IGNORECASE)
    lines = text.splitlines()
    for line_index, line in enumerate(lines):
        for match in current_label.finditer(line):
            next_label = min(
                (
                    other_match.start()
                    for other_key, other_pattern in labels
                    if other_key != key
                    for other_match in [other_pattern.search(line, match.end())]
                    if other_match is not None
                ),
                default=len(line),
            )
            segment = line[match.end():next_label]
            prefix = AMOUNT_PREFIX.match(segment)
            amount = re.match(AMOUNT, segment[prefix.end():], re.IGNORECASE) if prefix else None
            if amount is None and line_index + 1 < len(lines):
                next_line = lines[line_index + 1]
                if not any(pattern.search(next_line) for _, pattern in labels):
                    next_prefix = AMOUNT_PREFIX.match(next_line)
                    amount = (
                        re.match(AMOUNT, next_line[next_prefix.end():], re.IGNORECASE)
                        if next_prefix
                        else None
                    )
            if amount:
                results.append(amount.group(1))
    return list(dict.fromkeys(results))


def _extract_labeled_text_values(
    text: str,
    key: str,
    aliases: tuple[str, ...],
) -> list[str]:
    results = []
    label_pattern = _compile_labels(aliases)
    lines = text.splitlines()
    for line_index, line in enumerate(lines):
        for match in label_pattern.finditer(line):
            next_label = min(
                (
                    other_match.start()
                    for other_key, other_pattern in _ALL_LABEL_PATTERNS
                    if other_key != key
                    for other_match in [other_pattern.search(line, match.end())]
                    if other_match is not None
                ),
                default=len(line),
            )
            value = re.sub(r"^[ \t:=|#-]+", "", line[match.end():next_label]).strip()
            if not value and line_index + 1 < len(lines):
                next_line = lines[line_index + 1].strip()
                if next_line and not any(pattern.search(next_line) for _, pattern in _ALL_LABEL_PATTERNS):
                    value = next_line
            value = re.sub(r"[ \t|;]+$", "", value).strip()
            if key == "tax_rate":
                rate_match = re.match(r"(\d+(?:\.\d{1,2})?)\s*%", value)
                value = rate_match.group(1) if rate_match else ""
            if not value:
                continue
            if key in {
                "invoice_number",
                "purchase_order_number",
                "gstin",
                "supplier_gstin",
                "buyer_gstin",
                "supplier_pan",
                "buyer_pan",
                "account_number",
                "ifsc",
                "supplier_state_code",
                "state_code",
            }:
                token = re.match(r"[A-Za-z0-9./-]+", value)
                value = token.group(0) if token else ""
            if value:
                results.append(value)
    return list(dict.fromkeys(results))


def _extract(text: str, use_total_fallback: bool = True) -> dict[str, list[str]]:
    patterns = {
        "gstin": r"\b\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9]Z[A-Z0-9]\b",
        "dates": r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})\b",
        "ifsc": r"\b[A-Z]{4}0[A-Z0-9]{6}\b",
        "pan": r"\b[A-Z]{5}\d{4}[A-Z]\b",
        "invoice_number": r"(?im)\b(?:invoice\s*(?:no\.?|number|#)|inv\s*(?:no\.?|#)|bill\s*(?:no\.?|#)|tax\s+invoice\s*(?:no\.?|#))[ \t]*:?[ \t]*([\w./-]+)",
        "invoice_date": r"(?im)^\s*(?:invoice\s+date|date\s+of\s+invoice)[ \t]*:?[ \t]*(\d{4}-\d{2}-\d{2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})",
        "due_date": r"(?im)^\s*(?:due\s+date|payment\s+due\s+date)[ \t]*:?[ \t]*(\d{4}-\d{2}-\d{2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})",
        "tax_rate": r"(?im)^[ \t]*(?:GST rate|tax rate)[ \t]*:?[ \t]*(\d+(?:\.\d{1,2})?)%",
        "supplier_state": r"(?im)^[ \t]*(?:supplier state|seller state|state of supplier)[ \t]*:?[ \t]*([^\r\n]+)",
        "place_of_supply": r"(?im)^[ \t]*place of supply[ \t]*:?[ \t]*([^\r\n]+)",
    }
    result = {
        key: list(dict.fromkeys(re.findall(pattern, text, re.IGNORECASE)))
        for key, pattern in patterns.items()
    }
    for key in (*_TEXT_KEYS, *_AMOUNT_KEYS):
        result.setdefault(key, [])
    for key, aliases in FIELD_LABEL_ALIASES.items():
        result[key] = list(
            dict.fromkeys(result.get(key, []) + _extract_labeled_text_values(text, key, aliases))
        )
    if not result["invoice_date"] and re.search(r"\b(?:tax\s+)?invoice\b", text, re.I):
        result["invoice_date"] = list(
            dict.fromkeys(
                re.findall(
                    r"(?im)^[ \t]*date[ \t]*:?[ \t]*(\d{4}-\d{2}-\d{2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})",
                    text,
                )
            )
        )
    for key, label in AMOUNT_LABELS.items():
        result[key] = _extract_labeled_amounts(text, key, label)

    rate_labels = {
        "cgst_rate": r"cgst",
        "sgst_rate": r"sgst",
        "igst_rate": r"igst",
        "utgst_rate": r"utgst",
        "cess_rate": r"cess",
    }
    for key, label in rate_labels.items():
        matches = re.findall(
            rf"(?i)\b{label}\b[^\r\n%]{{0,80}}(\d+(?:\.\d{{1,2}})?[ \t]*%)",
            text,
        )
        result[key] = list(dict.fromkeys(value.replace(" ", "") for value in matches))

    for key, label in (("gstin", "GSTIN"), ("ifsc", "IFSC")):
        candidates = re.findall(
            r"(?im)\b" + label + r"(?:[ \t]+(?:no\.?|code|number))?[ \t]*:?[ \t]+([A-Z0-9-]{3,30})\b",
            text,
        )
        result[key] = list(
            dict.fromkeys(
                result.get(key, [])
                + [value.upper() for value in candidates if value.upper() != label.upper()]
            )
        )

    if use_total_fallback and not result["total"] and result["amount_payable"]:
        result["total"] = list(result["amount_payable"])
    return result


def extract(text: str) -> dict[str, list[str]]:
    """Extract explicitly labeled fields from text while preserving raw readings."""
    return _extract(text)


def _layout_lines(page: dict[str, Any]) -> list[list[dict[str, Any]]]:
    words = [
        word for word in page.get("words", [])
        if isinstance(word, dict) and str(word.get("text", "")).strip()
    ]
    if not words:
        return []
    ordered = sorted(words, key=lambda word: (word.get("y", 0), word.get("x", 0)))
    deduplicated = []
    for word in ordered:
        duplicate_index = next(
            (
                index
                for index, previous in enumerate(deduplicated)
                if str(previous.get("text", "")).casefold() == str(word.get("text", "")).casefold()
                and max(0, min(previous.get("x", 0) + previous.get("w", 0), word.get("x", 0) + word.get("w", 0))
                       - max(previous.get("x", 0), word.get("x", 0)))
                * max(0, min(previous.get("y", 0) + previous.get("h", 0), word.get("y", 0) + word.get("h", 0))
                      - max(previous.get("y", 0), word.get("y", 0)))
                >= 0.5 * min(
                    previous.get("w", 0) * previous.get("h", 0),
                    word.get("w", 0) * word.get("h", 0),
                )
            ),
            None,
        )
        if duplicate_index is None:
            deduplicated.append(word)
        else:
            previous = deduplicated[duplicate_index]
            if (
                isinstance(word.get("confidence"), (int, float))
                and (
                    not isinstance(previous.get("confidence"), (int, float))
                    or word["confidence"] > previous["confidence"]
                )
            ):
                deduplicated[duplicate_index] = word
    ordered = deduplicated
    rows: list[list[dict[str, Any]]] = []
    for word in ordered:
        center = word.get("y", 0) + word.get("h", 1) / 2
        row = next(
            (
                group for group in rows
                if abs(center - (group[0].get("y", 0) + group[0].get("h", 1) / 2))
                <= max(4, min(word.get("h", 1), group[0].get("h", 1)) * 0.6)
            ),
            None,
        )
        if row is None:
            rows.append([word])
        else:
            row.append(word)

    lines = []
    for row in rows:
        row = sorted(row, key=lambda word: word.get("x", 0))
        height = sorted(max(1, word.get("h", 1)) for word in row)[len(row) // 2]
        gap_threshold = max(40, round(height * 1.8))
        segment: list[dict[str, Any]] = []
        for word in row:
            if segment and word.get("x", 0) - (
                segment[-1].get("x", 0) + segment[-1].get("w", 0)
            ) > gap_threshold:
                lines.append(segment)
                segment = []
            segment.append(word)
        if segment:
            lines.append(segment)
    return sorted(lines, key=lambda line: (min(word.get("y", 0) for word in line), min(word.get("x", 0) for word in line)))


def _line_text(words: list[dict[str, Any]]) -> str:
    parts = []
    previous_word = None
    for word in words:
        text = str(word.get("text", "")).strip()
        if not text:
            continue
        if parts and previous_word is not None:
            previous = parts[-1]
            gap = word.get("x", 0) - (
                previous_word.get("x", 0) + previous_word.get("w", 0)
            )
            if (
                0 <= gap <= max(3, word.get("h", 1) * 0.12)
                and re.search(r"[\d,.]$", previous)
                and re.match(r"^[\d,.]", text)
            ):
                parts[-1] += text
                previous_word = word
                continue
        parts.append(text)
        previous_word = word
    return " ".join(parts)


def _extract_layout_page(page: dict[str, Any]) -> dict[str, list[str]]:
    lines = _layout_lines(page)
    if not lines:
        return extract(page.get("text", ""))

    texts = [_line_text(line) for line in lines]
    extracted: dict[str, list[str]] = {}

    def add_values(key: str, values: list[str]) -> None:
        if values:
            extracted.setdefault(key, []).extend(values)

    for line_text in texts:
        line_fields = _extract(line_text, use_total_fallback=False)
        for key, values in line_fields.items():
            add_values(key, values)

    # A value on the next line is accepted only when its geometry is column-compatible
    # and no intervening label could make the association ambiguous.
    for line_index, line in enumerate(lines):
        label_text = texts[line_index]
        for key, label_pattern in _ALL_LABEL_PATTERNS:
            if not label_pattern.search(label_text):
                continue
            existing = _extract(label_text, use_total_fallback=False).get(key, [])
            if existing:
                continue
            label_x = min(word.get("x", 0) for word in line)
            label_right = max(word.get("x", 0) + word.get("w", 0) for word in line)
            label_y = min(word.get("y", 0) for word in line)
            label_height = max(word.get("h", 1) for word in line)
            for candidate_index in range(line_index + 1, len(lines)):
                candidate_line = lines[candidate_index]
                candidate_text = texts[candidate_index]
                candidate_y = min(word.get("y", 0) for word in candidate_line)
                candidate_x = min(word.get("x", 0) for word in candidate_line)
                vertical_distance = candidate_y - label_y
                same_row = abs(vertical_distance) <= max(4, label_height * 0.6)
                if not same_row and not 0 < vertical_distance <= max(80, label_height * 3):
                    if vertical_distance > max(80, label_height * 3):
                        break
                    continue
                if candidate_x < label_x - max(20, label_height):
                    continue
                if not same_row and candidate_x > label_right + max(250, label_height * 8):
                    continue
                if any(pattern.search(candidate_text) for _, pattern in _ALL_LABEL_PATTERNS):
                    break

                if key in AMOUNT_LABELS:
                    combined = f"{label_text} {candidate_text}"
                    values = _extract(combined, use_total_fallback=False).get(key, [])
                else:
                    combined = f"{label_text}\n{candidate_text}"
                    values = _extract(combined, use_total_fallback=False).get(key, [])
                if values:
                    add_values(key, values)
                    break

    # Text extraction fills fields whose OCR words could not be spatially reconstructed.
    text_fields = extract(page.get("text", ""))
    for key, values in text_fields.items():
        current = extracted.get(key, [])
        for value in values:
            if value in current:
                continue
            if key in _MONEY_KEYS:
                parsed_value = parse_monetary_value(value)
                if (
                    parsed_value.status == "resolved"
                    and any(
                        parsed_value.normalized_value == parse_monetary_value(existing).normalized_value
                        and parse_monetary_value(existing).status == "resolved"
                        for existing in current
                    )
                ):
                    continue
            add_values(key, [value])

    buyer_section_start = _buyer_section_start(texts)
    generic_gstin = re.compile(r"\bgstin(?:/uin)?(?:\s*(?:no\.?|number))?\b", re.I)
    for line_index, line_text in enumerate(texts):
        if not generic_gstin.search(line_text) or re.search(
            r"\b(?:supplier|seller|vendor|buyer|recipient|customer)\b", line_text, re.I
        ):
            continue
        section = _field_section(lines, texts, line_index)
        role_key = "supplier_gstin" if section == "supplier" else "buyer_gstin" if section == "buyer" else None
        if role_key is None:
            continue
        candidates = _extract_labeled_text_values(
            line_text, "gstin", FIELD_LABEL_ALIASES["gstin"]
        )
        if not candidates and line_index + 1 < len(texts):
            candidates = _extract_labeled_text_values(
                f"{line_text}\n{texts[line_index + 1]}",
                "gstin",
                FIELD_LABEL_ALIASES["gstin"],
            )
        add_values(role_key, candidates)

    for line_index, line_text in enumerate(texts[:buyer_section_start]):
        state_match = re.match(r"(?i)^\s*state\s*[:#-]\s*(.+?)\s*$", line_text)
        if not state_match:
            continue
        state_value = state_match.group(1).strip()
        state_code = re.search(r"\((\d{1,2})\)", state_value)
        if state_code:
            add_values("supplier_state_code", [state_code.group(1)])
            add_values("state_code", [state_code.group(1)])
            state_value = state_value[:state_code.start()].strip()
        if state_value:
            add_values("supplier_state", [state_value])
    return {key: list(dict.fromkeys(values)) for key, values in extracted.items()}


def extract_pages(pages: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Extract fields per page, using OCR coordinates before text-only fallback."""
    merged: dict[str, list[str]] = {}
    for page in pages:
        page_fields = _extract_layout_page(page)
        for item in page.get("_targeted_fields", []):
            if not isinstance(item, dict):
                continue
            field_key = item.get("field")
            values = item.get("values")
            if isinstance(field_key, str) and isinstance(values, list):
                page_fields.setdefault(field_key, []).extend(
                    str(value) for value in values if str(value).strip()
                )
        field_resolution = page.get("_field_resolution")
        if isinstance(field_resolution, dict) and field_resolution:
            resolved_map = page.get("_resolved_fields") or {}
            for key, audit_entry in field_resolution.items():
                if not isinstance(audit_entry, dict):
                    continue
                status = audit_entry.get("agreement_status")
                selected = audit_entry.get("selected_value")
                if status in {
                    "agreed",
                    "resolved_format_artifact",
                    "paddle_recovered",
                    "paddle_recovered_over_fallback_conflict",
                } and selected:
                    page_fields[key] = [str(selected)]
                elif key in resolved_map and isinstance(resolved_map[key], list) and resolved_map[key]:
                    page_fields[key] = [str(v) for v in resolved_map[key] if str(v).strip()]
        for key, values in page_fields.items():
            if values:
                merged.setdefault(key, []).extend(values)
    for key in (*_TEXT_KEYS, *_AMOUNT_KEYS, "dates"):
        merged.setdefault(key, [])
    for key in ("pan", "cgst_rate", "sgst_rate", "igst_rate", "utgst_rate", "cess_rate"):
        merged.setdefault(key, [])
    merged = {key: list(dict.fromkeys(values)) for key, values in merged.items()}
    if not merged.get("total") and merged.get("amount_payable"):
        merged["total"] = list(merged["amount_payable"])
    return merged


def _compact(value: str) -> str:
    return re.sub(r"\s+", "", value).casefold()


def _word_match(
    words: list[dict[str, Any]],
    candidate: str,
    label_pattern: re.Pattern[str] | None,
) -> tuple[list[dict[str, Any]], str] | None:
    text_parts = []
    char_to_word = []
    for index, word in enumerate(words):
        if index:
            text_parts.append(" ")
            char_to_word.append(-1)
        token = str(word.get("text", ""))
        text_parts.append(token)
        char_to_word.extend([index] * len(token))
    joined = "".join(text_parts)
    compact_chars = []
    compact_to_word = []
    for char, word_index in zip(joined, char_to_word):
        if not char.isspace():
            compact_chars.append(char.casefold())
            compact_to_word.append(word_index)
    compact_text = "".join(compact_chars)
    search_start = 0
    method = "text_match"
    if label_pattern:
        match = label_pattern.search(joined)
        if match:
            search_start = len(_compact(joined[:match.end()]))
            method = "label_horizontal"
    compact_candidate = _compact(candidate)
    if not compact_candidate:
        return None
    start = compact_text.find(compact_candidate, search_start)
    if start < 0:
        return None
    indexes = sorted(set(compact_to_word[start:start + len(compact_candidate)]))
    selected = [words[index] for index in indexes if index >= 0]
    return (selected, method) if selected else None


def _section_for(lines: list[list[dict[str, Any]]], line_index: int) -> str:
    section = "invoice_header"
    for line in lines[:line_index + 1]:
        text = _line_text(line)
        if re.search(r"\b(?:supplier|seller|vendor|from)\b", text, re.I):
            section = "supplier"
        elif re.search(r"\b(?:buyer|recipient|customer|bill(?:ed)?\s+to|sold\s+to)\b", text, re.I):
            section = "buyer"
        elif re.search(r"\b(?:description|item|qty|quantity|unit\s+price|rate)\b", text, re.I):
            section = "item_table"
        elif re.search(r"\b(?:subtotal|taxable\s+value|grand\s+total|invoice\s+total|amount\s+payable)\b", text, re.I):
            section = "financial_summary"
    return section


def _buyer_section_start(texts: list[str]) -> int:
    pattern = _compile_labels(
        FIELD_LABEL_ALIASES["buyer_name"] + FIELD_LABEL_ALIASES["buyer_gstin"]
    )
    return next((index for index, text in enumerate(texts) if pattern.search(text)), len(texts))


def _field_section(lines: list[list[dict[str, Any]]], texts: list[str], line_index: int) -> str:
    section = _section_for(lines, line_index)
    if section == "invoice_header" and line_index < _buyer_section_start(texts):
        return "supplier"
    return section


def _labels_for_key(key: str) -> re.Pattern[str] | None:
    if key in AMOUNT_LABELS:
        return _compile_labels((AMOUNT_LABELS[key],))
    if key == "invoice_date":
        return _compile_labels(FIELD_LABEL_ALIASES["invoice_date"] + (r"date",))
    aliases = FIELD_LABEL_ALIASES.get(key)
    if key in {"supplier_gstin", "buyer_gstin"} and aliases:
        return _compile_labels(aliases + FIELD_LABEL_ALIASES["gstin"])
    if key in {"supplier_state", "supplier_state_code", "state_code"} and aliases:
        return _compile_labels(aliases + (r"state",))
    if aliases:
        return _compile_labels(aliases)
    if key == "gstin":
        return re.compile(r"\bgstin(?:/uin)?(?:\s*(?:no\.?|number))?\b", re.I)
    if key == "ifsc":
        return re.compile(r"\bifsc(?:\s*code)?\b", re.I)
    if key == "pan":
        return re.compile(r"\bpan\b", re.I)
    if key in {"cgst_rate", "sgst_rate", "igst_rate", "utgst_rate", "cess_rate"}:
        return re.compile(r"\b" + key.removesuffix("_rate") + r"\b", re.I)
    return None


def _match_location(
    lines: list[list[dict[str, Any]]],
    texts: list[str],
    line_index: int,
    candidate: str,
    label_pattern: re.Pattern[str] | None,
) -> tuple[list[dict[str, Any]], str] | None:
    same_line = _word_match(lines[line_index], candidate, label_pattern)
    if same_line:
        return same_line
    anchor = lines[line_index]
    anchor_y = min(word.get("y", 0) for word in anchor)
    anchor_x = min(word.get("x", 0) for word in anchor)
    anchor_right = max(word.get("x", 0) + word.get("w", 0) for word in anchor)
    anchor_height = max(word.get("h", 1) for word in anchor)

    for candidate_index in range(line_index + 1, len(lines)):
        next_line = lines[candidate_index]
        next_y = min(word.get("y", 0) for word in next_line)
        next_x = min(word.get("x", 0) for word in next_line)
        vertical_distance = next_y - anchor_y
        same_row = abs(vertical_distance) <= max(4, anchor_height * 0.6)
        if not same_row and not 0 < vertical_distance <= max(80, anchor_height * 3):
            if vertical_distance > max(80, anchor_height * 3):
                break
            continue
        if next_x < anchor_x - max(20, anchor_height):
            continue
        if not same_row and next_x > anchor_right + max(250, anchor_height * 8):
            continue
        if any(pattern.search(texts[candidate_index]) for _, pattern in _ALL_LABEL_PATTERNS):
            break
        match = _word_match(next_line, candidate, None)
        if match:
            return (match[0], "label_same_row" if same_row else "label_vertical")
    return None


def locate(pages: list[dict[str, Any]], fields: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Associate extracted candidates with their nearest label and original page coordinates."""
    out: dict[str, list[dict[str, Any]]] = {}
    for key, raw_values in fields.items():
        if isinstance(raw_values, (list, tuple)):
            values = [str(value) for value in raw_values if str(value).strip()]
        elif raw_values is None:
            values = []
        else:
            values = [str(raw_values)] if str(raw_values).strip() else []
        matches = []
        for page in pages:
            lines = _layout_lines(page)
            texts = [_line_text(line) for line in lines]
            role_sections = {
                "supplier_gstin": "supplier",
                "buyer_gstin": "buyer",
                "supplier_state": "supplier",
                "supplier_state_code": "supplier",
                "state_code": "supplier",
            }
            label_pattern = _labels_for_key(key)
            if (
                key == "total"
                and label_pattern is not None
                and not label_pattern.search("\n".join(texts))
            ):
                label_pattern = _compile_labels((AMOUNT_LABELS["amount_payable"],))
            for value in values:
                for line_index, line in enumerate(lines):
                    if key in role_sections and _field_section(lines, texts, line_index) != role_sections[key]:
                        continue
                    if key == "invoice_date" and re.search(
                        r"\b(?:due|payment)\s+date\b", texts[line_index], re.I
                    ):
                        continue
                    label_matches = label_pattern is None or label_pattern.search(texts[line_index])
                    if label_pattern is not None and not label_matches:
                        continue
                    found = _match_location(lines, texts, line_index, value, label_pattern)
                    if not found and label_pattern is None:
                        found = _word_match(line, value, None)
                    if not found:
                        continue

                    selected_words, method = found
                    x0 = min(word.get("x", 0) for word in selected_words)
                    y0 = min(word.get("y", 0) for word in selected_words)
                    x1 = max(word.get("x", 0) + word.get("w", 0) for word in selected_words)
                    y1 = max(word.get("y", 0) + word.get("h", 0) for word in selected_words)
                    confidences = [
                        float(word["confidence"])
                        for word in selected_words
                        if isinstance(word.get("confidence"), (int, float))
                    ]
                    confirmations = [
                        confirmation
                        for word in selected_words
                        for confirmation in (
                            list(word.get("ocr_confirmations", []))
                            + list(word.get("engine_confirmations", []))
                        )
                        if isinstance(confirmation, dict)
                        and isinstance(confirmation.get("confidence"), (int, float))
                    ]
                    confidences.extend(float(item["confidence"]) for item in confirmations)
                    confidence = mean(confidences) if confidences else None
                    ocr_passes = sorted(
                        {
                            str(word["ocr_pass"])
                            for word in selected_words
                            if word.get("ocr_pass")
                        }
                        | {
                            str(item["pass"])
                            for item in confirmations
                            if item.get("pass")
                        }
                    )
                    alternatives = list(dict.fromkeys(item for item in values if item != value))
                    normalized_value: str | None = value
                    warning = None
                    status = "resolved"
                    if key in _MONEY_KEYS:
                        parsed = parse_monetary_value(value)
                        normalized_value = (
                            format(parsed.normalized_value, "f")
                            if parsed.normalized_value is not None
                            else None
                        )
                        alternatives = list(dict.fromkeys(alternatives + list(parsed.alternatives)))
                        if parsed.status != "resolved":
                            status = "ambiguous" if parsed.status == "ambiguous" else "unresolved"
                            warning = parsed.warning
                    if alternatives and key != "gstin":
                        same_monetary_reading = False
                        if key in _MONEY_KEYS:
                            readings = [
                                parse_monetary_value(item)
                                for item in [value, *alternatives]
                            ]
                            normalized = {
                                item.normalized_value
                                for item in readings
                                if item.status == "resolved"
                            }
                            same_monetary_reading = (
                                len(normalized) == 1
                                and all(item.status == "resolved" for item in readings)
                            )
                        if not same_monetary_reading:
                            status = "ambiguous"
                            warning = warning or "Multiple extracted candidates require manual verification"
                    if confidence is not None and confidence < _OCR_FIELD_CONFIDENCE_FLOOR:
                        status = "ambiguous"
                        warning = warning or "OCR field confidence is low; verify against the source"
                        normalized_value = None
                    sources = {
                        str(word.get("source"))
                        for word in selected_words
                        if word.get("source")
                    }
                    source = (
                        "native_pdf+ocr"
                        if "native_pdf+ocr" in sources
                        else "native_pdf"
                        if sources and sources <= {"native_pdf"}
                        else "native_pdf"
                        if not sources and page.get("method") == "native_pdf"
                        else "ocr"
                    )
                    match_entry = {
                        "value": value,
                        "raw_value": value,
                        "normalized_value": normalized_value,
                        "confidence": confidence,
                        "page": page.get("page", 0),
                        "x": x0,
                        "y": y0,
                        "w": x1 - x0,
                        "h": y1 - y0,
                        "bbox": [x0, y0, x1 - x0, y1 - y0],
                        "status": status,
                        "alternatives": alternatives,
                        "source": source,
                        "warning": warning,
                        "extraction_method": (
                            "+".join(ocr_passes) + ":" + method if ocr_passes else method
                        ),
                        "ocr_passes": ocr_passes,
                        "independent_ocr_agreement": len(confirmations),
                        "independent_ocr_confidences": [
                            float(item["confidence"]) for item in confirmations
                        ],
                        "section": _section_for(lines, line_index),
                    }
                    page_res = page.get("_field_resolution")
                    if isinstance(page_res, dict) and key in page_res:
                        match_entry["ocr_resolution"] = page_res[key]
                    matches.append(match_entry)
        if key == "gstin" and len(matches) > 1:
            for idx_a, item_a in enumerate(matches):
                for idx_b in range(idx_a + 1, len(matches)):
                    item_b = matches[idx_b]
                    if item_a["page"] != item_b["page"]:
                        continue
                    if str(item_a["value"]).upper() == str(item_b["value"]).upper():
                        continue
                    left = max(item_a["x"], item_b["x"])
                    top = max(item_a["y"], item_b["y"])
                    right = min(item_a["x"] + item_a["w"], item_b["x"] + item_b["w"])
                    bottom = min(item_a["y"] + item_a["h"], item_b["y"] + item_b["h"])
                    overlap = max(0, right - left) * max(0, bottom - top)
                    smaller = min(max(1, item_a["w"] * item_a["h"]), max(1, item_b["w"] * item_b["h"]))
                    if overlap / smaller >= 0.45:
                        for item in (item_a, item_b):
                            item["status"] = "ambiguous"
                            item["warning"] = item.get("warning") or "Multiple conflicting OCR GSTIN candidates at the same region require manual verification"
        out[key] = matches
    return out
