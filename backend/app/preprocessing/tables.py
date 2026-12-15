"""Geometry-aware invoice table and compatible bank statement extraction."""

from __future__ import annotations

import re
from statistics import median
from typing import Any

import cv2
import numpy as np
import pytesseract
from PIL import Image

from app.preprocessing.monetary import parse_monetary_value

DATE = r"(?:\d{4}-\d{2}-\d{2}|\d{1,2}[-/]\d{1,2}[-/]\d{4})"
NUM = r"-?(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+)(?:\.\d{1,2})?"

DEFAULT_STOP_PATTERNS = (
    r"closing balance:",
    r"opening balance:",
    r"total\s+(?:debits|credits)",
    r"end of statement",
    r"statement summary",
    r"page\s+\d+\s+of\s+\d+",
)

HEADER_ALIASES = {
    "serial": (r"sl\s*no", r"s[ .]?no", r"sr\s*no", r"serial\s*(?:no|number)", r"#"),
    "description": (
        r"item(?:\s+description)?",
        r"product",
        r"particulars",
        r"description",
        r"goods\s+description",
        r"services?",
    ),
    "hsn_sac": (r"hsn(?:\s*/?\s*sac|\s*code)?", r"sac(?:\s*code)?"),
    "quantity": (r"qty(?:\.|uantity)?", r"quantity", r"units?", r"nos"),
    "unit": (r"uom", r"unit(?:\s+type)?"),
    "unit_price": (
        r"unit\s+price",
        r"basic\s+rate",
        r"rate\s+per\s+unit",
        r"price",
        r"rate",
    ),
    "discount": (r"discount(?:\s+amount)?", r"disc(?:ount)?(?:\s*%)?"),
    "tax": (r"gst(?:\s*%?)?", r"tax\s+rate", r"cgst", r"sgst", r"igst"),
    "amount": (
        r"amount",
        r"value",
        r"line\s+total",
        r"total\s+price",
        r"taxable\s+amount",
        r"net\s+amount",
    ),
}

TERMINATORS = re.compile(
    r"(?i)\b(?:sub[\s-]*total|grand\s+total|invoice\s+total|amount\s+payable|"
    r"net\s+payable|gst\s+breakdown|cgst|sgst|igst|utgst|cess|discount|"
    r"amount\s+in\s+words|payment\s+instructions?|bank\s+details?|"
    r"terms\s*(?:and)?\s*conditions?|signature|page\s+\d+|supply\s+details?)\b"
)

TABLE_RETRY_LIMIT = 4


def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.casefold())


def _word_lines(words: list[dict[str, Any]], tolerance: float) -> list[list[dict[str, Any]]]:
    lines: list[list[dict[str, Any]]] = []
    for word in sorted(words, key=lambda item: (item.get("y", 0), item.get("x", 0))):
        y = word.get("y", 0)
        for line in lines:
            center = median([item.get("y", 0) + item.get("h", 1) / 2 for item in line])
            word_center = y + word.get("h", 1) / 2
            if abs(word_center - center) <= tolerance:
                line.append(word)
                break
        else:
            lines.append([word])
    for line in lines:
        line.sort(key=lambda item: item.get("x", 0))
    return sorted(lines, key=lambda line: min(item.get("y", 0) for item in line))


def _median_word_height(words: list[dict[str, Any]]) -> float:
    heights = [float(word.get("h", 0)) for word in words if float(word.get("h", 0)) > 0]
    return median(heights) if heights else 20.0


def _header_categories(line_words: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    line_text = " ".join(str(word.get("text", "")) for word in sorted(line_words, key=lambda item: item.get("x", 0)))
    compact_line = _compact(line_text)
    matches: list[tuple[str, dict[str, Any]]] = []
    for category, aliases in HEADER_ALIASES.items():
        for alias in aliases:
            pattern = re.compile(r"(?<!\w)" + alias + r"(?!\w)", re.I)
            match = pattern.search(line_text)
            if not match:
                continue
            prefix = _compact(line_text[:match.start()])
            suffix = _compact(line_text[:match.end()])
            start_compact = len(prefix)
            end_compact = len(suffix)
            selected = []
            position = 0
            for word in sorted(line_words, key=lambda item: item.get("x", 0)):
                token = _compact(str(word.get("text", "")))
                next_position = position + len(token)
                if next_position > start_compact and position < end_compact:
                    selected.append(word)
                position = next_position
            if selected:
                matches.append((category, {
                    "words": selected,
                    "x": min(word.get("x", 0) for word in selected),
                    "right": max(word.get("x", 0) + word.get("w", 0) for word in selected),
                    "anchor": median([
                        word.get("x", 0) + word.get("w", 0) / 2
                        for word in selected
                    ]),
                }))
            break
    unique: dict[str, dict[str, Any]] = {}
    for category, evidence in matches:
        existing = unique.get(category)
        if existing is None or evidence["anchor"] < existing["anchor"]:
            unique[category] = evidence
    return [(category, evidence) for category, evidence in unique.items()]


def _find_invoice_header(page: dict[str, Any]) -> dict[str, Any] | None:
    words = [dict(word) for word in page.get("words", []) if isinstance(word, dict)]
    if len(words) < 3:
        return None
    height = _median_word_height(words)
    lines = _word_lines(words, max(3.0, height * 0.55))
    best = None
    for line_index, line in enumerate(lines):
        matches = _header_categories(line)
        categories = {category for category, _ in matches}
        required = {"description", "amount"} if "description" in categories else set()
        if len(categories) < 2:
            continue
        if not ({"description", "amount"} <= categories or {"quantity", "unit_price", "amount"} <= categories):
            continue
        if required and not required <= categories:
            continue
        header_confidence = min(1.0, len(categories) / 5.0 + 0.45)
        evidence = {
            "line_index": line_index,
            "line": line,
            "matches": matches,
            "confidence": header_confidence,
            "bottom": max(word.get("y", 0) + word.get("h", 0) for word in line),
        }
        if best is None or evidence["confidence"] > best["confidence"]:
            best = evidence
    if best is None:
        return None
    ordered = sorted(best["matches"], key=lambda item: item[1]["anchor"])
    best["columns"] = ordered
    return best


def _column_boundaries(columns: list[tuple[str, dict[str, Any]]]) -> dict[str, tuple[float, float]]:
    ordered = [(category, evidence["anchor"], evidence["x"], evidence["right"]) for category, evidence in columns]
    boundaries: dict[str, tuple[float, float]] = {}
    for index, (category, anchor, left, right) in enumerate(ordered):
        lower = -float("inf") if index == 0 else (ordered[index - 1][1] + anchor) / 2
        upper = float("inf") if index == len(ordered) - 1 else (anchor + ordered[index + 1][1]) / 2
        boundaries[category] = (lower, upper)
    return boundaries


def _column_for_word(
    word: dict[str, Any],
    boundaries: dict[str, tuple[float, float]],
) -> str | None:
    center = word.get("x", 0) + word.get("w", 0) / 2
    candidates = [
        (category, abs(center - ((lower if lower != -float("inf") else center) + (upper if upper != float("inf") else center)) / 2))
        for category, (lower, upper) in boundaries.items()
        if lower <= center < upper
    ]
    return candidates[0][0] if candidates else None


def _bbox(words: list[dict[str, Any]]) -> list[int]:
    if not words:
        return [0, 0, 0, 0]
    x0 = min(int(word.get("x", 0)) for word in words)
    y0 = min(int(word.get("y", 0)) for word in words)
    x1 = max(int(word.get("x", 0) + word.get("w", 0)) for word in words)
    y1 = max(int(word.get("y", 0) + word.get("h", 0)) for word in words)
    return [x0, y0, x1 - x0, y1 - y0]


def _split_or_join_column(words: list[dict[str, Any]], height: float) -> str:
    ordered = sorted(words, key=lambda item: item.get("x", 0))
    pieces: list[str] = []
    previous_word: dict[str, Any] | None = None
    for word in ordered:
        text = str(word.get("text", "")).strip()
        if not text:
            continue
        if pieces:
            # Adjacent split OCR tokens (for example "1,000" and ".00") are reconstructed
            # only when their horizontal gap is comparable to a character gap.
            if previous_word is not None:
                gap = word.get("x", 0) - (previous_word.get("x", 0) + previous_word.get("w", 0))
                if gap <= max(3.0, height * 0.15):
                    pieces[-1] += text
                    previous_word = word
                    continue
        pieces.append(text)
        previous_word = word
    return " ".join(pieces).strip()


def _retry_numeric_cell(page: dict[str, Any], bbox: list[int], retry_state: dict[str, int]) -> tuple[str | None, list[str], str]:
    if retry_state["calls"] >= TABLE_RETRY_LIMIT:
        return None, [], "budget"
    source = page.get("_source_image")
    if source is None:
        return None, [], "source_unavailable"
    x, y, w, h = bbox
    image = source if isinstance(source, Image.Image) else Image.fromarray(np.asarray(source).astype("uint8"))
    image_width, image_height = image.size
    padding = max(3, int(min(w, h) * 0.25))
    crop = image.crop((
        max(0, x - padding),
        max(0, y - padding),
        min(image_width, x + w + padding),
        min(image_height, y + h + padding),
    ))
    candidates: list[str] = []
    for variant in (crop.convert("L"), crop.resize(
        (max(1, crop.width * 2), max(1, crop.height * 2)),
        resample=Image.Resampling.BICUBIC,
    ).convert("L")):
        if retry_state["calls"] >= TABLE_RETRY_LIMIT:
            break
        gray = np.asarray(variant)
        adaptive = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            min(31, max(3, gray.shape[1] // 20 * 2 + 1)),
            11,
        )
        retry_state["calls"] += 1
        try:
            for config in ("--psm 7 -c tessedit_char_whitelist=0123456789,.OISBZG", "--psm 8"):
                if retry_state["calls"] >= TABLE_RETRY_LIMIT:
                    break
                retry_state["calls"] += 1
                text = pytesseract.image_to_string(
                    adaptive,
                    config=config,
                    timeout=3,
                ).strip()
                if text:
                    candidates.append(text)
        except (pytesseract.TesseractError, RuntimeError, cv2.error, MemoryError):
            continue
    unique = list(dict.fromkeys(candidates))
    for candidate in unique:
        parsed = parse_monetary_value(candidate)
        if parsed.status == "resolved":
            return candidate, unique, "resolved"
    return None, unique, "ambiguous" if unique else "unavailable"


def _cell_evidence(
    page: dict[str, Any],
    words: list[dict[str, Any]],
    category: str,
    height: float,
    retry_state: dict[str, int],
) -> dict[str, Any]:
    raw = _split_or_join_column(words, height)
    bbox = _bbox(words)
    confidences = [
        float(word["confidence"])
        for word in words
        if isinstance(word.get("confidence"), (int, float))
    ]
    confidence = median(confidences) if confidences else None
    if category in {"quantity", "unit_price", "amount", "discount", "tax"}:
        parsed = parse_monetary_value(raw)
        normalized = format(parsed.normalized_value, "f") if parsed.normalized_value is not None else None
        status = parsed.status
        alternatives = list(parsed.alternatives)
        warning = parsed.warning
        if status != "resolved" and raw and retry_state["calls"] < TABLE_RETRY_LIMIT:
            retried, retry_candidates, retry_status = _retry_numeric_cell(page, bbox, retry_state)
            for candidate in retry_candidates:
                if candidate not in alternatives:
                    alternatives.append(candidate)
            if retried:
                retried_parsed = parse_monetary_value(retried)
                raw = retried
                normalized = format(retried_parsed.normalized_value, "f") if retried_parsed.normalized_value is not None else None
                status = retried_parsed.status
                alternatives = list(retried_parsed.alternatives)
                warning = "Region OCR retry was used; verify the original document"
            elif retry_status == "ambiguous":
                status = "ambiguous"
                warning = "Competing OCR readings require manual verification"
    else:
        normalized = raw or None
        status = "resolved" if raw else "missing"
        alternatives = []
        warning = None
    return {
        "raw": raw or None,
        "raw_value": raw or None,
        "normalized_value": normalized,
        "bbox": bbox,
        "page": page.get("page", 0),
        "confidence": confidence,
        "status": status,
        "alternatives": alternatives,
        "warning": warning,
    }


def _is_summary_line(line_words: list[dict[str, Any]]) -> bool:
    text = " ".join(str(word.get("text", "")) for word in line_words)
    return bool(TERMINATORS.search(text))


def _extract_line_region_table(words: list[dict[str, Any]], page_index: int) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Extract rows from wide line-level OCR boxes without inventing sub-word coordinates."""
    if not words:
        return [], None
    height = _median_word_height(words)
    lines = _word_lines(words, max(4.0, height * 0.60))
    header_idx = None
    header_cols: set[str] = set()
    for idx, line in enumerate(lines):
        line_text = " ".join(str(w.get("text", "")) for w in line)
        has_desc = bool(re.search(r"(?i)\b(?:description|item|product|particulars)\b", line_text))
        has_amt = bool(re.search(r"(?i)\b(?:amount|value|line\s+total|total\s+price)\b", line_text))
        has_qty_or_rate = bool(re.search(r"(?i)\b(?:qty|quantity|rate|unit\s+price|hsn|sac)\b", line_text))
        if has_desc and has_amt and has_qty_or_rate:
            header_idx = idx
            if re.search(r"(?i)\bhsn|sac\b", line_text):
                header_cols.add("hsn_sac")
            if re.search(r"(?i)\bqty|quantity\b", line_text):
                header_cols.add("quantity")
            if re.search(r"(?i)\brate|unit\s+price\b", line_text):
                header_cols.add("unit_price")
            break
    if header_idx is None:
        return [], None

    rows: list[dict[str, Any]] = []
    pending_desc: list[str] = []
    pending_words: list[dict[str, Any]] = []
    for line in lines[header_idx + 1:]:
        line_text = " ".join(str(w.get("text", "")).strip() for w in line if str(w.get("text", "")).strip())
        if not line_text:
            continue
        if TERMINATORS.search(line_text) or re.search(r"(?i)\b(?:signature|authorized|payment terms|bank details|po number)\b", line_text):
            break

        # Match: description [hsn] qty unit_price amount
        m_full = re.match(
            rf"^(.+?)\s+([0-9]{{4,8}})\s+({NUM})\s+({NUM})\s+({NUM})$",
            line_text,
        )
        m_no_hsn = re.match(
            rf"^(.+?)\s+({NUM})\s+({NUM})\s+({NUM})$",
            line_text,
        )
        hsn_val = None
        if m_full and "hsn_sac" in header_cols:
            desc, hsn_val, qty, price, amt = m_full.groups()
        elif m_no_hsn:
            desc, qty, price, amt = m_no_hsn.groups()
        else:
            if not re.search(r"\d", line_text):
                pending_desc.append(line_text)
                pending_words.extend(line)
            continue

        full_desc = " ".join([*pending_desc, desc.strip()]).strip()
        row_words = [*pending_words, *line]
        pending_desc = []
        pending_words = []

        qty_parsed = parse_monetary_value(qty)
        price_parsed = parse_monetary_value(price)
        amt_parsed = parse_monetary_value(amt)
        status = (
            "resolved"
            if qty_parsed.status == "resolved"
            and price_parsed.status == "resolved"
            and amt_parsed.status == "resolved"
            else "ambiguous"
        )
        confs = [float(w["confidence"]) for w in row_words if isinstance(w.get("confidence"), (int, float))]
        row_conf = round(median(confs), 3) if confs else 0.0
        line_bbox = _bbox(row_words)
        cells: dict[str, dict[str, Any]] = {
            "description": {
                "raw": full_desc,
                "raw_value": full_desc,
                "normalized_value": full_desc,
                "bbox": line_bbox,
                "page": page_index,
                "confidence": row_conf,
                "status": "resolved",
                "alternatives": [],
                "warning": None,
                "granularity": "line",
            },
            "quantity": {
                "raw": qty,
                "raw_value": qty,
                "normalized_value": format(qty_parsed.normalized_value, "f") if qty_parsed.normalized_value is not None else None,
                "bbox": line_bbox,
                "page": page_index,
                "confidence": row_conf,
                "status": qty_parsed.status,
                "alternatives": list(qty_parsed.alternatives),
                "warning": qty_parsed.warning,
                "granularity": "line",
            },
            "unit_price": {
                "raw": price,
                "raw_value": price,
                "normalized_value": format(price_parsed.normalized_value, "f") if price_parsed.normalized_value is not None else None,
                "bbox": line_bbox,
                "page": page_index,
                "confidence": row_conf,
                "status": price_parsed.status,
                "alternatives": list(price_parsed.alternatives),
                "warning": price_parsed.warning,
                "granularity": "line",
            },
            "amount": {
                "raw": amt,
                "raw_value": amt,
                "normalized_value": format(amt_parsed.normalized_value, "f") if amt_parsed.normalized_value is not None else None,
                "bbox": line_bbox,
                "page": page_index,
                "confidence": row_conf,
                "status": amt_parsed.status,
                "alternatives": list(amt_parsed.alternatives),
                "warning": amt_parsed.warning,
                "granularity": "line",
            },
        }
        if hsn_val:
            cells["hsn_sac"] = {
                "raw": hsn_val,
                "raw_value": hsn_val,
                "normalized_value": hsn_val,
                "bbox": line_bbox,
                "page": page_index,
                "confidence": row_conf,
                "status": "resolved",
                "alternatives": [],
                "warning": None,
                "granularity": "line",
            }
        rows.append({
            "row_id": len(rows) + 1,
            "description": full_desc,
            "hsn_sac": hsn_val,
            "quantity": qty,
            "unit": None,
            "unit_price": price,
            "discount": None,
            "tax_rate": None,
            "tax_amount": None,
            "amount": amt,
            "page": page_index,
            "confidence": row_conf,
            "status": status,
            "bbox": line_bbox,
            "granularity": "line",
            "cells": cells,
        })

    if not rows:
        return [], {
            "table_detected": True,
            "status": "unavailable",
            "coverage": 0.0,
            "header_confidence": 0.75,
            "row_count": 0,
            "warning": "Invoice table header was detected in line-level OCR, but no table rows were reconstructed.",
        }
    status = "resolved" if all(r["status"] == "resolved" for r in rows) else "partial"
    metadata = {
        "table_detected": True,
        "status": status,
        "coverage": 1.0 if status == "resolved" else 0.5,
        "header_confidence": 0.85,
        "row_count": len(rows),
    }
    if status != "resolved":
        metadata["warning"] = "Invoice table extraction is incomplete or ambiguous; row-level validation may be inconclusive."
    return rows, metadata


def _row_signature(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("page"),
        _compact(str(row.get("description") or "")),
        _compact(str(row.get("hsn_sac") or "")),
        _compact(str(row.get("quantity") or "")),
        _compact(str(row.get("unit_price") or "")),
        _compact(str(row.get("amount") or "")),
    )


def _rows_overlap_vertically(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a.get("page") != b.get("page"):
        return False
    ab = a.get("bbox") or [0, 0, 0, 0]
    bb = b.get("bbox") or [0, 0, 0, 0]
    if ab[3] <= 0 or bb[3] <= 0:
        return False
    top = max(ab[1], bb[1])
    bottom = min(ab[1] + ab[3], bb[1] + bb[3])
    overlap = max(0, bottom - top)
    smaller = min(ab[3], bb[3])
    return overlap / smaller >= 0.50


def _merge_engine_table_results(
    primary_rows: list[dict[str, Any]],
    primary_meta: dict[str, Any] | None,
    secondary_rows: list[dict[str, Any]],
    secondary_meta: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    if not secondary_rows:
        return primary_rows, primary_meta
    if not primary_rows:
        return secondary_rows, secondary_meta

    # Prefer whichever engine achieved complete resolved row reconstruction without duplication.
    primary_resolved = sum(1 for r in primary_rows if r.get("status") == "resolved")
    secondary_resolved = sum(1 for r in secondary_rows if r.get("status") == "resolved")
    if secondary_resolved > primary_resolved and len(secondary_rows) >= len(primary_rows):
        return secondary_rows, secondary_meta

    merged = list(primary_rows)
    seen_sigs = {_row_signature(r) for r in merged}
    for sec in secondary_rows:
        sig = _row_signature(sec)
        if sig in seen_sigs or any(_rows_overlap_vertically(existing, sec) for existing in merged):
            continue
        sec_copy = dict(sec)
        sec_copy["row_id"] = len(merged) + 1
        merged.append(sec_copy)
        seen_sigs.add(sig)

    if len(merged) == len(primary_rows):
        return primary_rows, primary_meta

    required = sum(1 for row in merged if row.get("quantity") and row.get("unit_price") and row.get("amount"))
    coverage = required / len(merged) if merged else 0.0
    status = "resolved" if coverage == 1.0 and all(row.get("status") == "resolved" for row in merged) else "partial"
    if any(row.get("status") == "ambiguous" for row in merged):
        status = "ambiguous"
    meta = dict(primary_meta or secondary_meta or {})
    meta.update(
        {
            "table_detected": True,
            "status": status,
            "coverage": round(coverage, 3),
            "row_count": len(merged),
        }
    )
    if status != "resolved":
        meta["warning"] = "Invoice table extraction is incomplete or ambiguous; row-level validation may be inconclusive."
    else:
        meta.pop("warning", None)
    return merged, meta


def _extract_invoice_table_from_words(page: dict[str, Any], retry_state: dict[str, int]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    words = [dict(word) for word in page.get("words", []) if isinstance(word, dict)]
    header = _find_invoice_header(page)
    if header is None:
        return [], None
    height = _median_word_height(words)
    body_words = [
        word for word in words
        if word.get("y", 0) >= header["bottom"] + max(1.0, height * 0.15)
    ]
    if not body_words:
        return [], {
            "table_detected": True,
            "status": "unavailable",
            "coverage": 0.0,
            "header_confidence": header["confidence"],
            "row_count": 0,
            "warning": "Invoice table header was detected but no table body rows were reconstructed.",
        }

    row_lines = _word_lines(body_words, max(3.0, height * 0.70))
    boundaries = _column_boundaries(header["columns"])
    rows: list[dict[str, Any]] = []
    current_description: list[dict[str, Any]] | None = None
    current_row_y: int | None = None

    for line_words in row_lines:
        if _is_summary_line(line_words):
            break
        if not line_words:
            continue
        text = " ".join(str(word.get("text", "")) for word in line_words)
        if re.search(r"(?i)\b(?:signature|authorized|payment terms|bank details|po number)\b", text):
            break

        cells: dict[str, list[dict[str, Any]]] = {
            category: [] for category, _ in header["columns"]
        }
        for word in line_words:
            category = _column_for_word(word, boundaries)
            if category is not None:
                cells.setdefault(category, []).append(word)

        line_text_words = cells.get("description", [])
        numeric_text = " ".join(
            str(word.get("text", ""))
            for category, values in cells.items()
            for word in values
            if category != "description"
        )
        if line_text_words and not re.search(r"\d", numeric_text):
            if current_description is not None:
                current_description.extend(line_text_words)
            else:
                current_description = list(line_text_words)
            continue
        if not line_text_words and not numeric_text:
            continue

        cell_evidence: dict[str, dict[str, Any]] = {}
        for category, category_words in cells.items():
            if category_words:
                cell_evidence[category] = _cell_evidence(page, category_words, category, height, retry_state)

        description = " ".join(
            str(word.get("text", ""))
            for word in sorted(
                (current_description or []) + line_text_words,
                key=lambda item: item.get("x", 0),
            )
        ).strip()
        if current_description:
            current_description = None

        amount_cell = cell_evidence.get("amount")
        quantity_cell = cell_evidence.get("quantity")
        price_cell = cell_evidence.get("unit_price")
        hsn_cell = cell_evidence.get("hsn_sac")
        unit_cell = cell_evidence.get("unit")
        discount_cell = cell_evidence.get("discount")
        tax_cell = cell_evidence.get("tax")
        if hsn_cell and quantity_cell is None:
            split_match = re.match(
                r"(?i)^([A-Za-z0-9]{3,10})\s+([0-9]+(?:\.[0-9]+)?)$",
                hsn_cell["raw_value"] or "",
            )
            if split_match:
                hsn_cell["raw"] = split_match.group(1)
                hsn_cell["raw_value"] = split_match.group(1)
                hsn_cell["normalized_value"] = split_match.group(1)
                quantity_cell = {
                    "raw": split_match.group(2),
                    "raw_value": split_match.group(2),
                    "normalized_value": split_match.group(2),
                    "bbox": hsn_cell["bbox"],
                    "page": hsn_cell["page"],
                    "confidence": hsn_cell["confidence"],
                    "status": "resolved",
                    "alternatives": [],
                    "warning": None,
                }
                cell_evidence["quantity"] = quantity_cell
        if quantity_cell is not None:
            quantity_raw = quantity_cell.get("raw_value") or ""
            quantity_letters = " ".join(re.findall(r"[A-Za-z]+", quantity_raw))
            quantity_numbers = re.findall(r"(?:\d+(?:\.\d+)?)", quantity_raw)
            if (
                quantity_letters
                and quantity_numbers
                and quantity_letters.upper().strip() not in {"O", "I", "S", "B", "Z", "G"}
            ):
                quantity_cell["raw"] = quantity_numbers[0]
                quantity_cell["raw_value"] = quantity_numbers[0]
                quantity_cell["normalized_value"] = quantity_numbers[0]
                quantity_cell["status"] = "resolved"
                quantity_cell["warning"] = None
                if description:
                    description = f"{description} {quantity_letters}".strip()

        reliable_numeric_count = sum(
            1 for cell in (quantity_cell, price_cell, amount_cell)
            if cell and cell.get("status") == "resolved"
        )
        if not description and reliable_numeric_count == 0:
            continue
        if not description and len(numeric_text) < 3:
            continue

        status = "resolved"
        unresolved = [
            cell for cell in cell_evidence.values()
            if cell.get("status") in {"ambiguous", "unresolved", "invalid", "missing"}
        ]
        if unresolved:
            status = "ambiguous" if any(cell["status"] == "ambiguous" for cell in unresolved) else "partial"

        row_words = [word for values in cells.values() for word in values]
        if current_description:
            row_words.extend(current_description)
        confidences = [
            float(cell["confidence"])
            for cell in cell_evidence.values()
            if isinstance(cell.get("confidence"), (int, float))
        ]
        row_confidence = median(confidences) if confidences else 0.0
        row_confidence = round(min(1.0, row_confidence * 0.75 + header["confidence"] * 0.25), 3)

        row = {
            "row_id": len(rows) + 1,
            "description": description or None,
            "hsn_sac": hsn_cell["raw_value"] if hsn_cell else None,
            "quantity": quantity_cell["raw_value"] if quantity_cell else None,
            "unit": unit_cell["raw_value"] if unit_cell else None,
            "unit_price": price_cell["raw_value"] if price_cell else None,
            "discount": discount_cell["raw_value"] if discount_cell else None,
            "tax_rate": tax_cell["raw_value"] if tax_cell else None,
            "tax_amount": None,
            "amount": amount_cell["raw_value"] if amount_cell else None,
            "page": page.get("page", 0),
            "confidence": row_confidence,
            "status": status,
            "bbox": _bbox(row_words),
            "cells": cell_evidence,
        }
        rows.append(row)

    # Remove duplicate rows caused by repeated OCR/header passes or repeated page headers.
    deduplicated: list[dict[str, Any]] = []
    signatures: set[tuple[Any, ...]] = set()
    for row in rows:
        signature = (
            row.get("page"),
            row.get("description"),
            row.get("hsn_sac"),
            row.get("quantity"),
            row.get("unit_price"),
            row.get("amount"),
        )
        if signature not in signatures:
            signatures.add(signature)
            row["row_id"] = len(deduplicated) + 1
            deduplicated.append(row)

    required = sum(1 for row in deduplicated if row["quantity"] and row["unit_price"] and row["amount"])
    if deduplicated:
        coverage = required / len(deduplicated)
        table_status = "resolved" if coverage == 1.0 and all(row["status"] == "resolved" for row in deduplicated) else "partial"
        if any(row["status"] == "ambiguous" for row in deduplicated):
            table_status = "ambiguous"
    else:
        coverage = 0.0
        table_status = "unavailable"
    metadata = {
        "table_detected": True,
        "status": table_status,
        "coverage": round(coverage, 3),
        "header_confidence": round(header["confidence"], 3),
        "row_count": len(deduplicated),
    }
    if table_status != "resolved":
        metadata["warning"] = "Invoice table extraction is incomplete or ambiguous; row-level validation may be inconclusive."
    return deduplicated, metadata


def _extract_invoice_table(page: dict[str, Any], retry_state: dict[str, int]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    paddle_words = page.get("_paddle_words") or []
    all_words = [dict(word) for word in page.get("words", []) if isinstance(word, dict)]
    primary_words = (
        [w for w in all_words if w.get("source") != "paddle"]
        if paddle_words
        else all_words
    )
    primary_page = dict(page, words=primary_words) if primary_words else page
    primary_rows, primary_meta = (
        _extract_invoice_table_from_words(primary_page, retry_state)
        if primary_words
        else ([], None)
    )

    if not paddle_words:
        if not primary_rows and primary_meta is None and all_words:
            return _extract_line_region_table(all_words, page.get("page", 0))
        return primary_rows, primary_meta

    need_paddle_table = (
        primary_meta is None
        or primary_meta.get("status") in {"unavailable", "partial", "ambiguous"}
        or not primary_rows
    )
    if not need_paddle_table:
        return primary_rows, primary_meta

    paddle_page = dict(page, words=[dict(w) for w in paddle_words])
    paddle_rows, paddle_meta = _extract_invoice_table_from_words(paddle_page, retry_state)
    if not paddle_rows:
        line_rows, line_meta = _extract_line_region_table(paddle_words, page.get("page", 0))
        if line_rows:
            paddle_rows, paddle_meta = line_rows, line_meta
    return _merge_engine_table_results(primary_rows, primary_meta, paddle_rows, paddle_meta)


def _extract_bank_transactions(pages: list[dict[str, Any]], stop_patterns: tuple[str, ...]) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    valid = True
    seen_header = False
    active_stops = stop_patterns

    text_only_rows: list[dict[str, Any]] = []
    for page in pages:
        if page.get("words") or page.get("method") != "native_pdf":
            continue
        lines = [line.strip() for line in page.get("text", "").splitlines() if line.strip()]
        header_index = next(
            (
                index
                for index, line in enumerate(lines)
                if re.search(r"(?i)\bdate\b", line)
                and re.search(r"(?i)\b(?:description|narration|particulars)\b", line)
                and re.search(r"(?i)\bdebit\b", line)
                and re.search(r"(?i)\bcredit\b", line)
                and re.search(r"(?i)\bbalance\b", line)
            ),
            None,
        )
        if header_index is None:
            continue
        seen_header = True
        for line in lines[header_index + 1:]:
            if any(re.match(pattern, line, re.I) for pattern in active_stops):
                break
            match = re.match(
                rf"(?i)^({DATE})\s+(.+?)\s+({NUM}|-)\s+({NUM}|-)\s+({NUM})$",
                line,
            )
            if not match:
                continue
            date_value, description, debit, credit, balance = match.groups()
            text_only_rows.append({
                "date": date_value,
                "description": description,
                "debit": "0" if debit == "-" else debit,
                "credit": "0" if credit == "-" else credit,
                "balance": balance,
                "page": page.get("page", 0),
            })
    if text_only_rows:
        return text_only_rows, []

    for page in pages:
        lines = [line.strip() for line in page.get("text", "").splitlines() if line.strip()]
        header = next(
            (
                i
                for i in range(len(lines) - 4)
                if re.fullmatch("Date", lines[i], re.I)
                and re.fullmatch("Narration|Description|Particulars", lines[i + 1], re.I)
                and all(
                    re.fullmatch(key + r"(?: \(INR\))?", lines[i + j], re.I)
                    for j, key in [(2, "Debit"), (3, "Credit"), (4, "Balance")]
                )
            ),
            None,
        )
        if header is not None:
            seen_header = True
            i = header + 5
        elif seen_header:
            i = next((idx for idx, line in enumerate(lines) if re.fullmatch(DATE, line)), len(lines))
            if i >= len(lines):
                continue
        else:
            continue

        if page.get("method") != "native_pdf":
            valid = False
            continue

        while i < len(lines):
            if any(re.match(pattern, lines[i], re.I) for pattern in active_stops):
                break
            if not re.fullmatch(DATE, lines[i]):
                if any(re.fullmatch(DATE, lines[j]) for j in range(i + 1, len(lines))):
                    valid = False
                break
            if (
                i + 4 >= len(lines)
                or not all(re.fullmatch(NUM + "|-", value) for value in lines[i + 2:i + 4])
                or not re.fullmatch(NUM, lines[i + 4])
            ):
                valid = False
                break
            row = dict(
                date=lines[i],
                description=lines[i + 1],
                debit="0" if lines[i + 2] == "-" else lines[i + 2],
                credit="0" if lines[i + 3] == "-" else lines[i + 3],
                balance=lines[i + 4],
                page=page["page"],
            )
            candidates = [word for word in page.get("words", []) if word["text"] == row["balance"]]
            if len(candidates) == 1:
                word = candidates[0]
                row["bbox"] = [word["x"], word["y"], word["w"], word["h"]]
            rows.append(row)
            i += 5

    if seen_header and valid and rows:
        return rows, []
    if seen_header:
        return [], ["Bank table layout incomplete; running balance validation withheld."]
    return [], []


def _extract_text_invoice_table(pages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Conservative text-only fallback for callers that do not provide OCR words."""
    rows: list[dict[str, Any]] = []
    active = False
    header_seen = False
    for page in pages:
        if page.get("words"):
            continue
        for line in page.get("text", "").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if re.search(r"(?i)\b(?:description|item|product|particulars)\b", stripped) and re.search(
                r"(?i)\b(?:qty|quantity|unit price|rate)\b",
                stripped,
            ) and re.search(r"(?i)\b(?:amount|value|line total|total price)\b", stripped):
                active = True
                header_seen = True
                continue
            if not active:
                continue
            if TERMINATORS.search(stripped):
                break
            match = re.match(
                rf"(?i)^(.+?)\s+({NUM})\s+({NUM})\s+({NUM})$",
                stripped,
            )
            if not match:
                continue
            description, quantity, unit_price, amount = match.groups()
            qty_result = parse_monetary_value(quantity)
            price_result = parse_monetary_value(unit_price)
            amount_result = parse_monetary_value(amount)
            status = (
                "resolved"
                if qty_result.status == "resolved"
                and price_result.status == "resolved"
                and amount_result.status == "resolved"
                else "ambiguous"
            )
            row = {
                "row_id": len(rows) + 1,
                "description": description.strip(),
                "hsn_sac": None,
                "quantity": quantity,
                "unit": None,
                "unit_price": unit_price,
                "discount": None,
                "tax_rate": None,
                "tax_amount": None,
                "amount": amount,
                "page": page.get("page", 0),
                "confidence": 0.25 if page.get("method") == "native_pdf" else 0.0,
                "status": status,
                "bbox": [0, 0, 0, 0],
                "cells": {},
            }
            rows.append(row)
    if not header_seen:
        return [], None
    metadata = {
        "table_detected": True,
        "status": "resolved" if rows and all(row["status"] == "resolved" for row in rows) else ("partial" if rows else "unavailable"),
        "coverage": 1.0 if rows else 0.0,
        "header_confidence": 0.75 if rows else 0.0,
        "row_count": len(rows),
    }
    if not rows:
        metadata["warning"] = "Invoice table header was detected but text-only row reconstruction found no complete rows."
    return rows, metadata


def extract_tables(pages: list[dict[str, Any]], stop_patterns: tuple[str, ...] | None = None):
    """Extract invoice line items and compatible bank transactions conservatively."""
    out: dict[str, Any] = {}
    warnings: list[str] = []
    active_stops = DEFAULT_STOP_PATTERNS if stop_patterns is None else stop_patterns
    retry_state = {"calls": 0}

    invoice_rows: list[dict[str, Any]] = []
    table_metadata: dict[str, Any] | None = None
    for page in pages:
        rows, metadata = _extract_invoice_table(page, retry_state)
        if metadata is not None:
            if table_metadata is None:
                table_metadata = metadata
            elif metadata["table_detected"]:
                table_metadata["row_count"] = table_metadata.get("row_count", 0) + metadata.get("row_count", 0)
        invoice_rows.extend(rows)

    if not invoice_rows and all(not page.get("words") for page in pages):
        invoice_rows, table_metadata = _extract_text_invoice_table(pages)

    if not invoice_rows and table_metadata is None:
        text = "\n".join(str(page.get("text", "")) for page in pages)
        likely_invoice = bool(re.search(r"(?i)\b(?:tax\s+invoice|gst\s+invoice|invoice\s+number)\b", text))
        has_bank_header = bool(re.search(r"(?i)\b(?:debit|credit|balance|narration|particulars)\b", text))
        likely_table_markers = re.search(
            r"(?i)\b(?:item|description|particulars|hsn|sac|qty|quantity|unit\s+price|line\s+total|taxable\s+amount)\b",
            text,
        )
        if likely_invoice and not has_bank_header:
            table_metadata = {
                "table_detected": bool(likely_table_markers),
                "status": "unavailable",
                "coverage": 0.0,
                "header_confidence": 0.0,
                "row_count": 0,
                "warning": (
                    "Possible invoice table region was not reconstructable; verify product rows and amounts against the source."
                    if likely_table_markers
                    else "Invoice text was extracted, but no item-table evidence was found; table coverage is unavailable."
                ),
            }
            out["_table_extraction"] = table_metadata
            warnings.append(table_metadata["warning"])

    if invoice_rows:
        out["_line_items"] = invoice_rows
    if table_metadata is not None:
        out["_table_extraction"] = table_metadata
        warning = table_metadata.get("warning")
        if warning and warning not in warnings:
            warnings.append(warning)

    bank_rows, bank_warnings = _extract_bank_transactions(pages, active_stops)
    if bank_rows:
        out["_bank_transactions"] = bank_rows
    warnings.extend(bank_warnings)
    return out, list(dict.fromkeys(warnings))
