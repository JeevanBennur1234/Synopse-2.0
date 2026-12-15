"""Multi-engine OCR spatial merging and non-circular candidate resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import re
from typing import Any

from app.ocr.base import OCRWord
from app.preprocessing.fields import AMOUNT_LABELS, FIELD_LABEL_ALIASES
from app.preprocessing.monetary import parse_monetary_value

_MONEY_KEYS = frozenset(AMOUNT_LABELS) - {"opening_balance", "closing_balance"}


def _norm_text(value: str) -> str:
    return re.sub(r"\s+", "", value).casefold()


def _box_overlap_ratio(a: dict[str, Any], b: OCRWord) -> float:
    left = max(int(a.get("x", 0)), b.x)
    top = max(int(a.get("y", 0)), b.y)
    right = min(int(a.get("x", 0)) + int(a.get("w", 0)), b.x + b.w)
    bottom = min(int(a.get("y", 0)) + int(a.get("h", 0)), b.y + b.h)
    overlap = max(0, right - left) * max(0, bottom - top)
    smaller = min(max(1, int(a.get("w", 0)) * int(a.get("h", 0))), max(1, b.w * b.h))
    return overlap / smaller


def merge_words(
    tesseract_words: list[dict[str, Any]],
    paddle_words: list[OCRWord],
    page_index: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge PaddleOCR words/lines without duplicating overlapping Tesseract readings."""
    merged = [dict(word) for word in tesseract_words]
    added: list[dict[str, Any]] = []

    for paddle in paddle_words:
        # 1. Exact single-word spatial + text match
        matched_single = None
        for existing in merged:
            if _box_overlap_ratio(existing, paddle) >= 0.60 and _norm_text(str(existing.get("text", ""))) == _norm_text(paddle.text):
                matched_single = existing
                break
        if matched_single is not None:
            matched_single.setdefault("engine_confirmations", []).append(
                {"engine": "paddle", "confidence": paddle.confidence}
            )
            continue

        # 2. Multi-word Paddle span covering multiple Tesseract words with matching joined text
        overlapping = [
            existing
            for existing in merged
            if existing.get("source", "ocr") != "paddle" and _box_overlap_ratio(existing, paddle) >= 0.55
        ]
        if len(overlapping) >= 2:
            overlapping.sort(key=lambda item: (item.get("y", 0), item.get("x", 0)))
            joined_text = _norm_text("".join(str(item.get("text", "")) for item in overlapping))
            if joined_text and joined_text == _norm_text(paddle.text):
                for item in overlapping:
                    item.setdefault("engine_confirmations", []).append(
                        {"engine": "paddle", "confidence": paddle.confidence}
                    )
                continue

        word = {
            "text": paddle.text,
            "page": page_index,
            "x": paddle.x,
            "y": paddle.y,
            "w": paddle.w,
            "h": paddle.h,
            "confidence": paddle.confidence,
            "source": "paddle",
            "polygon": paddle.polygon,
            "granularity": paddle.granularity,
        }
        merged.append(word)
        added.append(word)

    merged.sort(key=lambda word: (word.get("y", 0), word.get("x", 0)))
    return merged, added


def _label_pattern_for_key(field_key: str) -> re.Pattern[str] | None:
    if field_key in AMOUNT_LABELS:
        return re.compile(r"(?<!\w)(?:" + AMOUNT_LABELS[field_key] + r")(?!\w)", re.I)
    aliases = FIELD_LABEL_ALIASES.get(field_key)
    if aliases:
        return re.compile(r"(?<!\w)(?:" + "|".join(aliases) + r")(?!\w)", re.I)
    if field_key in {"gstin", "ifsc"}:
        return re.compile(rf"\b{field_key}\b", re.I)
    return None


def _matching_paddle_confidence(
    field_key: str,
    values: list[str],
    paddle_words: list[OCRWord],
) -> tuple[float | None, bool]:
    if not paddle_words or not values:
        return None, False
    label_re = _label_pattern_for_key(field_key)
    confs: list[float] = []
    label_matched = False
    norm_values = [_norm_text(v) for v in values if v.strip()]
    for word in paddle_words:
        norm_w = _norm_text(word.text)
        if any(nv and nv in norm_w for nv in norm_values):
            if word.confidence is not None:
                confs.append(float(word.confidence))
            if label_re is not None and label_re.search(word.text):
                label_matched = True
    return ((sum(confs) / len(confs)) if confs else None), label_matched


def _matching_tesseract_confidence(
    field_key: str,
    values: list[str],
    tesseract_words: list[dict[str, Any]],
) -> float | None:
    if not tesseract_words or not values:
        return None
    confs: list[float] = []
    norm_values = [_norm_text(v) for v in values if v.strip()]
    for word in tesseract_words:
        token = _norm_text(str(word.get("text", "")))
        if not token:
            continue
        if any(token in nv or nv in token for nv in norm_values):
            conf = word.get("confidence")
            if isinstance(conf, (int, float)):
                confs.append(float(conf))
    return (sum(confs) / len(confs)) if confs else None


def _same_monetary_digits(ambiguous_raw: str, resolved_raw: str) -> bool:
    """True only when a comma-decimal artifact matches a standard decimal's exact digits."""
    if not re.fullmatch(r"\d+,\d{1,2}", ambiguous_raw.strip()):
        return False
    parsed_ambig = parse_monetary_value(ambiguous_raw)
    parsed_res = parse_monetary_value(resolved_raw)
    if parsed_ambig.status != "ambiguous" or parsed_res.status != "resolved":
        return False
    if parsed_res.normalized_value is None:
        return False
    return any(Decimal(alt) == parsed_res.normalized_value for alt in parsed_ambig.alternatives)


@dataclass
class FieldResolutionResult:
    fields: dict[str, list[str]]
    audit: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def resolve_field_evidence(
    *,
    tesseract_best_fields: dict[str, list[str]],
    tesseract_all_fields: dict[str, list[str]],
    paddle_fields: dict[str, list[str]],
    tesseract_words: list[dict[str, Any]],
    paddle_words: list[OCRWord],
    page_index: int = 0,
) -> FieldResolutionResult:
    """Resolve multi-engine field candidates using spatial/formatting/engine quality only."""
    all_keys = list(
        dict.fromkeys([*tesseract_all_fields.keys(), *paddle_fields.keys()])
    )
    resolved: dict[str, list[str]] = {}
    audit: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []

    for key in all_keys:
        tess_best = list(dict.fromkeys(str(v).strip() for v in tesseract_best_fields.get(key, []) if str(v).strip()))
        tess_all = list(dict.fromkeys(str(v).strip() for v in tesseract_all_fields.get(key, []) if str(v).strip()))
        pad_vals = list(dict.fromkeys(str(v).strip() for v in paddle_fields.get(key, []) if str(v).strip()))

        tess_conf = _matching_tesseract_confidence(key, tess_all, tesseract_words)
        pad_conf, pad_label_ok = _matching_paddle_confidence(key, pad_vals, paddle_words)

        if not tess_all and not pad_vals:
            resolved[key] = []
            continue

        if tess_all and not pad_vals:
            resolved[key] = tess_all
            audit[key] = {
                "tesseract_raw": tess_all,
                "paddle_raw": [],
                "alternatives": tess_all[1:] if len(tess_all) > 1 else [],
                "selected_value": tess_all[0] if len(tess_all) == 1 else None,
                "selection_reason": "Primary OCR (Tesseract) only; secondary OCR produced no reading." if len(tess_all) == 1 else None,
                "unresolved_reason": "Multiple primary OCR candidates present." if len(tess_all) > 1 else None,
                "agreement_status": "tesseract_only" if len(tess_all) == 1 else "unresolved_disagreement",
                "tesseract_confidence": tess_conf,
                "paddle_confidence": None,
            }
            continue

        if pad_vals and not tess_all:
            resolved[key] = pad_vals
            audit[key] = {
                "tesseract_raw": [],
                "paddle_raw": pad_vals,
                "alternatives": pad_vals[1:] if len(pad_vals) > 1 else [],
                "selected_value": pad_vals[0] if len(pad_vals) == 1 else None,
                "selection_reason": "Secondary OCR (PaddleOCR) recovered field missing in primary OCR." if len(pad_vals) == 1 else None,
                "unresolved_reason": "Multiple secondary OCR candidates present." if len(pad_vals) > 1 else None,
                "agreement_status": "paddle_recovered" if len(pad_vals) == 1 else "unresolved_disagreement",
                "tesseract_confidence": None,
                "paddle_confidence": pad_conf,
            }
            continue

        # Both engines produced values.
        if key in _MONEY_KEYS:
            tess_parsed = {v: parse_monetary_value(v) for v in tess_all}
            pad_parsed = {v: parse_monetary_value(v) for v in pad_vals}
            tess_decimals = {
                p.normalized_value for p in tess_parsed.values() if p.status == "resolved" and p.normalized_value is not None
            }
            pad_decimals = {
                p.normalized_value for p in pad_parsed.values() if p.status == "resolved" and p.normalized_value is not None
            }

            if len(tess_decimals) == 1 and tess_decimals == pad_decimals and all(
                p.status == "resolved" for p in [*tess_parsed.values(), *pad_parsed.values()]
            ):
                preferred = pad_vals[0] if "," in pad_vals[0] or "." in pad_vals[0] else tess_all[0]
                if "," in tess_all[0] and "," not in pad_vals[0]:
                    preferred = tess_all[0]
                resolved[key] = [preferred]
                audit[key] = {
                    "tesseract_raw": tess_all,
                    "paddle_raw": pad_vals,
                    "alternatives": [],
                    "selected_value": preferred,
                    "selection_reason": "Primary (Tesseract) and secondary (PaddleOCR) readings agree.",
                    "unresolved_reason": None,
                    "agreement_status": "agreed",
                    "tesseract_confidence": tess_conf,
                    "paddle_confidence": pad_conf,
                }
                continue

            # Comma-decimal formatting artifact in one engine vs exact-digit standard decimal in the other.
            if (
                len(tess_all) == 1
                and len(pad_vals) == 1
                and _same_monetary_digits(tess_all[0], pad_vals[0])
            ):
                resolved[key] = [pad_vals[0]]
                audit[key] = {
                    "tesseract_raw": tess_all,
                    "paddle_raw": pad_vals,
                    "alternatives": tess_all,
                    "selected_value": pad_vals[0],
                    "selection_reason": (
                        f"Comma-decimal OCR artifact '{tess_all[0]}' resolved to well-formed "
                        f"'{pad_vals[0]}' confirmed with matching digits by PaddleOCR."
                    ),
                    "unresolved_reason": None,
                    "agreement_status": "resolved_format_artifact",
                    "tesseract_confidence": tess_conf,
                    "paddle_confidence": pad_conf,
                }
                continue

            # Primary best pass missed the field and fallback passes disagreed internally,
            # while PaddleOCR produced a single high-confidence exact-label reading.
            if (
                not tess_best
                and len(tess_all) > 1
                and len(pad_vals) == 1
                and len(pad_decimals) == 1
                and pad_label_ok
                and (pad_conf is None or pad_conf >= 0.88)
            ):
                resolved[key] = [pad_vals[0]]
                audit[key] = {
                    "tesseract_raw": tess_all,
                    "paddle_raw": pad_vals,
                    "alternatives": tess_all,
                    "selected_value": pad_vals[0],
                    "selection_reason": (
                        "Primary Tesseract pass missed field and fallback passes conflicted internally; "
                        "selected clean exact-label secondary OCR (PaddleOCR) reading."
                    ),
                    "unresolved_reason": None,
                    "agreement_status": "paddle_recovered_over_fallback_conflict",
                    "tesseract_confidence": tess_conf,
                    "paddle_confidence": pad_conf,
                }
                continue

            combined = list(dict.fromkeys([*tess_all, *pad_vals]))
            resolved[key] = combined
            audit[key] = {
                "tesseract_raw": tess_all,
                "paddle_raw": pad_vals,
                "alternatives": combined,
                "selected_value": None,
                "selection_reason": None,
                "unresolved_reason": f"Engines disagree on {key}: Tesseract={tess_all}, PaddleOCR={pad_vals}.",
                "agreement_status": "unresolved_disagreement",
                "tesseract_confidence": tess_conf,
                "paddle_confidence": pad_conf,
            }
            warnings.append(
                f"Page {page_index}: Tesseract and PaddleOCR disagree on {key}; all readings retained for review."
            )
            continue

        # Non-monetary fields (identifiers, dates, names, etc.)
        tess_norm = {_norm_text(v) for v in tess_all}
        pad_norm = {_norm_text(v) for v in pad_vals}
        if tess_norm == pad_norm:
            resolved[key] = list(dict.fromkeys(pad_vals if len(pad_vals) == len(tess_all) else tess_all))
            audit[key] = {
                "tesseract_raw": tess_all,
                "paddle_raw": pad_vals,
                "alternatives": [],
                "selected_value": resolved[key][0] if len(resolved[key]) == 1 else None,
                "selection_reason": "Primary (Tesseract) and secondary (PaddleOCR) readings agree.",
                "unresolved_reason": None,
                "agreement_status": "agreed",
                "tesseract_confidence": tess_conf,
                "paddle_confidence": pad_conf,
            }
            continue

        combined = list(dict.fromkeys([*pad_vals, *tess_all]))
        resolved[key] = combined
        audit[key] = {
            "tesseract_raw": tess_all,
            "paddle_raw": pad_vals,
            "alternatives": combined,
            "selected_value": None,
            "selection_reason": None,
            "unresolved_reason": f"Engines disagree on {key}: Tesseract={tess_all}, PaddleOCR={pad_vals}.",
            "agreement_status": "unresolved_disagreement",
            "tesseract_confidence": tess_conf,
            "paddle_confidence": pad_conf,
        }
        warnings.append(
            f"Page {page_index}: Tesseract and PaddleOCR disagree on {key}; all readings retained for review."
        )

    return FieldResolutionResult(fields=resolved, audit=audit, warnings=warnings)
