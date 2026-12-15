from __future__ import annotations

import io
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import fitz
import numpy as np
import pytesseract
from PIL import Image, ImageOps

from app.preprocessing.fields import AMOUNT, AMOUNT_LABELS, FIELD_LABEL_ALIASES, extract, extract_pages
from app.preprocessing.monetary import parse_monetary_value
from app.ocr.hybrid_engine import HybridOCREngine

MAX_PAGES = 30
MAX_PIXELS = 20_000_000
OCR_MAX_PIXELS = 10_000_000
MAX_DOCUMENT_OCR_SECONDS = 55.0
MAX_HYBRID_DOCUMENT_OCR_SECONDS = 90.0
MAX_PAGE_OCR_SECONDS = 16.0
OCR_CALL_TIMEOUT_SECONDS = 5.0
MAX_TARGETED_OCR_CALLS = 2
MIN_TARGETED_OCR_CONFIDENCE = 0.50
MIN_NATIVE_WORDS = 5
MIN_NATIVE_CHARACTERS = 30
CORE_FIELDS = ("invoice_number", "gstin", "subtotal", "cgst", "sgst", "igst", "total")
OCR_PASSES = (
    ("default", ""),
    ("psm_6_adaptive", "--psm 6"),
    ("psm_11_otsu", "--psm 11"),
    ("psm_4_deskewed", "--psm 4"),
)

Image.MAX_IMAGE_PIXELS = MAX_PIXELS
if os.environ.get("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
elif Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe").exists():
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


@dataclass(frozen=True)
class OCRVariant:
    name: str
    image: np.ndarray
    source_to_variant: np.ndarray


def validate(data: bytes) -> str:
    try:
        if data.startswith(b"%PDF-"):
            with fitz.open(stream=data, filetype="pdf") as doc:
                if doc.needs_pass:
                    raise ValueError("Password-protected PDF is not supported")
                if not 1 <= len(doc) <= MAX_PAGES:
                    raise ValueError(f"PDF has {len(doc)} pages; allowed range is 1-{MAX_PAGES}")
                for page in doc:
                    if page.rect.width * page.rect.height * 4 > MAX_PIXELS:
                        raise ValueError("PDF page too large")
            return ".pdf"
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in ("PNG", "JPEG") or im.width * im.height > MAX_PIXELS:
                raise ValueError("Only PNG/JPEG images up to 20 megapixels are supported")
            suffix = ".png" if im.format == "PNG" else ".jpg"
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            im.load()
        return suffix
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Unreadable or corrupt document; upload a valid PDF, PNG or JPEG") from exc


def _working_scale(width: int, height: int) -> float:
    pixels = width * height
    scale = 1.0
    if pixels > OCR_MAX_PIXELS:
        scale = math.sqrt(OCR_MAX_PIXELS / pixels)
    elif min(width, height) < 900:
        scale = min(1.75, 900 / min(width, height))
        scale = min(scale, math.sqrt(OCR_MAX_PIXELS / pixels))
    return scale


def _estimate_deskew_angle(gray: np.ndarray) -> float:
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    height, width = binary.shape
    reduction = min(1.0, math.sqrt(1_000_000 / (width * height)))
    if reduction < 1:
        binary = cv2.resize(
            binary,
            (max(1, round(width * reduction)), max(1, round(height * reduction))),
            interpolation=cv2.INTER_AREA,
        )
    coordinates = cv2.findNonZero(binary)
    if coordinates is None or len(coordinates) < 50:
        return 0.0
    angle = float(cv2.minAreaRect(coordinates)[-1])
    if angle < -45:
        angle = 90 + angle
    correction = -angle
    return correction if 0.4 <= abs(correction) <= 15 else 0.0


def _adaptive_threshold(gray: np.ndarray) -> np.ndarray:
    height, width = gray.shape
    block_size = min(31, min(height, width))
    if block_size % 2 == 0:
        block_size -= 1
    block_size = max(3, block_size)
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        11,
    )


def _iter_ocr_variants(image: Image.Image):
    source_width, source_height = image.size
    scale = _working_scale(source_width, source_height)
    width = max(1, round(source_width * scale))
    height = max(1, round(source_height * scale))
    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    if (width, height) != (source_width, source_height):
        interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        gray = cv2.resize(gray, (width, height), interpolation=interpolation)

    default_gray = np.asarray(ImageOps.autocontrast(Image.fromarray(gray)))
    denoised = cv2.medianBlur(gray, 3) if min(gray.shape) >= 3 else gray
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(denoised)
    scale_transform = np.array(
        [
            [width / source_width, 0.0, 0.0],
            [0.0, height / source_height, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    yield OCRVariant("autocontrast_grayscale", default_gray, scale_transform)

    adaptive = _adaptive_threshold(enhanced)
    yield OCRVariant("adaptive_threshold", adaptive, scale_transform)

    _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    yield OCRVariant("otsu_threshold", otsu, scale_transform)

    angle = _estimate_deskew_angle(enhanced)
    rotation = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    rotation_transform = np.vstack([rotation, [0.0, 0.0, 1.0]])
    deskewed = cv2.warpAffine(
        enhanced,
        rotation,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    yield OCRVariant(
        "deskewed_adaptive",
        _adaptive_threshold(deskewed),
        rotation_transform @ scale_transform,
    )


def _map_box_to_source(
    left: int,
    top: int,
    width: int,
    height: int,
    source_to_variant: np.ndarray,
    source_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    source_width, source_height = source_size
    inverse = np.linalg.inv(source_to_variant)
    corners = np.array(
        [
            [left, top, 1.0],
            [left + width, top, 1.0],
            [left, top + height, 1.0],
            [left + width, top + height, 1.0],
        ],
        dtype=np.float64,
    )
    mapped = corners @ inverse.T
    x0 = max(0, min(source_width - 1, math.floor(float(mapped[:, 0].min()))))
    y0 = max(0, min(source_height - 1, math.floor(float(mapped[:, 1].min()))))
    x1 = max(x0 + 1, min(source_width, math.ceil(float(mapped[:, 0].max()))))
    y1 = max(y0 + 1, min(source_height, math.ceil(float(mapped[:, 1].max()))))
    return x0, y0, x1 - x0, y1 - y0


def _word_lines(words: list[dict]) -> list[list[dict]]:
    if not words:
        return []
    ordered = sorted(words, key=lambda word: (word["y"], word["x"]))
    lines: list[list[dict]] = []
    keyed_lines: dict[tuple[int, int, int], list[dict]] = {}
    unkeyed: list[dict] = []
    for word in ordered:
        line_id = word.get("_line_id")
        if line_id is None:
            unkeyed.append(word)
        else:
            keyed_lines.setdefault(line_id, []).append(word)
    lines.extend(keyed_lines.values())

    for word in unkeyed:
        center = word["y"] + word["h"] / 2
        line = next(
            (
                group
                for group in lines
                if abs(center - (group[0]["y"] + group[0]["h"] / 2))
                <= max(4, min(word["h"], group[0]["h"]) * 0.6)
            ),
            None,
        )
        if line is None:
            lines.append([word])
        else:
            line.append(word)

    columns = []
    for line in lines:
        ordered_line = sorted(line, key=lambda word: word["x"])
        median_height = int(np.median([word["h"] for word in ordered_line]))
        gap_threshold = max(40, round(median_height * 1.8))
        column = []
        for word in ordered_line:
            if column and word["x"] - (column[-1]["x"] + column[-1]["w"]) > gap_threshold:
                columns.append(column)
                column = []
            column.append(word)
        if column:
            columns.append(column)

    columns.sort(key=lambda group: (min(word["y"] for word in group), min(word["x"] for word in group)))
    return columns


def _line_text(words: list[dict]) -> str:
    return "\n".join(
        " ".join(word["text"] for word in sorted(group, key=lambda word: word["x"]))
        for group in _word_lines(words)
    )


def _parse_ocr_words(
    result: dict,
    page_index: int,
    source_to_variant: np.ndarray,
    source_size: tuple[int, int],
) -> list[dict]:
    words = []
    texts = result.get("text", [])
    for index, raw_text in enumerate(texts):
        text = str(raw_text).strip()
        if not text:
            continue
        try:
            box = _map_box_to_source(
                int(result.get("left", [0] * len(texts))[index]),
                int(result.get("top", [0] * len(texts))[index]),
                max(1, int(result.get("width", [1] * len(texts))[index])),
                max(1, int(result.get("height", [1] * len(texts))[index])),
                source_to_variant,
                source_size,
            )
        except (IndexError, TypeError, ValueError, OverflowError):
            continue

        confidence = None
        try:
            raw_confidence = float(result.get("conf", [-1] * len(texts))[index])
            if raw_confidence >= 0:
                confidence = min(1.0, max(0.0, raw_confidence / 100.0))
        except (IndexError, TypeError, ValueError, OverflowError):
            pass

        line_id = None
        try:
            block = int(result["block_num"][index])
            paragraph = int(result["par_num"][index])
            line = int(result["line_num"][index])
            if block >= 0 and paragraph >= 0 and line >= 0:
                line_id = (block, paragraph, line)
        except (KeyError, IndexError, TypeError, ValueError):
            pass

        words.append(
            {
                "text": text,
                "page": page_index,
                "x": box[0],
                "y": box[1],
                "w": box[2],
                "h": box[3],
                "confidence": confidence,
                "source": "ocr",
                "_line_id": line_id,
            }
        )
    return words


def _character_quality(text: str) -> float:
    meaningful = [char for char in text if not char.isspace()]
    if not meaningful:
        return 0.0
    readable = sum(char.isprintable() and char != "\ufffd" for char in meaningful) / len(meaningful)
    tokens = re.findall(r"\S+", text)
    token_quality = (
        sum(any(char.isalnum() for char in token) for token in tokens) / len(tokens)
        if tokens
        else 0.0
    )
    return (readable + token_quality) / 2


def _candidate_metrics(words: list[dict], text: str, image_size: tuple[int, int]) -> dict:
    fields = extract(text)
    width, height = image_size
    if not words:
        return {
            "fields": fields,
            "confidence": 0.0,
            "field_coverage": 0.0,
            "layout": 0.0,
            "character_quality": _character_quality(text),
            "score": 0.0,
        }

    confidence_values = [
        word["confidence"] for word in words if isinstance(word.get("confidence"), (int, float))
    ]
    confidence = sum(confidence_values) / len(confidence_values) if confidence_values else 0.0
    field_coverage = sum(bool(fields.get(key)) for key in CORE_FIELDS) / len(CORE_FIELDS)
    valid_boxes = sum(
        word["w"] > 0
        and word["h"] > 0
        and 0 <= word["x"] < width
        and 0 <= word["y"] < height
        and word["x"] + word["w"] <= width
        and word["y"] + word["h"] <= height
        for word in words
    ) / len(words)
    ordered_pairs = 0
    if len(words) > 1:
        ordered_pairs = sum(
            current["y"] >= previous["y"] - max(4, previous["h"] // 2)
            for previous, current in zip(words, words[1:])
        ) / (len(words) - 1)
    layout = 0.7 * valid_boxes + 0.3 * ordered_pairs
    character_quality = _character_quality(text)
    score = (
        0.68 * confidence
        + 0.12 * field_coverage
        + 0.08 * layout
        + 0.12 * character_quality
    )
    return {
        "fields": fields,
        "confidence": confidence,
        "field_coverage": field_coverage,
        "layout": layout,
        "character_quality": character_quality,
        "score": score,
    }


def _target_label_pattern(field_key: str) -> re.Pattern[str] | None:
    if field_key in AMOUNT_LABELS:
        return re.compile(r"(?<!\w)(?:" + AMOUNT_LABELS[field_key] + r")(?!\w)", re.IGNORECASE)
    if field_key == "gstin":
        return re.compile(r"\bgstin(?:/uin)?(?:\s*(?:no\.?|number))?\b", re.IGNORECASE)
    aliases = FIELD_LABEL_ALIASES.get(field_key)
    if aliases:
        return re.compile(r"(?<!\w)(?:" + "|".join(aliases) + r")(?!\w)", re.IGNORECASE)
    return None


def _needs_targeted_ocr(
    field_key: str,
    best: dict,
    candidates: list[dict],
) -> bool:
    readings = {
        tuple(candidate["fields"].get(field_key, []))
        for candidate in candidates
        if candidate["fields"].get(field_key)
    }
    if not best["fields"].get(field_key) or len(readings) > 1:
        return True
    if field_key in AMOUNT_LABELS:
        if any(
            parse_monetary_value(value).status != "resolved"
            for value in best["fields"].get(field_key, [])
        ):
            return True
        confidence_values = []
        label_pattern = _target_label_pattern(field_key)
        if label_pattern is not None:
            for line in best.get("lines", []):
                line_text = _line_text(line)
                if label_pattern.search(line_text):
                    value_words = [
                        word for word in line
                        if label_pattern.search(str(word.get("text", ""))) is None
                    ]
                    confidence_values.extend(
                        float(word["confidence"])
                        for word in value_words
                        if isinstance(word.get("confidence"), (int, float))
                    )
        if confidence_values and sum(confidence_values) / len(confidence_values) < 0.65:
            return True
    return False


def _target_region(
    best: dict,
    field_key: str,
    image_size: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    label_pattern = _target_label_pattern(field_key)
    if label_pattern is None:
        return None
    width, height = image_size
    missing = not best["fields"].get(field_key)
    choices = []
    for line in best["lines"]:
        line_text = _line_text(line)
        if not label_pattern.search(line_text):
            continue
        x0 = min(word["x"] for word in line)
        y0 = min(word["y"] for word in line)
        x1 = max(word["x"] + word["w"] for word in line)
        y1 = max(word["y"] + word["h"] for word in line)
        padding = max(8, round((y1 - y0) * 0.4))
        extra_right = max(220, round((y1 - y0) * 8)) if missing else max(50, round((y1 - y0) * 2))
        region = (
            max(0, x0 - padding),
            max(0, y0 - padding),
            min(width, x1 + extra_right),
            min(height, y1 + max(40, round((y1 - y0) * 2))),
        )
        area = max(0, region[2] - region[0]) * max(0, region[3] - region[1])
        if area:
            confidence_values = [
                word["confidence"]
                for word in line
                if isinstance(word.get("confidence"), (int, float))
            ]
            line_confidence = (
                sum(confidence_values) / len(confidence_values) if confidence_values else 0.0
            )
            choices.append((line_confidence, -area, region))
    return max(choices)[2] if choices else None


def _targeted_field_values(field_key: str, text: str) -> list[str]:
    values = extract(text).get(field_key, [])
    if not values and field_key in AMOUNT_LABELS:
        values = [match.group(1) for match in re.finditer(AMOUNT, text, re.IGNORECASE)]
    if not values and field_key == "invoice_number":
        ignored = {"invoice", "inv", "bill", "no", "number", "tax"}
        values = [
            value
            for value in re.findall(r"(?<!\w)[A-Za-z0-9][A-Za-z0-9./-]{1,39}(?!\w)", text)
            if value.casefold() not in ignored
        ]
    if not values and field_key == "gstin":
        values = re.findall(r"(?<!\w)[A-Za-z0-9]{12,20}(?!\w)", text)
    return list(dict.fromkeys(value for value in values if str(value).strip()))


def _run_targeted_ocr(
    image: Image.Image,
    page_index: int,
    deadline: float,
    best: dict,
    candidates: list[dict],
) -> tuple[list[dict], dict[str, list[str]], list[str]]:
    source_width, source_height = image.size
    critical_amount_fields = (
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
        "invoice_number",
        "gstin",
    )
    target_keys = [
        key
        for key in critical_amount_fields
        if _needs_targeted_ocr(key, best, candidates)
    ]
    supplemental = []
    field_values: dict[str, list[str]] = {}
    warnings = []
    calls = 0
    source_pixels = np.asarray(image.convert("RGB"))

    for field_key in target_keys:
        if calls >= MAX_TARGETED_OCR_CALLS:
            warnings.append(
                f"Page {page_index}: targeted OCR retry budget exhausted; unresolved fields need manual verification."
            )
            break
        region = _target_region(best, field_key, image.size)
        if region is None:
            continue
        x0, y0, x1, y1 = region
        crop = source_pixels[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        crop_scale = min(2.0, math.sqrt(OCR_MAX_PIXELS / max(1, crop.shape[0] * crop.shape[1])))
        crop_width = max(1, round(crop.shape[1] * crop_scale))
        crop_height = max(1, round(crop.shape[0] * crop_scale))
        if (crop_width, crop_height) != (crop.shape[1], crop.shape[0]):
            crop = cv2.resize(crop, (crop_width, crop_height), interpolation=cv2.INTER_CUBIC)
        source_to_crop = np.array(
            [
                [crop_width / max(1, x1 - x0), 0.0, -x0 * crop_width / max(1, x1 - x0)],
                [0.0, crop_height / max(1, y1 - y0), -y0 * crop_height / max(1, y1 - y0)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        configs = [("region_psm_7", "--psm 7")]
        if field_key in AMOUNT_LABELS:
            configs.append(
                (
                    "region_psm_8_numeric",
                    "--psm 8 -c tessedit_char_whitelist=0123456789.,-",
                )
            )

        for pass_name, config in configs:
            if calls >= MAX_TARGETED_OCR_CALLS:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0.1:
                warnings.append(
                    f"Page {page_index}: OCR time budget exhausted before targeted field retry."
                )
                break
            calls += 1
            try:
                result = pytesseract.image_to_data(
                    crop,
                    output_type=pytesseract.Output.DICT,
                    config=config,
                    timeout=min(OCR_CALL_TIMEOUT_SECONDS, remaining),
                )
            except pytesseract.TesseractNotFoundError:
                warnings.append(f"Page {page_index}: Tesseract OCR is unavailable for targeted retry.")
                break
            except (pytesseract.TesseractError, RuntimeError, cv2.error, MemoryError) as exc:
                warnings.append(
                    f"Page {page_index}: targeted OCR pass for {field_key} failed ({type(exc).__name__})."
                )
                continue

            words = _parse_ocr_words(
                result,
                page_index,
                source_to_crop,
                image.size,
            )
            text = "\n".join(
                " ".join(word["text"] for word in sorted(line, key=lambda word: word["x"]))
                for line in _word_lines(words)
            )
            values = _targeted_field_values(field_key, text)
            if not values:
                continue

            confidence_values = [
                word["confidence"]
                for word in words
                if isinstance(word.get("confidence"), (int, float))
            ]
            confidence = (
                sum(confidence_values) / len(confidence_values) if confidence_values else 0.0
            )
            character_quality = _character_quality(text)
            layout_quality = (
                sum(
                    word["w"] > 0
                    and word["h"] > 0
                    and 0 <= word["x"] < source_width
                    and 0 <= word["y"] < source_height
                    and word["x"] + word["w"] <= source_width
                    and word["y"] + word["h"] <= source_height
                    for word in words
                )
                / len(words)
                if words
                else 0.0
            )
            label_pattern = _target_label_pattern(field_key)
            label_quality = 1.0 if label_pattern and label_pattern.search(text) else 0.7
            if field_key in AMOUNT_LABELS:
                parsed_statuses = [parse_monetary_value(value).status for value in values]
                format_quality = 1.0 if "resolved" in parsed_statuses else 0.5
            else:
                format_quality = 1.0 if any(re.search(r"[A-Za-z0-9]", value) for value in values) else 0.0
            candidate_quality = (
                0.40 * confidence
                + 0.20 * character_quality
                + 0.15 * layout_quality
                + 0.15 * label_quality
                + 0.10 * format_quality
            )
            if confidence < MIN_TARGETED_OCR_CONFIDENCE or candidate_quality < 0.50:
                warnings.append(
                    f"Page {page_index}: targeted OCR confidence or readability is low for {field_key}; reading was not promoted."
                )
                continue

            existing_values = set(best["fields"].get(field_key, []))
            new_values = set(values) - existing_values
            if new_values:
                for word in words:
                    word["ocr_pass"] = pass_name
                supplemental_text = text
                supplemental_words = words
            else:
                compact_values = [re.sub(r"\s+", "", value).casefold() for value in values]
                for source_word in best["words"]:
                    if not (x0 <= source_word["x"] < x1 and y0 <= source_word["y"] < y1):
                        continue
                    token = re.sub(r"\s+", "", source_word["text"]).casefold()
                    if token and any(token in value for value in compact_values):
                        source_word.setdefault("ocr_confirmations", []).append(
                            {"pass": pass_name, "confidence": confidence}
                        )
                supplemental_text = ""
                supplemental_words = []
            supplemental.append(
                {
                    "text": supplemental_text,
                    "words": supplemental_words,
                    "field": field_key,
                    "values": values,
                    "pass": pass_name,
                    "confidence": confidence,
                    "candidate_quality": candidate_quality,
                }
            )
            field_values.setdefault(field_key, []).extend(values)

    return supplemental, {
        key: list(dict.fromkeys(values)) for key, values in field_values.items()
    }, warnings


def _run_ocr(image: Image.Image, page_index: int, deadline: float) -> tuple[dict | None, list[dict], list[str]]:
    source_size = image.size
    candidates = []
    warnings = []
    try:
        variants = _iter_ocr_variants(image)
        for (name, config), variant in zip(OCR_PASSES, variants):
            remaining = deadline - time.monotonic()
            if remaining <= 0.1:
                warnings.append(f"Page {page_index}: OCR time budget exhausted; extraction may be incomplete.")
                break
            try:
                result = pytesseract.image_to_data(
                    variant.image,
                    output_type=pytesseract.Output.DICT,
                    config=config,
                    timeout=min(OCR_CALL_TIMEOUT_SECONDS, remaining),
                )
            except pytesseract.TesseractNotFoundError:
                warnings.append(f"Page {page_index}: Tesseract OCR is unavailable; OCR extraction is incomplete.")
                break
            except (pytesseract.TesseractError, RuntimeError, cv2.error, MemoryError) as exc:
                warnings.append(f"Page {page_index}: OCR pass {name} failed ({type(exc).__name__}).")
                continue

            words = _parse_ocr_words(result, page_index, variant.source_to_variant, source_size)
            lines = _word_lines(words)
            text = "\n".join(
                " ".join(word["text"] for word in sorted(line, key=lambda word: word["x"]))
                for line in lines
            )
            metrics = _candidate_metrics(words, text, source_size)
            candidates.append({"name": name, "text": text, "words": words, "lines": lines, **metrics})
    except (cv2.error, MemoryError) as exc:
        warnings.append(f"Page {page_index}: image preprocessing failed ({type(exc).__name__}).")

    if not candidates:
        if not warnings:
            warnings.append(f"Page {page_index}: OCR returned no usable text; extraction is incomplete.")
        return None, candidates, warnings

    best = max(candidates, key=lambda candidate: candidate["score"])
    if not best["words"]:
        warnings.append(f"Page {page_index}: OCR returned no words; extraction is incomplete.")
        return best, candidates, warnings
    if best["confidence"] < 0.60:
        warnings.append(
            f"Page {page_index}: OCR word confidence is low ({best['confidence']:.2f}); verify extracted fields."
        )
    if best["character_quality"] < 0.75:
        warnings.append(f"Page {page_index}: OCR text quality is low; verify extracted fields.")
    comma_decimal_fields = [
        key
        for key in CORE_FIELDS
        if any(re.fullmatch(r"\d+,\d{1,2}", value) for value in best["fields"].get(key, []))
    ]
    if comma_decimal_fields:
        warnings.append(
            f"Page {page_index}: OCR used comma-decimal formatting for "
            f"{', '.join(comma_decimal_fields)}; verify the amounts."
        )
    if best["field_coverage"] < 3 / len(CORE_FIELDS) and re.search(
        r"\binvoice\b|\btax\s+invoice\b", best["text"], re.IGNORECASE
    ):
        warnings.append(
            f"Page {page_index}: OCR found few common invoice fields; check for missing amounts and identifiers."
        )

    plausible = [candidate for candidate in candidates if candidate["score"] >= best["score"] - 0.18]
    disagreements = []
    for key in CORE_FIELDS:
        values = {
            tuple(candidate["fields"].get(key, []))
            for candidate in plausible
            if candidate["fields"].get(key)
        }
        if len(values) > 1:
            disagreements.append(key)
    if disagreements:
        warnings.append(
            f"Page {page_index}: OCR passes disagree on {', '.join(disagreements)}; manual verification is recommended."
        )

    missing_fields = {key for key in CORE_FIELDS if not best["fields"].get(key)}
    alternate_gstin = "gstin" in disagreements
    fields_to_recover = missing_fields | ({"gstin"} if alternate_gstin else set())
    supplemental = []
    supplemental_keys = set()
    seen_supplemental_lines = set()
    if fields_to_recover:
        for candidate in plausible:
            if candidate is best:
                continue
            for line_index, line_words in enumerate(candidate["lines"]):
                group_indexes = [line_index]
                line_parts = [
                    " ".join(word["text"] for word in sorted(line_words, key=lambda word: word["x"]))
                ]
                if line_index + 1 < len(candidate["lines"]):
                    next_words = candidate["lines"][line_index + 1]
                    next_text = " ".join(
                        word["text"] for word in sorted(next_words, key=lambda word: word["x"])
                    )
                    line_parts.append(next_text)
                    group_indexes.append(line_index + 1)
                line_text = "\n".join(line_parts)
                line_fields = extract(line_text)
                recovered = missing_fields.intersection(
                    key for key in CORE_FIELDS if line_fields.get(key)
                )
                if alternate_gstin and line_fields.get("gstin"):
                    known_gstin = set(best["fields"].get("gstin", []))
                    if set(line_fields["gstin"]) - known_gstin:
                        recovered.add("gstin")
                if recovered:
                    supplemental_keys.update(recovered)
                    signature = line_text.casefold()
                    if signature not in seen_supplemental_lines:
                        supplemental_words = [
                            word
                            for index in group_indexes
                            for word in candidate["lines"][index]
                        ]
                        supplemental.append({"text": line_text, "words": supplemental_words})
                        seen_supplemental_lines.add(signature)
        if supplemental_keys:
            warnings.append(
                f"Page {page_index}: OCR recovered {', '.join(sorted(supplemental_keys))} "
                "from alternate passes; verify these values."
            )

    original_best_values = {
        key: list(best["fields"].get(key, []))
        for key in CORE_FIELDS
    }
    best["primary_fields"] = {key: list(values) for key, values in best["fields"].items()}
    targeted_supplemental, targeted_fields, targeted_warnings = _run_targeted_ocr(
        image,
        page_index,
        deadline,
        best,
        plausible,
    )
    warnings.extend(targeted_warnings)
    best["targeted_fields"] = targeted_supplemental
    targeted_conflicts = []
    targeted_agreements = []
    for key, values in targeted_fields.items():
        best["fields"][key] = list(dict.fromkeys(original_best_values[key] + values))
        supplemental_keys.add(key)
        if set(values) - set(original_best_values[key]):
            disagreements.append(key)
            targeted_conflicts.append(key)
        else:
            targeted_agreements.append(key)
    supplemental.extend(targeted_supplemental)
    if targeted_conflicts:
        warnings.append(
            "Page "
            + str(page_index)
            + ": targeted OCR produced additional readings for "
            + ", ".join(sorted(targeted_conflicts))
            + "; all readings are retained for review."
        )
    if targeted_agreements:
        warnings.append(
            f"Page {page_index}: targeted OCR independently agreed on "
            f"{', '.join(sorted(targeted_agreements))}; no reading was selected by calculation."
        )
    if disagreements:
        disagreements = list(dict.fromkeys(disagreements))
        if targeted_conflicts:
            warnings.append(
                f"Page {page_index}: targeted OCR readings conflict with full-page OCR for "
                f"{', '.join(sorted(set(disagreements) & set(targeted_conflicts)))}; manual verification is required."
            )

    missing = [
        key
        for key in CORE_FIELDS
        if (pattern := _target_label_pattern(key)) is not None
        and pattern.search(best["text"])
        and not best["fields"].get(key)
        and key not in supplemental_keys
    ]
    if missing:
        warnings.append(
            f"Page {page_index}: OCR found labels but could not extract values for {', '.join(missing)}; verify manually."
        )
    best["supplemental"] = supplemental
    best["disagreements"] = list(dict.fromkeys(disagreements))
    return best, candidates, warnings


def ocr(image: Image.Image, index: int) -> list[dict]:
    """Run bounded, multipass OCR and return words in the input image's coordinates."""
    candidate, _, _ = _run_ocr(image, index, time.monotonic() + MAX_PAGE_OCR_SECONDS)
    if candidate is None:
        return []
    return [{key: value for key, value in word.items() if not key.startswith("_")} for word in candidate["words"]]


def _native_text_is_sufficient(text: str, words: list[dict]) -> bool:
    visible_characters = sum(char.isalnum() for char in text)
    return len(words) >= MIN_NATIVE_WORDS and visible_characters >= MIN_NATIVE_CHARACTERS


def _native_pdf_words(
    page: fitz.Page,
    page_index: int,
    scale_x: float,
    scale_y: float,
    image_size: tuple[int, int],
) -> list[dict]:
    image_width, image_height = image_size
    words = []
    for x0, y0, x1, y1, text, *_ in page.get_text("words"):
        rect = fitz.Rect(x0, y0, x1, y1) * page.rotation_matrix
        left = max(0, min(image_width - 1, math.floor(rect.x0 * scale_x)))
        top = max(0, min(image_height - 1, math.floor(rect.y0 * scale_y)))
        right = max(left + 1, min(image_width, math.ceil(rect.x1 * scale_x)))
        bottom = max(top + 1, min(image_height, math.ceil(rect.y1 * scale_y)))
        words.append(
            {
                "text": text,
                "page": page_index,
                "x": left,
                "y": top,
                "w": right - left,
                "h": bottom - top,
                "confidence": None,
                "source": "native_pdf",
            }
        )
    return words


def _merge_native_and_ocr_words(native_words: list[dict], ocr_words: list[dict]) -> list[dict]:
    merged = [dict(word) for word in native_words]
    for ocr_word in ocr_words:
        match = None
        for native_word in merged:
            if native_word["text"].casefold() != ocr_word["text"].casefold():
                continue
            left = max(native_word["x"], ocr_word["x"])
            top = max(native_word["y"], ocr_word["y"])
            right = min(native_word["x"] + native_word["w"], ocr_word["x"] + ocr_word["w"])
            bottom = min(native_word["y"] + native_word["h"], ocr_word["y"] + ocr_word["h"])
            overlap = max(0, right - left) * max(0, bottom - top)
            smaller_area = min(
                native_word["w"] * native_word["h"],
                ocr_word["w"] * ocr_word["h"],
            )
            if smaller_area and overlap / smaller_area >= 0.35:
                match = native_word
                break
        if match is None:
            merged.append(dict(ocr_word))
        else:
            match["confidence"] = ocr_word["confidence"]
            match["source"] = "native_pdf+ocr"
    return sorted(merged, key=lambda word: (word["y"], word["x"]))


def _pdf_render_scale(page: fitz.Page) -> float:
    width = max(1.0, page.rect.width)
    height = max(1.0, page.rect.height)
    scale = 2.0
    if width * height * scale * scale > MAX_PIXELS:
        scale = math.sqrt(MAX_PIXELS / (width * height))
    return scale


def process(source: Path, preview_dir: Path | None = None):
    pages, warnings = [], []
    hybrid_ocr = HybridOCREngine()
    doc_budget = (
        MAX_HYBRID_DOCUMENT_OCR_SECONDS
        if hybrid_ocr.mode() in ("hybrid", "paddle")
        else MAX_DOCUMENT_OCR_SECONDS
    )
    document_deadline = time.monotonic() + doc_budget

    def add_image(
        image: Image.Image,
        page_index: int,
        native_text: str = "",
        native_words: list[dict] | None = None,
    ) -> None:
        native_words = native_words or []
        if preview_dir is not None:
            preview_dir.mkdir(parents=True, exist_ok=True)
            image.save(preview_dir / f"page-{page_index}.png")
        text = native_text
        words = native_words
        method = "native_pdf" if native_text or native_words else "ocr"
        targeted_fields: list[dict] = []
        paddle_words: list[dict] = []
        field_resolution: dict[str, dict] = {}
        resolved_fields: dict[str, list[str]] = {}
        ocr_metadata: dict = {}

        if method == "ocr" or not _native_text_is_sufficient(native_text, native_words):
            page_budget = (
                MAX_PAGE_OCR_SECONDS + hybrid_ocr.config.paddle_timeout_seconds
                if hybrid_ocr.mode() in ("hybrid", "paddle")
                else MAX_PAGE_OCR_SECONDS
            )
            page_deadline = min(document_deadline, time.monotonic() + page_budget)
            outcome = hybrid_ocr.run_page(
                image,
                page_index,
                deadline=page_deadline,
                tesseract_runner=_run_ocr,
            )
            warnings.extend(outcome.warnings)
            paddle_words = outcome.paddle_words
            field_resolution = outcome.field_resolution
            resolved_fields = outcome.fields
            ocr_metadata = outcome.metadata

            if outcome.text:
                text = "\n".join(part for part in (native_text, outcome.text) if part)
                words = _merge_native_and_ocr_words(native_words, outcome.words)
                targeted_fields = outcome.targeted_fields
                method = "ocr"
                if native_text:
                    native_fields = extract(native_text)
                    for key in CORE_FIELDS:
                        native_values = set(native_fields.get(key, []))
                        ocr_values = set(outcome.fields.get(key, []))
                        if native_values and ocr_values and native_values != ocr_values:
                            warnings.append(
                                f"Page {page_index}: native PDF text and OCR disagree on {key}; manual review is recommended."
                            )

        public_words = [
            {key: value for key, value in word.items() if not key.startswith("_")}
            for word in sorted(words, key=lambda word: (word["y"], word["x"]))
        ]
        if not public_words:
            warnings.append(f"Page {page_index}: no readable text was extracted.")
        pages.append(
            {
                "page": page_index,
                "width": image.width,
                "height": image.height,
                "text": text or "",
                "words": public_words,
                "method": method,
                "_targeted_fields": targeted_fields,
                "_paddle_words": paddle_words,
                "_field_resolution": field_resolution,
                "_resolved_fields": resolved_fields,
                "engines_used": (["native_pdf"] if native_text or native_words else [])
                + (outcome.engines_used if method == "ocr" else []),
                "_ocr_metadata": ocr_metadata,
                "_source_image": image.copy(),
            }
        )

    if source.suffix.lower() == ".pdf":
        with fitz.open(source) as doc:
            if not 1 <= len(doc) <= MAX_PAGES:
                raise ValueError(f"PDF has {len(doc)} pages; allowed range is 1-{MAX_PAGES}")
            for page_index, page in enumerate(doc):
                if page.rect.width * page.rect.height * 4 > MAX_PIXELS:
                    raise ValueError("PDF page too large")
                native_text = page.get_text()
                scale = _pdf_render_scale(page)
                pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                scale_x = pix.width / max(page.rect.width, 1.0)
                scale_y = pix.height / max(page.rect.height, 1.0)
                native_words = _native_pdf_words(
                    page,
                    page_index,
                    scale_x,
                    scale_y,
                    (pix.width, pix.height),
                )
                add_image(image, page_index, native_text, native_words)
    else:
        with Image.open(source) as uploaded:
            if uploaded.width * uploaded.height > MAX_PIXELS:
                raise ValueError("Only PNG/JPEG images up to 20 megapixels are supported")
            image = ImageOps.exif_transpose(uploaded).convert("RGB")
            add_image(image, 0)

    fields = extract_pages(pages)
    for page in pages:
        page.pop("_targeted_fields", None)
    return pages, fields, warnings
