"""OCR routing quality checks and photographed-document preprocessing."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.detectors.consistency.banking_date import IFSC_REGEX, parse_and_validate_date
from app.detectors.consistency.gstin import GSTIN_REGEX, GST_STATE_CODES, compute_gstin_checksum
from app.preprocessing.fields import AMOUNT_LABELS
from app.preprocessing.monetary import parse_monetary_value

_MONEY_FIELDS = tuple(
    key for key in AMOUNT_LABELS if key not in {"opening_balance", "closing_balance"}
)


@dataclass(frozen=True)
class PreparedImage:
    image: Image.Image
    method: str
    inverse_matrix: np.ndarray
    source_size: tuple[int, int]
    quality: dict[str, Any] = field(default_factory=dict)


def assess_image_quality(image: Image.Image) -> dict[str, Any]:
    """Compute non-destructive quality metrics on an OCR copy."""
    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    scale = min(1.0, math.sqrt(1_000_000 / max(1, width * height)))
    sample = (
        cv2.resize(
            gray,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1.0
        else gray
    )

    laplacian_var = float(cv2.Laplacian(sample, cv2.CV_64F).var())
    brightness_mean = float(sample.mean())
    contrast_std = float(sample.std())

    sh, sw = sample.shape
    grid_means = []
    for gy in range(4):
        for gx in range(4):
            y0, y1 = (gy * sh) // 4, ((gy + 1) * sh) // 4
            x0, x1 = (gx * sw) // 4, ((gx + 1) * sw) // 4
            patch = sample[y0:y1, x0:x1]
            if patch.size:
                grid_means.append(float(patch.mean()))
    illumination_unevenness = float(np.std(grid_means)) if grid_means else 0.0

    skew_angle = _estimate_skew_angle(sample)

    reasons: list[str] = []
    if illumination_unevenness > 18.0:
        reasons.append("uneven_illumination")
    if brightness_mean < 165.0:
        reasons.append("low_brightness_or_shadow")
    if contrast_std < 28.0:
        reasons.append("low_contrast")
    if laplacian_var < 90.0:
        reasons.append("low_sharpness")
    if abs(skew_angle) >= 0.8:
        reasons.append("skewed")

    return {
        "blur_score": round(laplacian_var, 2),
        "brightness_mean": round(brightness_mean, 2),
        "contrast_std": round(contrast_std, 2),
        "illumination_unevenness": round(illumination_unevenness, 2),
        "skew_angle": round(skew_angle, 2),
        "is_photographed_or_degraded": bool(reasons),
        "reasons": reasons,
    }


def _estimate_skew_angle(gray: np.ndarray) -> float:
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    coords = cv2.findNonZero(binary)
    if coords is None or len(coords) < 50:
        return 0.0
    angle = float(cv2.minAreaRect(coords)[-1])
    if angle < -45.0:
        angle = 90.0 + angle
    correction = -angle
    return correction if 0.5 <= abs(correction) <= 15.0 else 0.0


def map_polygon_inverse(
    polygon: list[list[int]] | np.ndarray,
    inverse_matrix: np.ndarray,
    source_size: tuple[int, int],
) -> list[list[int]]:
    source_width, source_height = source_size
    pts = np.asarray(polygon, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0:
        return []
    ones = np.ones((len(pts), 1), dtype=np.float64)
    hom = np.hstack([pts, ones])
    mapped = hom @ inverse_matrix.T
    denom = np.where(np.abs(mapped[:, 2:3]) < 1e-9, 1.0, mapped[:, 2:3])
    xy = mapped[:, :2] / denom
    out: list[list[int]] = []
    for px, py in xy:
        ix = max(0, min(source_width - 1, round(float(px))))
        iy = max(0, min(source_height - 1, round(float(py))))
        out.append([ix, iy])
    return out


def map_box_inverse(
    x: int,
    y: int,
    w: int,
    h: int,
    inverse_matrix: np.ndarray,
    source_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    source_width, source_height = source_size
    corners = np.array(
        [
            [x, y, 1.0],
            [x + w, y, 1.0],
            [x, y + h, 1.0],
            [x + w, y + h, 1.0],
        ],
        dtype=np.float64,
    )
    mapped = corners @ inverse_matrix.T
    denom = np.where(np.abs(mapped[:, 2:3]) < 1e-9, 1.0, mapped[:, 2:3])
    xy = mapped[:, :2] / denom
    x0 = max(0, min(source_width - 1, math.floor(float(xy[:, 0].min()))))
    y0 = max(0, min(source_height - 1, math.floor(float(xy[:, 1].min()))))
    x1 = max(x0 + 1, min(source_width, math.ceil(float(xy[:, 0].max()))))
    y1 = max(y0 + 1, min(source_height, math.ceil(float(xy[:, 1].max()))))
    return x0, y0, x1 - x0, y1 - y0


def _detect_perspective_transform(rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int]] | None:
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    candidates = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:20]:
        area = cv2.contourArea(contour)
        if area < 0.15 * width * height or area > 0.95 * width * height:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            candidates.append(approx.reshape(4, 2))
    if not candidates:
        return None

    points = candidates[0].astype(np.float32)
    s = points.sum(axis=1)
    diff = np.diff(points, axis=1).reshape(-1)
    tl = points[np.argmin(s)]
    br = points[np.argmax(s)]
    tr = points[np.argmin(diff)]
    bl = points[np.argmax(diff)]
    target_width = max(1, int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    target_height = max(1, int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    if target_width < width * 0.65 or target_height < height * 0.65:
        return None

    dst = np.array(
        [[0, 0], [target_width - 1, 0], [target_width - 1, target_height - 1], [0, target_height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype=np.float32), dst)
    return matrix.astype(np.float64), (target_width, target_height)


def _normalize_illumination_and_contrast(rgb: np.ndarray) -> np.ndarray:
    """Suppress shadows/uneven lighting and enhance local text contrast on an OCR copy."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    min_dim = min(l_channel.shape[:2])
    kernel_size = max(31, min(101, (min_dim // 12) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    background = cv2.morphologyEx(l_channel, cv2.MORPH_CLOSE, kernel)
    background = np.maximum(background, 1)
    normalized_l = np.clip((l_channel.astype(np.float32) / background.astype(np.float32)) * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(normalized_l)
    merged = cv2.merge([enhanced_l, a_channel, b_channel])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def prepare_photo_with_transform(
    image: Image.Image,
    *,
    force_enhance: bool = False,
) -> PreparedImage:
    """Apply conservative perspective, rotation, and shadow prep on an OCR copy only."""
    source_size = image.size
    rgb = np.asarray(image.convert("RGB")).copy()
    quality = assess_image_quality(image)
    forward = np.eye(3, dtype=np.float64)
    methods: list[str] = []

    persp = _detect_perspective_transform(rgb)
    if persp is not None:
        p_matrix, (target_width, target_height) = persp
        rgb = cv2.warpPerspective(
            rgb,
            p_matrix,
            (target_width, target_height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        forward = p_matrix @ forward
        methods.append("perspective_warp")

    gray_now = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    skew = _estimate_skew_angle(gray_now)
    if abs(skew) >= 0.6:
        h, w = rgb.shape[:2]
        rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), skew, 1.0)
        rot_3x3 = np.vstack([rot, [0.0, 0.0, 1.0]]).astype(np.float64)
        rgb = cv2.warpAffine(
            rgb,
            rot,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        forward = rot_3x3 @ forward
        methods.append("rotation_deskew")

    needs_lighting = (
        force_enhance
        or (
            quality["contrast_std"] > 1.0
            and (
                quality["illumination_unevenness"] > 15.0
                or quality["contrast_std"] < 35.0
                or quality["brightness_mean"] < 175.0
            )
        )
    )
    if needs_lighting:
        rgb = _normalize_illumination_and_contrast(rgb)
        methods.append("illumination_clahe")

    if not methods:
        return PreparedImage(
            image=image,
            method="original",
            inverse_matrix=np.eye(3, dtype=np.float64),
            source_size=source_size,
            quality=quality,
        )

    try:
        inverse_matrix = np.linalg.inv(forward)
    except np.linalg.LinAlgError:
        return PreparedImage(
            image=image,
            method="original",
            inverse_matrix=np.eye(3, dtype=np.float64),
            source_size=source_size,
            quality=quality,
        )

    return PreparedImage(
        image=Image.fromarray(rgb),
        method="+".join(methods),
        inverse_matrix=inverse_matrix,
        source_size=source_size,
        quality=quality,
    )


def prepare_photo_for_ocr(image: Image.Image) -> tuple[Image.Image, str]:
    """Conservative perspective/shadow prep with no crop when boundaries are uncertain."""
    prepared = prepare_photo_with_transform(image)
    return prepared.image, prepared.method


def _valid_gstin_syntax(value: str) -> bool:
    cand = value.strip().upper()
    if len(cand) != 15 or not GSTIN_REGEX.match(cand) or cand[:2] not in GST_STATE_CODES:
        return False
    return compute_gstin_checksum(cand[:14]) == cand[14]


def secondary_ocr_reasons(
    text: str,
    words: list[dict[str, Any]],
    fields: dict[str, list[str]],
    *,
    field_locations: dict[str, list[dict[str, Any]]] | None = None,
    table_metadata: dict[str, Any] | None = None,
    line_items: list[dict[str, Any]] | None = None,
    disagreements: list[str] | None = None,
    image_quality: dict[str, Any] | None = None,
) -> list[str]:
    """Return explicit diagnostic reasons why secondary OCR (PaddleOCR) is beneficial."""
    reasons: list[str] = []
    if not text or not words:
        reasons.append("empty_or_unreadable_ocr")
        return reasons

    confidences = [
        float(word["confidence"])
        for word in words
        if isinstance(word.get("confidence"), (int, float))
    ]
    if confidences and (sum(confidences) / len(confidences)) < 0.65:
        reasons.append("low_average_word_confidence")

    meaningful = [ch for ch in text if not ch.isspace()]
    if meaningful:
        alnum_ratio = sum(ch.isalnum() or ch in ".,:/-()%" for ch in meaningful) / len(meaningful)
        if alnum_ratio < 0.72:
            reasons.append("poor_character_quality")

    is_invoice = bool(re.search(r"\binvoice\b|\btax\s+invoice\b", text, re.I))
    if is_invoice:
        for key in ("invoice_number", "subtotal", "total"):
            if not fields.get(key):
                reasons.append(f"missing_{key}")

        has_intra = bool(re.search(r"\bcgst\b|\bsgst\b", text, re.I))
        has_igst = bool(re.search(r"\bigst\b", text, re.I))
        if has_intra:
            if not fields.get("cgst"):
                reasons.append("missing_cgst")
            if not fields.get("sgst"):
                reasons.append("missing_sgst")
        if has_igst and not fields.get("igst"):
            reasons.append("missing_igst")
        if not has_intra and not has_igst:
            for key in ("cgst", "sgst", "igst"):
                if not fields.get(key):
                    reasons.append(f"missing_tax_{key}")

        present_core = sum(
            bool(fields.get(key))
            for key in ("invoice_number", "gstin", "subtotal", "cgst", "sgst", "igst", "total")
        )
        if present_core < 3:
            reasons.append("poor_document_field_coverage")

    for key in _MONEY_FIELDS:
        values = fields.get(key, [])
        if not values:
            continue
        parsed_vals = set()
        for value in values:
            parsed = parse_monetary_value(value)
            if parsed.status != "resolved":
                reasons.append(f"ambiguous_monetary_{key}")
                break
            if parsed.normalized_value is not None:
                parsed_vals.add(parsed.normalized_value)
        if len(parsed_vals) > 1:
            reasons.append(f"conflicting_monetary_{key}")

    gstins = [str(v).strip().upper() for v in fields.get("gstin", []) if str(v).strip()]
    if any(not _valid_gstin_syntax(v) for v in gstins):
        reasons.append("conflicting_or_uncertain_gstin")
    elif re.search(r"\bgstin\b", text, re.I) and not gstins:
        reasons.append("missing_labeled_gstin")

    ifscs = [str(v).strip().upper() for v in fields.get("ifsc", []) if str(v).strip()]
    if len(set(ifscs)) > 1 or any(not IFSC_REGEX.fullmatch(v) for v in ifscs):
        reasons.append("conflicting_or_uncertain_ifsc")
    elif re.search(r"\bifsc\b", text, re.I) and not ifscs:
        reasons.append("missing_labeled_ifsc")

    for date_key in ("dates", "invoice_date", "due_date"):
        for raw_date in fields.get(date_key, []):
            parsed_dt, err = parse_and_validate_date(str(raw_date))
            if err or parsed_dt is None:
                reasons.append("invalid_ocr_date")
                break

    if field_locations:
        for key in ("invoice_number", "gstin", "ifsc", "subtotal", "cgst", "sgst", "igst", "total", "dates"):
            for item in field_locations.get(key, []):
                if not isinstance(item, dict):
                    continue
                conf = item.get("confidence")
                if item.get("status") in {"ambiguous", "unresolved"} or (
                    isinstance(conf, (int, float)) and float(conf) < 0.65
                ):
                    reasons.append(f"low_confidence_or_ambiguous_{key}")
                    break

    if disagreements:
        for key in disagreements:
            reasons.append(f"pass_disagreement_{key}")

    has_table_markers = bool(
        re.search(r"\b(?:description|item|particulars)\b", text, re.I)
        and re.search(r"\b(?:qty|quantity|hsn|sac|rate|unit\s+price)\b", text, re.I)
        and re.search(r"\b(?:amount|value|line\s+total)\b", text, re.I)
    )
    if table_metadata is not None:
        if table_metadata.get("status") in {"unavailable", "partial", "ambiguous"}:
            reasons.append("missing_or_partial_invoice_table")
    elif has_table_markers and not line_items:
        reasons.append("missing_invoice_table")

    if line_items:
        for row in line_items:
            if row.get("status") in {"partial", "ambiguous"}:
                reasons.append("low_confidence_product_cells")
                break
            for cell in (row.get("cells") or {}).values():
                conf = cell.get("confidence") if isinstance(cell, dict) else None
                if isinstance(conf, (int, float)) and float(conf) < 0.65:
                    reasons.append("low_confidence_product_cells")
                    break

    if image_quality and image_quality.get("is_photographed_or_degraded") and (
        is_invoice and not (fields.get("subtotal") and fields.get("total"))
    ):
        reasons.append("degraded_photo_incomplete_fields")

    return list(dict.fromkeys(reasons))


def needs_secondary_ocr(
    text: str,
    words: list[dict[str, Any]],
    fields: dict[str, list[str]],
    *,
    field_locations: dict[str, list[dict[str, Any]]] | None = None,
    table_metadata: dict[str, Any] | None = None,
    line_items: list[dict[str, Any]] | None = None,
    disagreements: list[str] | None = None,
    image_quality: dict[str, Any] | None = None,
) -> bool:
    return bool(
        secondary_ocr_reasons(
            text,
            words,
            fields,
            field_locations=field_locations,
            table_metadata=table_metadata,
            line_items=line_items,
            disagreements=disagreements,
            image_quality=image_quality,
        )
    )
