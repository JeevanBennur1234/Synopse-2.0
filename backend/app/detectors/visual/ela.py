"""Multi-quality block-local Error Level Analysis (ELA) detector for JPEG documents."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.schemas import BoundingBox, DetectorResult

JPEG_EXTENSIONS = {".jpg", ".jpeg"}
RECOMPRESS_QUALITIES = (75, 90, 95)
QUALITY_WEIGHTS = (0.25, 0.40, 0.35)
DEFAULT_RECOMPRESS_QUALITY = 90
MIN_IMAGE_DIM = 64

NUMERIC_FIELD_KEYS = frozenset(
    {
        "total",
        "subtotal",
        "cgst",
        "sgst",
        "igst",
        "utgst",
        "cess",
        "discount",
        "opening_balance",
        "closing_balance",
        "tax_rate",
    }
)


def _clamp_box(
    x: int, y: int, w: int, h: int, page_w: int, page_h: int, page_idx: int
) -> BoundingBox | None:
    """Clamp a bounding box to page bounds and return None if degenerate."""
    x1 = max(0, min(x, page_w - 1))
    y1 = max(0, min(y, page_h - 1))
    x2 = max(x1 + 1, min(x + w, page_w))
    y2 = max(y1 + 1, min(y + h, page_h))
    cw = x2 - x1
    ch = y2 - y1
    if cw <= 0 or ch <= 0:
        return None
    return BoundingBox(page=page_idx, x=x1, y=y1, w=cw, h=ch)


def _compute_ela_map(
    rgb_image: np.ndarray, quality: int = DEFAULT_RECOMPRESS_QUALITY, *, luminance_only: bool = False
) -> np.ndarray:
    """Recompress an RGB uint8 image as JPEG and return 2D luminance-weighted error map."""
    pil_img = Image.fromarray(rgb_image, mode="RGB")
    buffer = io.BytesIO()
    pil_img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as recomp_pil:
        recomp_rgb = np.asarray(recomp_pil.convert("RGB"), dtype=np.float32)

    if luminance_only:
        original_y = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32)
        recompressed_y = cv2.cvtColor(recomp_rgb.astype(np.uint8), cv2.COLOR_RGB2YCrCb)[:, :, 0]
        return np.abs(original_y - recompressed_y)

    diff = np.abs(rgb_image.astype(np.float32) - recomp_rgb)
    # Weight by luminance so 4:2:0 chroma subsampling on colored inks/stamps does not dominate.
    return 0.299 * diff[:, :, 0] + 0.587 * diff[:, :, 1] + 0.114 * diff[:, :, 2]


def _extract_numeric_boxes(
    fields: dict[str, Any], page_idx: int
) -> list[tuple[int, int, int, int]]:
    """Collect bounding boxes for OCR/extracted numeric fields on a page."""
    out: list[tuple[int, int, int, int]] = []
    if not isinstance(fields, dict):
        return out

    locations = fields.get("_field_locations")
    if isinstance(locations, dict):
        for key in NUMERIC_FIELD_KEYS:
            items = locations.get(key)
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict) or item.get("page", 0) != page_idx:
                    continue
                bbox = item.get("bbox") or (
                    [item["x"], item["y"], item["w"], item["h"]]
                    if all(k in item for k in ("x", "y", "w", "h"))
                    else None
                )
                if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                    out.append(tuple(int(v) for v in bbox))  # type: ignore[arg-type]

    pages_meta = fields.get("_pages")
    if isinstance(pages_meta, list):
        for pg in pages_meta:
            if not isinstance(pg, dict) or pg.get("page") != page_idx:
                continue
            for word in pg.get("words", []):
                if not isinstance(word, dict):
                    continue
                text = str(word.get("text") or "")
                if any(ch.isdigit() for ch in text) and all(
                    k in word for k in ("x", "y", "w", "h")
                ):
                    out.append(
                        (int(word["x"]), int(word["y"]), int(word["w"]), int(word["h"]))
                    )
    return out


def _boxes_overlap(
    a: BoundingBox, b: tuple[int, int, int, int], margin: int = 8
) -> bool:
    bx, by, bw, bh = b
    return (
        a.x - margin < bx + bw
        and a.x + a.w + margin > bx
        and a.y - margin < by + bh
        and a.y + a.h + margin > by
    )


def _background_error_regions(
    error_map: np.ndarray,
    gray: np.ndarray,
    sat: np.ndarray,
    suppressed: np.ndarray,
    block_size: int,
) -> list[tuple[int, int, int, int]]:
    """Find sustained recompression error in light background away from ink."""
    rows, cols = suppressed.shape
    blocks = (rows, block_size, cols, block_size)
    ink = cv2.dilate((gray < 230).astype(np.uint8), np.ones((7, 7), dtype=np.uint8))
    background = (ink == 0) & (sat < 20)
    background = background[: rows * block_size, : cols * block_size].reshape(blocks)
    error = error_map[: rows * block_size, : cols * block_size].reshape(blocks)

    count = background.sum(axis=(1, 3))
    error_fraction = (
        ((error >= 1.0) & background).sum(axis=(1, 3)) / np.maximum(count, 1)
    ).astype(np.float32)
    local_background = cv2.medianBlur(error_fraction, 5)
    candidates = (
        (count >= 0.65 * block_size**2)
        & (error_fraction >= 0.15)
        & (error_fraction - local_background >= 0.10)
        & ~suppressed
    ).astype(np.uint8)

    # Clipped page borders can create long, narrow compression artifacts.
    candidates[:2, :] = candidates[-2:, :] = 0
    candidates[:, :2] = candidates[:, -2:] = 0

    # Require coherent runs so isolated glyph halos do not produce alerts.
    runs = np.zeros_like(candidates)
    for shape in ((1, 5), (5, 1)):
        runs |= cv2.morphologyEx(
            candidates, cv2.MORPH_OPEN, np.ones(shape, dtype=np.uint8)
        )
    _, _, stats, _ = cv2.connectedComponentsWithStats(runs, connectivity=8)
    return [(int(x), int(y), int(w), int(h)) for x, y, w, h, _ in stats[1:]]


def _analyze_jpeg_blocks(
    ela_map: np.ndarray, grad_mag: np.ndarray, sat: np.ndarray, page_idx: int,
    target_size: tuple[int, int] | None,
) -> tuple[float, float, str, list[BoundingBox], str]:
    """Search JPEG-aligned luminance residuals for coherent fine-scale anomalies."""
    block_size = 8
    orig_h, orig_w = grad_mag.shape
    # Aggregate on JPEG's native 8x8 DCT block grid to preserve 8x8 blockiness / ringing
    # around spliced text without diluting it over large white-paper windows.
    bh = orig_h // block_size
    bw = orig_w // block_size
    if bh < 4 or bw < 4:
        return (
            0.0,
            0.1,
            "inconclusive",
            [],
            f"Page {page_idx}: too few 8x8 blocks ({bw}x{bh}) for ELA.",
        )

    blk_ela = ela_map[: bh * block_size, : bw * block_size].reshape(
        bh, block_size, bw, block_size
    ).mean(axis=(1, 3))
    blk_grad = grad_mag[: bh * block_size, : bw * block_size].reshape(
        bh, block_size, bw, block_size
    ).mean(axis=(1, 3))

    # Smooth slightly in block space (3x3 = 24x24 px) to capture contiguous region elevation
    local_blk_ela = cv2.boxFilter(blk_ela, ddepth=-1, ksize=(3, 3))
    local_blk_grad = cv2.boxFilter(blk_grad, ddepth=-1, ksize=(3, 3))

    med_ela = float(np.median(local_blk_ela))

    # Fit ELA-per-edge-unit ONLY on active blocks (where text/graphics exist)
    active_mask = local_blk_grad > 4.0
    if int(np.sum(active_mask)) >= 20:
        active_ratios = local_blk_ela[active_mask] / (local_blk_grad[active_mask] + 15.0)
        med_ratio = float(np.median(active_ratios))
        slope = 1.35 * med_ratio
        expected_ela = slope * (local_blk_grad + 15.0)
    else:
        expected_ela = np.full_like(local_blk_ela, med_ela)

    excess_ela = np.maximum(0.0, local_blk_ela - expected_ela)

    # Compute robust z-score on active blocks so 90% blank white paper doesn't collapse MAD to 0
    if int(np.sum(active_mask)) >= 20:
        act_excess = excess_ela[active_mask]
        exc_med = float(np.median(act_excess))
        exc_mad = float(np.median(np.abs(act_excess - exc_med)))
        scale = max(1.4826 * exc_mad, 0.22)
    else:
        exc_med = float(np.median(excess_ela))
        exc_mad = float(np.median(np.abs(excess_ela - exc_med)))
        scale = max(1.4826 * exc_mad, 0.22)

    z_map = (excess_ela - exc_med) / scale

    z_thresh = 3.8
    min_abs_excess = 0.75
    min_abs_blk_ela = max(med_ela + 1.8, 2.35)
    anomaly_blk = (
        (z_map > z_thresh)
        & (excess_ela > min_abs_excess)
        & (local_blk_ela > min_abs_blk_ela)
    ).astype(np.uint8)

    # Bridge 1-block gaps between words on the same spliced line
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2))
    anomaly_blk = cv2.morphologyEx(anomaly_blk, cv2.MORPH_CLOSE, close_k)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(anomaly_blk, connectivity=8)

    min_blk_area = 4
    max_blk_area = int(0.45 * bw * bh)

    page_w, page_h = target_size if target_size else (orig_w, orig_h)
    scale_x = page_w / float(orig_w)
    scale_y = page_h / float(orig_h)

    boxes: list[BoundingBox] = []
    peak_z = 0.0
    total_flagged_blocks = 0

    for label_idx in range(1, num_labels):
        bx, by, b_w, b_h, area = stats[label_idx]
        # Reject 1-block-thin horizontal/vertical rule lines
        if b_w < 2 or b_h < 2:
            continue
        if area < min_blk_area or area > max_blk_area:
            continue
        # Assess color over the compact candidate rather than masking adjacent text.
        region_sat = sat[
            by * block_size : (by + b_h) * block_size,
            bx * block_size : (bx + b_w) * block_size,
        ]
        if float(np.mean(region_sat)) > 20.0 or float(np.mean(region_sat > 45.0)) > 0.12:
            continue
        region_z = float(np.max(z_map[by : by + b_h, bx : bx + b_w]))
        peak_z = max(peak_z, region_z)
        total_flagged_blocks += int(area)
        px = bx * block_size
        py = by * block_size
        pw = b_w * block_size
        ph = b_h * block_size
        clamped = _clamp_box(
            int(round(px * scale_x)),
            int(round(py * scale_y)),
            max(1, int(round(pw * scale_x))),
            max(1, int(round(ph * scale_y))),
            page_w,
            page_h,
            page_idx,
        )
        if clamped is not None:
            boxes.append(clamped)

    if boxes:
        area_ratio = total_flagged_blocks / float(bw * bh)
        raw_score = 0.42 + min(0.28, (peak_z - z_thresh) * 0.03) + min(0.15, area_ratio * 2.0)
        score = float(np.clip(raw_score, 0.35, 0.85))
        confidence = float(np.clip(0.52 + min(0.25, (peak_z - z_thresh) * 0.025), 0.52, 0.78))
        detail = (
            f"Page {page_idx}: detected {len(boxes)} localized JPEG error-level outlier(s) "
            f"(peak z={peak_z:.1f}, median block ELA={med_ela:.2f})."
        )
        return score, confidence, "suspicious", boxes, detail

    global_p95 = float(np.percentile(local_blk_ela, 95))
    score = float(np.clip((global_p95 - med_ela) / 40.0, 0.0, 0.18))
    confidence = 0.65
    detail = (
        f"Page {page_idx}: error levels appear spatially consistent "
        f"(median block ELA={med_ela:.2f}, p95={global_p95:.2f})."
    )
    return score, confidence, "passed", [], detail



def _analyze_single_image(
    img_path: Path,
    page_idx: int,
    target_size: tuple[int, int] | None = None,
    fields: dict[str, Any] | None = None,
) -> tuple[float, float, str, list[BoundingBox], str]:
    """Run multi-quality block-local ELA on one JPEG and return (score, confidence, status, boxes, detail)."""
    with Image.open(img_path) as pil_img:
        rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)

    orig_h, orig_w = rgb.shape[:2]
    if orig_h < MIN_IMAGE_DIM or orig_w < MIN_IMAGE_DIM:
        return (
            0.0,
            0.1,
            "inconclusive",
            [],
            f"Page {page_idx}: image too small ({orig_w}x{orig_h}) for reliable ELA.",
        )

    if float(np.std(rgb)) < 2.0:
        return (
            0.0,
            0.1,
            "inconclusive",
            [],
            f"Page {page_idx}: image is blank or nearly uniform; ELA is inconclusive.",
        )

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1].astype(np.float32)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x * grad_x + grad_y * grad_y)

    block_size = max(16, min(32, min(orig_h, orig_w) // 16))
    rows_b, cols_b = orig_h // block_size, orig_w // block_size
    if rows_b < 3 or cols_b < 3:
        return (
            0.0,
            0.1,
            "inconclusive",
            [],
            f"Page {page_idx}: insufficient block grid ({cols_b}x{rows_b}) for block-local ELA.",
        )

    crop_h, crop_w = rows_b * block_size, cols_b * block_size
    b_grad = grad_mag[:crop_h, :crop_w].reshape(
        rows_b, block_size, cols_b, block_size
    ).mean(axis=(1, 3))
    b_sat = sat[:crop_h, :crop_w].reshape(
        rows_b, block_size, cols_b, block_size
    ).mean(axis=(1, 3))
    b_sat_frac = (sat[:crop_h, :crop_w] > 45.0).reshape(
        rows_b, block_size, cols_b, block_size
    ).mean(axis=(1, 3))

    # Suppress saturated graphic structures (colored stamps, seals, logos, banners) + 1-block halo.
    graphic_blocks = (b_sat > 20.0) | (b_sat_frac > 0.12)
    suppressed = (
        cv2.dilate(graphic_blocks.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    )

    fit_mask = (~suppressed) & (b_grad > 2.0)
    if int(np.sum(fit_mask)) < 8:
        return (
            0.0,
            0.2,
            "inconclusive",
            [],
            f"Page {page_idx}: insufficient active low-saturation blocks ({int(np.sum(fit_mask))}) to establish a reliable ELA baseline.",
        )

    z_grids: list[np.ndarray] = []
    q90_map: np.ndarray | None = None

    for quality, weight in zip(RECOMPRESS_QUALITIES, QUALITY_WEIGHTS):
        ela_map = _compute_ela_map(rgb, quality=quality)
        if quality == 90:
            q90_map = ela_map
        b_ela = ela_map[:crop_h, :crop_w].reshape(
            rows_b, block_size, cols_b, block_size
        ).mean(axis=(1, 3))

        # Fit edge-error slope strictly on active low-saturation blocks so blank white areas
        # cannot collapse the slope to zero.
        slope = float(np.median(b_ela[fit_mask] / (b_grad[fit_mask] + 2.0)))
        residual = np.maximum(0.0, b_ela - 0.85 * slope * b_grad)

        # Measure each block relative to its 5x5 local neighborhood median.
        local_med = cv2.medianBlur(residual.astype(np.float32), 5)
        local_diff = residual - local_med

        valid_diff = local_diff[~suppressed] if np.any(~suppressed) else local_diff.ravel()
        med_d = float(np.median(valid_diff))
        mad_d = float(np.median(np.abs(valid_diff - med_d)))
        active_vals = residual[fit_mask] if int(np.sum(fit_mask)) >= 8 else valid_diff
        active_mad = float(np.median(np.abs(active_vals - float(np.median(active_vals)))))
        scale = max(1.4826 * mad_d, 1.4826 * active_mad, 0.25)

        z_q = (local_diff - med_d) / scale
        z_q[suppressed] = 0.0
        z_grids.append(weight * z_q)

    z_comb = sum(z_grids)
    z_thresh = 4.2
    anomaly_mask = (z_comb > z_thresh).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(anomaly_mask, connectivity=8)

    page_w, page_h = target_size if target_size else (orig_w, orig_h)
    scale_x = page_w / orig_w
    scale_y = page_h / orig_h

    boxes: list[BoundingBox] = []
    peak_z = float(np.max(z_comb))
    flagged_peak_z = 0.0
    total_flagged_blocks = 0

    for label_idx in range(1, num_labels):
        bx, by, bw, bh, area = stats[label_idx]
        region_z = float(np.max(z_comb[by : by + bh, bx : bx + bw]))
        if area < 2 and region_z < 6.0:
            continue
        if area > int(0.45 * rows_b * cols_b):
            continue
        flagged_peak_z = max(flagged_peak_z, region_z)
        total_flagged_blocks += int(area)
        clamped = _clamp_box(
            int(round(bx * block_size * scale_x)),
            int(round(by * block_size * scale_y)),
            max(1, int(round(bw * block_size * scale_x))),
            max(1, int(round(bh * block_size * scale_y))),
            page_w,
            page_h,
            page_idx,
        )
        if clamped is not None:
            boxes.append(clamped)

    if boxes:
        area_ratio = total_flagged_blocks / float(rows_b * cols_b)
        raw_score = (
            0.42
            + min(0.28, (flagged_peak_z - z_thresh) * 0.04)
            + min(0.15, area_ratio * 2.0)
        )
        score = float(np.clip(raw_score, 0.35, 0.85))
        base_conf = float(
            np.clip(0.50 + min(0.22, (flagged_peak_z - z_thresh) * 0.03), 0.50, 0.72)
        )

        numeric_boxes = _extract_numeric_boxes(fields or {}, page_idx)
        overlap_note = ""
        if numeric_boxes:
            overlaps_numeric = any(
                _boxes_overlap(box, nbox) for box in boxes for nbox in numeric_boxes
            )
            if overlaps_numeric:
                confidence = min(0.82, base_conf + 0.10)
                overlap_note = " Flagged region overlaps extracted numeric field(s)."
            else:
                confidence = max(0.35, base_conf - 0.12)
                overlap_note = " Flagged region does not overlap extracted numeric fields."
        else:
            confidence = base_conf

        detail = (
            f"Page {page_idx}: detected {len(boxes)} localized multi-quality (75/90/95) JPEG "
            f"error-level outlier(s) (peak z={flagged_peak_z:.1f}; colored graphic regions suppressed)."
            f"{overlap_note}"
        )
        return score, confidence, "suspicious", boxes, detail

    # Coarse windows can average away a splice confined to a few JPEG blocks.
    fine = _analyze_jpeg_blocks(
        _compute_ela_map(rgb, luminance_only=True), grad_mag, sat, page_idx, target_size
    )
    if fine[2] == "suspicious":
        return fine

    if q90_map is not None:
        for bx, by, bw, bh in _background_error_regions(
            q90_map, gray, sat, suppressed, block_size
        ):
            box = _clamp_box(
                int(round(bx * block_size * scale_x)),
                int(round(by * block_size * scale_y)),
                max(1, int(round(bw * block_size * scale_x))),
                max(1, int(round(bh * block_size * scale_y))),
                page_w,
                page_h,
                page_idx,
            )
            if box is not None:
                boxes.append(box)
        if boxes:
            return (
                0.42,
                0.50,
                "suspicious",
                boxes,
                f"Page {page_idx}: localized JPEG recompression error persists across "
                f"{len(boxes)} region(s) of light background away from text edges.",
            )

    zero_frac = float(np.mean(q90_map < 0.5)) if q90_map is not None else 1.0
    # Weak or zero-inflated evidence cannot establish clean authenticity; return inconclusive.
    if peak_z >= 1.5 or zero_frac >= 0.87:
        detail = (
            f"Page {page_idx}: JPEG ELA evidence is weak or zero-inflated "
            f"(peak local z={peak_z:.2f}, flat-zero ratio={zero_frac:.0%}); "
            "cannot distinguish subtle or globally re-saved splices from normal text quantization."
        )
        return 0.0, 0.25, "inconclusive", [], detail

    q90_med = float(np.median(q90_map)) if q90_map is not None else 0.0
    q90_p95 = float(np.percentile(q90_map, 95)) if q90_map is not None else 0.0
    score = float(np.clip((q90_p95 - q90_med) / 40.0, 0.0, 0.18))
    detail = (
        f"Page {page_idx}: multi-quality (75/90/95) error levels appear spatially consistent "
        f"(peak local z={peak_z:.2f}, Q90 median={q90_med:.2f}, p95={q90_p95:.2f})."
    )
    return score, 0.65, "passed", [], detail


class ELADetector:
    """Error Level Analysis detector implementing the shared Detector protocol."""

    name = "ela"

    def analyze(
        self, source: Path, pages: list[Path], fields: dict[str, Any]
    ) -> list[DetectorResult]:
        try:
            source_path = Path(source)
        except TypeError:
            return [
                DetectorResult(
                    name=self.name,
                    score=0.0,
                    confidence=0.0,
                    status="error",
                    evidence="Invalid source path provided to ELA detector.",
                    boxes=[],
                )
            ]

        ext = source_path.suffix.lower()
        if ext not in JPEG_EXTENSIONS:
            return [
                DetectorResult(
                    name=self.name,
                    score=0.0,
                    confidence=0.0,
                    status="not_applicable",
                    evidence=(
                        f"ELA is not applicable to '{ext or 'unknown'}' files. "
                        "Lossless formats (e.g., PNG) and PDF-rendered pages do not preserve "
                        "original JPEG quantization history."
                    ),
                    boxes=[],
                )
            ]

        if not source_path.exists() or not source_path.is_file():
            return [
                DetectorResult(
                    name=self.name,
                    score=0.0,
                    confidence=0.0,
                    status="error",
                    evidence=f"Source JPEG file not found: {source_path.name}.",
                    boxes=[],
                )
            ]

        target_size: tuple[int, int] | None = None
        if pages:
            try:
                with Image.open(pages[0]) as p0:
                    target_size = p0.size
            except Exception:
                target_size = None

        try:
            score, confidence, status, boxes, detail = _analyze_single_image(
                source_path, page_idx=0, target_size=target_size, fields=fields
            )
        except Exception as exc:
            return [
                DetectorResult(
                    name=self.name,
                    score=0.0,
                    confidence=0.0,
                    status="error",
                    evidence=f"ELA failed to process JPEG image: {exc}",
                    boxes=[],
                )
            ]

        disclaimer = (
            " Note: ELA highlights compression differences and does not alone prove forgery."
        )
        return [
            DetectorResult(
                name=self.name,
                score=round(score, 4),
                confidence=round(confidence, 4),
                status=status,
                evidence=detail + disclaimer,
                boxes=boxes,
            )
        ]


def analyze(
    source: Path, pages: list[Path], fields: dict[str, Any]
) -> list[DetectorResult]:
    """Module-level entry point matching the Detector protocol."""
    return ELADetector().analyze(source, pages, fields)
