# Phase 5 Hybrid OCR Evaluation Report

## 1. Installed Dependency & Environment Versions

- **Host**: Windows 11 (`10.0.26300`, 64-bit), 11th Gen Intel Core i5-11320H (4 cores / 8 logical processors), ~8 GB RAM, ~68.8 GB free disk space.
- **Python**: `3.11.9` (64-bit) in both `backend/.venv` and `backend/.venv-paddle`.
- **Tesseract**: `tesseract v5.4.0.20240606` (`leptonica-1.84.1`), `pytesseract==0.3.13`.
- **Core backend (`backend/.venv`)**: `numpy==2.4.6`, `opencv-python==5.1.0.95`, `protobuf==7.36.2`, `pymupdf==2.1`, `fastapi==0.165.0`, `pydantic==2.14.4`, `pytest==9.2.0`.
- **Optional PaddleOCR environment (`backend/.venv-paddle`, `backend/requirements-paddle.txt`)**:
  - `paddlepaddle==2.6.2` (CPU inference)
  - `paddleocr==2.10.0`
  - `protobuf==3.20.2`
  - `opencv-contrib-python==4.10.0.84`
  - `numpy==2.3.5`
  - `shapely==2.2.0`, `pyclipper==1.4.0`, `albucore==0.0.24`, `albumentations==2.0.8`, `RapidFuzz==3.14.7`

## 2. OCR Model Versions

Pre-downloaded offline models cached under `%USERPROFILE%\.paddleocr\whl\` (outside Git):
- Detection: `en_PP-OCRv3_det_infer`
- Recognition: `en_PP-OCRv4_rec_infer`
- Textline orientation classifier: `ch_ppocr_mobile_v2.0_cls_infer`

## 3. Files Modified and Added (Phase 5)

- **New / upgraded OCR package**:
  - `backend/app/ocr/__init__.py`
  - `backend/app/ocr/base.py`
  - `backend/app/ocr/config.py`
  - `backend/app/ocr/tesseract_engine.py`
  - `backend/app/ocr/paddle_engine.py`
  - `backend/app/ocr/quality.py`
  - `backend/app/ocr/candidate_resolution.py`
  - `backend/app/ocr/hybrid_engine.py`
- **Pipeline, extraction, and table integration**:
  - `backend/app/preprocessing/document.py`
  - `backend/app/preprocessing/fields.py`
  - `backend/app/preprocessing/tables.py`
  - `backend/app/job_worker.py`
  - `backend/app/manual_review.py`
- **Environment, tests, and documentation**:
  - `.gitignore`
  - `backend/requirements-paddle.txt`
  - `backend/tests/test_ocr_phase5.py`
  - `docs/PHASE5_OCR_SETUP.md`
  - `docs/evaluation/PHASE5_OCR_COMPARISON.csv`
  - `docs/evaluation/PHASE5_HYBRID_OCR_REPORT.md`

(Note: working tree also includes prior Phase 4/4.5 and ELA changes present before Phase 5 completion.)

## 4. Architecture Implemented

- **Modular OCR interfaces (`backend/app/ocr/base.py`)**: `BaseOCREngine`, `OCRWord` (with `granularity` `"word"` vs `"line"`, normalized `[x, y, w, h]`, optional `polygon`, `confidence`, `page`, `source`), and `OCRResult` (text, words, processing time, warnings, metadata).
- **PaddleOCR adapter (`paddle_engine.py`)**: Lazy thread-safe singleton (`_get_model`), CPU-only execution (`use_gpu=False`, `enable_mkldnn=True`, `cpu_threads=4`), offline cache check (`PADDLE_OCR_OFFLINE_ONLY`), pixel-limit downscaling with inverse coordinate mapping (`paddle_max_pixels`), page timeout enforcement (`paddle_timeout_seconds`), bounded retries (`paddle_retry_limit`), and polygon-to-bbox normalization.
- **Photographed-document preprocessing (`quality.py`)**: Objective image quality assessment (`assess_image_quality`), conservative 4-point document boundary perspective correction, rotation deskew, and LAB-space illumination normalization + CLAHE (`prepare_photo_with_transform`) applied **only** to OCR copies, with full homography inverse coordinate mapping (`map_box_inverse`, `map_polygon_inverse`) back to unmodified original documents.
- **Hybrid routing (`hybrid_engine.py`, `quality.py`)**: Native PDF text is inspected first and preserved when sufficient. On OCR pages, Tesseract runs first; `secondary_ocr_reasons` triggers PaddleOCR selectively for missing core fields, ambiguous/comma-decimal/conflicting amounts, invalid/conflicting GSTIN or IFSC, invalid OCR dates, missing/partial tables, low cell/word confidence, poor character quality, or degraded photos.
- **Non-circular candidate resolution (`candidate_resolution.py`)**: Preserves raw Tesseract readings, raw PaddleOCR readings, bounding boxes, confidences, selection reasons, and unresolved disagreements. Never selects an amount because arithmetic passes and never selects an identifier because checksum/regex passes. Resolves comma-decimal artifacts (`900,00` -> `900.00`) only when the other engine confirms identical digits, and resolves primary-missed / fallback-corrupted fields only when PaddleOCR supplies an exact-label high-confidence reading.
- **Table reconstruction (`tables.py`)**: Avoids word/row duplication via multi-word spatial containment matching (`merge_words`) and keeps clean `_paddle_words` for table fallback when Tesseract misses table headers or yields partial/ambiguous rows, plus a line-region parser (`_extract_line_region_table`) that keeps real PaddleOCR line bounding boxes without inventing word coordinates.

## 5. IFSC False-Positive Root Causes (`extra_invoice_clean_photo.jpg`, `extra_invoice_clean_receipt.png`)

Investigation of both clean documents that previously produced `risk_score = 55.0` (`ifsc_validation = suspicious`) established:
1. **Printed text & dataset validity**: Both images render `"IFSC: ORIN0004321"` (`scripts/generate_extra_samples.py` line 219) in monospace font (`ORIN` + `0` + `004321`), which conforms to RBI IFSC structure `^[A-Z]{4}0[A-Z0-9]{6}$`. The synthetic dataset IFSC is valid.
2. **Root cause — OCR character substitution (`0` -> `O`)**: Raw Tesseract read `ORINO004321` on both documents (substituting `'O'` for `'0'` at character index 4, while reading indices 5-6 as `'00'`), with OCR confidence `0.80` (`photo.jpg`) and `0.82` (`receipt.png`), associated horizontally with the `IFSC:` label (`bbox=[143, 262, 129, 13]`, page 0).
3. **Why risk became `55.0`**: Because OCR confidence (`0.80`/`0.82`) exceeded the `0.65` low-confidence cutoff, Phase 4.5 `ifsc_validation` returned `status="suspicious"`, `score=0.85`, `confidence=0.85`. On PNG/JPEG images, `file_forensics` is `not_applicable` (excluded), `visual` max usable score was `0.05` (`copy_move`, weight `0.30`), and `consistency` weight is `0.50`: `100 * (0.30 * 0.05 + 0.50 * 0.85) / (0.30 + 0.50) = 55.0` (medium).
4. **Resolution without silent correction**: `banking_date.py` (`_ifsc_ocr_alternatives`) flags `'O'` at the reserved 5th position as structurally ambiguous (`inconclusive`, preserving `ORINO004321` without silently replacing `O` with `0`). In Hybrid mode, PaddleOCR reads `ORIN0004321` (`conf ~ 0.958`), so both candidates (`['ORIN0004321', 'ORINO004321']`) are preserved as an `unresolved_disagreement` -> `ifsc_validation` stays `inconclusive`, `risk_score = 1.88 (low)`, `0` false positives.

## 6. Tests Added and Results

Added 19 tests in `backend/tests/test_ocr_phase5.py` covering Tesseract-only mode, Paddle-only mode, Hybrid selective routing, missing dependency fallback, missing offline models, model init failure, timeout handling, engine disagreement vs agreement, multi-word span deduplication, GSTIN/IFSC character confusion vs native tampering, OCR date uncertainty, polygon/max-pixels coordinate mapping, perspective/rotation inverse mapping + original preservation, table fallback + line-level regions + duplicate-row prevention, manual review gating, multipage attribution, and genuine PaddleOCR integration on `extra_invoice_clean_photo.jpg`.

- **Core environment (`backend/.venv`, Tesseract-only)**: `208 passed, 1 skipped` in `42.74s` (the genuine PaddleOCR integration test skips cleanly when PaddleOCR is not installed).
- **Optional PaddleOCR environment (`backend/.venv-paddle`, CPU)**: `209 passed, 0 failed` in `84.29s` (all 19 Phase 5 tests including genuine PaddleOCR inference pass alongside all 190 existing backend tests).
- **`git diff --check`**: clean (exit code 0).

## 7. Three-Way Benchmark Comparison (22 Supported Documents)

Evaluated identically on `dataset/clean` (5), `dataset/tampered` (9), `dataset/eval_extra/clean` (4), and `dataset/eval_extra/tampered` (4) using `run_pipeline` in isolated temp job directories (no dataset modification, same suspicious-finding classification rules across all 3 modes):

| Metric | Tesseract | PaddleOCR | Hybrid (Tesseract + Selective PaddleOCR) |
|---|---:|---:|---:|
| Documents processed | 22 / 22 | 22 / 22 | 22 / 22 |
| Pipeline failures | 0 | 0 | 0 |
| True Positives (suspicious on tampered) | 12 | 12 | **13** |
| True Negatives (no suspicious on clean) | 9 | 7 | **9** |
| False Positives (suspicious on clean) | 0 | 2 | **0** |
| False Negatives (missed tampered) | 1 | 1 | **0** |
| Clean auto-cleared (`manual_review=False`) | 3 | 6 | 3 |
| Clean requiring manual review | 6 | 3 | 6 |
| Tampered auto-cleared | 0 | 0 | **0** |
| Tampered requiring manual review | 13 | 13 | 13 |
| Extracted invoice numbers | 19 | 19 | 19 |
| Extracted GSTINs (docs) | 19 | 19 | 19 |
| Extracted IFSCs (docs) | 22 | 22 | 22 |
| Extracted dates (docs) | 22 | 22 | 22 |
| Extracted subtotals (docs) | 19 | 19 | 19 |
| Extracted CGST (docs) | 19 | 18 | 19 |
| Extracted SGST (docs) | 19 | 19 | 19 |
| Extracted IGST (docs) | 19 | 19 | 19 |
| Extracted grand totals (docs) | 19 | 19 | 19 |
| Total reconstructed table rows | 42 | 42 | 42 |
| Secondary OCR invocations | 0 | 0 | 12 |
| Docs with unresolved cross-engine disagreements | 0 | 0 | 12 |
| Average latency (s) | 2.360 | 13.532 | 10.363 |
| Median latency (s) | 3.064 | 8.284 | 6.288 |
| Total sweep time (s) | 51.919 | 297.708 | 227.994 |
| Peak process RSS (MB) | 235.89 | 1151.95 | 1998.48 |

**Key benchmark takeaways**:
- **PaddleOCR-only** had 2 false positives (`extra_invoice_clean_photo.jpg`, `extra_invoice_clean_receipt.png`: high-confidence `290RION4321K1Z6` misread `O` as `0` without a second engine to flag uncertainty) and 1 false negative (`invoice_scanned_tampered_total.pdf`: read `CGSTINR 900.00` without space/colon, missing `cgst`).
- **Hybrid OCR** achieved **TP=13, TN=9, FP=0, FN=0** (0 tampered missed, 0 clean flagged suspicious, 0 tampered auto-cleared), skipping PaddleOCR completely on all 10 native PDFs.

## 8. Problematic Invoices — Before vs After (Hybrid Mode)

| Document | Baseline (Phase 4.5 / Tesseract) | Phase 5 Hybrid OCR |
|---|---|---|
| `invoice_scanned_tampered_total.pdf` | `SGST` unreliable; `risk=1.78 (low)`; `suspicious=none` (FN) | `SGST=900.00` confirmed; `rows=3` passed; `invoice_arithmetic_consistency=suspicious` (`11800 != 18800`); `risk=41.78 (medium)` |
| `invoice_scanned_clean_01.pdf` | `CGST="900,00"` (ambiguous); `dates` had `25/14/2028`; `grand_total=inconclusive` | `CGST="900.00"` resolved (raw `900,00` preserved in audit); `dates=['25/11/2026', '2026-11-25']`; `grand_total=passed`, `tax=passed`, `rows=3`; `risk=1.89 (low)`, `suspicious=none`, `review=True` (GSTIN uncertainty) |
| `extra_invoice_clean_photo.jpg` | `subtotal=['15,000.08', '15,060.00']`; `rows=0`; Phase 4.5 `ifsc_validation=suspicious` (`risk=55.0`) | `subtotal=['15,000.00']`; `grand_total=passed`; `ifsc=['ORIN0004321', 'ORINO004321']` (`inconclusive`); `risk=1.88 (low)`, `suspicious=none`, `review=True` (no table in image + ID uncertainty) |
| `extra_invoice_clean_receipt.png` | `rows=0`; Phase 4.5 `ifsc_validation=suspicious` (`risk=55.0`) | `subtotal=['5,000.00']`, `grand_total=passed`; `ifsc=['ORIN0004321', 'ORINO004321']` (`inconclusive`); `risk=1.88 (low)`, `suspicious=none`, `review=True` |
| `extra_invoice_tampered_visual_ela_splice.jpg` *(bonus)* | `subtotal=['15,000.00', '18,680.08']` -> `grand_total=inconclusive`; `risk=21.64 (medium)` | `subtotal=['15,000.00']` -> catches `27,700.00 != 17,700.00`; `risk=71.64 (high)` (`noise_inconsistency`, `invoice_arithmetic_consistency`) |

## 9. Installation and Execution Commands

See `docs/PHASE5_OCR_SETUP.md` for complete venv setup, offline model pre-download, and runtime commands.

## 10. Processing Time and Resource Impact

- **Isolated PaddleOCREngine latency** (`extra_invoice_clean_photo.jpg`):
  - Cold start (model initialization + first inference): `13.08s` total (`model_load_seconds=7.683s`)
  - Warm start (cached model reuse): `3.611s`
- **Per-job subprocess note**: `backend/app/main.py` spawns `python -m app.job_worker` per `/analyze` job for memory isolation and hard timeout (`KAVACH_JOB_TIMEOUT_SECONDS=120`). On jobs that trigger PaddleOCR under `OCR_ENGINE=hybrid`, cold model load adds ~7.7s (total ~10-25s depending on image size), while native PDFs and Tesseract-complete scans never load PaddleOCR (~0.5-3.5s). On 8 GB RAM hosts, keep `KAVACH_MAX_CONCURRENT_JOBS` at `1` or `2` when PaddleOCR is enabled (~1.0-1.2 GB peak RSS per PaddleOCR worker).

## 11. Remaining Limitations

- Synthetic monospace fonts still cause occasional `O`/`0` confusion in alphanumeric codes (`29ORION4321K1Z6` -> `290RION4321K1Z6` in both engines); these remain conservatively flagged for human review rather than auto-repaired via checksums.
- `extra_invoice_clean_photo.jpg` and `extra_invoice_clean_receipt.png` contain no product line-item table in the source artwork (`rows=0`), so `manual_review_required` correctly remains `True`.
- `backend/.venv-paddle` requires `protobuf==3.20.2`, kept separate from `backend/.venv`.

## 12. Recommended Default OCR Configuration

- **Core / minimal deployments (`backend/.venv`)**: Keep default `OCR_ENGINE=tesseract` (zero extra dependencies, 0 FP, 12/13 TP, safe manual review fallback).
- **Full accuracy deployments (`backend/.venv-paddle`)**: Enable `OCR_ENGINE=hybrid` with `PADDLE_OCR_OFFLINE_ONLY=1` and pre-cached models (achieves `TP=13, TN=9, FP=0, FN=0` on the 22-document benchmark while skipping PaddleOCR on native PDFs).
