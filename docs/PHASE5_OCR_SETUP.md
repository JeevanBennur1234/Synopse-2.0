# Phase 5 Hybrid OCR Setup and Architecture Guide

## 1. Inspected Host Environment

- **OS**: Microsoft Windows 11 Home Single Language (`10.0.26300`, 64-bit)
- **CPU**: 11th Gen Intel(R) Core(TM) i5-11320H @ 3.20GHz (4 cores / 8 logical processors)
- **RAM**: ~8 GB (`TotalVisibleMemorySize: 8166712 KB`)
- **Disk Space**: ~68.8 GB free (`73920237568` bytes)
- **Python**: `3.11.9` (64-bit)
- **Tesseract Binary**: `tesseract v5.4.0.20240606` (`leptonica-1.84.1`) at `C:\Program Files\Tesseract-OCR\tesseract.exe`

## 2. Why a Separate Optional OCR Virtual Environment Is Used

The core backend environment (`backend/.venv`) runs:
- `numpy==2.4.6`
- `opencv-python==5.1.0.95`
- `protobuf==7.36.2`
- `pytesseract==0.3.13`
- `pymupdf==2.1`

`paddlepaddle==2.6.2` requires `protobuf<=3.20.2` and `paddleocr==2.10.0` depends on `opencv-contrib-python==4.10.0.84` and `PyYAML==6.0.2`. Installing PaddleOCR directly into `backend/.venv` would downgrade `protobuf` and `opencv-python` and risk breaking the existing backend environment.

Therefore, PaddleOCR is isolated in an optional CPU-only environment (`backend/.venv-paddle`), pinned in `backend/requirements-paddle.txt`:
- `paddlepaddle==2.6.2` (CPU inference)
- `paddleocr==2.10.0`
- `protobuf==3.20.2`
- `opencv-contrib-python==4.10.0.84`
- `numpy==2.3.5`
- `shapely==2.2.0`
- `pyclipper==1.4.0`
- `albucore==0.0.24`
- `albumentations==2.0.8`
- `RapidFuzz==3.14.7`
- `python-docx==1.2.0`

Note: `pip check` in `backend/.venv-paddle` reports that `onnxruntime 1.32.0` prefers `protobuf>=4.25.8` while `protobuf==3.20.2` is pinned for `paddlepaddle==2.6.2`; `PaddleOCREngine` uses PaddlePaddle native CPU inference (`use_gpu=False`, `enable_mkldnn=True`) and does not invoke `onnxruntime`.

Both `.venv/`, `.venv-paddle/`, and `.paddleocr/` are excluded from Git in `.gitignore`.

## 3. Setup and Model Pre-Download Commands

### Core environment (Tesseract-only, default)

```powershell
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

### Optional PaddleOCR environment (CPU)

```powershell
python -m venv backend\.venv-paddle
backend\.venv-paddle\Scripts\python.exe -m pip install --upgrade pip
backend\.venv-paddle\Scripts\python.exe -m pip install -r backend\requirements-paddle.txt
```

### Explicit one-time model setup (outside Git)

Run once before starting offline or production screening so model files are not downloaded per request:

```powershell
backend\.venv-paddle\Scripts\python.exe -c "from paddleocr import PaddleOCR; PaddleOCR(use_angle_cls=True, lang='en', show_log=False, use_gpu=False)"
```

Downloaded official PP-OCR models cached under `%USERPROFILE%\.paddleocr\whl\` (outside Git):
- Text Detection: `en_PP-OCRv3_det_infer`
- Text Recognition: `en_PP-OCRv4_rec_infer`
- Textline Orientation Classifier: `ch_ppocr_mobile_v2.0_cls_infer`

## 4. Runtime Configuration (`OCR_ENGINE` and Safety Bounds)

| Environment Variable | Default | Description |
|---|---|---|
| `OCR_ENGINE` | `tesseract` | `tesseract`, `paddle`, or `hybrid`. Falls back safely to `tesseract` when invalid or when PaddleOCR is unavailable. |
| `PADDLE_OCR_TIMEOUT_SECONDS` | `20` | Per-page timeout budget for PaddleOCR initialization and inference. |
| `PADDLE_OCR_MAX_PIXELS` | `8000000` | Maximum pixel budget before downscaling an OCR copy (coordinates are mapped back to original pixels). |
| `PADDLE_OCR_RETRY_LIMIT` | `2` | Maximum bounded retries (including perspective/illumination preprocessed retry on degraded photos). |
| `PADDLE_OCR_CPU_THREADS` | `4` | CPU thread cap for PaddlePaddle inference. |
| `PADDLE_OCR_USE_ANGLE_CLS` | `true` | Enables textline angle classification on OCR copies. |
| `PADDLE_OCR_OFFLINE_ONLY` | `false` | When `true`, refuses model network downloads and fails gracefully if local cached models are absent. |
| `KAVACH_PHOTO_PREPROCESS` | `true` | Enables conservative perspective, deskew, and shadow/illumination preprocessing on OCR copies only. |

## 5. Worker Isolation and Model Lifecycle

`backend/app/main.py` executes each `/analyze` job in an isolated subprocess (`python -m app.job_worker <job_id> <source_path> <output_json>`) with `KAVACH_JOB_TIMEOUT_SECONDS=120` and process-tree termination on timeout.

- **Per-job subprocess isolation**: Preserved for memory cleanup, crash containment, and hard timeout enforcement.
- **Lazy initialization**: `PaddleOCREngine._get_model()` initializes the model only when `OCR_ENGINE` is `paddle` or `hybrid` AND secondary OCR is actually triggered on an OCR page. Native PDFs and clean Tesseract-complete pages incur zero PaddleOCR initialization overhead.
- **Model reuse**: Within a process (multi-page PDFs, retries, or direct `run_pipeline` batch runs), `PaddleOCREngine._model` is cached as a thread-safe class singleton (`threading.Lock`). In one-shot HTTP subprocess workers, cold initialization adds ~1.5-13s only on jobs that trigger PaddleOCR.
- **No external uploads**: All inference executes locally on CPU (`PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True`); no documents leave the machine.

## 6. Running Tests and Server

```powershell
# Core backend tests (Tesseract-only venv; Paddle integration test safely skipped)
$env:PYTHONPATH="backend"
backend\.venv\Scripts\pytest.exe backend\tests -q

# Full tests including genuine PaddleOCR integration (in optional Paddle venv)
$env:PYTHONPATH="backend"
backend\.venv-paddle\Scripts\pytest.exe backend\tests -q

# Start API server with Hybrid OCR enabled
$env:OCR_ENGINE="hybrid"
$env:PADDLE_OCR_OFFLINE_ONLY="1"
backend\.venv-paddle\Scripts\uvicorn.exe app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```
