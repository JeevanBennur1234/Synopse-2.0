# Kavach | Verification dashboard and end-to-end evaluation

## Outcome

The local hybrid API flagged all 13 altered benchmark documents. Six of the nine clean documents still needed human review. The clean photograph yielded a subtotal of 15,000.00 in the Phase 5 comparison and passed arithmetic through the API, but no product table was recovered. Do not interpret a passed check as proof of document authenticity.

| Dataset | Completed | Previews | TP | TN | FP | FN | Clean reviewed | Tampered cleared | Median | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 5 benchmark | 22/22 | 25/25 | 13 | 9 | 0 | 0 | 6/9 | 0/13 | 19.30 s | 20.51 s |
| Separate manifest | 6/6 | 6/6 | 3 | 3 | 0 | 0 | 0/3 | 0/3 | 4.49 s | 5.63 s |

A positive means at least one suspicious detector finding. A manual review request alone does not count. Each set has 100% observed document-level precision, recall and F1 under this definition. These are small development samples. The second manifest consists entirely of native PDFs, and prior independence from development has not been established. Neither set measures general field accuracy, fraud probability or localization performance. Per-field precision and recall require independently labeled values and regions.

## What was exercised

- Uploaded actual files over loopback HTTP, polled results, fetched all PNG previews, checked review reasons and verified deletion. Unsupported plain text returned HTTP 422.
- The API runs a fresh isolated worker per document. The 22 timings total 451.22 seconds, with an 80.28-second maximum. They include polling and preview retrieval under variable local load, including concurrent testing. They differ from the Phase 5 in-process comparison. The first sweep targeted the wrong deletion URL. Cleanup was repeated separately through DELETE /jobs/{id}, confirming disappearance of all benchmark jobs. The runner now uses the correct route.
- In Chrome the scanned altered invoice returned three products and 18,800.00 printed against 11,800.00 expected. The 7,000.00 discrepancy triggered invoice arithmetic and a review request at medium risk (41.78). Checked row and field highlights, text, OCR boxes, finding shading, JSON export, and a 390-pixel viewport.
- The verification workspace shows backend financial findings, source readings, alternatives and coverage. Choose a pinned value to move to the matching page. The heatmap shades overlapping suspicious bounding boxes. It is not a pixel-level forensic map. Confidence is only shown where supplied. Review reasons and available items also appear in the printable report.
- API response additions are optional for older clients. JobResult exposes line_items and table_status. PageResult exposes engines_used. No source image objects or private inference metadata are needed by the client.
- Backend in .venv-paddle passed 209 tests with 101 warnings including dependency deprecations. Frontend passed 19 tests including three new verification tests. The production build succeeded.

## Reproduce on Windows

Run from the repository root. The existing Paddle environment, cached models, Tesseract, frontend dependencies and Chrome must be present. Use an isolated data folder for evaluation. These commands are local only.

PowerShell terminal 1

~~~powershell
Set-Location backend
$env:OCR_ENGINE='hybrid'
$env:PADDLE_OCR_OFFLINE_ONLY='1'
$env:KAVACH_DATA=Join-Path $env:TEMP 'kavach-eval7-local'
.\.venv-paddle\Scripts\python.exe -m uvicorn app.main:app --port 18761 --host 127.0.0.1
~~~

PowerShell terminal 2

~~~powershell
Set-Location frontend
node --input-type=module -e "import {createServer} from 'vite'; const app=await createServer({server:{port:18762,host:'127.0.0.1',proxy:{'/api':{target:'http://127.0.0.1:18761',rewrite:p=>p.replace('/api','')}}}});await app.listen();app.printUrls()"
~~~

Open http://127.0.0.1:18762/ in the local browser. The ordinary backend default remains Tesseract.

PowerShell terminal 3. These commands regenerate evaluation CSVs. Set PW_CORE to the local playwright-core package directory if it is outside Node's module path.

~~~powershell
.\backend\.venv-paddle\Scripts\python.exe scripts/phase7_eval.py
.\backend\.venv-paddle\Scripts\python.exe scripts/phase7_eval.py --independent
.\backend\.venv-paddle\Scripts\python.exe scripts/phase7_stress.py
node scripts/phase7_browser.cjs
node scripts/phase7_pages.cjs
~~~

## Robustness and remaining work

Three additional benign transformations of invoice_clean_01.png were evaluated separately. All were referred for review. They are derivatives of one sample and should not be pooled with the benchmark.

| Transformation | Total | Rows | Risk | Findings |
|---|---|---:|---|---|
| Tilt 4 degrees | 11,800.00 | 3 | Medium | Typography |
| Gaussian blur, radius 2 px | 11,800.00 | 3 | Low | None |
| One-third dimensions | Missing | 3 | High | Noise inconsistency, typography and line arithmetic |

The tilt and reduced-resolution cases are false alarms under the suspicious-finding criterion. Review low-resolution row quality and typography sensitivity before deployment. Re-test with unseen camera captures and independently labeled cells. A three-row count alone does not establish accurate values.

Chrome also passed mobile page navigation, zoom and page-specific text on the two-page bank statement. Browser coverage used those two flows. All remaining documents were evaluated via HTTP.
