# Phase 4 Validation Report

## Scope

This report uses synthetic or consented dataset labels only. Ground truth was used only after extraction and is not an input to extraction or detectors.

## Before-and-after findings

- Phase 3 reconstructed the clean/tampered JPG and scanned invoices with three line items in the applicable baseline documents.
- Phase 4 keeps low-confidence or ambiguous tax, identifier and date readings inconclusive instead of converting them into suspicious findings.
- A clean OCR date `25/14/2028` is now inconclusive on OCR sources instead of a suspicious calendar defect.
- Missing and ambiguous grand-total evidence remains inconclusive; missing optional values are not silently inferred.
- The tampered scanned total remained inconclusive because reliable evidence for the SGST value was below the OCR confidence threshold; it was not promoted as a confirmed finding.

## Requested-document results

- `invoice_clean_01.jpg`: subtotal=10,000.00; CGST=900.00; SGST=900.00; IGST=0.00; total=11,800.00; rows=3; table=resolved; line=passed; grand=passed; GSTIN=inconclusive; tax=passed; risk=low (1.98); suspicious=none; time=11.05s
- `invoice_clean_01.png`: subtotal=10,000.00; CGST=900.00; SGST=900.00; IGST=0.00; total=11,800.00; rows=3; table=resolved; line=passed; grand=passed; GSTIN=inconclusive; tax=passed; risk=low (1.88); suspicious=none; time=8.75s
- `invoice_clean_gst_01.pdf`: subtotal=10,000.00; CGST=900.00; SGST=900.00; IGST=0.00; total=11,800.00; rows=3; table=resolved; line=passed; grand=passed; GSTIN=passed; tax=passed; risk=low (1.5); suspicious=none; time=2.57s
- `invoice_scanned_clean_01.pdf`: subtotal=10,000.00; CGST=900,00; SGST=900.00; IGST=0.00; total=11,800.00; rows=3; table=resolved; line=passed; grand=inconclusive; GSTIN=inconclusive; tax=inconclusive; risk=low (1.89); suspicious=none; time=10.01s
- `invoice_scanned_tampered_total.pdf`: subtotal=10,000.00; CGST=900.00; SGST=900.00; IGST=0.00; total=18,800.00; rows=3; table=resolved; line=passed; grand=inconclusive; GSTIN=inconclusive; tax=inconclusive; risk=low (1.78); suspicious=none; time=10.53s
- `extra_invoice_clean_photo.jpg`: subtotal=15,000.08 | 15,060.00; CGST=1,350.00; SGST=1,350.00; IGST=0.00; total=17,700.00; rows=0; table=unavailable; line=inconclusive; grand=inconclusive; GSTIN=inconclusive; tax=inconclusive; risk=low (1.88); suspicious=none; time=9.18s

## Dataset assessment

- Documents processed: 22 / 22 (pipeline errors: 0)
- Applicable ground-truth labels in this run:
  - Clean: 9
  - Tampered: 13

- Suspicious-class classification (not calibrated accuracy): TP=12, TN=9, FP=0, FN=1

- Inconclusive documents/check cases: 13; this count can overlap clean/tampered records and is not an accuracy denominator.

- Sum of measured pipeline processing times: 145.93 seconds

## Known limitations

- Risk remains a heuristic; suspicious findings are not proof of forgery.
- OCR identifiers and photographed subtotals remain unautocorrected.
- `25/14/2028` is retained as OCR evidence and reported inconclusive, not silently corrected.
- The photographed extra invoice has no reconstructed line-item table in the current evidence.
- No external GST verification or external AI API was used.

## Test and engineering status

- Backend suite: 178 passed, 0 failed; 2 dependency deprecation warnings.
- `git diff --check`: clean.
- No commit or push was made.
