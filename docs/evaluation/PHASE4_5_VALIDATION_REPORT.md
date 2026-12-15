# Phase 4.5 Evidence-Aware Manual Review Report

## Acceptance summary

- The tampered scanned invoice is not automatically cleared: manual review is true for unresolved SGST/grand-total evidence.
- The clean photographed invoice is referred for manual review because subtotal conflicts and table reconstruction are unavailable.
- Low risk may coexist with manual review: risk and verification completeness are separate outputs.

## Key before-and-after results

- `invoice_scanned_clean_01.pdf`: ground_truth=clean; risk=low (1.89); passed=7; suspicious=0; inconclusive=9; critical=invoice_arithmetic_consistency; tax_rate_arithmetic; cgst_sgst_symmetry; gst_jurisdiction_consistency; gstin_validation; calendar_date_validity; date_chronology; manual_review=True; reason=Grand total could not be verified because critical financial evidence was unresolved.; Important financial evidence was unreadable or unresolved: cgst.; Required gstin verification is unreliable and needs human review.; OCR or detector execution limits prevented complete verification.; time=12.59s
- `invoice_scanned_tampered_total.pdf`: ground_truth=tampered; risk=low (1.78); passed=8; suspicious=0; inconclusive=8; critical=invoice_arithmetic_consistency; tax_rate_arithmetic; cgst_sgst_symmetry; gst_jurisdiction_consistency; gstin_validation; date_chronology; manual_review=True; reason=Grand total could not be verified because critical financial evidence was unresolved.; Important financial evidence was unreadable or unresolved: sgst.; Required gstin verification is unreliable and needs human review.; time=12.76s
- `extra_invoice_clean_photo.jpg`: ground_truth=clean; risk=medium (55.0); passed=5; suspicious=1; inconclusive=10; critical=invoice_arithmetic_consistency; invoice_line_items_arithmetic; tax_rate_arithmetic; gst_jurisdiction_consistency; gstin_validation; date_chronology; manual_review=True; reason=Reliable suspicious document evidence requires manual review.; Grand total could not be verified because critical financial evidence was unresolved.; Conflicting critical monetary readings require manual verification: subtotal.; Invoice text was extracted, but no item-table evidence was found; table coverage is unavailable.; Required gstin verification is unreliable and needs human review.; OCR or detector execution limits prevented complete verification.; time=10.87s
- `invoice_clean_gst_01.pdf`: ground_truth=clean; risk=low (1.5); passed=11; suspicious=0; inconclusive=5; critical=gst_jurisdiction_consistency; date_chronology; manual_review=False; reason=none; time=6.86s
- `bank_statement_clean_01.pdf`: ground_truth=clean; risk=low (1.5); passed=7; suspicious=0; inconclusive=9; critical=invoice_arithmetic_consistency; invoice_line_items_arithmetic; tax_rate_arithmetic; cgst_sgst_symmetry; gst_jurisdiction_consistency; gstin_validation; date_chronology; manual_review=False; reason=none; time=4.61s

## Dataset categorization

- Documents processed: 22/22; pipeline errors: 0

- Clean documents automatically cleared: 3

- Clean documents requiring manual review: 6

- Tampered documents with suspicious findings: 12

- Tampered documents referred for manual review without a suspicious finding: 1

- Tampered documents incorrectly cleared: 0

- Measured full pipeline sweep time: 203.16 seconds

## Verification coverage

Each document now exposes `risk_level`, `coverage` (engine evidence coverage), `verification_coverage` (relevant critical-check resolution), and `manual_review_required/reasons` separately.

## Test status

- Backend suite: 189 passed, 0 failed; 2 deprecation warnings.
- `git diff --check`: clean.
- No commit or push was made.
