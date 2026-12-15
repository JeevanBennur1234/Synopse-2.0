"""Isolated subprocess worker for executing a single document analysis job."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys

import cv2

from app.adapters.gst_registry import check_registry
from app.explainability import explain
from app.pipeline.orchestrator import execute
from app.preprocessing.document import process
from app.preprocessing.fields import locate
from app.preprocessing.tables import extract_tables
from app.scoring.risk import evaluate
from app.manual_review import calculate_manual_review


def run_pipeline(job_id: str, source: Path) -> dict:
    """Execute document preprocessing, forensic detectors, scoring, and explanation."""
    # Detector-level parallelism owns the CPU concurrency in this worker.
    cv2.setNumThreads(1)
    pages, fields, warnings = process(source, preview_dir=source.parent)
    for page in pages:
        page["preview_url"] = f"/result/{job_id}/pages/{page['page']}"
    locations = locate(pages, fields)
    evidence_warnings = set()
    for key, items in locations.items():
        for item in items:
            if item.get("status") not in ("ambiguous", "unresolved"):
                continue
            page_number = item.get("page", 0)
            detail = item.get("warning") or "manual verification is required"
            evidence_warnings.add(f"Page {page_number}: {key} extraction is unresolved ({detail}).")
    warnings.extend(sorted(evidence_warnings))
    context = dict(fields, _pages=pages, _field_locations=locations)
    tables, table_warnings = extract_tables(pages)
    context.update(tables)
    warnings.extend(table_warnings)
    for page in pages:
        page.pop("_source_image", None)

    findings, runs, detector_warnings = execute(source, pages, context)
    for page in pages:
        for private_key in ("_paddle_words", "_field_resolution", "_resolved_fields", "_ocr_metadata"):
            page.pop(private_key, None)
    risk, risk_meta = evaluate(runs)
    review = calculate_manual_review(
        pages=pages,
        fields=context,
        findings=findings,
        runs=runs,
        warnings=warnings + detector_warnings,
        risk=risk,
    )

    result: dict = {}
    result.update(**risk)
    result["review_required"] = review["review_required"]
    result["verification_coverage"] = review["verification_coverage"]
    result["manual_review_reasons"] = review["review_reasons"]
    result["check_status_counts"] = {
        status: sum(f.status == status for f in findings)
        for status in ("passed", "suspicious", "inconclusive", "not_applicable", "error")
    }
    all_warnings = warnings + detector_warnings + (
        ["Insufficient conclusive evidence for overall risk."] if risk["risk_score"] is None else []
    ) + [
        f"Manual review required: {reason}"
        for reason in review["review_reasons"]
    ]
    result.update(
        status="completed",
        pages=pages,
        fields=fields,
        line_items=[{k: row[k] for k in (
            "page", "bbox", "description", "hsn_sac", "quantity", "unit_price",
            "unit", "discount", "tax_rate", "amount", "status",
        ) if k in row} for row in tables.get("_line_items", [])],
        table_status=(tables.get("_table_extraction") or {}).get("status"),
        field_locations=locations,
        findings=[f.model_dump() for f in findings],
        engine_runs=runs,
        warnings=all_warnings,
    )

    try:
        result["registry_checks"] = [r.model_dump() for r in check_registry(fields, locations)]
    except Exception:
        logging.exception("Mock registry lookup failed")
        result["warnings"].append("Mock registry lookup unavailable.")

    try:
        result["explanation"] = explain(
            risk,
            findings,
            runs,
            result["warnings"],
            floor_applied=risk_meta["floor_applied"],
            other_checks_clean=risk_meta["other_checks_clean"],
            review_required=review["review_required"],
            manual_review_reasons=review["review_reasons"],
        ).model_dump()
    except Exception:
        logging.exception("Explanation generation failed")
        result["warnings"].append("Explanation unavailable.")

    return result


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 3:
        sys.stderr.write("Usage: python -m app.job_worker <job_id> <source_path> <output_json>\n")
        return 2

    job_id, source_arg, output_arg = args
    source = Path(source_arg)
    output_path = Path(output_arg)
    try:
        payload = run_pipeline(job_id, source)
        output_path.write_text(json.dumps(payload), encoding="utf-8")
        return 0
    except Exception:
        logging.exception("Processing failed for job %s", job_id)
        failure_payload = {"status": "failed", "warnings": ["Document processing failed."]}
        output_path.write_text(json.dumps(failure_payload), encoding="utf-8")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
