import pytest
import fitz
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from app.preprocessing.document import process, extract
from app.preprocessing.fields import locate

def test_fields():
    f=extract("GSTIN: 29INVALID123\nInvoice no: TEST-1\nSubtotal: 1000\nCGST: 90\nSGST: 90\nGrand total: \u20b91,180.00\nIFSC: BAD123\nDate: 25/11/2026")
    assert f["gstin"]==["29INVALID123"]
    assert f["ifsc"]==["BAD123"]
    assert f["total"]==["1,180.00"]
    assert f["cgst"]==["90"]
    assert f["dates"]==["25/11/2026"]
    assert extract("CGST: 9%")["cgst"]==[]


def test_extracts_contextual_aliases_without_merging_distinct_totals():
    fields = extract(
        "Invoice Number: INV-42\n"
        "Supplier GSTIN: 29KAVCH1234F1Z4\n"
        "Buyer GSTIN: 27SYNTH5678G1Z6\n"
        "Total Before Tax: INR 1,000.00\n"
        "Net Amount: INR 1,180.00\n"
        "Amount Due: INR 80.00"
    )

    assert fields["invoice_number"] == ["INV-42"]
    assert fields["supplier_gstin"] == ["29KAVCH1234F1Z4"]
    assert fields["buyer_gstin"] == ["27SYNTH5678G1Z6"]
    assert fields["subtotal"] == ["1,000.00"]
    assert fields["total"] == ["1,180.00"]
    assert fields["amount_due"] == ["80.00"]


def test_locate_associates_same_amount_with_the_nearest_column_label():
    pages = [
        {
            "page": 0,
            "method": "ocr",
            "text": "CGST: 900\nSGST: 900",
            "words": [
                {"text": "CGST:", "page": 0, "x": 10, "y": 100, "w": 50, "h": 20, "confidence": 0.9},
                {"text": "900", "page": 0, "x": 80, "y": 100, "w": 40, "h": 20, "confidence": 0.9},
                {"text": "SGST:", "page": 0, "x": 400, "y": 100, "w": 50, "h": 20, "confidence": 0.8},
                {"text": "900", "page": 0, "x": 470, "y": 100, "w": 40, "h": 20, "confidence": 0.8},
            ],
        }
    ]

    locations = locate(pages, {"cgst": ["900"], "sgst": ["900"]})

    assert len(locations["cgst"]) == len(locations["sgst"]) == 1
    assert locations["cgst"][0]["bbox"] == [80, 100, 40, 20]
    assert locations["sgst"][0]["bbox"] == [470, 100, 40, 20]
    assert locations["cgst"][0]["raw_value"] == "900"
    assert locations["cgst"][0]["normalized_value"] == "900"
    assert locations["cgst"][0]["source"] == "ocr"


def test_vertical_label_value_and_split_amount_keep_the_value_bbox():
    from app.preprocessing.fields import extract_pages

    page = {
        "page": 2,
        "method": "ocr",
        "text": "Subtotal:\n1,000\n.00",
        "words": [
            {"text": "Subtotal:", "page": 2, "x": 100, "y": 100, "w": 80, "h": 20, "confidence": 0.9},
            {"text": "1,000", "page": 2, "x": 100, "y": 128, "w": 50, "h": 20, "confidence": 0.9},
            {"text": ".00", "page": 2, "x": 152, "y": 128, "w": 28, "h": 20, "confidence": 0.9},
        ],
    }

    fields = extract_pages([page])
    locations = locate([page], fields)

    assert fields["subtotal"] == ["1,000.00"]
    assert len(locations["subtotal"]) == 1
    assert locations["subtotal"][0]["page"] == 2
    assert locations["subtotal"][0]["bbox"] == [100, 128, 80, 20]
    assert locations["subtotal"][0]["extraction_method"] == "label_vertical"


def test_unqualified_gstin_is_assigned_by_document_section_without_validation_repair():
    from app.preprocessing.fields import extract_pages

    page = {
        "page": 0,
        "method": "native_pdf",
        "text": "Tax Invoice\nInvoice No: TEST-2\nDate: 24/11/2026\nGSTIN: 29BADGSTIN12345\nState: Karnataka (29)\nBilled To: Customer Co\nBuyer GSTIN: 27BADGSTIN67890",
        "words": [
            {"text": token, "page": 0, "x": index * 10, "y": y, "w": 8, "h": 12, "confidence": 1.0}
            for y, line in (
                (10, "Tax Invoice"),
                (30, "Invoice No: TEST-2"),
                (50, "Date: 24/11/2026"),
                (70, "GSTIN: 29BADGSTIN12345"),
                (90, "State: Karnataka (29)"),
                (110, "Billed To: Customer Co"),
                (130, "Buyer GSTIN: 27BADGSTIN67890"),
            )
            for index, token in enumerate(line.split())
        ],
    }

    fields = extract_pages([page])
    locations = locate([page], fields)

    assert fields["supplier_gstin"] == ["29BADGSTIN12345"]
    assert fields["buyer_gstin"] == ["27BADGSTIN67890"]
    assert fields["buyer_name"] == ["Customer Co"]
    assert fields["invoice_date"] == ["24/11/2026"]
    assert fields["supplier_state"] == ["Karnataka"]
    assert fields["supplier_state_code"] == ["29"]
    assert locations["supplier_gstin"][0]["bbox"]
    assert locations["buyer_gstin"][0]["bbox"]
    assert locations["invoice_date"][0]["bbox"]
    assert extract("Bank statement\nDate: 24/11/2026")["invoice_date"] == []


def test_native_multipage_pdf_keeps_fields_on_their_source_pages(tmp_path):
    pdf_path = tmp_path / "multipage-invoice.pdf"
    pdf = fitz.open()
    first = pdf.new_page()
    first.insert_text(
        (50, 60),
        "Supplier GSTIN: 29KAVCH1234F1Z4\nInvoice No: PAGE-0\nSynthetic invoice header",
    )
    second = pdf.new_page()
    second.insert_text(
        (50, 60),
        "Subtotal: INR 1,000.00\nGrand Total: INR 1,180.00\nSynthetic invoice summary",
    )
    pdf.save(pdf_path)
    pdf.close()

    pages, fields, warnings = process(pdf_path)
    locations = locate(pages, fields)

    assert len(pages) == 2
    assert pages[0]["method"] == pages[1]["method"] == "native_pdf"
    assert fields["invoice_number"] == ["PAGE-0"]
    assert fields["subtotal"] == ["1,000.00"]
    assert fields["total"] == ["1,180.00"]
    assert locations["invoice_number"][0]["page"] == 0
    assert locations["subtotal"][0]["page"] == 1
    assert locations["subtotal"][0]["source"] == "native_pdf"
    assert not warnings


def test_geometry_native_pdf_table_reconstruction_and_reordered_columns():
    from app.preprocessing.tables import extract_tables

    page = {
        "page": 0,
        "method": "native_pdf",
        "text": "Amount HSN/SAC Description Qty Rate\n6400.00 8537 Synthetic Server Rack 2 3200.00\n2600.00 8544 Demo Fiber Patch Kit 4 650.00\nSubtotal: 9000.00",
        "words": [
            {"text": "Amount", "page": 0, "x": 400, "y": 100, "w": 60, "h": 20, "confidence": None, "source": "native_pdf"},
            {"text": "HSN/SAC", "page": 0, "x": 300, "y": 100, "w": 70, "h": 20, "confidence": None, "source": "native_pdf"},
            {"text": "Description", "page": 0, "x": 100, "y": 100, "w": 100, "h": 20, "confidence": None, "source": "native_pdf"},
            {"text": "Qty", "page": 0, "x": 220, "y": 100, "w": 30, "h": 20, "confidence": None, "source": "native_pdf"},
            {"text": "Rate", "page": 0, "x": 350, "y": 100, "w": 40, "h": 20, "confidence": None, "source": "native_pdf"},
            {"text": "6400.00", "page": 0, "x": 400, "y": 140, "w": 70, "h": 20, "confidence": None, "source": "native_pdf"},
            {"text": "8537", "page": 0, "x": 300, "y": 140, "w": 45, "h": 20, "confidence": None, "source": "native_pdf"},
            {"text": "Synthetic", "page": 0, "x": 100, "y": 140, "w": 70, "h": 20, "confidence": None, "source": "native_pdf"},
            {"text": "Server", "page": 0, "x": 175, "y": 140, "w": 55, "h": 20, "confidence": None, "source": "native_pdf"},
            {"text": "Rack", "page": 0, "x": 235, "y": 140, "w": 40, "h": 20, "confidence": None, "source": "native_pdf"},
            {"text": "2", "page": 0, "x": 220, "y": 140, "w": 10, "h": 20, "confidence": None, "source": "native_pdf"},
            {"text": "3200.00", "page": 0, "x": 350, "y": 140, "w": 70, "h": 20, "confidence": None, "source": "native_pdf"},
            {"text": "Subtotal:", "page": 0, "x": 100, "y": 200, "w": 80, "h": 20, "confidence": None, "source": "native_pdf"},
            {"text": "9000.00", "page": 0, "x": 400, "y": 200, "w": 70, "h": 20, "confidence": None, "source": "native_pdf"},
        ],
    }

    tables, warnings = extract_tables([page])

    assert len(tables["_line_items"]) == 1
    row = tables["_line_items"][0]
    assert row["description"] == "Synthetic Server Rack"
    assert row["hsn_sac"] == "8537"
    assert row["quantity"] == "2"
    assert row["unit_price"] == "3200.00"
    assert row["amount"] == "6400.00"
    assert row["status"] == "resolved"
    assert tables["_table_extraction"]["table_detected"] is True
    assert not warnings


def test_geometry_table_split_mon_numeric_and_ambiguous_cells():
    from app.preprocessing.tables import extract_tables

    page = {
        "page": 0,
        "method": "ocr",
        "text": "Description Qty Rate Amount\nAmbiguous Item 1O 3,2O0.00 6,400.OO",
        "words": [
            {"text": "Description", "page": 0, "x": 20, "y": 50, "w": 90, "h": 20, "confidence": 0.95},
            {"text": "Qty", "page": 0, "x": 200, "y": 50, "w": 30, "h": 20, "confidence": 0.95},
            {"text": "Rate", "page": 0, "x": 300, "y": 50, "w": 40, "h": 20, "confidence": 0.95},
            {"text": "Amount", "page": 0, "x": 400, "y": 50, "w": 60, "h": 20, "confidence": 0.95},
            {"text": "Ambiguous", "page": 0, "x": 20, "y": 90, "w": 80, "h": 20, "confidence": 0.70},
            {"text": "Item", "page": 0, "x": 105, "y": 90, "w": 40, "h": 20, "confidence": 0.70},
            {"text": "1O", "page": 0, "x": 200, "y": 90, "w": 30, "h": 20, "confidence": 0.60},
            {"text": "3,2O0.00", "page": 0, "x": 300, "y": 90, "w": 80, "h": 20, "confidence": 0.60},
            {"text": "6,400.OO", "page": 0, "x": 400, "y": 90, "w": 80, "h": 20, "confidence": 0.60},
            {"text": "Grand", "page": 0, "x": 20, "y": 130, "w": 50, "h": 20, "confidence": 0.95},
            {"text": "Total", "page": 0, "x": 75, "y": 130, "w": 40, "h": 20, "confidence": 0.95},
        ],
    }

    tables, warnings = extract_tables([page])

    assert len(tables["_line_items"]) == 1
    row = tables["_line_items"][0]
    assert row["description"] == "Ambiguous Item"
    assert row["quantity"] == "1O"
    assert row["unit_price"] == "3,2O0.00"
    assert row["amount"] == "6,400.OO"
    assert row["status"] in {"ambiguous", "partial"}
    assert tables["_table_extraction"]["status"] in {"ambiguous", "partial"}
    assert warnings


def test_invoice_no_reconstructable_table_returns_actionable_warning():
    from app.preprocessing.tables import extract_tables

    page = {
        "page": 0,
        "method": "ocr",
        "text": "Tax Invoice\nInvoice Number: EXT-1\nSubtotal: 15000.00\nGrand Total: 17700.00",
        "words": [
            {"text": "Tax", "page": 0, "x": 10, "y": 10, "w": 30, "h": 20, "confidence": 0.9},
            {"text": "Invoice", "page": 0, "x": 45, "y": 10, "w": 50, "h": 20, "confidence": 0.9},
        ],
    }

    tables, warnings = extract_tables([page])

    assert tables["_table_extraction"]["status"] == "unavailable"
    assert tables["_table_extraction"]["row_count"] == 0
    assert warnings
    assert "table" in warnings[0].lower()


def test_low_confidence_critical_amount_triggers_bounded_targeted_recovery():
    from app.preprocessing.document import _needs_targeted_ocr

    best = {
        "fields": {"sgst": ["900.00"]},
        "lines": [
            [
                {"text": "SGST:", "x": 10, "y": 100, "w": 50, "h": 20, "confidence": 0.58},
                {"text": "900.00", "x": 80, "y": 100, "w": 50, "h": 20, "confidence": 0.55},
            ]
        ],
    }

    assert _needs_targeted_ocr("sgst", best, [{"fields": {"sgst": ["900.00"]}}]) is True


def test_geometry_table_footer_and_duplicate_rows_are_excluded():
    from app.preprocessing.tables import extract_tables

    page = {
        "page": 0,
        "method": "native_pdf",
        "text": "Description HSN/SAC Qty Rate Amount\nProduct A 8537 2 100.00 200.00\nProduct A 8537 2 100.00 200.00\nAmount in words Two hundred only",
        "words": [
            {"text": "Description", "page": 0, "x": 20, "y": 40, "w": 90, "h": 20, "confidence": None},
            {"text": "HSN/SAC", "page": 0, "x": 180, "y": 40, "w": 60, "h": 20, "confidence": None},
            {"text": "Qty", "page": 0, "x": 260, "y": 40, "w": 30, "h": 20, "confidence": None},
            {"text": "Rate", "page": 0, "x": 320, "y": 40, "w": 40, "h": 20, "confidence": None},
            {"text": "Amount", "page": 0, "x": 400, "y": 40, "w": 60, "h": 20, "confidence": None},
        ]
        + [
            {"text": text, "page": 0, "x": x, "y": y, "w": 40, "h": 20, "confidence": None}
            for y in (80, 120)
            for text, x in (("Product",20),("A",70),("8537",180),("2",260),("100.00",320),("200.00",400))
        ]
        + [
            {"text": "Amount", "page": 0, "x": 20, "y": 160, "w": 50, "h": 20, "confidence": None},
            {"text": "in", "page": 0, "x": 75, "y": 160, "w": 20, "h": 20, "confidence": None},
            {"text": "words", "page": 0, "x": 100, "y": 160, "w": 50, "h": 20, "confidence": None},
        ],
    }

    tables, warnings = extract_tables([page])

    assert len(tables["_line_items"]) == 1
    assert tables["_line_items"][0]["amount"] == "200.00"
    assert not warnings


@pytest.mark.parametrize("suffix",[".png",".jpg",".pdf"])
def test_real_ocr(tmp_path,suffix):
    im=Image.new("RGB",(1200,500),"white")
    draw=ImageDraw.Draw(im)
    font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",48)
    draw.text((50,50),"SAMPLE TEST ONLY\nInvoice no: TEST-1\nGrand total: 1180",font=font,fill="black",spacing=20)
    source=tmp_path/("original"+suffix)
    if suffix==".pdf":
        im.save(source,"PDF",resolution=144)
    else:
        im.save(source)
    pages,fields,warnings=process(source)
    assert pages[0]["method"]=="ocr",warnings
    assert fields["total"]==["1180"],pages[0]["text"]
    assert locate(pages,fields)["total"]
    assert all(w["x"]>=0 and w["y"]>=0 for w in pages[0]["words"])
    assert not (tmp_path / "page-0.png").exists()


def _mock_tesseract_data(text, confidence):
    words = []
    for line_index, line in enumerate(text.splitlines(), start=1):
        left = 25
        for token in line.split():
            width = max(20, len(token) * 10)
            words.append(
                {
                    "text": token,
                    "conf": str(confidence),
                    "left": str(left),
                    "top": str(35 + (line_index - 1) * 55),
                    "width": str(width),
                    "height": "24",
                    "block_num": "1",
                    "par_num": "1",
                    "line_num": str(line_index),
                }
            )
            left += width + 15
    return {key: [word[key] for word in words] for key in words[0]} if words else {
        key: [] for key in ("text", "conf", "left", "top", "width", "height", "block_num", "par_num", "line_num")
    }


def test_extract_labeled_amounts_from_columns_and_noisy_subtotal_label():
    fields = extract(
        "Invoice no: TEST-2\n"
        "GST Breakdown (9% CGST + 9% SGST) Suptoual: INR 1,000.00\n"
        "CGST: 9% INR 90.00 | SGST: 9% INR 90.00\n"
        "IGST: INR 0.00\n"
        "Grand total: INR 1,180.00"
    )
    assert fields["subtotal"] == ["1,000.00"]
    assert fields["cgst"] == ["90.00"]
    assert fields["sgst"] == ["90.00"]
    assert fields["igst"] == ["0.00"]
    assert fields["total"] == ["1,180.00"]
    assert extract("Sustotal: INR 15,000.08\nSudtotal: INR 15,060.00")["subtotal"] == [
        "15,000.08",
        "15,060.00",
    ]


def test_ocr_line_builder_keeps_distant_columns_separate_and_extracts_amounts():
    from app.preprocessing.document import _line_text

    words = [
        {"text": "CGST:", "x": 10, "y": 100, "w": 50, "h": 20, "_line_id": (1, 1, 1)},
        {"text": "900.00", "x": 80, "y": 100, "w": 70, "h": 20, "_line_id": (1, 1, 1)},
        {"text": "SGST:", "x": 400, "y": 100, "w": 50, "h": 20, "_line_id": (1, 1, 1)},
        {"text": "900.00", "x": 470, "y": 100, "w": 70, "h": 20, "_line_id": (1, 1, 1)},
    ]
    text = _line_text(words)
    fields = extract(text)

    assert text == "CGST: 900.00\nSGST: 900.00"
    assert fields["cgst"] == ["900.00"]
    assert fields["sgst"] == ["900.00"]


def test_deskew_estimator_corrects_a_tilted_page():
    from app.preprocessing.document import _estimate_deskew_angle

    image = Image.new("L", (1200, 800), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 36)
    for line in range(10):
        draw.text((70, 50 + line * 65), f"SAMPLE INVOICE LINE {line} 12345", font=font, fill="black")
    tilted = image.rotate(3, resample=Image.Resampling.BICUBIC, expand=False, fillcolor="white")

    assert _estimate_deskew_angle(np.asarray(tilted)) == pytest.approx(3, abs=0.5)


def test_multipass_ocr_selects_field_rich_candidate_and_maps_exif_boxes(tmp_path, monkeypatch):
    from app.preprocessing import document

    raw_image = Image.new("RGB", (1200, 700), "white")
    exif = raw_image.getexif()
    exif[274] = 6
    source = tmp_path / "oriented.jpg"
    raw_image.save(source, exif=exif)
    original_bytes = source.read_bytes()
    seen_configs = []
    seen_sizes = []
    candidates = {
        "": ("Invoice no: OCR-1\nGrand total: INR 11800", 82),
        "--psm 6": (
            "Invoice no: OCR-2\n"
            "GSTIN: 29KAVCH1234F1Z4\n"
            "Subtotal: INR 10000\n"
            "CGST: INR 900\n"
            "SGST: INR 900\n"
            "IGST: INR 0\n"
            "Grand total: INR 11800",
            75,
        ),
        "--psm 11": (
            "Invoice no: OCR-2\n"
            "GSTIN: 29KAVCH1234F1Z4\n"
            "Subtotal: INR 10000\n"
            "CGST: INR 900\n"
            "SGST: INR 900\n"
            "IGST: INR 0\n"
            "Grand total: INR 11800",
            75,
        ),
        "--psm 4": (
            "Invoice no: OCR-2\n"
            "GSTIN: 29KAVCH1234F1Z4\n"
            "Subtotal: INR 10000\n"
            "CGST: INR 900\n"
            "SGST: INR 900\n"
            "IGST: INR 0\n"
            "Grand total: INR 11800",
            75,
        ),
        "--psm 7": ("Invoice no: OCR-2", 75),
    }

    def fake_image_to_data(image, output_type, config, timeout):
        seen_configs.append(config)
        seen_sizes.append((image.shape[1], image.shape[0]))
        text, confidence = candidates.get(config, candidates["--psm 6"])
        return _mock_tesseract_data(text, confidence)

    monkeypatch.setattr(document.pytesseract, "image_to_data", fake_image_to_data)
    pages, fields, warnings = process(source)

    assert seen_configs[:4] == ["", "--psm 6", "--psm 11", "--psm 4"]
    assert seen_configs[4:] == ["--psm 7"]
    assert all(width * height <= document.OCR_MAX_PIXELS for width, height in seen_sizes)
    assert fields["invoice_number"] == ["OCR-2"]
    assert fields["cgst"] == ["900"]
    assert (pages[0]["width"], pages[0]["height"]) == (700, 1200)
    assert all(
        word["x"] >= 0
        and word["y"] >= 0
        and word["x"] + word["w"] <= pages[0]["width"]
        and word["y"] + word["h"] <= pages[0]["height"]
        for word in pages[0]["words"]
    )
    assert locate(pages, fields)["invoice_number"][0]["confidence"] == pytest.approx(0.75)
    assert source.read_bytes() == original_bytes
    assert warnings


def test_gstin_alternate_ocr_readings_are_preserved_with_warning(tmp_path, monkeypatch):
    from app.preprocessing import document

    source = tmp_path / "gstin.png"
    Image.new("RGB", (900, 1200), "white").save(source)
    readings = {
        "": ("GSTIN: 29KAVCH1234F124\nInvoice no: TEST-1\nGrand total: INR 11800", 98),
        "--psm 6": ("GSTIN: 29KAVCH1234F1Z4\nInvoice no: TEST-1\nGrand total: INR 11800", 75),
        "--psm 11": ("GSTIN: 29KAVCH1234F124\nInvoice no: TEST-1\nGrand total: INR 11800", 98),
        "--psm 4": ("GSTIN: 29KAVCH1234F1Z4\nInvoice no: TEST-1\nGrand total: INR 11800", 75),
        "--psm 7": ("GSTIN: 29KAVCH1234F1Z4", 75),
    }

    def fake_image_to_data(image, output_type, config, timeout):
        text, confidence = readings.get(config, readings["--psm 6"])
        return _mock_tesseract_data(text, confidence)

    monkeypatch.setattr(document.pytesseract, "image_to_data", fake_image_to_data)
    pages, fields, warnings = process(source)

    assert set(fields["gstin"]) == {"29KAVCH1234F124", "29KAVCH1234F1Z4"}
    assert any("disagree on gstin" in warning for warning in warnings)
    assert {round(item["confidence"], 2) for item in locate(pages, fields)["gstin"]} == {0.75, 0.98}


def test_conflicting_amount_uses_bounded_numeric_region_retries(tmp_path, monkeypatch):
    from app.detectors.consistency.arithmetic import resolve_candidate_field
    from app.preprocessing import document

    source = tmp_path / "conflicting-subtotal.png"
    Image.new("RGB", (900, 1200), "white").save(source)
    seen_configs = []
    full_text = (
        "Invoice no: RETRY-1\n"
        "Subtotal: INR 1000.00\n"
        "Grand total: INR 1180.00"
    )
    readings = {
        "": (
            "Invoice no: RETRY-1\n"
            "Subtotal: INR 1000.08\n"
            "Grand total: INR 1180.00",
            90,
        ),
        "--psm 6": (full_text, 90),
        "--psm 11": (full_text, 90),
        "--psm 4": (full_text, 90),
        "--psm 7": ("Subtotal: INR 1000.08", 92),
        "--psm 8 -c tessedit_char_whitelist=0123456789.,-": ("1000.00", 89),
    }

    def fake_image_to_data(image, output_type, config, timeout):
        seen_configs.append(config)
        text, confidence = readings[config]
        return _mock_tesseract_data(text, confidence)

    monkeypatch.setattr(document.pytesseract, "image_to_data", fake_image_to_data)
    pages, fields, warnings = process(source)
    locations = locate(pages, fields)

    assert seen_configs == [
        "",
        "--psm 6",
        "--psm 11",
        "--psm 4",
        "--psm 7",
        "--psm 8 -c tessedit_char_whitelist=0123456789.,-",
    ]
    assert {"1000.00", "1000.08"} <= set(fields["subtotal"])
    assert any("targeted OCR readings conflict" in warning for warning in warnings)
    value, candidates, status = resolve_candidate_field(
        "subtotal",
        dict(fields, _field_locations=locations),
    )
    assert value is None
    assert set(candidates) >= {"1000.00", "1000.08"}
    assert status == "conflicting"
    assert all(
        item["x"] >= 0 and item["y"] >= 0 and item["w"] > 0 and item["h"] > 0
        for item in locations["subtotal"]
    )


def test_ocr_warns_when_labeled_amount_is_unreadable(tmp_path, monkeypatch):
    from app.preprocessing import document

    source = tmp_path / "incomplete.png"
    Image.new("RGB", (900, 1200), "white").save(source)

    def fake_image_to_data(image, output_type, config, timeout):
        return _mock_tesseract_data("Invoice no: OCR-3\nGrand total: unreadable", 42)

    monkeypatch.setattr(document.pytesseract, "image_to_data", fake_image_to_data)
    pages, fields, warnings = process(source)

    assert pages[0]["method"] == "ocr"
    assert fields["total"] == []
    assert any("confidence is low" in warning for warning in warnings)
    assert any("could not extract values for total" in warning for warning in warnings)


def test_insufficient_native_pdf_text_is_kept_with_ocr_fallback(tmp_path, monkeypatch):
    from app.preprocessing import document

    source = tmp_path / "mixed.pdf"
    pdf = fitz.open()
    first = pdf.new_page()
    first.insert_text((50, 50), "Invoice no: NATIVE-1")
    second = pdf.new_page()
    second.insert_text((50, 50), "Page two")
    pdf.save(source)
    pdf.close()

    calls = []

    def fake_image_to_data(image, output_type, config, timeout):
        calls.append(config)
        return _mock_tesseract_data("Grand total: INR 1180", 88)

    monkeypatch.setattr(document.pytesseract, "image_to_data", fake_image_to_data)
    pages, fields, warnings = process(source)

    assert len(pages) == 2
    assert all(page["method"] == "ocr" for page in pages)
    assert "Invoice no: NATIVE-1" in pages[0]["text"]
    assert fields["invoice_number"] == ["NATIVE-1"]
    assert fields["total"] == ["1180"]
    assert any(word["text"] == "NATIVE-1" and word["confidence"] is None for word in pages[0]["words"])
    assert calls.count("--psm 6") == 2


def test_process_enforces_direct_raster_and_page_limits(tmp_path, monkeypatch):
    from app.preprocessing import document

    image_source = tmp_path / "large.png"
    Image.new("RGB", (20, 20), "white").save(image_source)
    monkeypatch.setattr(document, "MAX_PIXELS", 399)
    with pytest.raises(ValueError, match="20 megapixels"):
        process(image_source)

    pdf_source = tmp_path / "too-many-pages.pdf"
    pdf = fitz.open()
    pdf.new_page()
    pdf.new_page()
    pdf.save(pdf_source)
    pdf.close()
    monkeypatch.setattr(document, "MAX_PIXELS", 20_000_000)
    monkeypatch.setattr(document, "MAX_PAGES", 1)
    with pytest.raises(ValueError, match="allowed range"):
        process(pdf_source)
