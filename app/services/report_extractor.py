"""Clinical lab/parameter extraction from uploaded PDF, CSV, XLSX, and image reports."""
import re
from pathlib import Path
import pandas as pd

LAB_PATTERNS = {
    "egfr": r"(?:egfr|e-gfr)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
    "creatinine": r"(?:creatinine|scr)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
    "hba1c": r"(?:hba1c|a1c)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
    "blood_glucose": r"(?:glucose|blood\s*glucose|fbs)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
    "alt": r"(?:\balt\b|sgpt)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
    "ast": r"(?:\bast\b|sgot)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
    "systolic": r"(?:systolic|sbp)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
    "diastolic": r"(?:diastolic|dbp)\s*[:=\-]?\s*(\d+(?:\.\d+)?)",
}


def _extract_from_text(text: str) -> dict:
    found = {}
    low = (text or "").lower()
    for key, pat in LAB_PATTERNS.items():
        m = re.search(pat, low)
        if m:
            try:
                found[key] = float(m.group(1))
            except ValueError:
                pass
    bp = re.search(r"bp\s*[:=\-]?\s*(\d{2,3})\s*/\s*(\d{2,3})", low)
    if bp:
        found.setdefault("systolic", float(bp.group(1)))
        found.setdefault("diastolic", float(bp.group(2)))
    return found


def extract_report_values(file_path: str) -> dict:
    """Extract candidate laboratory values without fabricating missing measurements."""
    p = Path(file_path)
    ext = p.suffix.lower()
    result = {"values": {}, "raw_text_preview": "", "extraction_method": "none", "requires_verification": True}

    try:
        if ext == ".csv":
            df = pd.read_csv(p)
            result["extraction_method"] = "csv_table"
            if not df.empty:
                row = df.iloc[0].to_dict()
                for k in LAB_PATTERNS:
                    if k in row and pd.notna(row[k]):
                        result["values"][k] = float(row[k])
                result["raw_text_preview"] = df.head(5).to_string()
        elif ext in (".xlsx", ".xls"):
            df = pd.read_excel(p)
            result["extraction_method"] = "excel_table"
            if not df.empty:
                row = df.iloc[0].to_dict()
                for k in LAB_PATTERNS:
                    if k in row and pd.notna(row[k]):
                        result["values"][k] = float(row[k])
                result["raw_text_preview"] = df.head(5).to_string()
        elif ext == ".pdf":
            text = ""
            try:
                from pypdf import PdfReader
                reader = PdfReader(str(p))
                text = "\n".join(page.extract_text() or "" for page in reader.pages[:5])
                result["extraction_method"] = "pypdf_text"
            except Exception:
                text = p.read_bytes().decode("latin-1", errors="ignore")[:4000]
                result["extraction_method"] = "pdf_raw_text"
            result["values"] = _extract_from_text(text)
            result["raw_text_preview"] = text[:600]
        elif ext in (".jpg", ".jpeg", ".png"):
            try:
                import pytesseract
                from PIL import Image
                text = pytesseract.image_to_string(Image.open(p))
                result["extraction_method"] = "tesseract_ocr"
                result["values"] = _extract_from_text(text)
                result["raw_text_preview"] = text[:600]
            except Exception:
                result["extraction_method"] = "ocr_unavailable_manual_entry"
                result["raw_text_preview"] = "OCR engine unavailable; please enter/verify values manually."
    except Exception as exc:
        result["extraction_method"] = f"error:{exc}"

    return result
