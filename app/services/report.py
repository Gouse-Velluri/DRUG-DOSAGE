"""CSV and PDF clinical report exporters."""
import csv
import io
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def recommendations_to_csv(rows) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "UID", "Cohort", "Drug", "Recommended Dose", "Unit",
        "ADR Probability", "ADR Class", "Safety Status", "Is Demo/Sample", "Created At",
    ])
    for r in rows:
        writer.writerow([
            r.uid, r.cohort_key, r.drug_name, r.recommended_dose, r.dose_unit,
            r.adr_probability, r.adr_class, r.safety_status, r.is_demo,
            r.created_at.isoformat() if r.created_at else "",
        ])
    return buf.getvalue().encode("utf-8")


def recommendation_to_pdf(r) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    y = 750
    c.setFont("Helvetica-Bold", 15)
    c.drawString(50, y, "MediDoseAI — Explainable Dosage Recommendation Report")
    y -= 25
    c.setFont("Helvetica", 10)
    if r.is_demo:
        c.drawString(50, y, "[DEMO / SAMPLE DATA RECORD — NOT A REAL PATIENT OUTCOME]")
        y -= 18
    lines = [
        f"Recommendation UID: {r.uid}",
        f"Clinical Cohort: {r.cohort_key}",
        f"Drug: {r.drug_name}",
        f"Recommended Dose: {r.recommended_dose} {r.dose_unit}",
        f"ADR Probability: {r.adr_probability} ({r.adr_class})",
        f"Safety Status: {r.safety_status}",
        f"Created At: {r.created_at.isoformat() if r.created_at else ''}",
        "",
        "Clinical Advisory:",
    ]
    for line in lines:
        c.drawString(50, y, line)
        y -= 16
    for adv_line in (r.llm_advisory or "").splitlines():
        c.drawString(55, y, adv_line[:95])
        y -= 14
        if y < 60:
            c.showPage()
            y = 750
    c.save()
    return buf.getvalue()
