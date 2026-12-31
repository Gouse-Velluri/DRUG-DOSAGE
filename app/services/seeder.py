"""
Idempotent development database seeder for MediDoseAI.
Disabled in production by default unless ENABLE_DEMO_MODE=true.
"""
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
from flask import current_app
from app.extensions import db
from app.models import (
    User, Cohort, Drug, Dataset, EvidenceDocument,
    Recommendation, SystemSetting, Notification,
)

DEMO_ADMIN_EMAIL = "admin@academicsuccess.com"
DEMO_ADMIN_PASS = "Admin@12345"
DEMO_USER_EMAIL = "demo@academicsuccess.com"
DEMO_USER_PASS = "Demo@12345"


def seed_demo_accounts() -> dict:
    """Safely create or reset demo Admin and User accounts without creating duplicates."""
    created_or_updated = []

    admin = User.query.filter_by(email=DEMO_ADMIN_EMAIL).first()
    if not admin:
        admin = User(
            name="Admin Demo",
            email=DEMO_ADMIN_EMAIL,
            mobile="9990001111",
            role="admin",
            is_active=True,
            is_demo=True,
        )
        db.session.add(admin)
    admin.role = "admin"
    admin.is_active = True
    admin.is_demo = True
    admin.set_password(DEMO_ADMIN_PASS)
    created_or_updated.append(DEMO_ADMIN_EMAIL)

    user = User.query.filter_by(email=DEMO_USER_EMAIL).first()
    if not user:
        user = User(
            name="Demo Clinician",
            email=DEMO_USER_EMAIL,
            mobile="9990002222",
            role="user",
            is_active=True,
            is_demo=True,
        )
        db.session.add(user)
    user.role = "user"
    user.is_active = True
    user.is_demo = True
    user.set_password(DEMO_USER_PASS)
    created_or_updated.append(DEMO_USER_EMAIL)

    db.session.commit()
    return {"accounts": created_or_updated, "admin_id": admin.id, "user_id": user.id}


def seed_clinical_reference_data():
    cohorts_data = [
        ("hypertension", "Hypertension", 5400, ["lisinopril", "amlodipine", "losartan"]),
        ("diabetes", "Diabetes Mellitus", 5200, ["metformin", "glipizide", "empagliflozin"]),
        ("oncology", "Oncology", 4630, ["cisplatin", "doxorubicin", "tamoxifen"]),
        ("renal_impairment", "Renal Impairment", 4800, ["gabapentin", "lisinopril", "atorvastatin"]),
    ]
    for key, label, n_pat, drugs in cohorts_data:
        if not Cohort.query.filter_by(key=key).first():
            db.session.add(Cohort(key=key, label=label, n_patients=n_pat, primary_drugs=drugs))

    drugs_data = [
        ("lisinopril", "ACE Inhibitor", "C09AA03", ["hypertension", "renal_impairment"], 5.0, 40.0, "mg", "qd", ["CYP2D6"]),
        ("metformin", "Biguanide", "A10BA02", ["diabetes"], 500.0, 2000.0, "mg", "bid", ["CYP2C19"]),
        ("cisplatin", "Platinum Chemotherapy", "L01XA01", ["oncology"], 40.0, 120.0, "mg", "q21d", ["CYP2D6", "CYP2C19"]),
        ("gabapentin", "Anticonvulsant", "N02BF01", ["renal_impairment"], 100.0, 900.0, "mg", "tid", ["CYP2D6"]),
        ("amlodipine", "Calcium Channel Blocker", "C08CA01", ["hypertension"], 2.5, 10.0, "mg", "qd", ["CYP2D6"]),
    ]
    for name, cls, atc, inds, dmin, dmax, unit, freq, genes in drugs_data:
        if not Drug.query.filter_by(name=name).first():
            db.session.add(Drug(
                name=name, drug_class=cls, atc_code=atc, indications=inds,
                dose_min=dmin, dose_max=dmax, dose_unit=unit, frequency=freq, pgx_genes=genes,
            ))

    evidence_data = [
        ("GUIDELINE_HTN_01", "ACC/AHA Hypertension ACEi Renal Dosing", "guideline", "hypertension",
         "Initiate lisinopril at 5-10 mg daily when eGFR < 45 mL/min; titrate slowly up to 40 mg while monitoring serum creatinine and potassium.",
         ["hypertension", "lisinopril", "egfr"]),
        ("GUIDELINE_DM_01", "ADA Metformin Renal Thresholds", "guideline", "diabetes",
         "Metformin is contraindicated if eGFR < 30 mL/min; reduce maximum daily dose to 1000 mg when eGFR is 30-45 mL/min.",
         ["diabetes", "metformin", "renal"]),
        ("PGX_ONC_01", "CPIC Pharmacogenomic Guidance for Oncology", "pharmgkb", "oncology",
         "Patients with CYP2D6 *4/*4 or *1/*4 poor/intermediate metabolizer phenotypes require dose reduction and heightened ADR monitoring.",
         ["oncology", "cyp2d6", "cisplatin"]),
        ("GUIDELINE_RI_01", "KDIGO Gabapentin Renal Adjustment", "guideline", "renal_impairment",
         "Gabapentin clearance is strictly proportional to creatinine clearance; cap at 300 mg/day when eGFR < 30 mL/min.",
         ["renal_impairment", "gabapentin", "egfr"]),
    ]
    for doc_id, title, src, coh, content, tags in evidence_data:
        if not EvidenceDocument.query.filter_by(doc_id=doc_id).first():
            db.session.add(EvidenceDocument(
                doc_id=doc_id, title=title, source=src, cohort_key=coh, content=content, tags=tags,
            ))

    settings_defaults = [
        ("llm_backend", "template", "Advisory generator backend (template|openai)"),
        ("safety_shap_threshold", 0.05, "Minimum max |SHAP| before escalating to clinician review"),
        ("safety_adr_threshold", 0.70, "ADR probability threshold for automatic escalation"),
        ("rag_top_k", 5, "Number of RAG evidence citations retrieved per recommendation"),
        ("ece_n_bins", 15, "Number of calibration bins for ECE calculation"),
    ]
    for k, v, desc in settings_defaults:
        if not SystemSetting.query.filter_by(key=k).first():
            db.session.add(SystemSetting(key=k, value=v, description=desc))

    db.session.commit()


def seed_generated_datasets(admin_id: int):
    gen_dir = Path(current_app.config["GENERATED_DATA_DIR"])
    candidates = [
        ("ADR-20K Primary Multi-Cohort Dataset", "hypertension", "train", gen_dir / "dataset_1" / "adr20k_primary.csv"),
        ("ADR-20K Elderly & Renal-Impaired Cohort", "renal_impairment", "test", gen_dir / "dataset_2" / "adr20k_elderly_renal.csv"),
        ("ADR-20K Pharmacogenomics Extended Dataset", "oncology", "train", gen_dir / "dataset_3" / "adr20k_pgx_extended.csv"),
    ]
    for name, cohort_key, role, fpath in candidates:
        if fpath.exists() and not Dataset.query.filter_by(name=name).first():
            df = pd.read_csv(fpath)
            n = len(df)
            n_synth = int(df["is_synthetic"].sum()) if "is_synthetic" in df.columns else n
            db.session.add(Dataset(
                name=name,
                cohort_key=cohort_key,
                description=f"Pre-generated synthetic clinical dataset ({n} records, {df.shape[1]} features).",
                file_path=str(fpath),
                rows=n,
                n_patients=n,
                n_real=n - n_synth,
                n_synthetic=n_synth,
                split_role=role,
                validation_status="passed",
                status="uploaded",
                uploaded_by=admin_id,
                meta={"columns": list(df.columns), "is_demo_dataset": True},
            ))
    db.session.commit()


def seed_demo_user_predictions(user_id: int):
    """Seed clearly marked sample/demo recommendations so the demo user dashboard is populated."""
    if Recommendation.query.filter_by(user_id=user_id, is_demo=True).count() > 0:
        return

    now = datetime.utcnow()
    samples = [
        {
            "cohort_key": "hypertension",
            "drug_name": "lisinopril",
            "recommended_dose": 15.0,
            "dose_range": [5.0, 40.0],
            "dose_confidence_interval": [12.5, 17.5],
            "adr_probability": 0.18,
            "adr_class": "low",
            "safety_status": "approved",
            "patient_snapshot": {"age": 58, "sex": "M", "egfr": 76, "systolic": 148, "cyp2d6_genotype": "*1/*1"},
            "shap_values": {
                "method": "DemoSampleSHAP",
                "base_value": 12.0,
                "top_features": [
                    {"feature": "systolic", "shap": 3.4, "value": 1.12, "direction": "increases dose/risk"},
                    {"feature": "egfr", "shap": 1.2, "value": 0.15, "direction": "increases dose/risk"},
                    {"feature": "age", "shap": -0.8, "value": 0.30, "direction": "decreases dose/risk"},
                ],
            },
            "notes": ["DEMO / SAMPLE DATA: Seeded illustrative recommendation, not a real patient outcome."],
            "offset_hours": 48,
        },
        {
            "cohort_key": "diabetes",
            "drug_name": "metformin",
            "recommended_dose": 1000.0,
            "dose_range": [500.0, 2000.0],
            "dose_confidence_interval": [850.0, 1150.0],
            "adr_probability": 0.34,
            "adr_class": "low",
            "safety_status": "approved",
            "patient_snapshot": {"age": 62, "sex": "F", "egfr": 54, "hba1c": 8.4, "bmi": 29.5},
            "shap_values": {
                "method": "DemoSampleSHAP",
                "base_value": 1100.0,
                "top_features": [
                    {"feature": "hba1c", "shap": 180.0, "value": 1.45, "direction": "increases dose/risk"},
                    {"feature": "egfr", "shap": -210.0, "value": -0.95, "direction": "decreases dose/risk"},
                    {"feature": "bmi", "shap": 65.0, "value": 0.62, "direction": "increases dose/risk"},
                ],
            },
            "notes": ["DEMO / SAMPLE DATA: Seeded illustrative recommendation, not a real patient outcome."],
            "offset_hours": 24,
        },
        {
            "cohort_key": "renal_impairment",
            "drug_name": "gabapentin",
            "recommended_dose": 250.0,
            "dose_range": [100.0, 900.0],
            "dose_confidence_interval": [200.0, 300.0],
            "adr_probability": 0.74,
            "adr_class": "high",
            "safety_status": "escalated",
            "patient_snapshot": {"age": 77, "sex": "M", "egfr": 24, "creatinine": 2.8, "concomitant_drugs_count": 5},
            "shap_values": {
                "method": "DemoSampleSHAP",
                "base_value": 420.0,
                "top_features": [
                    {"feature": "egfr", "shap": -145.0, "value": -2.10, "direction": "decreases dose/risk"},
                    {"feature": "age", "shap": -45.0, "value": 1.65, "direction": "decreases dose/risk"},
                    {"feature": "concomitant_drugs_count", "shap": 32.0, "value": 1.80, "direction": "increases dose/risk"},
                ],
            },
            "notes": [
                "DEMO / SAMPLE DATA: Seeded illustrative recommendation, not a real patient outcome.",
                "High ADR risk probability (0.74 >= 0.70)",
            ],
            "offset_hours": 6,
        },
    ]

    for s in samples:
        db.session.add(Recommendation(
            user_id=user_id,
            cohort_key=s["cohort_key"],
            drug_name=s["drug_name"],
            recommended_dose=s["recommended_dose"],
            dose_unit="mg",
            dose_range=s["dose_range"],
            dose_confidence_interval=s["dose_confidence_interval"],
            adr_probability=s["adr_probability"],
            adr_class=s["adr_class"],
            risk_reduction_index=0.78,
            shap_values=s["shap_values"],
            llm_advisory=f"[DEMO / SAMPLE RECORD] Illustrative {s['drug_name']} {s['recommended_dose']} mg recommendation for {s['cohort_key']} cohort.",
            citations=[{"doc_id": "GUIDELINE_RI_01", "title": "Clinical Dosing Reference", "score": 0.89}],
            safety_status=s["safety_status"],
            safety_notes=s["notes"],
            patient_snapshot=s["patient_snapshot"],
            is_demo=True,
            latency_ms=42.5,
            created_at=now - timedelta(hours=s["offset_hours"]),
        ))

    db.session.add(Notification(
        user_id=user_id,
        title="Welcome to MediDoseAI Demo",
        body="Sample/demo recommendations have been pre-loaded so you can explore charts, SHAP, and history immediately.",
        level="info",
    ))
    db.session.commit()


def run_full_seed():
    acct = seed_demo_accounts()
    seed_clinical_reference_data()
    seed_generated_datasets(acct["admin_id"])
    seed_demo_user_predictions(acct["user_id"])
    return acct
