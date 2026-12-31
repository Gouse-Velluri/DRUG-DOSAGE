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
    """Seed 30 clearly marked sample/demo recommendations across all 4 cohorts."""
    existing = Recommendation.query.filter_by(user_id=user_id, is_demo=True).count()
    if existing >= 30:
        return

    now = datetime.utcnow()
    cohort_specs = [
        ("hypertension", "lisinopril", [5.0, 40.0], 20.0, "GUIDELINE_HTN_01", "ACC/AHA Hypertension ACEi Renal Dosing"),
        ("diabetes", "metformin", [500.0, 2000.0], 1000.0, "GUIDELINE_DM_01", "ADA Metformin Renal Thresholds"),
        ("oncology", "cisplatin", [40.0, 120.0], 75.0, "PGX_ONC_01", "CPIC Pharmacogenomic Guidance for Oncology"),
        ("renal_impairment", "gabapentin", [100.0, 900.0], 300.0, "GUIDELINE_RI_01", "KDIGO Gabapentin Renal Adjustment"),
    ]
    genotypes = ["*1/*1", "*1/*2", "*1/*4", "*2/*2", "*4/*4"]

    for i in range(existing, 30):
        ck, drug, drange, base_dose, doc_id, doc_title = cohort_specs[i % len(cohort_specs)]
        age = 42 + (i * 3) % 45
        sex = "M" if i % 2 == 0 else "F"
        egfr = round(22.0 + ((i * 11) % 85), 1)
        bmi = round(22.5 + ((i * 1.7) % 12), 1)
        systolic = 118 + (i * 5) % 55
        hba1c = round(5.4 + ((i * 0.4) % 4.5), 1)
        geno = genotypes[i % len(genotypes)]

        scale = max(0.45, min(1.15, egfr / 80.0))
        dose = round(max(drange[0], min(drange[1], base_dose * scale)), 2)
        adr_prob = round(min(0.92, max(0.08, 0.14 + (65.0 - egfr) * 0.011 + (0.12 if geno in ("*1/*4", "*4/*4") else 0.0))), 4)
        adr_class = "high" if adr_prob >= 0.70 else "moderate" if adr_prob >= 0.40 else "low"
        safety_status = "escalated" if (adr_prob >= 0.70 or egfr < 30) else "approved"

        notes = ["DEMO / SAMPLE DATA: Seeded illustrative recommendation, not a real patient outcome."]
        if safety_status == "escalated":
            notes.append(f"Escalated for clinician review (ADR={adr_prob:.2f}, eGFR={egfr}).")

        db.session.add(Recommendation(
            user_id=user_id,
            cohort_key=ck,
            drug_name=drug,
            recommended_dose=dose,
            dose_unit="mg",
            dose_range=drange,
            dose_confidence_interval=[round(dose * 0.88, 2), round(dose * 1.12, 2)],
            adr_probability=adr_prob,
            adr_class=adr_class,
            risk_reduction_index=round(0.72 + (i % 15) * 0.01, 2),
            shap_values={
                "method": "DemoSampleSHAP",
                "base_value": base_dose,
                "top_features": [
                    {"feature": "egfr", "shap": round((egfr - 70.0) * 0.25, 2), "value": round((egfr - 70.0) / 22.0, 2), "direction": "increases dose/risk" if egfr >= 70 else "decreases dose/risk"},
                    {"feature": "age", "shap": round((60 - age) * 0.12, 2), "value": round((age - 55) / 14.0, 2), "direction": "decreases dose/risk" if age > 60 else "increases dose/risk"},
                    {"feature": "systolic", "shap": round((systolic - 130) * 0.15, 2), "value": round((systolic - 130) / 15.0, 2), "direction": "increases dose/risk"},
                ],
            },
            llm_advisory=f"[DEMO RECORD #{i+1}] Illustrative {drug} {dose} mg recommendation for {ck} cohort (eGFR={egfr}, {geno}).",
            citations=[{"doc_id": doc_id, "title": doc_title, "score": 0.89}],
            safety_status=safety_status,
            safety_notes=notes,
            patient_snapshot={
                "patient_id": f"DEMO-{i+1:03d}", "age": age, "sex": sex, "bmi": bmi,
                "egfr": egfr, "systolic": systolic, "hba1c": hba1c, "cyp2d6_genotype": geno,
            },
            is_demo=True,
            latency_ms=round(32.0 + (i % 12) * 2.5, 1),
            created_at=now - timedelta(hours=(30 - i) * 3),
        ))

    if existing == 0:
        db.session.add(Notification(
            user_id=user_id,
            title="Welcome to MediDoseAI Demo",
            body="30 sample/demo recommendations have been pre-loaded so you can explore charts, SHAP, and history immediately.",
            level="info",
        ))
    db.session.commit()


def ensure_baseline_models(admin_id: int):
    """Deactivate stale model rows missing artifacts on disk, and train fast baseline models if none active."""
    import time
    import joblib
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, roc_auc_score
    from app.models import TrainedModel
    from app.services import preprocessing, dosage_model, adr_model

    # 1. Deactivate any model whose artifact file is missing on disk
    for m in TrainedModel.query.filter_by(is_active=True).all():
        art = Path(m.artifact_path) if m.artifact_path else None
        fname = "twin.pkl" if m.model_type == "twin_policy" else "model.pkl"
        if not art or not (art / fname).exists():
            m.is_active = False
            m.is_deployed = False
    db.session.commit()

    has_dose = any(
        m.artifact_path and (Path(m.artifact_path) / "model.pkl").exists()
        for m in TrainedModel.query.filter_by(model_type="dosage_regressor", is_active=True).all()
    )
    has_adr = any(
        m.artifact_path and (Path(m.artifact_path) / "model.pkl").exists()
        for m in TrainedModel.query.filter_by(model_type="adr_classifier", is_active=True).all()
    )
    if has_dose and has_adr:
        return

    ds = Dataset.query.order_by(Dataset.id.asc()).first()
    if not ds or not ds.file_path or not Path(ds.file_path).exists():
        return

    df = preprocessing.load_dataset(ds.file_path).head(3000)
    X, y_dose, y_adr, _, feature_names, scaler, report = preprocessing.preprocess_clinical(df, "all")
    art_root = Path(current_app.config["ARTIFACT_DIR"])
    art_root.mkdir(parents=True, exist_ok=True)

    if not has_dose:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y_dose, test_size=0.2, random_state=42)
        est = dosage_model.DOSAGE_ZOO["ridge"]().fit(X_tr, y_tr)
        y_pred = est.predict(X_te)
        art = art_root / f"baseline_dose_{int(time.time())}"
        art.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, art / "scaler.pkl")
        joblib.dump(est, art / "model.pkl")
        db.session.add(TrainedModel(
            name="dosage_regressor/ridge-baseline", model_type="dosage_regressor", algorithm="ridge",
            cohort_key="hypertension", dataset_id=ds.id, artifact_path=str(art),
            metrics={"mae": round(float(mean_absolute_error(y_te, y_pred)), 4), "r2": round(float(r2_score(y_te, y_pred)), 4)},
            feature_names=feature_names, status="ready", is_deployed=True, is_active=True, trained_by=admin_id,
        ))

    if not has_adr:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y_adr, test_size=0.2, random_state=42, stratify=y_adr)
        est = adr_model.ADR_ZOO["logreg"]().fit(X_tr, y_tr)
        y_pred = est.predict(X_te)
        y_proba = est.predict_proba(X_te)[:, 1]
        art = art_root / f"baseline_adr_{int(time.time())}"
        art.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, art / "scaler.pkl")
        joblib.dump(est, art / "model.pkl")
        db.session.add(TrainedModel(
            name="adr_classifier/logreg-baseline", model_type="adr_classifier", algorithm="logreg",
            cohort_key="hypertension", dataset_id=ds.id, artifact_path=str(art),
            metrics={"accuracy": round(float(accuracy_score(y_te, y_pred)), 4), "auc_roc": round(float(roc_auc_score(y_te, y_proba)), 4)},
            feature_names=feature_names, status="ready", is_deployed=True, is_active=True, trained_by=admin_id,
        ))

    db.session.commit()


def run_full_seed():
    acct = seed_demo_accounts()
    seed_clinical_reference_data()
    seed_generated_datasets(acct["admin_id"])
    seed_demo_user_predictions(acct["user_id"])
    ensure_baseline_models(acct["admin_id"])
    return acct
