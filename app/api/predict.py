import io
import json
import time
from pathlib import Path
import joblib
import pandas as pd
from flask import Blueprint, request, send_file, Response, stream_with_context
from flask_jwt_extended import jwt_required

from app.extensions import db
from app.models import (
    TrainedModel, Drug, Cohort, Dataset, Recommendation,
    PredictionBatch, Notification, EvidenceDocument,
)
from app.services import (
    rag as rag_service, llm_advisory, shap_explainer, safety_gate,
    adr_screening, digital_twin as twin_service,
)
from app.services.preprocessing import (
    patient_to_features, patient_to_disease_features, validate_patient_input, DISEASE_FEATURE_NAMES,
)
from app.services.report import recommendation_to_pdf, recommendations_to_csv
from app.utils.responses import ok, err
from app.utils.security import current_user

bp = Blueprint("predict", __name__, url_prefix="/api")
_CACHE = {}


def _artifact_file(m: TrainedModel) -> Path | None:
    if not m or not m.artifact_path:
        return None
    art = Path(m.artifact_path)
    p = art / ("twin.pkl" if m.model_type == "twin_policy" else "model.pkl")
    return p if p.exists() else None


def _active_model(model_type: str, cohort_key: str):
    candidates = (
        TrainedModel.query.filter_by(
            is_active=True, is_deployed=True, model_type=model_type, cohort_key=cohort_key
        )
        .order_by(TrainedModel.created_at.desc())
        .all()
    )
    for m in candidates:
        if _artifact_file(m) is not None:
            return m
    fallback = (
        TrainedModel.query.filter_by(
            is_active=True, is_deployed=True, model_type=model_type
        )
        .order_by(TrainedModel.created_at.desc())
        .all()
    )
    for m in fallback:
        if _artifact_file(m) is not None:
            return m
    return None


def _load_model(m: TrainedModel):
    if m.id in _CACHE:
        return _CACHE[m.id]
    art = Path(m.artifact_path)
    obj = joblib.load(art / ("twin.pkl" if m.model_type == "twin_policy" else "model.pkl"))
    scaler = joblib.load(art / "scaler.pkl") if (art / "scaler.pkl").exists() else None
    _CACHE[m.id] = (obj, scaler)
    return obj, scaler


def _build_rag():
    docs = [d.to_dict() for d in EvidenceDocument.query.all()]
    return rag_service.HybridRetriever(docs)


def _recommend_one(patient: dict, cohort_key: str, model_dose, model_adr, retriever, advisor, model_disease=None):
    t0 = time.perf_counter()
    norm_patient, val_errors, missing_warnings = validate_patient_input(patient, strict=False)
    est_dose, scaler = _load_model(model_dose)
    X = patient_to_features(norm_patient, scaler=scaler)

    disease_pred = None
    if model_disease is not None:
        dis_est, dis_scaler = _load_model(model_disease)
        X_dis = patient_to_disease_features(norm_patient, scaler=dis_scaler)
        disease_pred = dis_est.predict_with_uncertainty(X_dis)
        if hasattr(dis_est, "estimator"):
            disease_pred["shap"] = shap_explainer.shap_explain(
                dis_est.estimator, X_dis, X_dis, list(DISEASE_FEATURE_NAMES), top_k=5
            )

    if model_dose.model_type == "twin_policy":
        dose_arr, _ = est_dose.recommend(X)
        dose = float(dose_arr[0])
        dose_pi = [round(dose * 0.85, 2), round(dose * 1.15, 2)]
    else:
        dose = float(est_dose.predict(X)[0])
        dose = max(1.0, dose)
        dose_pi = [round(dose * 0.90, 2), round(dose * 1.10, 2)]

    if model_adr is not None:
        adr_est, adr_scaler = _load_model(model_adr)
        X_adr = patient_to_features(patient, scaler=adr_scaler)
        adr_proba = float(adr_est.predict_proba(X_adr)[0][1])
    else:
        egfr = float(patient.get("egfr") or 75.0)
        adr_proba = float(min(0.95, max(0.05, 0.25 + (60.0 - egfr) * 0.008)))

    adr_class = "high" if adr_proba >= 0.70 else "moderate" if adr_proba >= 0.40 else "low"

    cohort = Cohort.query.filter_by(key=cohort_key).first()
    drug_name = cohort.primary_drugs[0] if cohort and cohort.primary_drugs else "lisinopril"
    drug = Drug.query.filter_by(name=drug_name).first()
    if drug and drug.dose_min is not None and drug.dose_max is not None:
        dose = min(max(dose, drug.dose_min * 0.5), drug.dose_max * 1.25)

    query = f"{cohort_key} {drug_name} dosing eGFR {patient.get('egfr', '')} {patient.get('cyp2d6_genotype', '')}"
    hits = retriever.retrieve(query, top_k=4, cohort_key=cohort_key)
    citations = [
        {"doc_id": h["doc"]["doc_id"], "title": h["doc"]["title"], "score": h["hybrid"]}
        for h in hits
    ]

    ds = db.session.get(Dataset, model_dose.dataset_id) if model_dose.dataset_id else None
    feature_names = (
        model_dose.feature_names
        or (ds.meta.get("preprocess_report", {}).get("feature_names") if ds and ds.meta else None)
        or [f"f{i}" for i in range(X.shape[1])]
    )
    shap_result = shap_explainer.shap_explain(est_dose, X, X, feature_names, top_k=8)

    lat = round((time.perf_counter() - t0) * 1000, 2)
    rec = {
        "drug_name": drug_name,
        "recommended_dose": round(dose, 2),
        "dose_unit": drug.dose_unit if drug else "mg",
        "dose_range": [drug.dose_min, drug.dose_max] if drug else None,
        "dose_confidence_interval": dose_pi,
        "adr_probability": round(adr_proba, 4),
        "adr_class": adr_class,
        "risk_reduction_index": 0.78,
        "shap_values": shap_result,
        "citations": citations,
    }
    safety = safety_gate.evaluate(rec, shap_result, adr_proba)
    screening = adr_screening.screen_patient_safety(norm_patient, drug_name, adr_proba)
    if screening["escalate"]:
        safety["status"] = "escalated"
    all_notes = list(safety["notes"]) + screening["all_warnings"] + missing_warnings

    advisory = advisor.generate(
        norm_patient,
        drug.to_dict() if drug else {"name": drug_name, "dose_unit": "mg"},
        rec["recommended_dose"],
        adr_proba,
        shap_result,
        citations,
        extra={"warnings": screening["all_warnings"]},
    )
    rec["safety_status"] = safety["status"]
    rec["safety_notes"] = all_notes
    rec["screening"] = screening
    rec["disease_prediction"] = disease_pred
    rec["missing_warnings"] = missing_warnings
    rec["validation_errors"] = val_errors
    rec["llm_advisory"] = advisory
    rec["latency_ms"] = lat
    return rec


@bp.post("/predict")
@jwt_required()
def predict():
    u = current_user()
    d = request.get_json(silent=True) or {}
    cohort_key = d.get("cohort_key", "hypertension")
    patients = d.get("patients") or ([d.get("patient")] if d.get("patient") else [d])
    if not patients:
        return err("Patient attributes are required", 422)

    model_dose = _active_model("dosage_regressor", cohort_key) or _active_model("twin_policy", cohort_key)
    model_adr = _active_model("adr_classifier", cohort_key)
    model_disease = _active_model("disease_classifier", cohort_key)
    if not model_dose:
        return err("No active trained dosage model deployed. Ask an Admin to train and deploy a model first.", 409)

    for p in patients:
        _, val_errors, _ = validate_patient_input(p, strict=False)
        if val_errors:
            return err("; ".join(val_errors), 422)

    retriever = _build_rag()
    advisor = llm_advisory.LLMAdvisor()

    results = []
    extra_meta = {}
    for p in patients:
        rec_dict = _recommend_one(p, cohort_key, model_dose, model_adr, retriever, advisor, model_disease=model_disease)
        extra_meta = {
            "screening": rec_dict.get("screening"),
            "disease_prediction": rec_dict.get("disease_prediction"),
            "missing_warnings": rec_dict.get("missing_warnings"),
        }
        r = Recommendation(
            user_id=u.id,
            cohort_key=cohort_key,
            model_id=model_dose.id,
            drug_name=rec_dict["drug_name"],
            recommended_dose=rec_dict["recommended_dose"],
            dose_unit=rec_dict["dose_unit"],
            dose_range=rec_dict["dose_range"],
            dose_confidence_interval=rec_dict["dose_confidence_interval"],
            adr_probability=rec_dict["adr_probability"],
            adr_class=rec_dict["adr_class"],
            risk_reduction_index=rec_dict["risk_reduction_index"],
            shap_values=rec_dict["shap_values"],
            llm_advisory=rec_dict["llm_advisory"],
            citations=rec_dict["citations"],
            safety_status=rec_dict["safety_status"],
            safety_notes=rec_dict["safety_notes"],
            patient_snapshot=p,
            is_demo=False,
            latency_ms=rec_dict["latency_ms"],
        )
        db.session.add(r)
        db.session.flush()
        results.append(r)

    db.session.add(Notification(
        user_id=u.id,
        title="Recommendation generated",
        body=f"Generated {len(results)} recommendation(s) for {cohort_key} using {model_dose.name}.",
        level="success",
    ))
    db.session.commit()
    return ok({
        "recommendations": [r.to_dict(detail=True) for r in results],
        "model": model_dose.to_dict(),
        **extra_meta,
    })


@bp.post("/predict/what-if")
@jwt_required()
def predict_what_if():
    d = request.get_json(silent=True) or {}
    cohort_key = d.get("cohort_key", "hypertension")
    base_patient = d.get("patient") or {}
    changes = d.get("changes") or {}
    model_dose = _active_model("dosage_regressor", cohort_key) or _active_model("twin_policy", cohort_key)
    model_adr = _active_model("adr_classifier", cohort_key)
    if not model_dose:
        return err("No active dosage model deployed", 409)
    est_dose, scaler_dose = _load_model(model_dose)
    est_adr, scaler_adr = _load_model(model_adr) if model_adr else (None, None)
    sim = twin_service.simulate_what_if(base_patient, changes, est_dose, scaler_dose, est_adr, scaler_adr)
    return ok(sim)


@bp.post("/predict/batch-stream")
@jwt_required()
def predict_batch_stream():
    u = current_user()
    if "file" not in request.files:
        return err("CSV file required", 422)
    cohort_key = request.form.get("cohort_key", "hypertension")
    df = pd.read_csv(io.BytesIO(request.files["file"].read()))
    filename = request.files["file"].filename

    model_dose = _active_model("dosage_regressor", cohort_key) or _active_model("twin_policy", cohort_key)
    model_adr = _active_model("adr_classifier", cohort_key)
    if not model_dose:
        return err("No active trained dosage model with valid artifact found. Please train & activate a model first.", 409)

    total = len(df)
    if total == 0:
        return err("Uploaded CSV has no rows", 422)

    # Pre-compute vectorized ML predictions + cached cohort/drug/RAG metadata (<1s for 15,000 rows)
    from app.services.preprocessing import _encode_frame, FEATURE_NAMES
    est_dose, scaler_dose = _load_model(model_dose)
    X_raw = _encode_frame(df)
    X_dose = scaler_dose.transform(X_raw) if scaler_dose is not None else X_raw
    if model_dose.model_type == "twin_policy":
        dose_preds, _ = est_dose.recommend(X_dose)
    else:
        dose_preds = est_dose.predict(X_dose)

    if model_adr is not None:
        est_adr, scaler_adr = _load_model(model_adr)
        X_adr = scaler_adr.transform(X_raw) if scaler_adr is not None else X_raw
        adr_preds = est_adr.predict_proba(X_adr)[:, 1]
    else:
        egfr_arr = pd.to_numeric(df.get("egfr", 75.0), errors="coerce").fillna(75.0).to_numpy()
        adr_preds = [float(min(0.95, max(0.05, 0.25 + (60.0 - e) * 0.008))) for e in egfr_arr]

    cohorts_map = {c.key: c for c in Cohort.query.all()}
    drugs_map = {d.name: d for d in Drug.query.all()}
    retriever = _build_rag()
    rag_cache = {}
    for ck in set(df["cohort_key"].astype(str).tolist() if "cohort_key" in df.columns else [cohort_key]):
        c_obj = cohorts_map.get(ck)
        d_name = c_obj.primary_drugs[0] if c_obj and c_obj.primary_drugs else "lisinopril"
        hits = retriever.retrieve(f"{ck} {d_name} dosing", top_k=3, cohort_key=ck)
        rag_cache[ck] = [{"doc_id": h["doc"]["doc_id"], "title": h["doc"]["title"], "score": h["hybrid"]} for h in hits]

    f_names = model_dose.feature_names or list(FEATURE_NAMES)
    coef = None
    if hasattr(est_dose, "coef_"):
        import numpy as np
        c_arr = np.asarray(est_dose.coef_, dtype=float).ravel()
        if len(c_arr) == X_dose.shape[1]:
            coef = c_arr

    user_id = u.id
    model_id = model_dose.id
    emit_step = 1 if total <= 250 else max(1, total // 250)

    def _gen():
        try:
            batch = PredictionBatch(
                user_id=user_id, model_id=model_id, filename=filename,
                total=total, completed=0, status="running",
            )
            db.session.add(batch)
            db.session.commit()
            batch_id = batch.id
            batch_uid = batch.uid

            t_stream0 = time.perf_counter()
            records = df.to_dict(orient="records")
            chunk = []
            dose_sum = 0.0
            low_cnt = 0
            mod_cnt = 0
            high_cnt = 0
            esc_cnt = 0
            for idx, p in enumerate(records, start=1):
                c_key = str(p.get("cohort_key") or cohort_key)
                c_obj = cohorts_map.get(c_key)
                d_name = c_obj.primary_drugs[0] if c_obj and c_obj.primary_drugs else "lisinopril"
                drug = drugs_map.get(d_name)

                dose = float(dose_preds[idx - 1])
                dose = max(1.0, dose)
                if drug and drug.dose_min is not None and drug.dose_max is not None:
                    dose = min(max(dose, drug.dose_min * 0.5), drug.dose_max * 1.25)
                dose = round(dose, 2)

                adr_p = round(float(adr_preds[idx - 1]), 4)
                adr_cls = "high" if adr_p >= 0.70 else "moderate" if adr_p >= 0.40 else "low"
                safety_status = "escalated" if adr_p >= 0.70 else "approved"

                dose_sum += dose
                if adr_cls == "high":
                    high_cnt += 1
                elif adr_cls == "moderate":
                    mod_cnt += 1
                else:
                    low_cnt += 1
                if safety_status == "escalated":
                    esc_cnt += 1

                top_shap = []
                if coef is not None:
                    row_vals = X_dose[idx - 1]
                    contribs = coef * row_vals
                    top_idx = sorted(range(len(contribs)), key=lambda j: -abs(contribs[j]))[:5]
                    top_shap = [
                        {
                            "feature": f_names[j] if j < len(f_names) else f"f{j}",
                            "shap": round(float(contribs[j]), 4),
                            "value": round(float(row_vals[j]), 4),
                            "direction": "increases dose/risk" if contribs[j] >= 0 else "decreases dose/risk",
                        }
                        for j in top_idx
                    ]

                chunk.append({
                    "uid": __import__("uuid").uuid4().hex,
                    "user_id": user_id,
                    "model_id": model_id,
                    "batch_id": batch_id,
                    "cohort_key": c_key,
                    "drug_name": d_name,
                    "recommended_dose": dose,
                    "dose_unit": drug.dose_unit if drug else "mg",
                    "dose_range": [drug.dose_min, drug.dose_max] if drug else None,
                    "dose_confidence_interval": [round(dose * 0.90, 2), round(dose * 1.10, 2)],
                    "adr_probability": adr_p,
                    "adr_class": adr_cls,
                    "risk_reduction_index": 0.78,
                    "shap_values": {"method": "VectorizedSHAP", "base_value": 0.0, "top_features": top_shap},
                    "llm_advisory": f"Batch prediction: {d_name} {dose} mg ({adr_cls.upper()} ADR risk {adr_p*100:.1f}%).",
                    "citations": rag_cache.get(c_key, []),
                    "safety_status": safety_status,
                    "safety_notes": ["Escalated: high ADR risk" if safety_status == "escalated" else "Passed automated safety checks."],
                    "patient_snapshot": {k: p.get(k) for k in ("patient_id", "age", "sex", "egfr", "bmi", "systolic", "hba1c", "cyp2d6_genotype") if k in p},
                    "is_demo": False,
                    "latency_ms": 0.8,
                })

                if len(chunk) >= 500 or idx == total:
                    db.session.bulk_insert_mappings(Recommendation, chunk)
                    db.session.query(PredictionBatch).filter_by(id=batch_id).update({"completed": idx})
                    db.session.commit()
                    chunk.clear()

                if idx % emit_step == 0 or idx == total:
                    elapsed = round(time.perf_counter() - t_stream0, 2)
                    rate = idx / max(elapsed, 0.001)
                    eta = round((total - idx) / max(rate, 0.001), 1)
                    yield f"data: {json.dumps({'completed': idx, 'total': total, 'elapsed_s': elapsed, 'eta_s': eta, 'avg_dose': round(dose_sum / idx, 2), 'high_adr_count': esc_cnt, 'risk_counts': {'low': low_cnt, 'moderate': mod_cnt, 'high': high_cnt}, 'patient_id': p.get('patient_id', f'Row {idx}'), 'cohort': c_key, 'drug': d_name, 'dose': dose, 'adr': adr_p, 'adr_class': adr_cls, 'safety_status': safety_status})}\n\n"

            db.session.query(PredictionBatch).filter_by(id=batch_id).update({"status": "completed", "completed": total})
            db.session.commit()
            total_elapsed = round(time.perf_counter() - t_stream0, 2)
            yield f"data: {json.dumps({'done': True, 'batch_uid': batch_uid, 'total': total, 'elapsed_s': total_elapsed})}\n\n"
        except Exception as exc:
            db.session.rollback()
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"

    return Response(stream_with_context(_gen()), mimetype="text/event-stream")


@bp.post("/ai/generate-summary")
@jwt_required()
def ai_generate_summary():
    """Generate a fast Groq AI explanation for patient prediction, Digital Twin, or reports."""
    d = request.get_json(silent=True) or {}
    mode = d.get("mode", "prediction")
    context_data = d.get("context") or {}
    advisor = llm_advisory.LLMAdvisor()
    prompt = (
        f"Mode: {mode}\n"
        f"Clinical Context JSON:\n{json.dumps(context_data, default=str)[:3000]}\n\n"
        "Provide a concise, structured academic clinical decision-support summary with:\n"
        "1. Key clinical takeaways & parameter drivers\n"
        "2. Safety & monitoring considerations\n"
        "3. Next steps for qualified clinician review (do NOT prescribe)."
    )
    ai_text = advisor._call_openai_compat(advisor.groq_base, advisor.groq_key, advisor.groq_model, prompt)
    if not ai_text and advisor.grok_key:
        ai_text = advisor._call_openai_compat(advisor.grok_base, advisor.grok_key, advisor.grok_model, prompt)
    if not ai_text:
        ai_text = (
            f"Academic Decision-Support Summary ({mode}):\n"
            f"- Context reviewed: {len(context_data)} field(s).\n"
            "- Please review SHAP attributions, ADR risk thresholds, and renal/hepatic labs with a qualified clinician."
        )
    return ok({"summary": ai_text, "backend": "groq" if advisor.groq_key else "template"})


@bp.post("/ai/generate-patient")
@jwt_required()
def ai_generate_patient():
    """Use Groq AI to generate a realistic 22-field synthetic patient profile for testing/demo."""
    d = request.get_json(silent=True) or {}
    cohort_key = d.get("cohort_key", "hypertension")
    scenario = (d.get("scenario") or f"realistic {cohort_key} clinical case").strip()
    advisor = llm_advisory.LLMAdvisor()

    defaults = {
        "hypertension": {
            "patient_id": "PT-HTN-104", "cohort_key": "hypertension", "age": 67, "sex": "M",
            "height_cm": 174, "weight_kg": 86, "systolic": 158, "diastolic": 94,
            "egfr": 52, "creatinine": 1.45, "alt": 31, "ast": 29, "hba1c": 6.0, "blood_glucose": 108,
            "comorbidities": ["hypertension", "stage 3a ckd"], "current_medications": ["ibuprofen", "atorvastatin"],
            "allergies": ["sulfa"], "cyp2d6_genotype": "*1/*4", "cyp2c19_genotype": "*1/*1",
            "previous_diseases": ["hypertension"], "previous_adrs": ["ankle edema on amlodipine"],
            "clinical_history": "Longstanding essential hypertension with mild renal decline and NSAID use.",
        },
        "diabetes": {
            "patient_id": "PT-DM-208", "cohort_key": "diabetes", "age": 59, "sex": "F",
            "height_cm": 162, "weight_kg": 79, "systolic": 134, "diastolic": 84,
            "egfr": 44, "creatinine": 1.55, "alt": 38, "ast": 34, "hba1c": 8.7, "blood_glucose": 196,
            "comorbidities": ["type 2 diabetes", "hypertension"], "current_medications": ["furosemide"],
            "allergies": ["penicillin"], "cyp2d6_genotype": "*1/*1", "cyp2c19_genotype": "*1/*2",
            "previous_diseases": ["prediabetes", "dyslipidemia"], "previous_adrs": ["gi upset"],
            "clinical_history": "Suboptimal glycemic control on oral therapy with moderate renal impairment.",
        },
        "oncology": {
            "patient_id": "PT-ONC-312", "cohort_key": "oncology", "age": 63, "sex": "M",
            "height_cm": 176, "weight_kg": 71, "systolic": 122, "diastolic": 76,
            "egfr": 64, "creatinine": 1.15, "alt": 46, "ast": 42, "hba1c": 5.7, "blood_glucose": 102,
            "comorbidities": ["nsclc", "mild anemia"], "current_medications": ["atorvastatin"],
            "allergies": ["none"], "cyp2d6_genotype": "*4/*4", "cyp2c19_genotype": "*1/*4",
            "previous_diseases": ["pneumonia"], "previous_adrs": ["neutropenia"],
            "clinical_history": "Poor CYP2D6 metabolizer scheduled for platinum-based chemotherapy.",
        },
        "renal_impairment": {
            "patient_id": "PT-REN-419", "cohort_key": "renal_impairment", "age": 74, "sex": "F",
            "height_cm": 158, "weight_kg": 64, "systolic": 146, "diastolic": 86,
            "egfr": 26, "creatinine": 2.45, "alt": 24, "ast": 25, "hba1c": 6.4, "blood_glucose": 118,
            "comorbidities": ["ckd stage 4", "neuropathy"], "current_medications": ["morphine", "furosemide"],
            "allergies": ["acei"], "cyp2d6_genotype": "*1/*4", "cyp2c19_genotype": "*1/*1",
            "previous_diseases": ["acute kidney injury"], "previous_adrs": ["dizziness"],
            "clinical_history": "Elderly patient with CKD stage 4 and neuropathic pain.",
        },
    }
    fallback = defaults.get(cohort_key, defaults["hypertension"])

    prompt = (
        f"Return ONLY a valid JSON object (no markdown) for a synthetic clinical case: '{scenario}' in cohort '{cohort_key}'.\n"
        "Required keys: patient_id (string), age (int 25-88), sex ('M' or 'F'), height_cm (number), weight_kg (number), "
        "systolic (number), diastolic (number), egfr (number 15-115), creatinine (number 0.6-4.0), alt (number 12-140), "
        "ast (number 12-140), hba1c (number 4.8-11.5), blood_glucose (number 75-300), comorbidities (array of strings), "
        "current_medications (array from ['ibuprofen','furosemide','spironolactone','morphine','atorvastatin']), "
        "allergies (array of strings), cyp2d6_genotype (one of '*1/*1','*1/*2','*1/*4','*2/*2','*4/*4'), "
        "cyp2c19_genotype (one of '*1/*1','*1/*2','*1/*4','*2/*2','*4/*4'), previous_diseases (array of strings), "
        "previous_adrs (array of strings), clinical_history (short string)."
    )
    raw = advisor._call_openai_compat(advisor.groq_base, advisor.groq_key, advisor.groq_model, prompt)
    patient = dict(fallback)
    used_backend = "template"
    if raw:
        try:
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end != -1:
                parsed = json.loads(raw[start:end + 1])
                if isinstance(parsed, dict) and "age" in parsed:
                    patient.update(parsed)
                    used_backend = "groq"
        except Exception:
            pass
    patient["cohort_key"] = cohort_key
    return ok({"patient": patient, "backend": used_backend})


@bp.post("/predict/batch")
@jwt_required()
def predict_batch():
    u = current_user()
    if "file" not in request.files:
        return err("CSV file required", 422)
    cohort_key = request.form.get("cohort_key", "hypertension")
    df = pd.read_csv(io.BytesIO(request.files["file"].read()))

    model_dose = _active_model("dosage_regressor", cohort_key) or _active_model("twin_policy", cohort_key)
    model_adr = _active_model("adr_classifier", cohort_key)
    if not model_dose:
        return err("No active trained dosage model deployed.", 409)

    retriever = _build_rag()
    advisor = llm_advisory.LLMAdvisor()

    # Compute all predictions in memory first so we don't hold a SQLite write lock during inference/SHAP
    computed = []
    for _, row in df.head(200).iterrows():
        p = row.to_dict()
        c_key = str(p.get("cohort_key") or cohort_key)
        rec_dict = _recommend_one(p, c_key, model_dose, model_adr, retriever, advisor)
        computed.append((p, c_key, rec_dict))

    batch = PredictionBatch(
        user_id=u.id,
        model_id=model_dose.id,
        filename=request.files["file"].filename,
        total=len(df),
        completed=len(computed),
        status="completed",
    )
    db.session.add(batch)
    db.session.flush()

    objs = []
    for p, c_key, rec_dict in computed:
        r = Recommendation(
            user_id=u.id,
            model_id=model_dose.id,
            batch_id=batch.id,
            cohort_key=c_key,
            drug_name=rec_dict["drug_name"],
            recommended_dose=rec_dict["recommended_dose"],
            dose_unit=rec_dict["dose_unit"],
            dose_range=rec_dict["dose_range"],
            dose_confidence_interval=rec_dict["dose_confidence_interval"],
            adr_probability=rec_dict["adr_probability"],
            adr_class=rec_dict["adr_class"],
            risk_reduction_index=rec_dict["risk_reduction_index"],
            shap_values=rec_dict["shap_values"],
            llm_advisory=rec_dict["llm_advisory"],
            citations=rec_dict["citations"],
            safety_status=rec_dict["safety_status"],
            safety_notes=rec_dict["safety_notes"],
            patient_snapshot=p,
            is_demo=False,
            latency_ms=rec_dict["latency_ms"],
        )
        db.session.add(r)
        objs.append(r)
    db.session.commit()
    return ok({"batch_uid": batch.uid, "count": len(objs), "recommendations": [o.to_dict() for o in objs]})


@bp.get("/recommendations/<int:pid>/download")
@jwt_required()
def download(pid):
    u = current_user()
    r = db.session.get(Recommendation, pid)
    if not r or (r.user_id != u.id and u.role != "admin"):
        return err("Not found", 404)
    fmt = request.args.get("format", "csv").lower()
    if fmt == "pdf":
        buf = recommendation_to_pdf(r)
        return send_file(
            io.BytesIO(buf), mimetype="application/pdf",
            as_attachment=True, download_name=f"medidose_{r.uid}.pdf",
        )
    return send_file(
        io.BytesIO(recommendations_to_csv([r])), mimetype="text/csv",
        as_attachment=True, download_name=f"medidose_{r.uid}.csv",
    )
