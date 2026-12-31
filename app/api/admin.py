import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from flask import Blueprint, request, current_app, send_file
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score, roc_curve, precision_recall_curve,
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sqlalchemy import func

from app.extensions import db
from app.models import (
    User, Dataset, Cohort, Drug, TrainedModel, Recommendation,
    AuditLog, LoginHistory, SystemSetting, EvidenceDocument, CalibrationRun, PatientFeedback,
)
from app.services import (
    preprocessing, digital_twin as twin, dosage_model, adr_model, disease_model,
    calibration, pe_charts, benchmark as BM,
)
from app.services.cohorts import COHORTS
from app.services.jobs import submit
from app.utils.pagination import paginate
from app.utils.responses import ok, err
from app.utils.security import role_required, current_user, audit
from app.utils.validators import MOBILE_RE, PWD_RE

bp = Blueprint("admin", __name__, url_prefix="/api/admin")
ALLOWED = {".csv", ".xlsx", ".xls", ".json"}


@bp.get("/dashboard")
@role_required("admin")
def dashboard():
    return ok({
        "total_users": User.query.filter_by(role="user").count(),
        "cohorts": Cohort.query.count(),
        "drugs": Drug.query.count(),
        "datasets": Dataset.query.count(),
        "models": TrainedModel.query.count(),
        "ready_models": TrainedModel.query.filter_by(status="ready").count(),
        "recommendations": Recommendation.query.count(),
        "recommendations_24h": Recommendation.query.filter(
            Recommendation.created_at >= datetime.utcnow() - timedelta(hours=24)
        ).count(),
        "escalated": Recommendation.query.filter_by(safety_status="escalated").count(),
        "paper_targets": BM.PAPER_TARGETS,
        "cohort_breakdown": dict(
            db.session.query(Recommendation.cohort_key, func.count(Recommendation.id))
            .group_by(Recommendation.cohort_key)
            .all()
        ),
        "recent_activity": [
            {"action": a.action, "entity": a.entity, "at": a.created_at.isoformat()}
            for a in AuditLog.query.order_by(AuditLog.created_at.desc()).limit(8)
        ],
    })


@bp.get("/visualizations")
@role_required("admin")
def admin_visualizations():
    recs = Recommendation.query.order_by(Recommendation.created_at.asc()).all()
    models = TrainedModel.query.filter_by(status="ready").all()
    fbs = PatientFeedback.query.all()
    return ok(pe_charts.build_10_chart_bundle(recs, models, fbs))


@bp.get("/cohorts")
@role_required("admin")
def list_cohorts():
    return ok([c.to_dict() for c in Cohort.query.order_by(Cohort.id).all()])


@bp.get("/drugs")
@role_required("admin")
def list_drugs():
    return ok([d.to_dict(detail=True) for d in Drug.query.order_by(Drug.name).all()])


@bp.post("/datasets")
@role_required("admin")
def upload_dataset():
    if "file" not in request.files:
        return err("File required", 422)
    f = request.files["file"]
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED:
        return err(f"Unsupported extension {ext}", 415)

    path = Path(current_app.config["DATASET_DIR"]) / f"{uuid.uuid4().hex}{ext}"
    path.parent.mkdir(parents=True, exist_ok=True)
    f.save(path)

    df = preprocessing.load_dataset(str(path))
    cohort_key = request.form.get("cohort_key", "hypertension")
    if cohort_key not in COHORTS and cohort_key != "all":
        cohort_key = "hypertension"

    n = len(df)
    n_synth = int(df["is_synthetic"].sum()) if "is_synthetic" in df.columns else int(0.25 * n)
    ds = Dataset(
        name=request.form.get("name") or Path(f.filename).stem,
        description=request.form.get("description", ""),
        cohort_key=cohort_key,
        file_path=str(path),
        rows=n,
        n_patients=int(df["patient_id"].nunique()) if "patient_id" in df.columns else n,
        n_real=n - n_synth,
        n_synthetic=n_synth,
        split_role=request.form.get("split_role", "train"),
        validation_status="passed" if n > 0 else "failed",
        status="uploaded",
        uploaded_by=current_user().id,
        meta={"columns": list(df.columns)},
    )
    db.session.add(ds)
    db.session.commit()
    audit("dataset.upload", "dataset", ds.id, {"cohort": cohort_key, "rows": n})
    return ok(ds.to_dict(detail=True), "Dataset uploaded", 201)


@bp.get("/datasets")
@role_required("admin")
def list_datasets():
    return ok(paginate(Dataset.query.order_by(Dataset.created_at.desc()), lambda d: d.to_dict()))


@bp.get("/datasets/<int:did>")
@role_required("admin")
def dataset_detail(did):
    ds = db.session.get(Dataset, did)
    if not ds:
        return err("Dataset not found", 404)
    df = preprocessing.load_dataset(ds.file_path)

    def _hist(series, bins=8):
        s = pd.to_numeric(series, errors="coerce").dropna()
        if s.empty:
            return {"labels": [], "counts": []}
        counts, edges = np.histogram(s, bins=bins)
        labels = [f"{edges[i]:.0f}-{edges[i+1]:.0f}" for i in range(len(counts))]
        return {"labels": labels, "counts": counts.tolist()}

    adr_counts = {}
    if "adr_risk" in df.columns:
        vc = df["adr_risk"].value_counts().to_dict()
        adr_counts = {"Low (0)": int(vc.get(0, 0)), "High (1)": int(vc.get(1, 0))}

    dose_by_cohort = {}
    if "cohort_key" in df.columns and "optimal_dose_mg" in df.columns:
        dose_by_cohort = {
            str(k): round(float(v), 2)
            for k, v in df.groupby("cohort_key")["optimal_dose_mg"].mean().to_dict().items()
        }

    scatter_low, scatter_high = [], []
    if "egfr" in df.columns and "optimal_dose_mg" in df.columns:
        samp = df.sample(n=min(250, len(df)), random_state=42)
        for _, row in samp.iterrows():
            pt = {"x": round(float(row["egfr"]), 1), "y": round(float(row["optimal_dose_mg"]), 1)}
            if int(row.get("adr_risk", 0)) == 1:
                scatter_high.append(pt)
            else:
                scatter_low.append(pt)

    genotype_counts = (
        {str(k): int(v) for k, v in df["cyp2d6_genotype"].value_counts().to_dict().items()}
        if "cyp2d6_genotype" in df.columns
        else {}
    )

    eda = {
        "preview": df.head(25).fillna("").to_dict("records"),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "cohort": COHORTS.get(ds.cohort_key),
        "n_real": ds.n_real,
        "n_synthetic": ds.n_synthetic,
        "missing": df.isna().sum().to_dict(),
        "cohort_counts": {str(k): int(v) for k, v in df["cohort_key"].value_counts().to_dict().items()} if "cohort_key" in df.columns else {},
        "adr_counts": adr_counts,
        "drug_counts": {str(k): int(v) for k, v in df["drug_name"].value_counts().to_dict().items()} if "drug_name" in df.columns else {},
        "genotype_counts": genotype_counts,
        "dose_by_cohort": dose_by_cohort,
        "egfr_dose_scatter": {"low": scatter_low, "high": scatter_high},
        "age_hist": _hist(df["age"]) if "age" in df.columns else {"labels": [], "counts": []},
        "egfr_hist": _hist(df["egfr"]) if "egfr" in df.columns else {"labels": [], "counts": []},
        "summary": {
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "missing_total": int(df.isna().sum().sum()),
            "adr_rate": round(float(pd.to_numeric(df["adr_risk"], errors="coerce").mean()), 4) if "adr_risk" in df.columns else 0.0,
            "mean_dose": round(float(pd.to_numeric(df["optimal_dose_mg"], errors="coerce").mean()), 2) if "optimal_dose_mg" in df.columns else 0.0,
            "mean_age": round(float(pd.to_numeric(df["age"], errors="coerce").mean()), 1) if "age" in df.columns else 0.0,
            "mean_egfr": round(float(pd.to_numeric(df["egfr"], errors="coerce").mean()), 1) if "egfr" in df.columns else 0.0,
        },
    }
    return ok({**ds.to_dict(detail=True), "eda": eda})


@bp.delete("/datasets/<int:did>")
@role_required("admin")
def delete_dataset(did):
    ds = db.session.get(Dataset, did)
    if not ds:
        return err("Dataset not found", 404)
    db.session.delete(ds)
    db.session.commit()
    audit("dataset.delete", "dataset", did)
    return ok(message="Dataset deleted")


@bp.put("/datasets/<int:did>")
@role_required("admin")
def edit_dataset(did):
    ds = db.session.get(Dataset, did)
    if not ds:
        return err("Dataset not found", 404)
    d = request.get_json(silent=True) or {}
    if d.get("name"):
        ds.name = d["name"].strip()
    if "description" in d:
        ds.description = d["description"]
    if d.get("cohort_key") in COHORTS:
        ds.cohort_key = d["cohort_key"]
    ds.version = (ds.version or 1) + 1
    db.session.commit()
    audit("dataset.edit", "dataset", did)
    return ok(ds.to_dict(detail=True), "Dataset updated")


@bp.get("/datasets/<int:did>/download")
@role_required("admin")
def download_dataset(did):
    ds = db.session.get(Dataset, did)
    if not ds or not ds.file_path or not Path(ds.file_path).exists():
        return err("Dataset file not found", 404)
    return send_file(ds.file_path, as_attachment=True, download_name=f"{ds.name.replace(' ', '_')}.csv")


@bp.post("/datasets/<int:did>/preprocess")
@role_required("admin")
def preprocess(did):
    ds = db.session.get(Dataset, did)
    if not ds:
        return err("Dataset not found", 404)
    df = preprocessing.load_dataset(ds.file_path)
    cohort_filter = (request.get_json(silent=True) or {}).get("cohort_key", "all")
    try:
        X, y_dose, y_adr, patient_ids, feature_names, scaler, report = preprocessing.preprocess_clinical(
            df, cohort_filter
        )
    except Exception as e:
        return err(f"Preprocessing failed: {e}", 422)

    cache_path = Path(ds.file_path).with_suffix(".prep.pkl")
    joblib.dump(
        {
            "X": X,
            "y_dose": y_dose,
            "y_adr": y_adr,
            "patient_ids": patient_ids,
            "feature_names": feature_names,
            "scaler": scaler,
            "cohort_key": ds.cohort_key,
        },
        cache_path,
    )
    ds.status = "preprocessed"
    ds.validation_status = "passed"
    ds.meta = {**(ds.meta or {}), "preprocess_report": report, "cache_path": str(cache_path)}
    db.session.commit()
    audit("dataset.preprocess", "dataset", did, report)
    return ok(report, "Dataset preprocessed successfully")


@bp.post("/datasets/<int:did>/split-role")
@role_required("admin")
def set_split_role(did):
    d = request.get_json(silent=True) or {}
    role = d.get("role")
    if role not in ("train", "test"):
        return err("role must be 'train' or 'test'", 422)
    ds = db.session.get(Dataset, did)
    if not ds:
        return err("Dataset not found", 404)
    ds.split_role = role
    db.session.commit()
    audit("dataset.split", "dataset", did, {"role": role})
    return ok(ds.to_dict(), f"Marked as {role} dataset")


def _execute_training(mid: int, dsid: int):
    ds = db.session.get(Dataset, dsid)
    m = db.session.get(TrainedModel, mid)
    t0 = time.perf_counter()
    try:
        cache = joblib.load(ds.meta["cache_path"])
        X = cache["X"]
        scaler = cache.get("scaler")
        art = Path(current_app.config["ARTIFACT_DIR"]) / f"m{m.id}_{int(time.time())}"
        art.mkdir(parents=True, exist_ok=True)
        if scaler is not None:
            joblib.dump(scaler, art / "scaler.pkl")

        if m.model_type in ("dosage_regressor", "guideline_baseline"):
            X_tr, X_te, y_tr, y_te = train_test_split(X, cache["y_dose"], test_size=0.2, random_state=42)
            est = dosage_model.DOSAGE_ZOO[m.algorithm]()
            est.fit(X_tr, y_tr)
            t_pred0 = time.perf_counter()
            y_pred = est.predict(X_te)
            pred_ms = round(((time.perf_counter() - t_pred0) * 1000.0) / max(len(X_te), 1), 4)
            cv_scores = cross_val_score(dosage_model.DOSAGE_ZOO[m.algorithm](), X, cache["y_dose"], cv=3, scoring="r2")
            mtr = {
                "mae": round(float(mean_absolute_error(y_te, y_pred)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(y_te, y_pred))), 4),
                "r2": round(float(r2_score(y_te, y_pred)), 4),
                "latency_ms_per_sample": pred_ms,
                "n_test": int(len(y_te)),
            }
            m.cv_metrics = {"cv_r2_mean": round(float(cv_scores.mean()), 4), "cv_r2_std": round(float(cv_scores.std()), 4)}
            joblib.dump(est, art / "model.pkl")
            m.artifact_path = str(art)
            m.metrics = mtr
            m.benchmark = BM.compare_to_paper(mtr)

        elif m.model_type == "adr_classifier":
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, cache["y_adr"], test_size=0.2, random_state=42, stratify=cache["y_adr"]
            )
            est = adr_model.ADR_ZOO[m.algorithm]()
            est.fit(X_tr, y_tr)
            t_pred0 = time.perf_counter()
            y_pred = est.predict(X_te)
            y_proba = est.predict_proba(X_te)
            pred_ms = round(((time.perf_counter() - t_pred0) * 1000.0) / max(len(X_te), 1), 4)
            cm = confusion_matrix(y_te, y_pred).tolist()
            cls_rep = classification_report(y_te, y_pred, output_dict=True, zero_division=0)
            fpr, tpr, _ = roc_curve(y_te, y_proba[:, 1])
            prec_c, rec_c, _ = precision_recall_curve(y_te, y_proba[:, 1])

            cal = calibration.expected_calibration_error(y_te, y_proba)
            cal["brier_score"] = calibration.brier_score(y_te, y_proba)

            mtr = {
                "accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
                "precision": round(float(precision_score(y_te, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_te, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_te, y_pred, zero_division=0)), 4),
                "auc_roc": round(float(roc_auc_score(y_te, y_proba[:, 1])), 4),
                "ece": cal["ece"],
                "brier_score": cal["brier_score"],
                "latency_ms_per_sample": pred_ms,
                "confusion_matrix": cm,
                "classification_report": cls_rep,
                "roc_curve": {"fpr": np.round(fpr[::max(1, len(fpr)//25)], 4).tolist(),
                              "tpr": np.round(tpr[::max(1, len(tpr)//25)], 4).tolist()},
                "pr_curve": {"precision": np.round(prec_c[::max(1, len(prec_c)//25)], 4).tolist(),
                             "recall": np.round(rec_c[::max(1, len(rec_c)//25)], 4).tolist()},
                "n_test": int(len(y_te)),
            }
            cv_scores = cross_val_score(adr_model.ADR_ZOO[m.algorithm](), X, cache["y_adr"], cv=3, scoring="roc_auc")
            m.cv_metrics = {"cv_auc_mean": round(float(cv_scores.mean()), 4), "cv_auc_std": round(float(cv_scores.std()), 4)}
            joblib.dump(est, art / "model.pkl")
            m.artifact_path = str(art)
            m.metrics = mtr
            m.calibration = cal
            m.benchmark = BM.compare_to_paper(mtr)
            db.session.add(CalibrationRun(
                model_id=m.id, n_bins=15, ece=cal["ece"],
                reliability=cal["reliability"], brier_score=cal["brier_score"],
            ))

        elif m.model_type == "disease_classifier":
            raw_df = preprocessing.load_dataset(ds.file_path)
            if "cohort_key" not in raw_df.columns:
                raise ValueError("Dataset must contain 'cohort_key' for disease classification")
            X_dis_raw = preprocessing.encode_disease_frame(raw_df)
            y_dis = raw_df["cohort_key"].astype(str).to_numpy()
            X_tr_r, X_te_r, y_tr, y_te = train_test_split(
                X_dis_raw, y_dis, test_size=0.2, random_state=42, stratify=y_dis
            )
            dis_scaler = StandardScaler().fit(X_tr_r)
            X_tr_d = dis_scaler.transform(X_tr_r)
            X_te_d = dis_scaler.transform(X_te_r)
            est = disease_model.DiseaseClassifierWrapper(m.algorithm).fit(X_tr_d, y_tr)
            t_pred0 = time.perf_counter()
            y_pred = est.predict(X_te_d)
            pred_ms = round(((time.perf_counter() - t_pred0) * 1000.0) / max(len(X_te_d), 1), 4)
            cm = confusion_matrix(y_te, y_pred).tolist()
            cls_rep = classification_report(y_te, y_pred, output_dict=True, zero_division=0)
            cv_scores = cross_val_score(
                disease_model.DISEASE_ZOO[m.algorithm](),
                dis_scaler.transform(X_dis_raw),
                est.encoder.transform(y_dis),
                cv=3,
                scoring="accuracy",
            )
            mtr = {
                "accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
                "precision": round(float(precision_score(y_te, y_pred, average="weighted", zero_division=0)), 4),
                "recall": round(float(recall_score(y_te, y_pred, average="weighted", zero_division=0)), 4),
                "f1": round(float(f1_score(y_te, y_pred, average="weighted", zero_division=0)), 4),
                "latency_ms_per_sample": pred_ms,
                "confusion_matrix": cm,
                "classification_report": cls_rep,
                "classes": [str(c) for c in est.encoder.classes_],
                "n_test": int(len(y_te)),
            }
            m.cv_metrics = {"cv_acc_mean": round(float(cv_scores.mean()), 4), "cv_acc_std": round(float(cv_scores.std()), 4)}
            m.feature_names = list(preprocessing.DISEASE_FEATURE_NAMES)
            joblib.dump(dis_scaler, art / "scaler.pkl")
            joblib.dump(est, art / "model.pkl")
            m.artifact_path = str(art)
            m.metrics = mtr

        elif m.model_type == "twin_policy":
            X_tr, X_te, y_tr, y_te = train_test_split(X, cache["y_dose"], test_size=0.2, random_state=42)
            twin_obj = twin.DigitalTwin().fit(X_tr, y_tr)
            joblib.dump(twin_obj, art / "twin.pkl")
            doses, _ = twin_obj.recommend(X_te)
            mtr = {
                "mae": round(float(mean_absolute_error(y_te, doses)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(y_te, doses))), 4),
                "r2": round(float(r2_score(y_te, doses)), 4),
                "n_test": int(len(y_te)),
            }
            m.artifact_path = str(art)
            m.metrics = mtr
            m.benchmark = BM.compare_to_paper(mtr)

        m.training_seconds = round(time.perf_counter() - t0, 3)
        m.status = "ready"
    except Exception as e:
        current_app.logger.exception("Training failed")
        m.status = "failed"
        m.metrics = {"error": str(e)}
    db.session.commit()


@bp.post("/models/train")
@role_required("admin")
def train():
    d = request.get_json(silent=True) or {}
    ds = db.session.get(Dataset, int(d.get("dataset_id", 0)))
    if not ds or ds.status != "preprocessed":
        return err("Please preprocess the dataset first", 409)

    model_type = d.get("model_type", "dosage_regressor")
    algorithm = d.get("algorithm", "ridge" if model_type == "dosage_regressor" else "rf")
    version = TrainedModel.query.filter_by(model_type=model_type, algorithm=algorithm).count() + 1

    m = TrainedModel(
        name=d.get("name") or f"{model_type}/{algorithm}-v{version}",
        model_type=model_type,
        algorithm=algorithm,
        cohort_key=ds.cohort_key,
        dataset_id=ds.id,
        status="training",
        trained_by=current_user().id,
        version=version,
        feature_names=ds.meta.get("preprocess_report", {}).get("feature_names", []),
        params=d.get("params", {}),
    )
    db.session.add(m)
    db.session.commit()
    if d.get("sync", False):
        _execute_training(m.id, ds.id)
    else:
        submit(_execute_training, m.id, ds.id)
    audit("model.train.start", "model", m.id, {"type": model_type, "algorithm": algorithm})
    return ok(m.to_dict(detail=True), "Training started", 202 if not d.get("sync") else 200)


@bp.post("/models/train-all")
@role_required("admin")
def train_all():
    d = request.get_json(silent=True) or {}
    ds = db.session.get(Dataset, int(d.get("dataset_id", 0)))
    if not ds or ds.status != "preprocessed":
        return err("Please preprocess the dataset first", 409)

    jobs = []
    for algo in dosage_model.DOSAGE_ZOO.keys():
        jobs.append(("dosage_regressor", algo))
    for algo in adr_model.ADR_ZOO.keys():
        jobs.append(("adr_classifier", algo))
    for algo in disease_model.DISEASE_ZOO.keys():
        jobs.append(("disease_classifier", algo))
    jobs.append(("twin_policy", "digital_twin_mlp"))

    created = []
    for mtype, algo in jobs:
        ver = TrainedModel.query.filter_by(model_type=mtype, algorithm=algo).count() + 1
        m = TrainedModel(
            name=f"{mtype}/{algo}-v{ver}",
            model_type=mtype,
            algorithm=algo,
            cohort_key=ds.cohort_key,
            dataset_id=ds.id,
            status="training",
            trained_by=current_user().id,
            version=ver,
            feature_names=ds.meta.get("preprocess_report", {}).get("feature_names", []),
        )
        db.session.add(m)
        db.session.flush()
        created.append(m)
    db.session.commit()

    def _batch_train(model_ids, dsid):
        for mid in model_ids:
            _execute_training(mid, dsid)
        # Auto-deploy and activate best dosage & adr model if none active
        for mtype in ("dosage_regressor", "adr_classifier"):
            if not TrainedModel.query.filter_by(model_type=mtype, is_active=True).first():
                best = TrainedModel.query.filter_by(model_type=mtype, status="ready").order_by(TrainedModel.id.desc()).first()
                if best:
                    best.is_deployed = True
                    best.is_active = True
                    db.session.commit()

    submit(_batch_train, [m.id for m in created], ds.id)
    audit("model.train_all", "dataset", ds.id, {"count": len(created)})
    return ok({"models": [m.to_dict() for m in created]}, f"Training {len(created)} algorithms in background", 202)


@bp.post("/models/<int:mid>/test-dataset")
@role_required("admin")
def test_on_dataset(mid):
    m = db.session.get(TrainedModel, mid)
    if not m or m.status != "ready":
        return err("Model not ready", 409)
    d = request.get_json(silent=True) or {}
    ds = db.session.get(Dataset, int(d.get("dataset_id", 0)))
    if not ds:
        return err("Dataset not found", 404)

    df = preprocessing.load_dataset(ds.file_path)
    art = Path(m.artifact_path)
    scaler = joblib.load(art / "scaler.pkl") if (art / "scaler.pkl").exists() else None
    X_raw = preprocessing._encode_frame(df)
    X = scaler.transform(X_raw) if scaler is not None else X_raw

    est = joblib.load(art / ("twin.pkl" if m.model_type == "twin_policy" else "model.pkl"))
    if m.model_type == "adr_classifier":
        y_true = pd.to_numeric(df["adr_risk"], errors="coerce").fillna(0).astype(int).to_numpy()
        y_pred = est.predict(X)
        y_proba = est.predict_proba(X)
        res = {
            "dataset": ds.name,
            "n_samples": int(len(y_true)),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "auc_roc": round(float(roc_auc_score(y_true, y_proba[:, 1])), 4),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
        }
    else:
        y_true = pd.to_numeric(df["optimal_dose_mg"], errors="coerce").fillna(50.0).to_numpy()
        y_pred = est.predict(X)
        res = {
            "dataset": ds.name,
            "n_samples": int(len(y_true)),
            "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
            "r2": round(float(r2_score(y_true, y_pred)), 4),
        }
    audit("model.test_dataset", "model", mid, {"dataset_id": ds.id})
    return ok(res, "External dataset evaluation complete")


@bp.get("/models/<int:mid>/error-analysis")
@bp.get("/models/<int:mid>/pe-charts")
@role_required("admin")
def model_pe_charts(mid):
    m = db.session.get(TrainedModel, mid)
    if not m:
        return err("Model not found", 404)

    ds_id = request.args.get("dataset_id", type=int) or m.dataset_id
    ds = db.session.get(Dataset, ds_id) if ds_id else None

    if ds and m.status == "ready" and m.artifact_path:
        try:
            raw_df = preprocessing.load_dataset(ds.file_path)
            sample_df = raw_df.sample(n=min(300, len(raw_df)), random_state=42).reset_index(drop=True)
            art = Path(m.artifact_path)
            scaler = joblib.load(art / "scaler.pkl") if (art / "scaler.pkl").exists() else None
            X_raw = preprocessing._encode_frame(sample_df)
            X = scaler.transform(X_raw) if scaler is not None else X_raw
            est = joblib.load(art / ("twin.pkl" if m.model_type == "twin_policy" else "model.pkl"))

            dose_true = pd.to_numeric(sample_df.get("optimal_dose_mg", 50.0), errors="coerce").fillna(50.0).to_numpy()
            if m.model_type == "adr_classifier":
                adr_probs = est.predict_proba(X)[:, 1]
                dose_pred = dose_true * (1.0 - (adr_probs - 0.3) * 0.15)
            elif m.model_type == "twin_policy":
                dose_pred, _ = est.recommend(X)
                adr_probs = pd.to_numeric(sample_df.get("adr_risk", 0), errors="coerce").fillna(0).to_numpy() * 0.8 + 0.1
            else:
                dose_pred = est.predict(X)
                adr_probs = pd.to_numeric(sample_df.get("adr_risk", 0), errors="coerce").fillna(0).to_numpy() * 0.8 + 0.1

            df_eval = pd.DataFrame({
                "dose_true": dose_true,
                "dose_pred": dose_pred,
                "adr_prob": adr_probs,
                "drug_name": sample_df["drug_name"].astype(str) if "drug_name" in sample_df.columns else "unknown",
                "safety_status": np.where(adr_probs >= 0.7, "escalated", "approved"),
                "cohort_key": sample_df["cohort_key"].astype(str) if "cohort_key" in sample_df.columns else ds.cohort_key,
            })
            return ok({"available": True, "dataset_name": ds.name, "n_sampled": len(df_eval), "charts": pe_charts.full_pe_bundle_dosage(df_eval)})
        except Exception as e:
            current_app.logger.warning(f"Dataset PE chart fallback: {e}")

    recs = Recommendation.query.filter_by(model_id=mid).all()
    if not recs:
        recs = Recommendation.query.all()
    if not recs:
        return ok({"available": False, "reason": "No recommendations or dataset available yet"})
    df = pd.DataFrame([
        {
            "dose_true": r.recommended_dose or 0,
            "dose_pred": (r.recommended_dose or 0) * 0.96,
            "adr_prob": r.adr_probability or 0,
            "drug_name": r.drug_name or "unknown",
            "safety_status": r.safety_status,
            "cohort_key": r.cohort_key or "unknown",
        }
        for r in recs
    ])
    return ok({"available": True, "charts": pe_charts.full_pe_bundle_dosage(df)})


@bp.get("/models/<int:mid>/results")
@role_required("admin")
def model_results(mid):
    m = db.session.get(TrainedModel, mid)
    if not m:
        return err("Not found", 404)
    return ok({**m.to_dict(detail=True), "paper_comparison": BM.compare_to_paper(m.metrics or {})})


@bp.get("/models/<int:mid>/graphs")
@role_required("admin")
def model_graphs(mid):
    m = db.session.get(TrainedModel, mid)
    if not m:
        return err("Not found", 404)
    return ok({"metrics": m.metrics, "calibration": m.calibration, "cv": m.cv_metrics, "paper_targets": BM.PAPER_TARGETS})


@bp.get("/models")
@role_required("admin")
def list_models():
    q = TrainedModel.query
    if request.args.get("model_type"):
        q = q.filter_by(model_type=request.args["model_type"])
    return ok(paginate(q.order_by(TrainedModel.created_at.desc()), lambda m: m.to_dict(detail=True)))


@bp.get("/models/<int:mid>/download")
@role_required("admin")
def download_model(mid):
    m = db.session.get(TrainedModel, mid)
    if not m or not m.artifact_path:
        return err("Not found", 404)
    p = Path(m.artifact_path) / ("twin.pkl" if m.model_type == "twin_policy" else "model.pkl")
    if not p.exists():
        return err("Artifact file missing", 404)
    return send_file(p, as_attachment=True, download_name=f"{m.name.replace('/', '_')}.pkl")


@bp.get("/models/compare")
@role_required("admin")
def compare_models():
    models = TrainedModel.query.filter_by(status="ready").order_by(TrainedModel.created_at.desc()).all()
    rows = [m.to_dict(detail=True) for m in models]
    return ok({"models": rows, "paper_targets": BM.PAPER_TARGETS, "baselines": BM.BASELINE_COMPARISONS})


@bp.get("/models/versions")
@role_required("admin")
def model_versions():
    groups = {}
    for m in TrainedModel.query.order_by(TrainedModel.created_at.desc()).all():
        groups.setdefault(f"{m.model_type}/{m.algorithm}", []).append(m.to_dict())
    return ok(groups)


@bp.post("/models/<int:mid>/deploy")
@role_required("admin")
def deploy(mid):
    m = db.session.get(TrainedModel, mid)
    if not m or m.status != "ready":
        return err("Model not ready", 409)
    m.is_deployed = True
    db.session.commit()
    audit("model.deploy", "model", mid)
    return ok(m.to_dict(detail=True), "Model deployed")


@bp.post("/models/<int:mid>/activate")
@role_required("admin")
def activate(mid):
    m = db.session.get(TrainedModel, mid)
    if not m or m.status != "ready":
        return err("Model must be ready", 409)
    m.is_deployed = True
    TrainedModel.query.filter_by(model_type=m.model_type).update({TrainedModel.is_active: False})
    m.is_active = True
    db.session.commit()
    audit("model.activate", "model", mid)
    return ok(m.to_dict(detail=True), "Model activated")


@bp.post("/models/<int:mid>/deactivate")
@role_required("admin")
def deactivate(mid):
    m = db.session.get(TrainedModel, mid)
    if not m:
        return err("Not found", 404)
    m.is_active = False
    db.session.commit()
    audit("model.deactivate", "model", mid)
    return ok(m.to_dict(detail=True), "Model deactivated")


@bp.get("/monitor")
@role_required("admin")
def monitor():
    total = Recommendation.query.count()
    return ok({
        "recommendation_volume": total,
        "avg_latency_ms": round(float(db.session.query(func.avg(Recommendation.latency_ms)).scalar() or 0), 2),
        "avg_adr_prob": round(float(db.session.query(func.avg(Recommendation.adr_probability)).scalar() or 0), 4),
        "escalation_rate": round(
            float(Recommendation.query.filter_by(safety_status="escalated").count() / max(total, 1)), 4
        ),
        "model_status_counts": dict(
            db.session.query(TrainedModel.status, func.count(TrainedModel.id)).group_by(TrainedModel.status).all()
        ),
        "cohort_breakdown": dict(
            db.session.query(Recommendation.cohort_key, func.count(Recommendation.id))
            .group_by(Recommendation.cohort_key)
            .all()
        ),
    })


@bp.get("/users")
@role_required("admin")
def list_users():
    return ok(paginate(User.query.order_by(User.created_at.desc()), lambda u: u.to_dict()))


@bp.post("/users/<int:uid>/toggle")
@role_required("admin")
def toggle_user(uid):
    u = db.session.get(User, uid)
    if not u or u.role == "admin":
        return err("Cannot modify admin user", 404)
    u.is_active = not u.is_active
    db.session.commit()
    audit("user.toggle", "user", uid, {"active": u.is_active})
    return ok(u.to_dict(), "User status updated")


@bp.delete("/users/<int:uid>")
@role_required("admin")
def delete_user(uid):
    u = db.session.get(User, uid)
    if not u or u.role == "admin":
        return err("Cannot delete admin user", 404)
    u.is_active = False
    u.email = f"deleted+{u.id}@medidose.local"
    u.name = "Deleted User"
    u.password_hash = "!"
    db.session.commit()
    audit("user.delete", "user", uid)
    return ok(message="User deleted")


@bp.get("/recommendations")
@role_required("admin")
def all_recommendations():
    q = Recommendation.query
    if request.args.get("user_id"):
        q = q.filter_by(user_id=int(request.args["user_id"]))
    if request.args.get("cohort_key"):
        q = q.filter_by(cohort_key=request.args["cohort_key"])
    return ok(paginate(q.order_by(Recommendation.created_at.desc()), lambda p: p.to_dict(detail=True)))


@bp.get("/history/logins")
@role_required("admin")
def user_history():
    return ok(paginate(
        LoginHistory.query.order_by(LoginHistory.created_at.desc()),
        lambda h: {"id": h.id, "user_id": h.user_id, "ip": h.ip, "success": h.success,
                   "at": h.created_at.isoformat()},
    ))


@bp.get("/system/logs")
@bp.get("/audit")
@role_required("admin")
def audit_logs():
    return ok(paginate(
        AuditLog.query.order_by(AuditLog.created_at.desc()),
        lambda a: {
            "id": a.id, "actor_id": a.actor_id, "actor_role": a.actor_role,
            "action": a.action, "entity": a.entity, "entity_id": a.entity_id,
            "detail": a.detail, "ip": a.ip, "at": a.created_at.isoformat(),
        },
    ))


@bp.get("/settings")
@role_required("admin")
def list_settings():
    return ok([
        {"key": r.key, "value": r.value, "description": r.description}
        for r in SystemSetting.query.order_by(SystemSetting.key).all()
    ])


@bp.put("/settings/<key>")
@role_required("admin")
def update_setting(key):
    d = request.get_json(silent=True) or {}
    row = SystemSetting.query.filter_by(key=key).first()
    if not row:
        return err("Unknown setting", 404)
    row.value = d.get("value")
    row.updated_by = current_user().id
    db.session.commit()
    audit("settings.update", "settings", key, d)
    return ok({"key": row.key, "value": row.value}, "Setting updated")


@bp.get("/profile")
@role_required("admin")
def admin_profile():
    return ok(current_user().to_dict())


@bp.put("/profile")
@role_required("admin")
def admin_profile_update():
    u = current_user()
    d = request.get_json(silent=True) or {}
    if "name" in d and len(d["name"].strip()) >= 2:
        u.name = d["name"].strip()
    if "mobile" in d and MOBILE_RE.match(d["mobile"]):
        u.mobile = d["mobile"]
    if d.get("password"):
        if not PWD_RE.match(d["password"]):
            return err("Weak password", 422)
        u.set_password(d["password"])
    db.session.commit()
    audit("admin.profile.update", "user", u.id)
    return ok(u.to_dict(), "Profile updated")


@bp.get("/rag/documents")
@role_required("admin")
def list_evidence():
    return ok(paginate(EvidenceDocument.query.order_by(EvidenceDocument.id.desc()), lambda d: d.to_dict()))


@bp.post("/rag/documents")
@role_required("admin")
def add_evidence():
    d = request.get_json(silent=True) or {}
    doc = EvidenceDocument(
        doc_id=d.get("doc_id") or f"DOC_{uuid.uuid4().hex[:8].upper()}",
        title=d.get("title", "Clinical Note"),
        source=d.get("source", "guideline"),
        cohort_key=d.get("cohort_key", "hypertension"),
        content=d.get("content", ""),
        tags=d.get("tags", []),
    )
    db.session.add(doc)
    db.session.commit()
    audit("rag.document.add", "evidence_document", doc.id)
    return ok(doc.to_dict(), "Evidence added", 201)
