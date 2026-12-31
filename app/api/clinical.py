"""APIs for Patient Profile, Digital Twin, Medical Reports, and Patient Feedback."""
from datetime import datetime
from pathlib import Path
import uuid
from flask import Blueprint, request, current_app, send_file
from flask_jwt_extended import jwt_required
from werkzeug.utils import secure_filename

from app.extensions import db
from app.models import (
    PatientProfile, DigitalTwinSnapshot, MedicalReport, PatientFeedback, Recommendation,
)
from app.services import digital_twin as twin_service, report_extractor
from app.services.preprocessing import validate_patient_input
from app.utils.pagination import paginate
from app.utils.responses import ok, err
from app.utils.security import current_user, role_required, audit

bp = Blueprint("clinical", __name__, url_prefix="/api")

ALLOWED_REPORT_EXTS = {".pdf", ".csv", ".xlsx", ".xls", ".jpg", ".jpeg", ".png"}
MAX_REPORT_BYTES = 10 * 1024 * 1024  # 10 MB


def _get_or_create_profile(user_id: int) -> PatientProfile:
    prof = PatientProfile.query.filter_by(user_id=user_id).first()
    if not prof:
        prof = PatientProfile(user_id=user_id)
        db.session.add(prof)
        db.session.flush()
    return prof


def _sync_twin_for_profile(prof: PatientProfile, source: str = "recorded_measurement"):
    snap = twin_service.build_twin_snapshot(
        prof.to_dict(),
        previous_snapshot=prof.twin_snapshot or None,
        source=source,
    )
    prof.twin_snapshot = snap
    prof.twin_updated_at = datetime.utcnow()
    db.session.add(DigitalTwinSnapshot(user_id=prof.user_id, source=source, snapshot_data=snap))
    return snap


# ────── PATIENT PROFILE & DIGITAL TWIN ──────
@bp.get("/user/patient-profile")
@jwt_required()
def get_patient_profile():
    prof = _get_or_create_profile(current_user().id)
    db.session.commit()
    return ok(prof.to_dict())


@bp.put("/user/patient-profile")
@jwt_required()
def update_patient_profile():
    u = current_user()
    d = request.get_json(silent=True) or {}
    norm, errors, _ = validate_patient_input(d, strict=False)
    if errors:
        return err("; ".join(errors), 422)

    prof = _get_or_create_profile(u.id)
    scalar_fields = (
        "age", "sex", "height_cm", "weight_kg", "bmi", "systolic", "diastolic",
        "egfr", "creatinine", "alt", "ast", "hba1c", "blood_glucose",
        "cyp2d6_genotype", "cyp2c19_genotype", "clinical_history",
    )
    for k in scalar_fields:
        if k in norm and norm[k] not in (None, ""):
            setattr(prof, k, norm[k])

    for list_k in ("comorbidities", "current_medications", "allergies", "previous_diseases", "previous_adrs"):
        if list_k in d and isinstance(d[list_k], list):
            setattr(prof, list_k, [str(x).strip() for x in d[list_k] if str(x).strip()])

    snap = _sync_twin_for_profile(prof, source="recorded_measurement")
    db.session.commit()
    return ok({"profile": prof.to_dict(), "twin": snap}, "Patient profile and Digital Twin updated")


@bp.get("/user/digital-twin")
@jwt_required()
def get_digital_twin():
    u = current_user()
    prof = _get_or_create_profile(u.id)
    if not prof.twin_snapshot:
        _sync_twin_for_profile(prof, source="initial_profile")
    db.session.commit()
    timeline = [
        s.to_dict()
        for s in DigitalTwinSnapshot.query.filter_by(user_id=u.id)
        .order_by(DigitalTwinSnapshot.created_at.desc())
        .limit(20)
        .all()
    ]
    return ok({"profile": prof.to_dict(), "current_twin": prof.twin_snapshot, "timeline": timeline})


# ────── MEDICAL REPORT UPLOAD & VERIFICATION ──────
@bp.post("/user/reports")
@jwt_required()
def upload_report():
    u = current_user()
    if "file" not in request.files:
        return err("Report file is required", 422)
    f = request.files["file"]
    orig_name = secure_filename(f.filename or "report")
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_REPORT_EXTS:
        return err(f"Unsupported file type {ext}", 415)

    raw_bytes = f.read()
    if len(raw_bytes) > MAX_REPORT_BYTES:
        return err("File exceeds 10 MB limit", 413)

    rep_dir = Path(current_app.config["BASE_DIR"]) / "ml" / "reports" / str(u.id) if "BASE_DIR" in current_app.config else Path(current_app.config["ARTIFACT_DIR"]).parent / "reports" / str(u.id)
    rep_dir.mkdir(parents=True, exist_ok=True)
    stored_path = rep_dir / f"{uuid.uuid4().hex}{ext}"
    stored_path.write_bytes(raw_bytes)

    extracted = report_extractor.extract_report_values(str(stored_path))
    rep = MedicalReport(
        user_id=u.id,
        original_filename=orig_name,
        stored_path=str(stored_path),
        file_type=ext.lstrip("."),
        report_date=request.form.get("report_date", ""),
        category=request.form.get("category", "lab_report"),
        provider_name=request.form.get("provider_name", ""),
        extracted_values=extracted,
        verified=False,
    )
    db.session.add(rep)
    db.session.commit()
    return ok(rep.to_dict(), "Report uploaded; please verify extracted values before syncing", 201)


@bp.post("/user/reports/<int:rid>/verify")
@jwt_required()
def verify_report(rid):
    u = current_user()
    rep = db.session.get(MedicalReport, rid)
    if not rep or rep.user_id != u.id:
        return err("Report not found", 404)

    d = request.get_json(silent=True) or {}
    confirmed_values = d.get("values") or (rep.extracted_values or {}).get("values") or {}
    rep.extracted_values = {**(rep.extracted_values or {}), "values": confirmed_values, "requires_verification": False}
    rep.verified = True
    rep.verified_at = datetime.utcnow()

    if d.get("sync_to_profile", True) and confirmed_values:
        prof = _get_or_create_profile(u.id)
        for k in ("egfr", "creatinine", "alt", "ast", "hba1c", "blood_glucose", "systolic", "diastolic"):
            if k in confirmed_values and confirmed_values[k] not in (None, ""):
                try:
                    setattr(prof, k, float(confirmed_values[k]))
                except (TypeError, ValueError):
                    pass
        _sync_twin_for_profile(prof, source="verified_report")

    db.session.commit()
    return ok(rep.to_dict(), "Report verified and integrated into patient profile")


@bp.get("/user/reports")
@jwt_required()
def list_reports():
    u = current_user()
    rows = MedicalReport.query.filter_by(user_id=u.id).order_by(MedicalReport.created_at.desc()).all()
    return ok([r.to_dict() for r in rows])


@bp.get("/user/reports/<int:rid>/download")
@jwt_required()
def download_report(rid):
    u = current_user()
    rep = db.session.get(MedicalReport, rid)
    if not rep or (rep.user_id != u.id and u.role != "admin"):
        return err("Report not found", 404)
    if not Path(rep.stored_path).exists():
        return err("File missing on disk", 404)
    return send_file(rep.stored_path, as_attachment=True, download_name=rep.original_filename)


@bp.delete("/user/reports/<int:rid>")
@jwt_required()
def delete_report(rid):
    u = current_user()
    rep = db.session.get(MedicalReport, rid)
    if not rep or rep.user_id != u.id:
        return err("Report not found", 404)
    p = Path(rep.stored_path)
    if p.exists():
        p.unlink(missing_ok=True)
    db.session.delete(rep)
    db.session.commit()
    return ok({"deleted": rid}, "Report deleted")


# ────── PATIENT FEEDBACK & ADMIN REVIEW ──────
@bp.post("/user/feedback")
@jwt_required()
def submit_feedback():
    u = current_user()
    d = request.get_json(silent=True) or {}
    try:
        rating = int(d.get("rating", 0))
    except (TypeError, ValueError):
        rating = 0
    if rating < 1 or rating > 5:
        return err("Rating must be between 1 and 5", 422)

    rec_id = d.get("recommendation_id")
    if rec_id is not None:
        rec = db.session.get(Recommendation, int(rec_id))
        if not rec or rec.user_id != u.id:
            return err("Recommendation not found", 404)

    fb = PatientFeedback(
        user_id=u.id,
        recommendation_id=rec_id,
        rating=rating,
        clarity_rating=int(d.get("clarity_rating", rating)),
        report_incorrect=bool(d.get("report_incorrect", False)),
        comment=(d.get("comment") or "").strip(),
        status="pending",
    )
    db.session.add(fb)
    db.session.commit()
    return ok(fb.to_dict(), "Feedback submitted", 201)


@bp.get("/user/feedback")
@jwt_required()
def list_user_feedback():
    u = current_user()
    rows = PatientFeedback.query.filter_by(user_id=u.id).order_by(PatientFeedback.created_at.desc()).all()
    return ok([r.to_dict() for r in rows])


@bp.get("/admin/feedback")
@role_required("admin")
def admin_list_feedback():
    q = PatientFeedback.query.order_by(PatientFeedback.created_at.desc())
    if request.args.get("user_id", type=int):
        q = q.filter_by(user_id=request.args.get("user_id", type=int))
    if request.args.get("recommendation_id", type=int):
        q = q.filter_by(recommendation_id=request.args.get("recommendation_id", type=int))
    if request.args.get("status"):
        q = q.filter_by(status=request.args["status"])
    return ok(paginate(q, lambda f: f.to_dict()))


@bp.put("/admin/feedback/<int:fid>")
@role_required("admin")
def admin_review_feedback(fid):
    fb = db.session.get(PatientFeedback, fid)
    if not fb:
        return err("Feedback not found", 404)
    d = request.get_json(silent=True) or {}
    if d.get("status") in ("pending", "reviewed", "resolved", "dismissed"):
        fb.status = d["status"]
    if "admin_notes" in d:
        fb.admin_notes = str(d["admin_notes"])
    fb.reviewed_by = current_user().id
    fb.reviewed_at = datetime.utcnow()
    db.session.commit()
    audit("feedback.review", "feedback", fid, {"status": fb.status})
    return ok(fb.to_dict(), "Feedback updated")


@bp.get("/admin/digital-twins")
@role_required("admin")
def admin_digital_twins():
    q = PatientProfile.query.order_by(PatientProfile.updated_at.desc())
    return ok(paginate(q, lambda p: p.to_dict()))
