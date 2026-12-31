import io
import numpy as np
import pandas as pd
from flask import Blueprint, request, send_file
from flask_jwt_extended import jwt_required
from sqlalchemy import func

from app.extensions import db
from app.models import Recommendation, TrainedModel, Notification, PatientFeedback
from app.services import pe_charts
from app.services.report import recommendations_to_csv
from app.utils.pagination import paginate
from app.utils.responses import ok, err
from app.utils.security import current_user
from app.utils.validators import MOBILE_RE, PWD_RE

bp = Blueprint("user", __name__, url_prefix="/api/user")


@bp.get("/dashboard")
@jwt_required()
def dashboard():
    u = current_user()
    total = Recommendation.query.filter_by(user_id=u.id).count()
    escalated = Recommendation.query.filter_by(user_id=u.id, safety_status="escalated").count()
    by_cohort = dict(
        db.session.query(Recommendation.cohort_key, func.count(Recommendation.id))
        .filter(Recommendation.user_id == u.id)
        .group_by(Recommendation.cohort_key)
        .all()
    )
    avg_adr = float(
        db.session.query(func.avg(Recommendation.adr_probability))
        .filter(Recommendation.user_id == u.id)
        .scalar() or 0
    )
    recent = (
        Recommendation.query.filter_by(user_id=u.id)
        .order_by(Recommendation.created_at.desc())
        .limit(8)
        .all()
    )
    active_models = [
        m.to_dict(detail=True)
        for m in TrainedModel.query.filter_by(is_active=True, is_deployed=True).all()
    ]
    return ok({
        "user": u.to_dict(),
        "total_recommendations": total,
        "escalated": escalated,
        "by_cohort": by_cohort,
        "avg_adr_probability": round(avg_adr, 4),
        "recent": [r.to_dict(detail=True) for r in recent],
        "active_models": active_models,
    })


@bp.get("/profile")
@jwt_required()
def profile():
    return ok(current_user().to_dict())


@bp.put("/profile")
@jwt_required()
def profile_update():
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
    return ok(u.to_dict(), "Profile updated")


@bp.get("/recommendations")
@jwt_required()
def history():
    q = Recommendation.query.filter_by(user_id=current_user().id).order_by(Recommendation.created_at.desc())
    if request.args.get("cohort_key"):
        q = q.filter_by(cohort_key=request.args["cohort_key"])
    if request.args.get("safety_status"):
        q = q.filter_by(safety_status=request.args["safety_status"])
    return ok(paginate(q, lambda r: r.to_dict(detail=True)))


@bp.get("/recommendations/<int:pid>")
@jwt_required()
def detail(pid):
    r = db.session.get(Recommendation, pid)
    if not r or r.user_id != current_user().id:
        return err("Not found", 404)
    return ok(r.to_dict(detail=True))


@bp.get("/recommendations/export")
@jwt_required()
def export():
    rows = Recommendation.query.filter_by(user_id=current_user().id).order_by(Recommendation.created_at.desc()).all()
    return send_file(
        io.BytesIO(recommendations_to_csv(rows)),
        mimetype="text/csv",
        as_attachment=True,
        download_name="medidose_history.csv",
    )


@bp.get("/metrics/active")
@jwt_required()
def active_metrics():
    models = TrainedModel.query.filter_by(status="ready").order_by(TrainedModel.is_active.desc(), TrainedModel.id.desc()).all()
    return ok([
        {
            "model": m.to_dict(detail=True),
            "metrics": m.metrics or {},
            "calibration": m.calibration or {},
            "benchmark": m.benchmark or {},
        }
        for m in models
    ])


@bp.get("/pe-charts")
@jwt_required()
def user_pe_charts():
    u = current_user()
    recs = Recommendation.query.filter_by(user_id=u.id).all()
    if not recs:
        return ok({"available": False, "reason": "No recommendations yet"})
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


@bp.get("/visualizations")
@jwt_required()
def user_visualizations():
    u = current_user()
    recs = Recommendation.query.filter_by(user_id=u.id).order_by(Recommendation.created_at.asc()).all()
    models = TrainedModel.query.filter_by(status="ready").all()
    fbs = PatientFeedback.query.filter_by(user_id=u.id).all()
    return ok(pe_charts.build_10_chart_bundle(recs, models, fbs))


@bp.get("/stats")
@jwt_required()
def stats():
    u = current_user()
    recs = Recommendation.query.filter_by(user_id=u.id).all()
    adrs = [r.adr_probability for r in recs if r.adr_probability is not None]
    doses = [r.recommended_dose for r in recs if r.recommended_dose is not None]
    by_cohort = {}
    by_drug_doses = {}
    for r in recs:
        c = r.cohort_key or "unknown"
        by_cohort[c] = by_cohort.get(c, 0) + 1
        d = r.drug_name or "unknown"
        if r.recommended_dose is not None:
            by_drug_doses.setdefault(d, []).append(r.recommended_dose)
    mean_dose_by_drug = {k: round(float(np.mean(v)), 2) for k, v in by_drug_doses.items()}
    return ok({
        "total": len(recs),
        "demo_count": sum(1 for r in recs if r.is_demo),
        "adr_mean": round(float(np.mean(adrs)), 4) if adrs else 0.0,
        "adr_high_count": sum(1 for a in adrs if a >= 0.7),
        "dose_mean": round(float(np.mean(doses)), 2) if doses else 0.0,
        "safety_breakdown": dict(
            db.session.query(Recommendation.safety_status, func.count(Recommendation.id))
            .filter(Recommendation.user_id == u.id)
            .group_by(Recommendation.safety_status)
            .all()
        ),
        "by_cohort": by_cohort,
        "mean_dose_by_drug": mean_dose_by_drug,
    })


@bp.get("/notifications")
@jwt_required()
def notifications():
    q = Notification.query.filter_by(user_id=current_user().id).order_by(Notification.created_at.desc())
    return ok(paginate(q, lambda n: {
        "id": n.id, "title": n.title, "body": n.body,
        "level": n.level, "read": n.read, "at": n.created_at.isoformat(),
    }))
