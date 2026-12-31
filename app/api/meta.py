from flask import Blueprint, current_app
from app.models import Dataset, TrainedModel, Cohort, Recommendation
from app.utils.responses import ok

bp = Blueprint("meta", __name__, url_prefix="/api")


@bp.get("/health")
def health():
    return ok({
        "status": "healthy",
        "demo_mode": current_app.config.get("ENABLE_DEMO_MODE", False),
        "cohorts": Cohort.query.count(),
        "datasets": Dataset.query.count(),
        "models": TrainedModel.query.count(),
        "recommendations": Recommendation.query.count(),
    })
