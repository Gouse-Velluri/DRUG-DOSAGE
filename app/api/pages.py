from functools import wraps
from flask import Blueprint, render_template, redirect, url_for, current_app, abort
from flask_jwt_extended import verify_jwt_in_request
from app.models import Dataset, TrainedModel, Cohort, Recommendation, User
from app.utils.security import current_user

bp = Blueprint("pages", __name__)


def _page_role_required(role: str):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                verify_jwt_in_request(locations=["cookies", "headers"])
                u = current_user()
            except Exception:
                return redirect(url_for("pages.login_page"))
            if not u or not u.is_active:
                return redirect(url_for("pages.login_page"))
            if u.role != role:
                abort(403)
            return fn(*args, **kwargs)
        return wrapper
    return decorator


@bp.get("/")
def landing():
    stats = {
        "cohorts": Cohort.query.count() or 4,
        "datasets": Dataset.query.count(),
        "models": TrainedModel.query.filter_by(status="ready").count(),
        "recommendations": Recommendation.query.count(),
    }
    return render_template("public/landing.html", stats=stats)


@bp.get("/login")
def login_page():
    return render_template(
        "public/login.html",
        demo_enabled=current_app.config.get("ENABLE_DEMO_MODE", False),
    )


@bp.get("/register")
def register_page():
    return render_template("public/register.html")


@bp.get("/forgot-password")
def forgot_password_page():
    return render_template("public/forgot_password.html")


# ────── ADMIN PAGES ──────
@bp.get("/admin")
@_page_role_required("admin")
def admin_dashboard():
    return render_template("admin/dashboard.html", active_page="dashboard")


@bp.get("/admin/datasets/upload")
@_page_role_required("admin")
def admin_datasets_upload():
    return render_template("admin/datasets.html", active_page="upload", mode="upload")


@bp.get("/admin/datasets")
@_page_role_required("admin")
def admin_datasets_view():
    return render_template("admin/datasets.html", active_page="datasets", mode="view")


@bp.get("/admin/datasets/train")
@_page_role_required("admin")
def admin_datasets_train():
    return render_template("admin/datasets.html", active_page="train_ds", mode="train")


@bp.get("/admin/datasets/test")
@_page_role_required("admin")
def admin_datasets_test():
    return render_template("admin/datasets.html", active_page="test_ds", mode="test")


@bp.get("/admin/preprocess")
@_page_role_required("admin")
def admin_preprocess():
    return render_template("admin/preprocess.html", active_page="preprocess")


@bp.get("/admin/cohorts")
@_page_role_required("admin")
def admin_cohorts():
    return render_template("admin/reference.html", active_page="cohorts", section="cohorts")


@bp.get("/admin/drugs")
@_page_role_required("admin")
def admin_drugs():
    return render_template("admin/reference.html", active_page="drugs", section="drugs")


@bp.get("/admin/rag/documents")
@_page_role_required("admin")
def admin_rag():
    return render_template("admin/reference.html", active_page="rag", section="rag")


@bp.get("/admin/train")
@_page_role_required("admin")
def admin_train():
    return render_template("admin/train.html", active_page="train")


@bp.get("/admin/error-analysis")
@_page_role_required("admin")
def admin_error_analysis():
    return render_template("admin/test_dataset.html", active_page="error_analysis")


@bp.get("/admin/results")
@_page_role_required("admin")
def admin_results():
    return render_template("admin/results.html", active_page="results")


@bp.get("/admin/graphs")
@_page_role_required("admin")
def admin_graphs():
    return render_template("admin/graphs.html", active_page="graphs")


@bp.get("/admin/pe-charts")
@_page_role_required("admin")
def admin_pe_charts():
    return render_template("admin/pe_charts.html", active_page="pe_charts")


@bp.get("/admin/models/saved")
@_page_role_required("admin")
def admin_models_saved():
    return render_template("admin/compare.html", active_page="saved_models")


@bp.get("/admin/compare")
@_page_role_required("admin")
def admin_compare():
    return render_template("admin/compare.html", active_page="compare")


@bp.get("/admin/versions")
@_page_role_required("admin")
def admin_versions():
    return render_template("admin/compare.html", active_page="versions")


@bp.get("/admin/calibration")
@_page_role_required("admin")
def admin_calibration():
    return render_template("admin/graphs.html", active_page="calibration")


@bp.get("/admin/monitor")
@_page_role_required("admin")
def admin_monitor():
    return render_template("admin/monitor.html", active_page="monitor")


@bp.get("/admin/users")
@_page_role_required("admin")
def admin_users():
    return render_template("admin/users.html", active_page="users", section="users")


@bp.get("/admin/recommendations")
@_page_role_required("admin")
def admin_recommendations():
    return render_template("admin/users.html", active_page="user_recs", section="recs")


@bp.get("/admin/users/history")
@_page_role_required("admin")
def admin_user_history():
    return render_template("admin/users.html", active_page="user_history", section="history")


@bp.get("/admin/system/logs")
@_page_role_required("admin")
def admin_system_logs():
    return render_template("admin/audit.html", active_page="sys_logs")


@bp.get("/admin/audit")
@_page_role_required("admin")
def admin_audit():
    return render_template("admin/audit.html", active_page="audit")


@bp.get("/admin/settings")
@_page_role_required("admin")
def admin_settings():
    return render_template("admin/settings.html", active_page="settings")


@bp.get("/admin/profile")
@_page_role_required("admin")
def admin_profile():
    return render_template("admin/profile.html", active_page="profile")


# ────── USER PAGES ──────
@bp.get("/dashboard")
@_page_role_required("user")
def user_dashboard():
    return render_template("user/dashboard.html", active_page="dashboard")


@bp.get("/recommend")
@bp.get("/recommend/single")
@_page_role_required("user")
def user_recommend():
    return render_template("user/recommend.html", active_page="recommend", mode="single")


@bp.get("/recommend/bulk")
@bp.get("/recommend/upload")
@_page_role_required("user")
def user_recommend_bulk():
    return render_template("user/recommend.html", active_page="bulk", mode="bulk")


@bp.get("/recommendations")
@bp.get("/history")
@bp.get("/history/detail")
@bp.get("/downloads")
@_page_role_required("user")
def user_history():
    return render_template("user/history.html", active_page="history")


@bp.get("/stats")
@_page_role_required("user")
def user_stats():
    return render_template("user/stats.html", active_page="stats")


@bp.get("/performance")
@bp.get("/performance/metrics")
@bp.get("/performance/cm")
@bp.get("/performance/graphs")
@bp.get("/performance/roc")
@bp.get("/performance/pr")
@_page_role_required("user")
def user_performance():
    return render_template("user/performance.html", active_page="performance")


@bp.get("/performance/pe-charts")
@_page_role_required("user")
def user_pe_charts():
    return render_template("user/pe_charts.html", active_page="pe_charts")


@bp.get("/explain/shap")
@bp.get("/explain/prediction")
@_page_role_required("user")
def user_shap():
    return render_template("user/shap.html", active_page="shap")


@bp.get("/profile")
@bp.get("/settings")
@_page_role_required("user")
def user_profile():
    return render_template("user/profile.html", active_page="profile")
