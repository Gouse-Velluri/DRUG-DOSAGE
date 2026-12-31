from datetime import datetime
from flask import Blueprint, request, current_app, make_response
from flask_jwt_extended import (
    create_access_token, jwt_required, get_jwt, set_access_cookies, unset_jwt_cookies,
)
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired

from app.extensions import db
from app.models import User, RevokedToken, LoginHistory
from app.services.seeder import DEMO_ADMIN_EMAIL, DEMO_USER_EMAIL
from app.utils.responses import ok, err
from app.utils.security import current_user, audit
from app.utils.validators import EMAIL_RE, MOBILE_RE, PWD_RE

bp = Blueprint("auth", __name__, url_prefix="/api/auth")


def _issue_login_response(user: User, message: str = "Login successful"):
    token = create_access_token(identity=str(user.id), additional_claims={"role": user.role})
    db.session.add(LoginHistory(
        user_id=user.id,
        ip=request.remote_addr,
        user_agent=(request.headers.get("User-Agent") or "")[:255],
        success=True,
    ))
    db.session.commit()
    resp = make_response(ok({"access_token": token, "user": user.to_dict()}, message))
    set_access_cookies(resp, token)
    return resp


@bp.post("/register")
def register():
    d = request.get_json(silent=True) or {}
    name = (d.get("name") or "").strip()
    email = (d.get("email") or "").strip().lower()
    mobile = (d.get("mobile") or "0000000000").strip()
    password = d.get("password") or ""

    if len(name) < 2:
        return err("Name must be at least 2 characters", 422)
    if not EMAIL_RE.match(email):
        return err("Invalid email address", 422)
    if mobile and not MOBILE_RE.match(mobile):
        return err("Invalid mobile number", 422)
    if not PWD_RE.match(password):
        return err("Password must be at least 6 characters with letters and digits", 422)
    if User.query.filter_by(email=email).first():
        return err("Email already registered", 409)

    u = User(name=name, email=email, mobile=mobile, role="user", is_active=True, is_demo=False)
    u.set_password(password)
    db.session.add(u)
    db.session.commit()
    audit("auth.register", "user", u.id, {"email": email})
    return _issue_login_response(u, "Registered successfully")


@bp.post("/login")
def login():
    d = request.get_json(silent=True) or {}
    email = (d.get("email") or "").strip().lower()
    password = d.get("password") or ""
    if not email or not password:
        return err("Email and password are required", 422)

    u = User.query.filter_by(email=email).first()
    if not u or not u.check_password(password):
        if u:
            db.session.add(LoginHistory(user_id=u.id, ip=request.remote_addr, success=False))
            db.session.commit()
        return err("Invalid email or password", 401)
    if not u.is_active:
        return err("Account is deactivated. Contact administrator.", 403)

    audit("auth.login", "user", u.id, {"role": u.role, "is_demo": u.is_demo})
    return _issue_login_response(u, "Login successful")


@bp.post("/demo-login")
def demo_login():
    if not current_app.config.get("ENABLE_DEMO_MODE", False):
        return err("Demo login is disabled in production mode", 403)

    d = request.get_json(silent=True) or {}
    role = (d.get("role") or "").strip().lower()
    if role not in ("admin", "user"):
        return err("role must be 'admin' or 'user'", 422)

    email = DEMO_ADMIN_EMAIL if role == "admin" else DEMO_USER_EMAIL
    u = User.query.filter_by(email=email, is_demo=True).first()
    if not u or not u.is_active:
        return err("Demo account not initialized. Run 'flask seed-demo' first.", 404)

    audit("auth.demo_login", "user", u.id, {"role": u.role})
    return _issue_login_response(u, f"Authenticated as {u.role.title()} Demo Account")


@bp.post("/forgot-password")
def forgot_password():
    d = request.get_json(silent=True) or {}
    email = (d.get("email") or "").strip().lower()
    u = User.query.filter_by(email=email).first()
    if not u:
        return ok({"reset_token": None}, "If that email exists, a reset link has been generated.")
    s = URLSafeTimedSerializer(current_app.config["SECRET_KEY"])
    token = s.dumps({"uid": u.id, "email": u.email}, salt="medidose-reset")
    return ok({"reset_token": token}, "Password reset token generated (no OTP required).")


@bp.post("/reset-password")
def reset_password():
    d = request.get_json(silent=True) or {}
    token = d.get("token") or ""
    new_pwd = d.get("password") or ""
    if not PWD_RE.match(new_pwd):
        return err("Password must be at least 6 characters with letters and digits", 422)

    s = URLSafeTimedSerializer(current_app.config["SECRET_KEY"])
    try:
        payload = s.loads(token, salt="medidose-reset", max_age=1800)
    except (BadSignature, SignatureExpired):
        return err("Invalid or expired reset token", 400)

    u = db.session.get(User, int(payload["uid"]))
    if not u:
        return err("User not found", 404)
    u.set_password(new_pwd)
    db.session.commit()
    audit("auth.password_reset", "user", u.id)
    return ok(message="Password updated successfully")


@bp.post("/logout")
@jwt_required(optional=True)
def logout():
    jwt_data = get_jwt()
    if jwt_data and jwt_data.get("jti"):
        if not RevokedToken.query.filter_by(jti=jwt_data["jti"]).first():
            db.session.add(RevokedToken(jti=jwt_data["jti"]))
            db.session.commit()
    resp = make_response(ok(message="Logged out successfully"))
    unset_jwt_cookies(resp)
    return resp


@bp.get("/me")
@jwt_required()
def me():
    u = current_user()
    if not u:
        return err("Unauthorized", 401)
    return ok(u.to_dict())
