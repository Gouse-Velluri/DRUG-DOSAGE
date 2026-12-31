from functools import wraps
from flask import request
from flask_jwt_extended import verify_jwt_in_request, get_jwt_identity
from app.extensions import db
from app.models import User, AuditLog
from app.utils.responses import err


def current_user():
    uid = get_jwt_identity()
    if uid is None:
        return None
    return db.session.get(User, int(uid))


def role_required(role: str):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            verify_jwt_in_request()
            u = current_user()
            if not u or not u.is_active:
                return err("Unauthorized", 401)
            if u.role != role:
                return err("Forbidden: insufficient role permissions", 403)
            return fn(*args, **kwargs)
        return wrapper
    return decorator


def audit(action: str, entity: str = None, entity_id=None, detail=None):
    try:
        u = current_user()
        actor_id = u.id if u else None
        actor_role = u.role if u else "system"
    except Exception:
        actor_id, actor_role = None, "system"

    log = AuditLog(
        actor_id=actor_id,
        actor_role=actor_role,
        action=action,
        entity=entity,
        entity_id=str(entity_id) if entity_id is not None else None,
        detail=detail or {},
        ip=request.remote_addr if request else None,
    )
    db.session.add(log)
    db.session.commit()
