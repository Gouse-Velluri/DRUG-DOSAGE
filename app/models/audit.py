from datetime import datetime
from app.extensions import db


class AuditLog(db.Model):
    __tablename__ = "audit_logs"
    id = db.Column(db.Integer, primary_key=True)
    actor_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    actor_role = db.Column(db.String(24))
    action = db.Column(db.String(80), nullable=False, index=True)
    entity = db.Column(db.String(64))
    entity_id = db.Column(db.String(64))
    detail = db.Column(db.JSON, default=dict)
    ip = db.Column(db.String(64))
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
