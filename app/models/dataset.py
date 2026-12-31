from datetime import datetime
from app.extensions import db


class Dataset(db.Model):
    __tablename__ = "datasets"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(160), nullable=False)
    cohort_key = db.Column(db.String(32))
    description = db.Column(db.Text)
    file_path = db.Column(db.String(512))
    rows = db.Column(db.Integer, default=0)
    n_patients = db.Column(db.Integer, default=0)
    n_real = db.Column(db.Integer, default=0)
    n_synthetic = db.Column(db.Integer, default=0)
    split_role = db.Column(db.String(16), default="train")
    validation_status = db.Column(db.String(24), default="pending")
    validation_report = db.Column(db.JSON, default=dict)
    status = db.Column(db.String(24), default="uploaded")
    version = db.Column(db.Integer, default=1)
    parent_id = db.Column(db.Integer, db.ForeignKey("datasets.id"))
    meta = db.Column(db.JSON, default=dict)
    uploaded_by = db.Column(db.Integer, db.ForeignKey("users.id"))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self, detail=False):
        base = {
            "id": self.id,
            "name": self.name,
            "cohort_key": self.cohort_key,
            "description": self.description,
            "rows": self.rows,
            "n_patients": self.n_patients,
            "n_real": self.n_real,
            "n_synthetic": self.n_synthetic,
            "split_role": self.split_role,
            "validation_status": self.validation_status,
            "status": self.status,
            "version": self.version,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
        if detail:
            base["meta"] = self.meta
            base["validation_report"] = self.validation_report
            base["file_path"] = self.file_path
        return base
