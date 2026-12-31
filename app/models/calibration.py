from datetime import datetime
from app.extensions import db


class CalibrationRun(db.Model):
    __tablename__ = "calibration_runs"
    id = db.Column(db.Integer, primary_key=True)
    model_id = db.Column(db.Integer, db.ForeignKey("trained_models.id"))
    n_bins = db.Column(db.Integer, default=15)
    ece = db.Column(db.Float)
    reliability = db.Column(db.JSON, default=list)
    brier_score = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "model_id": self.model_id,
            "n_bins": self.n_bins,
            "ece": self.ece,
            "brier_score": self.brier_score,
            "reliability": self.reliability,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
