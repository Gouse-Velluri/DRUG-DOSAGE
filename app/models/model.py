from datetime import datetime
from app.extensions import db


class TrainedModel(db.Model):
    __tablename__ = "trained_models"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(160), nullable=False)
    model_type = db.Column(db.String(24), nullable=False)
    algorithm = db.Column(db.String(48), nullable=False)
    cohort_key = db.Column(db.String(32))
    dataset_id = db.Column(db.Integer, db.ForeignKey("datasets.id"))
    artifact_path = db.Column(db.String(512))
    metrics = db.Column(db.JSON, default=dict)
    calibration = db.Column(db.JSON, default=dict)
    cv_metrics = db.Column(db.JSON, default=dict)
    benchmark = db.Column(db.JSON, default=dict)
    feature_names = db.Column(db.JSON, default=list)
    params = db.Column(db.JSON, default=dict)
    status = db.Column(db.String(24), default="training")
    is_deployed = db.Column(db.Boolean, default=False)
    is_active = db.Column(db.Boolean, default=False)
    version = db.Column(db.Integer, default=1)
    training_seconds = db.Column(db.Float)
    trained_by = db.Column(db.Integer, db.ForeignKey("users.id"))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self, detail=False):
        base = {
            "id": self.id,
            "name": self.name,
            "model_type": self.model_type,
            "algorithm": self.algorithm,
            "cohort_key": self.cohort_key,
            "dataset_id": self.dataset_id,
            "status": self.status,
            "is_deployed": self.is_deployed,
            "is_active": self.is_active,
            "version": self.version,
            "training_seconds": self.training_seconds,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
        if detail:
            base.update(
                metrics=self.metrics,
                calibration=self.calibration,
                cv_metrics=self.cv_metrics,
                benchmark=self.benchmark,
                feature_names=self.feature_names,
                params=self.params,
            )
        return base
