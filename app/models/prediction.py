from datetime import datetime
import uuid
from app.extensions import db


class PredictionBatch(db.Model):
    __tablename__ = "prediction_batches"
    id = db.Column(db.Integer, primary_key=True)
    uid = db.Column(db.String(36), default=lambda: uuid.uuid4().hex, unique=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    model_id = db.Column(db.Integer, db.ForeignKey("trained_models.id"))
    filename = db.Column(db.String(255))
    total = db.Column(db.Integer, default=0)
    completed = db.Column(db.Integer, default=0)
    status = db.Column(db.String(24), default="queued")
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Recommendation(db.Model):
    __tablename__ = "recommendations"
    id = db.Column(db.Integer, primary_key=True)
    uid = db.Column(db.String(36), default=lambda: uuid.uuid4().hex, unique=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), index=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("patients.id"))
    model_id = db.Column(db.Integer, db.ForeignKey("trained_models.id"))
    batch_id = db.Column(db.Integer, db.ForeignKey("prediction_batches.id"))
    cohort_key = db.Column(db.String(32))

    drug_id = db.Column(db.Integer, db.ForeignKey("drugs.id"))
    drug_name = db.Column(db.String(120))
    recommended_dose = db.Column(db.Float)
    dose_unit = db.Column(db.String(16), default="mg")
    dose_range = db.Column(db.JSON)
    dose_confidence_interval = db.Column(db.JSON)

    adr_probability = db.Column(db.Float)
    adr_class = db.Column(db.String(16))
    risk_reduction_index = db.Column(db.Float)

    shap_values = db.Column(db.JSON)
    llm_advisory = db.Column(db.Text)
    citations = db.Column(db.JSON, default=list)
    safety_status = db.Column(db.String(24), default="pending")
    safety_notes = db.Column(db.JSON, default=list)
    patient_snapshot = db.Column(db.JSON, default=dict)
    is_demo = db.Column(db.Boolean, default=False)

    latency_ms = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)

    def to_dict(self, detail=False):
        base = {
            "id": self.id,
            "uid": self.uid,
            "user_id": self.user_id,
            "patient_id": self.patient_id,
            "model_id": self.model_id,
            "cohort_key": self.cohort_key,
            "drug_name": self.drug_name,
            "recommended_dose": self.recommended_dose,
            "dose_unit": self.dose_unit,
            "adr_probability": self.adr_probability,
            "adr_class": self.adr_class,
            "risk_reduction_index": self.risk_reduction_index,
            "safety_status": self.safety_status,
            "is_demo": self.is_demo,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
        if detail:
            base.update(
                dose_range=self.dose_range,
                dose_confidence_interval=self.dose_confidence_interval,
                shap_values=self.shap_values,
                llm_advisory=self.llm_advisory,
                citations=self.citations,
                safety_notes=self.safety_notes,
                patient_snapshot=self.patient_snapshot,
                latency_ms=self.latency_ms,
            )
        return base
