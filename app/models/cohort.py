from datetime import datetime
from app.extensions import db


class Cohort(db.Model):
    __tablename__ = "cohorts"
    id = db.Column(db.Integer, primary_key=True)
    key = db.Column(db.String(32), unique=True, nullable=False)
    label = db.Column(db.String(120))
    n_patients = db.Column(db.Integer, default=0)
    primary_drugs = db.Column(db.JSON, default=list)
    guideline_doses = db.Column(db.JSON, default=dict)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "key": self.key,
            "label": self.label,
            "n_patients": self.n_patients,
            "primary_drugs": self.primary_drugs,
            "guideline_doses": self.guideline_doses,
        }
