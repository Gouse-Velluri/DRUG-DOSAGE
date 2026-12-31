from datetime import datetime
import uuid
from app.extensions import db


class Patient(db.Model):
    __tablename__ = "patients"
    id = db.Column(db.Integer, primary_key=True)
    uid = db.Column(db.String(36), default=lambda: uuid.uuid4().hex, unique=True)
    cohort_id = db.Column(db.Integer, db.ForeignKey("cohorts.id"), index=True)
    age = db.Column(db.Integer)
    sex = db.Column(db.String(8))
    bmi = db.Column(db.Float)
    egfr = db.Column(db.Float)
    creatinine = db.Column(db.Float)
    alt = db.Column(db.Float)
    ast = db.Column(db.Float)
    hba1c = db.Column(db.Float)
    systolic = db.Column(db.Float)
    diastolic = db.Column(db.Float)
    cyp2d6_genotype = db.Column(db.String(16))
    cyp2c19_genotype = db.Column(db.String(16))
    concomitant_drugs = db.Column(db.JSON, default=list)
    comorbidities = db.Column(db.JSON, default=list)
    twin_embedding = db.Column(db.JSON)
    twin_updated_at = db.Column(db.DateTime)
    raw_ehr = db.Column(db.JSON, default=dict)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self, detail=False):
        base = {
            "id": self.id,
            "uid": self.uid,
            "cohort_id": self.cohort_id,
            "age": self.age,
            "sex": self.sex,
            "bmi": self.bmi,
            "egfr": self.egfr,
            "hba1c": self.hba1c,
            "twin_updated_at": self.twin_updated_at.isoformat() if self.twin_updated_at else None,
        }
        if detail:
            base.update(
                creatinine=self.creatinine,
                alt=self.alt,
                ast=self.ast,
                systolic=self.systolic,
                diastolic=self.diastolic,
                cyp2d6_genotype=self.cyp2d6_genotype,
                cyp2c19_genotype=self.cyp2c19_genotype,
                concomitant_drugs=self.concomitant_drugs,
                comorbidities=self.comorbidities,
                raw_ehr=self.raw_ehr,
            )
        return base
