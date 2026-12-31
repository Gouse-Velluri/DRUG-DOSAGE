from datetime import datetime
import uuid
from app.extensions import db


class PatientProfile(db.Model):
    __tablename__ = "patient_profiles"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), unique=True, nullable=False, index=True)
    patient_code = db.Column(db.String(64), default=lambda: f"PT-{uuid.uuid4().hex[:8].upper()}")
    age = db.Column(db.Integer)
    sex = db.Column(db.String(16))
    height_cm = db.Column(db.Float)
    weight_kg = db.Column(db.Float)
    bmi = db.Column(db.Float)
    systolic = db.Column(db.Float)
    diastolic = db.Column(db.Float)
    egfr = db.Column(db.Float)
    creatinine = db.Column(db.Float)
    alt = db.Column(db.Float)
    ast = db.Column(db.Float)
    hba1c = db.Column(db.Float)
    blood_glucose = db.Column(db.Float)
    comorbidities = db.Column(db.JSON, default=list)
    current_medications = db.Column(db.JSON, default=list)
    allergies = db.Column(db.JSON, default=list)
    cyp2d6_genotype = db.Column(db.String(16), default="*1/*1")
    cyp2c19_genotype = db.Column(db.String(16), default="*1/*1")
    previous_diseases = db.Column(db.JSON, default=list)
    previous_adrs = db.Column(db.JSON, default=list)
    clinical_history = db.Column(db.Text, default="")
    twin_snapshot = db.Column(db.JSON, default=dict)
    twin_updated_at = db.Column(db.DateTime)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "patient_code": self.patient_code,
            "age": self.age,
            "sex": self.sex,
            "height_cm": self.height_cm,
            "weight_kg": self.weight_kg,
            "bmi": self.bmi,
            "systolic": self.systolic,
            "diastolic": self.diastolic,
            "egfr": self.egfr,
            "creatinine": self.creatinine,
            "alt": self.alt,
            "ast": self.ast,
            "hba1c": self.hba1c,
            "blood_glucose": self.blood_glucose,
            "comorbidities": self.comorbidities or [],
            "current_medications": self.current_medications or [],
            "allergies": self.allergies or [],
            "cyp2d6_genotype": self.cyp2d6_genotype,
            "cyp2c19_genotype": self.cyp2c19_genotype,
            "previous_diseases": self.previous_diseases or [],
            "previous_adrs": self.previous_adrs or [],
            "clinical_history": self.clinical_history or "",
            "twin_snapshot": self.twin_snapshot or {},
            "twin_updated_at": self.twin_updated_at.isoformat() if self.twin_updated_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class DigitalTwinSnapshot(db.Model):
    __tablename__ = "digital_twin_snapshots"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    source = db.Column(db.String(48), default="recorded_measurement")
    snapshot_data = db.Column(db.JSON, default=dict)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)

    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "source": self.source,
            "snapshot_data": self.snapshot_data or {},
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class MedicalReport(db.Model):
    __tablename__ = "medical_reports"
    id = db.Column(db.Integer, primary_key=True)
    uid = db.Column(db.String(36), default=lambda: uuid.uuid4().hex, unique=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    original_filename = db.Column(db.String(255), nullable=False)
    stored_path = db.Column(db.String(512), nullable=False)
    file_type = db.Column(db.String(16), nullable=False)
    report_date = db.Column(db.String(32))
    category = db.Column(db.String(64), default="lab_report")
    provider_name = db.Column(db.String(160), default="")
    extracted_values = db.Column(db.JSON, default=dict)
    verified = db.Column(db.Boolean, default=False)
    verified_at = db.Column(db.DateTime)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)

    def to_dict(self):
        return {
            "id": self.id,
            "uid": self.uid,
            "user_id": self.user_id,
            "original_filename": self.original_filename,
            "file_type": self.file_type,
            "report_date": self.report_date,
            "category": self.category,
            "provider_name": self.provider_name,
            "extracted_values": self.extracted_values or {},
            "verified": self.verified,
            "verified_at": self.verified_at.isoformat() if self.verified_at else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class PatientFeedback(db.Model):
    __tablename__ = "patient_feedback"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    recommendation_id = db.Column(db.Integer, db.ForeignKey("recommendations.id"), index=True)
    rating = db.Column(db.Integer, nullable=False)
    clarity_rating = db.Column(db.Integer, default=5)
    report_incorrect = db.Column(db.Boolean, default=False)
    comment = db.Column(db.Text, default="")
    status = db.Column(db.String(24), default="pending")
    admin_notes = db.Column(db.Text, default="")
    reviewed_by = db.Column(db.Integer, db.ForeignKey("users.id"))
    reviewed_at = db.Column(db.DateTime)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)

    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "recommendation_id": self.recommendation_id,
            "rating": self.rating,
            "clarity_rating": self.clarity_rating,
            "report_incorrect": self.report_incorrect,
            "comment": self.comment,
            "status": self.status,
            "admin_notes": self.admin_notes,
            "reviewed_by": self.reviewed_by,
            "reviewed_at": self.reviewed_at.isoformat() if self.reviewed_at else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
