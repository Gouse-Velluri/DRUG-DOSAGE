from datetime import datetime
from app.extensions import db


class Drug(db.Model):
    __tablename__ = "drugs"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), unique=True, nullable=False)
    drug_class = db.Column(db.String(64))
    atc_code = db.Column(db.String(16))
    indications = db.Column(db.JSON, default=list)
    dose_min = db.Column(db.Float)
    dose_max = db.Column(db.Float)
    dose_unit = db.Column(db.String(16), default="mg")
    frequency = db.Column(db.String(48))
    contraindications = db.Column(db.JSON, default=list)
    pgx_genes = db.Column(db.JSON, default=list)
    pgx_notes = db.Column(db.JSON, default=dict)
    evidence_ids = db.Column(db.JSON, default=list)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self, detail=False):
        base = {
            "id": self.id,
            "name": self.name,
            "drug_class": self.drug_class,
            "atc_code": self.atc_code,
            "indications": self.indications,
            "dose_range": {"min": self.dose_min, "max": self.dose_max, "unit": self.dose_unit},
            "dose_unit": self.dose_unit,
            "frequency": self.frequency,
        }
        if detail:
            base.update(
                contraindications=self.contraindications,
                pgx_genes=self.pgx_genes,
                pgx_notes=self.pgx_notes,
                evidence_ids=self.evidence_ids,
            )
        return base
