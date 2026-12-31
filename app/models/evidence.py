from datetime import datetime
from app.extensions import db


class EvidenceDocument(db.Model):
    __tablename__ = "evidence_documents"
    id = db.Column(db.Integer, primary_key=True)
    doc_id = db.Column(db.String(64), unique=True, index=True)
    title = db.Column(db.String(255))
    source = db.Column(db.String(64))
    cohort_key = db.Column(db.String(32), index=True)
    content = db.Column(db.Text)
    tags = db.Column(db.JSON, default=list)
    bm25_index_pos = db.Column(db.Integer)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "doc_id": self.doc_id,
            "title": self.title,
            "source": self.source,
            "cohort_key": self.cohort_key,
            "tags": self.tags,
            "content": self.content,
        }
