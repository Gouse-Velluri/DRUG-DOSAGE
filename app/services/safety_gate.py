"""SHAP-gated clinical safety evaluation."""
from app.config import BaseConfig


def evaluate(rec: dict, shap_result: dict, adr_prob: float, config=BaseConfig) -> dict:
    notes = []
    status = "approved"

    max_shap = max(
        (abs(f["shap"]) for f in shap_result.get("top_features", [])),
        default=0.0,
    )
    if max_shap < config.SAFETY_SHAP_THRESHOLD:
        status = "escalated"
        notes.append(f"Low SHAP attribution (max={max_shap:.4f}) — requires clinician review")

    if adr_prob >= config.SAFETY_ADR_THRESHOLD:
        status = "escalated"
        notes.append(f"High ADR risk probability ({adr_prob:.2f} >= {config.SAFETY_ADR_THRESHOLD})")

    drug_range = rec.get("dose_range") or []
    if len(drug_range) == 2 and all(x is not None for x in drug_range):
        lo, hi = drug_range
        dose = rec.get("recommended_dose", 0)
        if dose < lo or dose > hi:
            status = "escalated"
            notes.append(f"Recommended dose {dose} outside guideline range [{lo}, {hi}]")

    if not notes:
        notes.append("All SHAP, ADR risk, and guideline dose range checks passed.")

    return {"status": status, "notes": notes, "max_shap": round(max_shap, 4)}
