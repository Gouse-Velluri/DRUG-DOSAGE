"""Structured clinical advisory generator with Groq, Grok (xAI), and template backends."""
import json
import os
import urllib.request


def _risk_label(p: float) -> str:
    if p >= 0.70:
        return "high"
    if p >= 0.40:
        return "moderate"
    return "low"


class LLMAdvisor:
    def __init__(self, backend: str = "template"):
        self.backend = os.getenv("LLM_BACKEND", backend).lower()
        self.groq_key = os.getenv("GROQ_API_KEY") or ""
        self.groq_model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        self.groq_base = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
        self.grok_key = os.getenv("GROK_API_KEY") or os.getenv("XAI_API_KEY") or ""
        self.grok_model = os.getenv("GROK_MODEL", "grok-3-mini")
        self.grok_base = os.getenv("GROK_BASE_URL", "https://api.x.ai/v1").rstrip("/")

    def _generate_template(self, patient, drug, dose, adr_prob, shap_result, citations, extra=None):
        drug_name = drug.get("name", "unknown")
        unit = drug.get("dose_unit", "mg")
        risk_lbl = _risk_label(adr_prob)

        lines = [
            "Clinical Decision-Support Summary (Academic Prototype — Clinician Review Required)",
            f"Candidate Drug & Estimated Dose: {drug_name.title()} {dose} {unit}",
            f"Patient Profile: Age {patient.get('age', 'N/A')}, Sex {patient.get('sex', 'N/A')}, "
            f"eGFR {patient.get('egfr', 'N/A')} mL/min, BMI {patient.get('bmi', 'N/A')}",
            f"Predicted ADR Risk: {adr_prob * 100:.1f}% ({risk_lbl.upper()})",
            "",
            "Explainable AI Rationale (SHAP):",
        ]
        for f in shap_result.get("top_features", [])[:4]:
            lines.append(f"  - {f['feature']} (z={f['value']}): {f['direction']} [SHAP={f['shap']}]")

        if extra and extra.get("warnings"):
            lines.append("")
            lines.append("Safety & Screening Warnings:")
            for w in extra["warnings"]:
                lines.append(f"  - {w}")

        if citations:
            lines.append("")
            lines.append("RAG Guideline Citations:")
            for c in citations[:4]:
                lines.append(f"  - [{c['doc_id']}] {c['title']} (relevance={c['score']})")

        return "\n".join(lines)

    def _call_openai_compat(self, base_url: str, api_key: str, model: str, prompt: str) -> str | None:
        if not api_key:
            return None
        payload = json.dumps({
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an explainable clinical decision-support assistant for an academic prototype. "
                        "Never present outputs as prescriptions. Ground explanations strictly in the provided SHAP values, "
                        "ADR risk, safety warnings, and RAG citations. Require clinician review."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 450,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "MediDoseAI/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except Exception:
            return None

    def generate(self, patient, drug, dose, adr_prob, shap_result, citations, extra=None):
        template_text = self._generate_template(patient, drug, dose, adr_prob, shap_result, citations, extra=extra)
        if self.backend == "groq" or (self.backend == "auto" and self.groq_key):
            out = self._call_openai_compat(self.groq_base, self.groq_key, self.groq_model, template_text)
            if out:
                return out
        if self.backend in ("grok", "xai") or (self.backend == "auto" and self.grok_key):
            out = self._call_openai_compat(self.grok_base, self.grok_key, self.grok_model, template_text)
            if out:
                return out
        return template_text
