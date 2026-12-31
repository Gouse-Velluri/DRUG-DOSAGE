"""
Patient-specific Digital Twin service:
  1. MLP-based multi-source clinical feature encoder (FeatureFusionEncoder)
  2. Gaussian latent perturbation augmenter (GaussianAugmenter)
  3. Candidate-grid dosage estimator (DosageEstimator)
  4. Persistent patient-specific Digital Twin state, longitudinal deltas, and what-if simulation.
"""
from datetime import datetime, timezone
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from app.services.preprocessing import patient_to_features, validate_patient_input


class FeatureFusionEncoder:
    """MLP encoder projecting standardized clinical features into a 32-dim embedding."""

    def __init__(self, dim=32):
        self.dim = dim
        self.scaler = StandardScaler()
        self.encoder = MLPRegressor(
            hidden_layer_sizes=(64, dim),
            activation="tanh",
            max_iter=200,
            random_state=42,
        )

    def fit(self, X):
        Xs = self.scaler.fit_transform(X)
        target = np.zeros((len(Xs), self.dim))
        k = min(Xs.shape[1], self.dim)
        target[:, :k] = Xs[:, :k]
        self.encoder.fit(Xs, target)
        return self

    def transform(self, X):
        Xs = self.scaler.transform(X)
        return self.encoder.predict(Xs)


class GaussianAugmenter:
    """Gaussian latent-space sampling for synthetic embedding augmentation."""

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
        self.mu = None
        self.sigma = None

    def fit(self, X_emb):
        self.mu = X_emb.mean(axis=0)
        self.sigma = X_emb.std(axis=0) + 1e-5
        return self

    def synthesize(self, n=32):
        return self.rng.normal(self.mu, self.sigma, size=(n, len(self.mu)))


class DosageEstimator:
    """MLP regressor with softmax weighting over a candidate dosage grid."""

    def __init__(self):
        self.dose_candidates = np.linspace(5, 2000, 100)
        self.regressor = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            max_iter=300,
            random_state=42,
        )

    def fit(self, X_emb, y_dose):
        self.regressor.fit(X_emb, y_dose)
        return self

    def predict(self, X_emb):
        dose_pred = np.clip(self.regressor.predict(X_emb), 5.0, 2000.0)
        logits = -np.abs(dose_pred[:, None] - self.dose_candidates[None, :]) / 25.0
        logits -= logits.max(axis=1, keepdims=True)
        proba = np.exp(logits)
        proba /= proba.sum(axis=1, keepdims=True)
        return dose_pred, proba


# Backwards-compatible aliases for any serialized pickle artifacts
TransformerFusion = FeatureFusionEncoder
GanAugmenter = GaussianAugmenter
DosagePolicy = DosageEstimator


class DigitalTwin:
    def __init__(self):
        self.fusion = FeatureFusionEncoder(dim=32)
        self.gan = GaussianAugmenter()
        self.policy = DosageEstimator()

    def fit(self, X_tabular, y_dose):
        E_input = self.fusion.fit(X_tabular).transform(X_tabular)
        self.gan.fit(E_input)
        n_syn = max(10, len(E_input) // 4)
        X_syn = self.gan.synthesize(n=n_syn)
        E_enhanced = np.vstack([E_input, X_syn])
        y_enhanced = np.concatenate([y_dose, np.repeat(np.median(y_dose), len(X_syn))])
        self.policy.fit(E_enhanced, y_enhanced)
        return self

    def recommend(self, X_tabular):
        E_input = self.fusion.transform(X_tabular)
        return self.policy.predict(E_input)

    def predict(self, X_tabular):
        doses, _ = self.recommend(X_tabular)
        return doses


TRACKED_PARAMS = ("bmi", "egfr", "creatinine", "alt", "ast", "hba1c", "systolic", "diastolic")


def build_twin_snapshot(patient_dict: dict, previous_snapshot: dict | None = None, source: str = "recorded_measurement") -> dict:
    """Build a persistent, transparent Digital Twin snapshot distinguishing real vs calculated values."""
    norm, _, missing_warnings = validate_patient_input(patient_dict, strict=False)
    vec = patient_to_features(norm)[0]

    deltas = {}
    if previous_snapshot and isinstance(previous_snapshot.get("parameters"), dict):
        prev_p = previous_snapshot["parameters"]
        for k in TRACKED_PARAMS:
            if norm.get(k) is not None and prev_p.get(k) is not None:
                deltas[k] = round(float(norm[k]) - float(prev_p[k]), 2)

    egfr = norm.get("egfr")
    alt = norm.get("alt")
    ast = norm.get("ast")
    hba1c = norm.get("hba1c")
    systolic = norm.get("systolic")

    organ_indicators = {
        "renal": {
            "status": "impaired" if (egfr is not None and egfr < 60) else "normal" if egfr is not None else "unknown",
            "egfr": egfr,
            "creatinine": norm.get("creatinine"),
            "source": "recorded_measurement" if egfr is not None else "missing",
        },
        "hepatic": {
            "status": "elevated" if ((alt is not None and alt > 55) or (ast is not None and ast > 55)) else "normal" if (alt is not None or ast is not None) else "unknown",
            "alt": alt,
            "ast": ast,
            "source": "recorded_measurement" if (alt is not None or ast is not None) else "missing",
        },
        "cardiovascular": {
            "status": "hypertensive" if (systolic is not None and systolic >= 140) else "normal" if systolic is not None else "unknown",
            "systolic": systolic,
            "diastolic": norm.get("diastolic"),
            "source": "recorded_measurement" if systolic is not None else "missing",
        },
        "metabolic": {
            "status": "elevated" if (hba1c is not None and hba1c >= 6.5) else "normal" if hba1c is not None else "unknown",
            "hba1c": hba1c,
            "bmi": norm.get("bmi"),
            "source": "calculated_indicator" if (norm.get("height_cm") and norm.get("weight_kg")) else "recorded_measurement",
        },
    }

    return {
        "synchronized_at": datetime.now(timezone.utc).isoformat(),
        "data_source": source,
        "parameters": {k: norm.get(k) for k in ("age", "sex", "height_cm", "weight_kg", *TRACKED_PARAMS, "cyp2d6_genotype", "cyp2c19_genotype")},
        "deltas_from_previous": deltas,
        "organ_indicators": organ_indicators,
        "embedding": [round(float(x), 4) for x in vec.tolist()],
        "missing_warnings": missing_warnings,
    }


def simulate_what_if(
    base_patient: dict,
    changes: dict,
    est_dose,
    scaler_dose,
    est_adr=None,
    scaler_adr=None,
) -> dict:
    """Run a model-backed what-if scenario simulation comparing baseline vs modified clinical parameters."""
    sim_patient = {**base_patient, **changes}
    X_base = patient_to_features(base_patient, scaler=scaler_dose)
    X_sim = patient_to_features(sim_patient, scaler=scaler_dose)

    def _pred_dose(est, X):
        if hasattr(est, "recommend"):
            d, _ = est.recommend(X)
            return float(d[0])
        return float(est.predict(X)[0])

    base_dose = round(_pred_dose(est_dose, X_base), 2)
    sim_dose = round(_pred_dose(est_dose, X_sim), 2)

    base_adr = None
    sim_adr = None
    if est_adr is not None:
        Xb_a = patient_to_features(base_patient, scaler=scaler_adr)
        Xs_a = patient_to_features(sim_patient, scaler=scaler_adr)
        base_adr = round(float(est_adr.predict_proba(Xb_a)[0][1]), 4)
        sim_adr = round(float(est_adr.predict_proba(Xs_a)[0][1]), 4)

    return {
        "data_source": "simulated_estimate",
        "changes_applied": changes,
        "baseline": {"dose_mg": base_dose, "adr_probability": base_adr},
        "simulated": {"dose_mg": sim_dose, "adr_probability": sim_adr},
        "delta": {
            "dose_mg": round(sim_dose - base_dose, 2),
            "adr_probability": round(sim_adr - base_adr, 4) if (base_adr is not None and sim_adr is not None) else None,
        },
        "disclaimer": "Simulated model estimate for academic decision support only.",
    }
