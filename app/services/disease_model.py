"""Independent disease/cohort classification module with uncertainty abstention."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

DISEASE_ZOO = {
    "logreg": lambda: LogisticRegression(max_iter=500, class_weight="balanced", random_state=42),
    "rf": lambda: RandomForestClassifier(n_estimators=150, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1),
    "gb": lambda: GradientBoostingClassifier(n_estimators=120, max_depth=3, random_state=42),
    "dt": lambda: DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=42),
    "knn": lambda: KNeighborsClassifier(n_neighbors=7, weights="distance"),
}
if HAS_XGB:
    DISEASE_ZOO["xgb"] = lambda: XGBClassifier(
        n_estimators=150, max_depth=4, eval_metric="logloss", random_state=42, verbosity=0
    )

CONFIDENCE_THRESHOLD = 0.55


class DiseaseClassifierWrapper:
    """Wraps a multiclass classifier + LabelEncoder for clinical disease/cohort prediction."""

    def __init__(self, algorithm: str = "rf"):
        self.algorithm = algorithm
        self.encoder = LabelEncoder()
        self.estimator = DISEASE_ZOO[algorithm]()

    def fit(self, X: np.ndarray, y_labels):
        y_enc = self.encoder.fit_transform(list(y_labels))
        self.estimator.fit(X, y_enc)
        return self

    def predict(self, X: np.ndarray):
        idx = self.estimator.predict(X)
        return self.encoder.inverse_transform(idx)

    def predict_proba(self, X: np.ndarray):
        return self.estimator.predict_proba(X)

    def predict_with_uncertainty(self, X: np.ndarray) -> dict:
        proba = self.predict_proba(X)[0]
        classes = [str(c) for c in self.encoder.classes_]
        pairs = sorted(zip(classes, proba.tolist()), key=lambda t: -t[1])
        top_class, top_prob = pairs[0]
        uncertain = top_prob < CONFIDENCE_THRESHOLD
        return {
            "predicted_disease": top_class,
            "confidence": round(float(top_prob), 4),
            "class_probabilities": {c: round(float(p), 4) for c, p in pairs},
            "top_3": [{"disease": c, "probability": round(float(p), 4)} for c, p in pairs[:3]],
            "uncertain": uncertain,
            "warning": (
                "Prediction confidence is insufficient. Please consult a qualified healthcare professional."
                if uncertain
                else None
            ),
            "disclaimer": "Academic ML classification only — not a medical diagnosis.",
        }
