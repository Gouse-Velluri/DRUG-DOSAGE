"""SHAP feature attribution helper for dosage and ADR models."""
import numpy as np

try:
    import shap
    HAS_SHAP = True
except ImportError:
    shap = None
    HAS_SHAP = False


def _predict_scalar(model, X: np.ndarray) -> np.ndarray:
    """Return 1D predictions (or positive-class probabilities) for any supported model."""
    if hasattr(model, "recommend"):
        doses, _ = model.recommend(X)
        return np.asarray(doses, dtype=float).ravel()
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X), dtype=float)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
        return proba.ravel()
    return np.asarray(model.predict(X), dtype=float).ravel()


def shap_explain(model, X_bg: np.ndarray, X_sample: np.ndarray, feature_names: list, top_k: int = 8) -> dict:
    """Compute per-feature SHAP attributions for a single sample."""
    X_row = np.asarray(X_sample, dtype=float)
    if X_row.ndim == 1:
        X_row = X_row.reshape(1, -1)
    row = X_row[0]
    n_features = len(row)
    names = list(feature_names) if feature_names and len(feature_names) == n_features else [f"f{i}" for i in range(n_features)]

    method = "ZeroBaselineSHAP"
    base_value = 0.0
    shap_vals = None

    # 1. Linear models with coef_
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        if coef.ndim == 2:
            coef = coef[0]
        if coef.shape[0] == n_features:
            shap_vals = coef * row
            if hasattr(model, "intercept_"):
                base_value = float(np.asarray(model.intercept_, dtype=float).ravel()[0])
            method = "LinearSHAP"

    # 2. Tree-based models via shap.TreeExplainer (when shap is installed)
    if HAS_SHAP and shap_vals is None and (hasattr(model, "estimators_") or type(model).__name__.startswith(("RandomForest", "ExtraTrees", "GradientBoosting", "XGB", "DecisionTree"))):
        try:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_row)
            if isinstance(sv, list):
                sv_arr = np.asarray(sv[1] if len(sv) > 1 else sv[0], dtype=float)
            else:
                sv_arr = np.asarray(sv, dtype=float)
            if sv_arr.ndim == 3:
                sv_arr = sv_arr[:, :, 1]
            shap_vals = sv_arr[0]
            ev = explainer.expected_value
            if isinstance(ev, (list, np.ndarray)):
                ev_arr = np.asarray(ev, dtype=float).ravel()
                base_value = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
            else:
                base_value = float(ev)
            method = "TreeSHAP"
        except Exception:
            shap_vals = None

    # 3. Fallback: zero-baseline (standardized mean) leave-one-out attribution
    if shap_vals is None:
        baseline = np.zeros((1, n_features), dtype=float)
        base_value = float(_predict_scalar(model, baseline)[0])
        full_pred = float(_predict_scalar(model, X_row)[0])

        masked = np.repeat(X_row, n_features, axis=0)
        for i in range(n_features):
            masked[i, i] = 0.0
        masked_preds = _predict_scalar(model, masked)
        raw_attr = full_pred - masked_preds

        # Normalize to match (full_pred - base_value) when non-zero
        total_diff = full_pred - base_value
        attr_sum = float(raw_attr.sum())
        if abs(attr_sum) > 1e-9 and abs(total_diff) > 1e-9:
            shap_vals = raw_attr * (total_diff / attr_sum)
        else:
            shap_vals = raw_attr

    order = np.argsort(-np.abs(shap_vals))[:top_k]
    top_features = [
        {
            "feature": names[i],
            "shap": round(float(shap_vals[i]), 4),
            "value": round(float(row[i]), 4),
            "direction": "increases dose/risk" if shap_vals[i] >= 0 else "decreases dose/risk",
        }
        for i in order
    ]

    return {
        "method": method,
        "base_value": round(float(base_value), 4),
        "top_features": top_features,
    }
