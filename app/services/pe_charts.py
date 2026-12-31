"""Prediction Error (PE) + Pie charts for dosage & ADR analysis."""
from collections import Counter
import numpy as np


def pe_dosage(y_true, y_pred):
    err = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
    return {
        "chart_type": "line",
        "title": "Dosage Prediction Error per Record",
        "x": list(range(len(err))),
        "series": [{"label": "|y_true - y_pred| (mg)", "data": err.round(4).tolist()}],
        "annotations": {
            "mae": round(float(err.mean()), 4) if len(err) else 0.0,
            "median": round(float(np.median(err)), 4) if len(err) else 0.0,
            "max": round(float(err.max()), 4) if len(err) else 0.0,
            "min": round(float(err.min()), 4) if len(err) else 0.0,
        },
    }


def pe_histogram(y_true, y_pred):
    err = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
    bins = min(15, max(5, len(err) // 2))
    hist, edges = np.histogram(err, bins=bins)
    return {
        "chart_type": "bar",
        "title": "Distribution of Dose Prediction Errors",
        "labels": [f"{edges[i]:.1f}-{edges[i+1]:.1f}" for i in range(len(hist))],
        "series": [{"label": "Frequency", "data": hist.tolist()}],
    }


def pe_by_drug(df, drug_col, true_col, pred_col):
    df = df.copy()
    df["abs_err"] = np.abs(df[true_col] - df[pred_col])
    g = df.groupby(drug_col)["abs_err"].mean().reset_index()
    return {
        "chart_type": "bar",
        "title": "Mean Prediction Error by Drug",
        "labels": g[drug_col].tolist(),
        "series": [{"label": "MAE (mg)", "data": g["abs_err"].round(4).tolist()}],
    }


def pie_adr_distribution(adr_probs, threshold=0.5):
    labels = [f"Low (<{threshold})", f"High (>={threshold})"]
    counts = [sum(1 for p in adr_probs if p < threshold), sum(1 for p in adr_probs if p >= threshold)]
    return {"chart_type": "pie", "title": "ADR Risk Distribution", "labels": labels, "data": counts}


def pie_safety_status(recs):
    counts = Counter(r.get("safety_status", "pending") for r in recs)
    return {"chart_type": "pie", "title": "Safety Gate Status", "labels": list(counts.keys()), "data": list(counts.values())}


def pie_cohort_distribution(recs):
    counts = Counter(r.get("cohort_key", "unknown") for r in recs)
    return {"chart_type": "pie", "title": "Recommendations by Cohort", "labels": list(counts.keys()), "data": list(counts.values())}


def full_pe_bundle_dosage(df):
    return {
        "pe_line": pe_dosage(df["dose_true"], df["dose_pred"]),
        "pe_histogram": pe_histogram(df["dose_true"], df["dose_pred"]),
        "pe_by_drug": pe_by_drug(df, "drug_name", "dose_true", "dose_pred"),
        "pie_adr": pie_adr_distribution(df["adr_prob"].tolist()),
        "pie_safety": pie_safety_status(df.to_dict("records")),
        "pie_cohort": pie_cohort_distribution(df.to_dict("records")),
    }


def build_10_chart_bundle(recs, models, feedbacks=None) -> dict:
    """Build 10 real-data Chart.js datasets for User & Admin dashboards."""
    cohort_counts = Counter((r.cohort_key or "unknown") for r in recs)
    adr_classes = Counter((r.adr_class or "low") for r in recs)
    safety_counts = Counter((r.safety_status or "pending") for r in recs)

    drug_doses = {}
    for r in recs:
        if r.recommended_dose is not None:
            drug_doses.setdefault(r.drug_name or "unknown", []).append(float(r.recommended_dose))
    mean_dose_by_drug = {k: round(float(np.mean(v)), 2) for k, v in drug_doses.items()}

    # Timeline (last 30 ordered chronologically)
    chrono = sorted(recs, key=lambda r: r.created_at or 0)[-30:]
    timeline_labels = [f"#{r.id}" for r in chrono]
    timeline_doses = [round(float(r.recommended_dose or 0), 2) for r in chrono]
    timeline_adr = [round(float(r.adr_probability or 0) * 100.0, 2) for r in chrono]

    # Scatter: Dose vs ADR % and eGFR vs ADR %
    dose_adr_scatter = [
        {"x": round(float(r.recommended_dose or 0), 2), "y": round(float(r.adr_probability or 0) * 100.0, 2)}
        for r in recs[-60:]
        if r.recommended_dose is not None and r.adr_probability is not None
    ]
    egfr_adr_scatter = []
    for r in recs[-60:]:
        snap = r.patient_snapshot or {}
        if snap.get("egfr") is not None and r.adr_probability is not None:
            try:
                egfr_adr_scatter.append({"x": float(snap["egfr"]), "y": round(float(r.adr_probability) * 100.0, 2)})
            except (TypeError, ValueError):
                pass

    # Mean |SHAP| feature importance across recommendations
    shap_totals = {}
    shap_counts = {}
    for r in recs:
        top_f = (r.shap_values or {}).get("top_features") or []
        for f in top_f:
            name = str(f.get("feature", "unknown"))
            val = abs(float(f.get("shap", 0)))
            shap_totals[name] = shap_totals.get(name, 0.0) + val
            shap_counts[name] = shap_counts.get(name, 0) + 1
    mean_shap = sorted(
        ((k, round(shap_totals[k] / shap_counts[k], 4)) for k in shap_totals),
        key=lambda t: -t[1],
    )[:8]

    # Model performance comparison
    ready_models = [m for m in models if m.status == "ready" and m.metrics]
    model_labels = [m.name for m in ready_models[:10]]
    model_scores = [
        round(float(m.metrics.get("auc_roc") or m.metrics.get("accuracy") or m.metrics.get("r2") or 0), 4)
        for m in ready_models[:10]
    ]

    # Feedback rating distribution (or latency trend if no feedback yet)
    fb_list = feedbacks or []
    rating_counts = Counter(int(f.rating) for f in fb_list if f.rating is not None)
    latency_vals = [round(float(r.latency_ms or 0), 1) for r in chrono]

    return {
        "1_cohort_distribution": {"labels": list(cohort_counts.keys()), "data": list(cohort_counts.values())},
        "2_adr_risk_distribution": {
            "labels": ["low", "moderate", "high"],
            "data": [adr_classes.get("low", 0), adr_classes.get("moderate", 0), adr_classes.get("high", 0)],
        },
        "3_safety_status": {"labels": list(safety_counts.keys()), "data": list(safety_counts.values())},
        "4_mean_dose_by_drug": {"labels": list(mean_dose_by_drug.keys()), "data": list(mean_dose_by_drug.values())},
        "5_prediction_timeline": {"labels": timeline_labels, "doses": timeline_doses, "adr_pct": timeline_adr},
        "6_dose_vs_adr_scatter": dose_adr_scatter,
        "7_model_comparison": {"labels": model_labels, "scores": model_scores},
        "8_shap_importance": {"labels": [k for k, _ in mean_shap], "data": [v for _, v in mean_shap]},
        "9_egfr_vs_adr_scatter": egfr_adr_scatter,
        "10_latency_and_feedback": {
            "latency_labels": timeline_labels,
            "latency_ms": latency_vals,
            "rating_labels": ["1★", "2★", "3★", "4★", "5★"],
            "rating_counts": [rating_counts.get(i, 0) for i in range(1, 6)],
        },
    }
