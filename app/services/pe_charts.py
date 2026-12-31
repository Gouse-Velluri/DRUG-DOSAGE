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
