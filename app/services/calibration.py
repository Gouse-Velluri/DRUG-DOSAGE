"""Expected Calibration Error (ECE) + Reliability Diagrams + Brier Score."""
import numpy as np


def expected_calibration_error(y_true, y_proba, n_bins=15):
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    if y_proba.ndim == 2:
        conf = y_proba.max(axis=1)
        pred = y_proba.argmax(axis=1)
    else:
        pred = (y_proba > 0.5).astype(int)
        conf = np.where(pred == 1, y_proba, 1.0 - y_proba)
    acc = (pred == y_true).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    reliability = []
    for i in range(n_bins):
        mask = (conf > bin_edges[i]) & (conf <= bin_edges[i + 1])
        if not mask.any():
            continue
        bin_acc = float(acc[mask].mean())
        bin_conf = float(conf[mask].mean())
        bin_n = int(mask.sum())
        ece += (bin_n / max(len(y_true), 1)) * abs(bin_acc - bin_conf)
        reliability.append({
            "bin": i,
            "bin_range": [round(float(bin_edges[i]), 3), round(float(bin_edges[i + 1]), 3)],
            "avg_pred": round(bin_conf, 4),
            "avg_true": round(bin_acc, 4),
            "n": bin_n,
        })
    return {"ece": round(float(ece), 4), "reliability": reliability}


def brier_score(y_true, y_proba):
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    p1 = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
    return round(float(np.mean((p1 - y_true) ** 2)), 4)
