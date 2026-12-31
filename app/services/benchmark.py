"""Benchmark targets & baseline comparisons."""

PAPER_TARGETS = {
    "rri": 0.78,
    "rri_ci95": [0.72, 0.85],
    "adr20k_total": 20030,
    "real_fraction": 0.75,
    "synthetic_fraction": 0.25,
}

BASELINE_COMPARISONS = {
    "llm_only": {"has_digital_twin": False, "has_policy": False, "has_gan": False},
    "transformer_no_gan": {"has_digital_twin": True, "has_policy": True, "has_gan": False},
    "full_medidose": {"has_digital_twin": True, "has_policy": True, "has_gan": True},
}


def compare_to_paper(metrics: dict) -> dict:
    out = {"targets": PAPER_TARGETS, "achieved": {}}
    for k in ("mae", "r2", "auc_roc", "ece", "accuracy", "f1"):
        if metrics.get(k) is not None:
            out["achieved"][k] = metrics[k]
    return out
