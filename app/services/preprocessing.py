"""Clinical dataset loading, validation, encoding, and preprocessing utilities."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

GENO_SCORE = {
    "*1/*1": 1.0,
    "*1/*2": 0.92,
    "*1/*4": 0.80,
    "*2/*2": 1.12,
    "*4/*4": 0.65,
}

COHORT_KEYS = ["hypertension", "diabetes", "oncology", "renal_impairment"]

DISEASE_FEATURE_NAMES = [
    "age",
    "sex_male",
    "bmi",
    "egfr",
    "creatinine",
    "alt",
    "ast",
    "hba1c",
    "systolic",
    "diastolic",
    "cyp2d6_score",
    "cyp2c19_score",
    "comorbidities_count",
    "concomitant_drugs_count",
]

FEATURE_NAMES = DISEASE_FEATURE_NAMES + [
    "cohort_hypertension",
    "cohort_diabetes",
    "cohort_oncology",
    "cohort_renal_impairment",
]

CLINICAL_RANGES = {
    "age": (18, 110, "years"),
    "height_cm": (100, 230, "cm"),
    "weight_kg": (25, 250, "kg"),
    "bmi": (12, 70, "kg/m^2"),
    "systolic": (60, 250, "mmHg"),
    "diastolic": (40, 150, "mmHg"),
    "egfr": (5, 160, "mL/min/1.73m^2"),
    "creatinine": (0.2, 15.0, "mg/dL"),
    "alt": (5, 500, "U/L"),
    "ast": (5, 500, "U/L"),
    "hba1c": (3.0, 18.0, "%"),
    "blood_glucose": (40, 600, "mg/dL"),
}

CRITICAL_FIELDS = ("age", "sex", "egfr")

NUMERIC_DEFAULTS = {
    "age": 55.0,
    "bmi": 26.0,
    "egfr": 75.0,
    "creatinine": 1.0,
    "alt": 28.0,
    "ast": 28.0,
    "hba1c": 5.8,
    "systolic": 125.0,
    "diastolic": 80.0,
    "comorbidities_count": 1.0,
    "concomitant_drugs_count": 2.0,
}


def compute_bmi(patient: dict) -> float | None:
    """Compute BMI from height_cm and weight_kg when available."""
    if patient.get("bmi") not in (None, ""):
        try:
            return round(float(patient["bmi"]), 2)
        except (TypeError, ValueError):
            return None
    h = patient.get("height_cm") or patient.get("height")
    w = patient.get("weight_kg") or patient.get("weight")
    if h not in (None, "") and w not in (None, ""):
        try:
            hm = float(h) / 100.0
            if hm > 0:
                return round(float(w) / (hm * hm), 2)
        except (TypeError, ValueError):
            return None
    return None


def validate_patient_input(patient: dict, strict: bool = False) -> tuple[dict, list[str], list[str]]:
    """
    Validate patient clinical fields and compute derived BMI.
    Returns (normalized_patient, errors, missing_warnings).
    """
    norm = dict(patient or {})
    errors = []
    missing_warnings = []

    bmi_val = compute_bmi(norm)
    if bmi_val is not None:
        norm["bmi"] = bmi_val

    for field in CRITICAL_FIELDS:
        val = norm.get(field)
        if val in (None, ""):
            msg = f"Missing critical clinical field: {field}"
            if strict:
                errors.append(msg)
            else:
                missing_warnings.append(msg)

    for key, (lo, hi, unit) in CLINICAL_RANGES.items():
        val = norm.get(key)
        if val in (None, ""):
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            errors.append(f"Invalid numeric value for {key}: {val}")
            continue
        if num < lo or num > hi:
            errors.append(f"{key}={num} {unit} is outside physiological range [{lo}, {hi}]")
        else:
            norm[key] = num

    if norm.get("concomitant_drugs_count") in (None, "") and isinstance(norm.get("current_medications"), list):
        norm["concomitant_drugs_count"] = len(norm["current_medications"])
    if norm.get("comorbidities_count") in (None, "") and isinstance(norm.get("comorbidities"), list):
        norm["comorbidities_count"] = len(norm["comorbidities"])

    for opt in ("creatinine", "alt", "ast", "hba1c", "systolic", "diastolic", "bmi"):
        if norm.get(opt) in (None, ""):
            missing_warnings.append(f"Optional lab/vital '{opt}' not provided; clinical interpretation may be limited.")

    return norm, errors, missing_warnings


def load_dataset(path: str) -> pd.DataFrame:
    """Load a clinical dataset from CSV, Excel, or JSON."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(p)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(p)
    if ext == ".json":
        return pd.read_json(p)
    raise ValueError(f"Unsupported dataset format: {ext}")


def encode_disease_frame(df: pd.DataFrame) -> np.ndarray:
    """Encode the 14 non-cohort clinical features (prevents cohort target leakage)."""
    n = len(df)
    cols = []

    def _num_col(name: str, default: float) -> np.ndarray:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").fillna(default).to_numpy(dtype=float)
        return np.full(n, default, dtype=float)

    cols.append(_num_col("age", NUMERIC_DEFAULTS["age"]))

    if "sex" in df.columns:
        sex_male = df["sex"].astype(str).str.strip().str.upper().isin(["M", "MALE", "1", "TRUE"]).astype(float).to_numpy()
    else:
        sex_male = np.zeros(n, dtype=float)
    cols.append(sex_male)

    for col in ("bmi", "egfr", "creatinine", "alt", "ast", "hba1c", "systolic", "diastolic"):
        cols.append(_num_col(col, NUMERIC_DEFAULTS[col]))

    for geno_col in ("cyp2d6_genotype", "cyp2c19_genotype"):
        if geno_col in df.columns:
            mapped = df[geno_col].astype(str).str.strip().map(GENO_SCORE).fillna(1.0).to_numpy(dtype=float)
        else:
            mapped = np.ones(n, dtype=float)
        cols.append(mapped)

    cols.append(_num_col("comorbidities_count", NUMERIC_DEFAULTS["comorbidities_count"]))
    cols.append(_num_col("concomitant_drugs_count", NUMERIC_DEFAULTS["concomitant_drugs_count"]))

    return np.column_stack(cols)


def _encode_frame(df: pd.DataFrame) -> np.ndarray:
    """Convert a clinical DataFrame into the full 18-column numeric feature matrix."""
    base = encode_disease_frame(df)
    n = len(df)
    cohort_series = df["cohort_key"].astype(str).str.strip() if "cohort_key" in df.columns else pd.Series([""] * n)
    cohort_cols = [(cohort_series == ck).astype(float).to_numpy() for ck in COHORT_KEYS]
    return np.column_stack([base] + cohort_cols)


def patient_to_features(patient: dict, scaler=None) -> np.ndarray:
    """Encode a single patient dictionary into a 2D feature array."""
    norm, _, _ = validate_patient_input(patient, strict=False)
    X_raw = _encode_frame(pd.DataFrame([norm]))
    if scaler is not None:
        return scaler.transform(X_raw)
    return X_raw


def patient_to_disease_features(patient: dict, scaler=None) -> np.ndarray:
    """Encode a single patient dictionary into the 14 non-cohort features."""
    norm, _, _ = validate_patient_input(patient, strict=False)
    X_raw = encode_disease_frame(pd.DataFrame([norm]))
    if scaler is not None:
        return scaler.transform(X_raw)
    return X_raw


def preprocess_clinical(df: pd.DataFrame, cohort_filter: str = "all"):
    """Filter, encode, and standardize clinical dataset for model training."""
    work = df.copy()
    if cohort_filter and cohort_filter != "all" and "cohort_key" in work.columns:
        work = work[work["cohort_key"] == cohort_filter].reset_index(drop=True)

    if work.empty:
        raise ValueError(f"No records found for cohort_filter='{cohort_filter}'")

    X_raw = _encode_frame(work)
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)

    if "optimal_dose_mg" in work.columns:
        y_dose = pd.to_numeric(work["optimal_dose_mg"], errors="coerce").fillna(50.0).to_numpy(dtype=float)
    else:
        y_dose = np.full(len(work), 50.0, dtype=float)

    if "adr_risk" in work.columns:
        y_adr = pd.to_numeric(work["adr_risk"], errors="coerce").fillna(0).astype(int).to_numpy()
    else:
        y_adr = np.zeros(len(work), dtype=int)

    if "cohort_key" in work.columns:
        y_disease = work["cohort_key"].astype(str).tolist()
    else:
        y_disease = ["hypertension"] * len(work)

    if "patient_id" in work.columns:
        patient_ids = work["patient_id"].astype(str).tolist()
    else:
        patient_ids = [f"P{i + 1:05d}" for i in range(len(work))]

    report = {
        "n_rows": int(len(work)),
        "n_features": int(X.shape[1]),
        "feature_names": list(FEATURE_NAMES),
        "disease_feature_names": list(DISEASE_FEATURE_NAMES),
        "cohort_filter": cohort_filter,
        "adr_positive_rate": round(float(y_adr.mean()), 4),
        "dose_mean": round(float(y_dose.mean()), 2),
        "dose_std": round(float(y_dose.std()), 2),
        "disease_distribution": pd.Series(y_disease).value_counts().to_dict(),
    }

    return X, y_dose, y_adr, patient_ids, list(FEATURE_NAMES), scaler, report
