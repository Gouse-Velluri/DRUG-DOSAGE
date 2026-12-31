"""
Reusable Synthetic Clinical Dataset Generator for MediDoseAI.

Generates 3 independent, clinically realistic datasets (15,000 records each)
for Explainable Generative Drug & Dosage Recommendation across 4 cohorts:
  - hypertension
  - diabetes
  - oncology
  - renal_impairment

Each dataset represents a distinct patient population distribution and clinical scenario.
All data is explicitly marked as synthetic.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

COHORT_DRUGS = {
    "hypertension": ("lisinopril", 5.0, 40.0),
    "diabetes": ("metformin", 500.0, 2000.0),
    "oncology": ("cisplatin", 40.0, 120.0),
    "renal_impairment": ("gabapentin", 100.0, 900.0),
}

GENOTYPES = ["*1/*1", "*1/*2", "*1/*4", "*2/*2", "*4/*4"]
GENO_MULT = {"*1/*1": 1.0, "*1/*2": 0.92, "*1/*4": 0.80, "*2/*2": 1.12, "*4/*4": 0.65}


def _generate_cohort_records(
    n: int,
    seed: int,
    profile: str,
    cohort_weights: dict[str, float],
    id_prefix: str,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cohorts = list(cohort_weights.keys())
    probs = np.array(list(cohort_weights.values()), dtype=float)
    probs /= probs.sum()

    assigned_cohorts = rng.choice(cohorts, size=n, p=probs)
    rows = []

    for idx, cohort in enumerate(assigned_cohorts):
        drug_name, d_min, d_max = COHORT_DRUGS[cohort]

        if profile == "elderly_renal":
            age = int(np.clip(rng.normal(69, 10), 45, 92))
            egfr = float(np.clip(rng.normal(46, 18), 12, 105))
            comorbid = int(np.clip(rng.poisson(2.6), 0, 7))
            concom = int(np.clip(rng.poisson(3.4), 0, 9))
        elif profile == "pgx_extended":
            age = int(np.clip(rng.normal(56, 15), 21, 88))
            egfr = float(np.clip(rng.normal(72, 22), 15, 125))
            comorbid = int(np.clip(rng.poisson(1.8), 0, 6))
            concom = int(np.clip(rng.poisson(2.8), 0, 8))
        else:  # primary
            age = int(np.clip(rng.normal(54, 14), 20, 89))
            egfr = float(np.clip(rng.normal(78, 24), 15, 130))
            comorbid = int(np.clip(rng.poisson(1.5), 0, 6))
            concom = int(np.clip(rng.poisson(2.0), 0, 7))

        sex = rng.choice(["M", "F"])
        bmi = float(np.clip(rng.normal(27.8 if cohort == "diabetes" else 26.2, 4.8), 16.5, 48.0))
        creatinine = float(np.clip(1.0 + (90.0 - egfr) * 0.018 + rng.normal(0, 0.15), 0.5, 5.5))
        alt = float(np.clip(rng.normal(28 if cohort != "oncology" else 36, 11), 8, 160))
        ast = float(np.clip(alt * rng.uniform(0.85, 1.25) + rng.normal(0, 4), 10, 170))
        hba1c = float(np.clip(rng.normal(8.1 if cohort == "diabetes" else 5.6, 1.1), 4.2, 13.5))
        systolic = float(np.clip(rng.normal(148 if cohort == "hypertension" else 126, 15), 92, 205))
        diastolic = float(np.clip(systolic * 0.62 + rng.normal(0, 6), 55, 125))

        if profile == "pgx_extended":
            geno_p = [0.35, 0.22, 0.20, 0.10, 0.13]
        else:
            geno_p = [0.55, 0.18, 0.14, 0.06, 0.07]
        cyp2d6 = str(rng.choice(GENOTYPES, p=geno_p))
        cyp2c19 = str(rng.choice(GENOTYPES, p=geno_p))

        # Clinically grounded dose calculation with realistic biological noise
        renal_factor = np.clip(egfr / 90.0, 0.35, 1.15)
        age_factor = 1.0 - max(0, age - 60) * 0.005
        pgx_factor = 0.5 * (GENO_MULT[cyp2d6] + GENO_MULT[cyp2c19])
        bmi_factor = np.clip(bmi / 26.0, 0.82, 1.22)

        severity = 1.0
        if cohort == "hypertension":
            severity = np.clip((systolic - 115) / 45.0, 0.5, 1.35)
        elif cohort == "diabetes":
            severity = np.clip((hba1c - 5.5) / 4.0, 0.5, 1.35)
        elif cohort == "oncology":
            severity = np.clip(bmi_factor, 0.8, 1.25)
        elif cohort == "renal_impairment":
            severity = np.clip(renal_factor, 0.4, 1.1)

        base_dose = d_min + (d_max - d_min) * 0.52 * severity * renal_factor * age_factor * pgx_factor
        noisy_dose = base_dose + rng.normal(0, (d_max - d_min) * 0.05)
        optimal_dose = round(float(np.clip(noisy_dose, d_min, d_max)), 2)

        # ADR risk driven by low eGFR, high age, poor metabolizer genotype, polypharmacy, high dose ratio
        dose_ratio = (optimal_dose - d_min) / max(d_max - d_min, 1.0)
        adr_logit = (
            -2.1
            + (60.0 - egfr) * 0.032
            + max(0, age - 62) * 0.028
            + (1.0 - pgx_factor) * 2.4
            + concom * 0.22
            + comorbid * 0.18
            + dose_ratio * 0.9
            + rng.normal(0, 0.45)
        )
        adr_prob = 1.0 / (1.0 + np.exp(-adr_logit))
        adr_risk = int(rng.random() < adr_prob)

        rows.append({
            "patient_id": f"{id_prefix}_{idx + 1:05d}",
            "cohort_key": cohort,
            "age": age,
            "sex": sex,
            "bmi": round(bmi, 2),
            "egfr": round(egfr, 2),
            "creatinine": round(creatinine, 2),
            "alt": round(alt, 1),
            "ast": round(ast, 1),
            "hba1c": round(hba1c, 2),
            "systolic": round(systolic, 1),
            "diastolic": round(diastolic, 1),
            "cyp2d6_genotype": cyp2d6,
            "cyp2c19_genotype": cyp2c19,
            "comorbidities_count": comorbid,
            "concomitant_drugs_count": concom,
            "drug_name": drug_name,
            "optimal_dose_mg": optimal_dose,
            "adr_risk": adr_risk,
            "is_synthetic": True,
        })

    df = pd.DataFrame(rows)
    return df


def validate_dataset(df: pd.DataFrame, expected_rows: int, name: str) -> dict:
    feature_cols = [c for c in df.columns if c not in ("patient_id",)]
    dup_features = int(df.duplicated(subset=feature_cols).sum())
    dup_ids = int(df["patient_id"].duplicated().sum())
    missing_total = int(df.isna().sum().sum())

    checks = {
        "exact_record_count": len(df) == expected_rows,
        "unique_patient_ids": dup_ids == 0,
        "no_duplicate_records": dup_features == 0,
        "no_missing_values": missing_total == 0,
        "valid_cohorts": set(df["cohort_key"].unique()).issubset(set(COHORT_DRUGS.keys())),
        "valid_adr_classes": set(df["adr_risk"].unique()).issubset({0, 1}),
        "valid_age_range": bool((df["age"] >= 18).all() and (df["age"] <= 100).all()),
        "valid_egfr_range": bool((df["egfr"] >= 5).all() and (df["egfr"] <= 150).all()),
        "positive_doses": bool((df["optimal_dose_mg"] > 0).all()),
    }

    return {
        "dataset_name": name,
        "records": int(len(df)),
        "expected_records": expected_rows,
        "features": int(df.shape[1]),
        "missing_values": missing_total,
        "duplicate_records": dup_features,
        "duplicate_ids": dup_ids,
        "cohort_distribution": df["cohort_key"].value_counts().to_dict(),
        "adr_distribution": {str(k): int(v) for k, v in df["adr_risk"].value_counts().to_dict().items()},
        "dose_summary": {
            "min": round(float(df["optimal_dose_mg"].min()), 2),
            "max": round(float(df["optimal_dose_mg"].max()), 2),
            "mean": round(float(df["optimal_dose_mg"].mean()), 2),
            "std": round(float(df["optimal_dose_mg"].std()), 2),
        },
        "checks": checks,
        "status": "PASSED" if all(checks.values()) else "FAILED",
    }


def build_metadata(df: pd.DataFrame, val: dict, spec: dict, file_path: Path) -> dict:
    return {
        "dataset_name": spec["name"],
        "project_name": "MediDoseAI — Explainable Generative Drug & Dosage Recommendation",
        "domain": "Clinical Pharmacology / Precision Medicine",
        "filename": file_path.name,
        "format": "CSV",
        "records": int(len(df)),
        "features": int(df.shape[1]),
        "feature_descriptions": {
            "patient_id": "Unique synthetic patient identifier",
            "cohort_key": "Clinical cohort (hypertension, diabetes, oncology, renal_impairment)",
            "age": "Patient age in years",
            "sex": "Biological sex (M/F)",
            "bmi": "Body Mass Index (kg/m^2)",
            "egfr": "Estimated Glomerular Filtration Rate (mL/min/1.73m^2)",
            "creatinine": "Serum creatinine (mg/dL)",
            "alt": "Alanine aminotransferase (U/L)",
            "ast": "Aspartate aminotransferase (U/L)",
            "hba1c": "Glycated hemoglobin (%)",
            "systolic": "Systolic blood pressure (mmHg)",
            "diastolic": "Diastolic blood pressure (mmHg)",
            "cyp2d6_genotype": "CYP2D6 metabolizer allele pair",
            "cyp2c19_genotype": "CYP2C19 metabolizer allele pair",
            "comorbidities_count": "Number of documented comorbidities",
            "concomitant_drugs_count": "Number of concomitant medications",
            "drug_name": "Recommended primary medication for cohort",
            "optimal_dose_mg": "Target continuous dosage in mg",
            "adr_risk": "Binary Adverse Drug Reaction risk label (0=low, 1=high)",
            "is_synthetic": "Boolean flag declaring synthetic origin",
        },
        "data_types": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "target_variables": ["optimal_dose_mg", "adr_risk"],
        "target_classes": {"adr_risk": [0, 1]},
        "class_distribution": val["adr_distribution"],
        "missing_value_count": val["missing_values"],
        "duplicate_record_count": val["duplicate_records"],
        "data_generation_method": spec["description"],
        "random_seed": spec["seed"],
        "generation_timestamp": datetime.now(timezone.utc).isoformat(),
        "synthetic_declaration": "100% synthetic data generated for ML development and demonstration; not real patient outcomes.",
        "known_limitations": [
            "Synthetic clinical relationships approximate pharmacogenomic and renal dosing guidelines.",
            "Does not replace clinical trials or licensed medical judgment.",
        ],
        "sha256": hashlib.sha256(file_path.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description="Generate 3 MediDoseAI clinical datasets.")
    parser.add_argument("--n1", type=int, default=15000)
    parser.add_argument("--n2", type=int, default=15000)
    parser.add_argument("--n3", type=int, default=15000)
    parser.add_argument("--out-dir", type=str, default="data")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    specs = [
        {
            "key": "dataset_1",
            "name": "ADR-20K Primary Multi-Cohort Dataset",
            "filename": "adr20k_primary.csv",
            "n": args.n1,
            "seed": 10801,
            "profile": "primary",
            "weights": {"hypertension": 0.30, "diabetes": 0.30, "oncology": 0.20, "renal_impairment": 0.20},
            "id_prefix": "P1",
            "description": "Balanced multi-cohort adult clinical population for primary model training.",
        },
        {
            "key": "dataset_2",
            "name": "ADR-20K Elderly & Renal-Impaired Cohort",
            "filename": "adr20k_elderly_renal.csv",
            "n": args.n2,
            "seed": 20802,
            "profile": "elderly_renal",
            "weights": {"hypertension": 0.25, "diabetes": 0.25, "oncology": 0.15, "renal_impairment": 0.35},
            "id_prefix": "P2",
            "description": "Older, lower-eGFR population with higher polypharmacy and ADR incidence for robustness testing.",
        },
        {
            "key": "dataset_3",
            "name": "ADR-20K Pharmacogenomics Extended Dataset",
            "filename": "adr20k_pgx_extended.csv",
            "n": args.n3,
            "seed": 30803,
            "profile": "pgx_extended",
            "weights": {"hypertension": 0.25, "diabetes": 0.20, "oncology": 0.35, "renal_impairment": 0.20},
            "id_prefix": "P3",
            "description": "Enriched CYP2D6/CYP2C19 variant distribution with higher oncology representation.",
        },
    ]

    validation_reports = {}
    summary_rows = []

    for spec in specs:
        ds_dir = out_dir / "generated" / spec["key"]
        ds_dir.mkdir(parents=True, exist_ok=True)
        csv_path = ds_dir / spec["filename"]
        tmp_path = ds_dir / f".{spec['filename']}.tmp"

        df = _generate_cohort_records(
            n=spec["n"],
            seed=spec["seed"],
            profile=spec["profile"],
            cohort_weights=spec["weights"],
            id_prefix=spec["id_prefix"],
        )
        df.to_csv(tmp_path, index=False)
        tmp_path.replace(csv_path)

        val = validate_dataset(df, spec["n"], spec["name"])
        validation_reports[spec["key"]] = val

        meta_dir = out_dir / "metadata"
        meta_dir.mkdir(parents=True, exist_ok=True)
        meta = build_metadata(df, val, spec, csv_path)
        (meta_dir / f"{spec['key']}_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        summary_rows.append((spec["key"], spec["n"], df.shape[1], val["status"], val["adr_distribution"]))

    (out_dir / "metadata" / "dataset_validation_report.json").write_text(
        json.dumps(validation_reports, indent=2), encoding="utf-8"
    )

    print("=== MediDoseAI Dataset Generation Summary ===")
    for k, n, f, st, adr in summary_rows:
        print(f"  {k}: {n} records, {f} features, validation={st}, adr_dist={adr}")


if __name__ == "__main__":
    main()
