# MediDoseAI Clinical Datasets

Three independent synthetic clinical datasets generated for Explainable Generative Drug & Dosage Recommendation across four clinical cohorts (`hypertension`, `diabetes`, `oncology`, `renal_impairment`).

> **Synthetic Data Declaration:** All records are 100% synthetically generated for machine learning research, development, and demonstration. They do not represent real patient outcomes.

## Dataset Comparison Report

| Parameter | Dataset 1 (Primary) | Dataset 2 (Elderly & Renal) | Dataset 3 (PGx Extended) |
|---|---|---|---|
| **File** | `data/generated/dataset_1/adr20k_primary.csv` | `data/generated/dataset_2/adr20k_elderly_renal.csv` | `data/generated/dataset_3/adr20k_pgx_extended.csv` |
| **Records** | 15,000 | 15,000 | 15,000 |
| **Features** | 20 | 20 | 20 |
| **Data Types** | Numeric (float/int), Categorical (str), Boolean | Numeric (float/int), Categorical (str), Boolean | Numeric (float/int), Categorical (str), Boolean |
| **Target Variables** | `optimal_dose_mg` (continuous), `adr_risk` (binary 0/1) | `optimal_dose_mg` (continuous), `adr_risk` (binary 0/1) | `optimal_dose_mg` (continuous), `adr_risk` (binary 0/1) |
| **Missing Values** | 0 | 0 | 0 |
| **Duplicate Records** | 0 | 0 | 0 |
| **ADR Class Distribution** | `0`: 11,617 (77.45%), `1`: 3,383 (22.55%) | `0`: 7,210 (48.07%), `1`: 7,790 (51.93%) | `0`: 10,476 (69.84%), `1`: 4,524 (30.16%) |
| **Validation Status** | PASSED | PASSED | PASSED |

## Suitability & Assumptions

- **Initial Model Development:** **Dataset 1 (Primary)** is most suitable for initial training because it provides 15,000 balanced adult clinical records across all four cohorts.
- **Greater Variation:** **Dataset 3 (PGx Extended)** provides higher variation in `CYP2D6` and `CYP2C19` metabolizer genotypes (`*1/*4`, `*4/*4`, `*2/*2`) and oncology representation.
- **Robustness Testing:** **Dataset 2 (Elderly & Renal-Impaired)** is ideal for out-of-distribution robustness and safety-gate testing due to lower eGFR, higher age, and higher polypharmacy/ADR rates.
- **Limitations:** Feature-target relationships approximate clinical dosing heuristics with Gaussian noise and do not substitute for prospective clinical validation.

## Regenerating Datasets

```bash
python generate_datasets.py --n1 15000 --n2 15000 --n3 15000 --out-dir data
```

## Integrating into MediDoseAI

When running `flask seed-demo` (or `python run.py` in development), all three datasets are automatically registered in the `datasets` table with independent IDs and ready for preview, preprocessing, and model training in the Admin Dashboard.
