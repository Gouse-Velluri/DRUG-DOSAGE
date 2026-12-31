"""The 4 clinical cohorts for MediDoseAI."""

COHORTS = {
    "hypertension": {
        "label": "Hypertension",
        "primary_drugs": ["lisinopril", "amlodipine", "losartan", "hydrochlorothiazide"],
        "features": [
            "age", "sex", "bmi", "systolic", "diastolic", "egfr", "creatinine",
            "cyp2d6_genotype", "cyp2c19_genotype", "concomitant_drugs_count",
        ],
    },
    "diabetes": {
        "label": "Diabetes Mellitus",
        "primary_drugs": ["metformin", "glipizide", "sitagliptin", "empagliflozin"],
        "features": [
            "age", "sex", "bmi", "hba1c", "egfr", "creatinine",
            "alt", "ast", "concomitant_drugs_count",
        ],
    },
    "oncology": {
        "label": "Oncology",
        "primary_drugs": ["cisplatin", "doxorubicin", "paclitaxel", "tamoxifen"],
        "features": [
            "age", "sex", "bmi", "egfr", "creatinine",
            "alt", "ast", "cyp2d6_genotype", "cyp2c19_genotype",
        ],
    },
    "renal_impairment": {
        "label": "Renal Impairment",
        "primary_drugs": ["gabapentin", "lisinopril", "metformin", "atorvastatin"],
        "features": [
            "age", "sex", "bmi", "egfr", "creatinine",
            "comorbidities_count", "concomitant_drugs_count",
        ],
    },
}
