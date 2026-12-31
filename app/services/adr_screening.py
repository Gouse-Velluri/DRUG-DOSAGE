"""Dedicated ADR, allergy, drug-interaction, and organ safety screening."""

KNOWN_ALLERGY_CLASSES = {
    "lisinopril": ["ace inhibitor", "acei", "lisinopril", "enalapril", "ramipril"],
    "metformin": ["metformin", "biguanide"],
    "cisplatin": ["cisplatin", "platinum", "carboplatin"],
    "gabapentin": ["gabapentin", "gabapentinoid", "pregabalin"],
    "amlodipine": ["amlodipine", "calcium channel blocker", "dihydropyridine"],
}

KNOWN_INTERACTIONS = {
    "lisinopril": {
        "ibuprofen": "NSAIDs may reduce ACEi antihypertensive effect and worsen renal function.",
        "naproxen": "NSAIDs may reduce ACEi antihypertensive effect and worsen renal function.",
        "spironolactone": "Potassium-sparing diuretics increase hyperkalemia risk with lisinopril.",
        "potassium": "Potassium supplements increase hyperkalemia risk with ACE inhibitors.",
        "lithium": "ACE inhibitors may increase serum lithium levels.",
    },
    "metformin": {
        "furosemide": "Loop diuretics may alter metformin plasma levels and renal clearance.",
        "cimetidine": "Cimetidine reduces renal tubular secretion of metformin.",
        "contrast": "Iodinated contrast increases lactic acidosis risk; hold metformin per protocol.",
    },
    "cisplatin": {
        "gentamicin": "Concurrent aminoglycosides increase nephrotoxicity and ototoxicity risk.",
        "vancomycin": "Concurrent nephrotoxic antibiotics increase acute kidney injury risk.",
        "furosemide": "Loop diuretics may potentiate cisplatin ototoxicity and nephrotoxicity.",
    },
    "gabapentin": {
        "morphine": "Opioids + gabapentin increase CNS depression and respiratory depression risk.",
        "oxycodone": "Opioids + gabapentin increase CNS depression and respiratory depression risk.",
        "lorazepam": "Benzodiazepines + gabapentin increase sedation and respiratory depression risk.",
    },
}


def screen_patient_safety(patient: dict, drug_name: str, adr_prob: float) -> dict:
    """Screen allergies, concomitant medications, renal/hepatic labs, and prior ADR history."""
    drug_l = (drug_name or "").strip().lower()
    allergies = [str(a).strip().lower() for a in (patient.get("allergies") or []) if str(a).strip()]
    meds = [str(m).strip().lower() for m in (patient.get("current_medications") or patient.get("concomitant_drugs") or []) if str(m).strip()]
    prev_adrs = [str(x).strip().lower() for x in (patient.get("previous_adrs") or []) if str(x).strip()]

    allergy_alerts = []
    for kw in KNOWN_ALLERGY_CLASSES.get(drug_l, [drug_l]):
        for a in allergies:
            if kw in a or a in kw:
                allergy_alerts.append(f"Allergy match: patient reported '{a}' (conflicts with {drug_name}).")

    interaction_alerts = []
    drug_ix = KNOWN_INTERACTIONS.get(drug_l, {})
    for m in meds:
        for ix_key, msg in drug_ix.items():
            if ix_key in m or m in ix_key:
                interaction_alerts.append(f"Interaction ({drug_name} + {m}): {msg}")

    renal_warnings = []
    egfr = patient.get("egfr")
    if egfr is not None:
        try:
            egfr_v = float(egfr)
            if egfr_v < 30:
                renal_warnings.append(f"Severe renal impairment (eGFR={egfr_v} mL/min): dose reduction or contraindication check required.")
            elif egfr_v < 45:
                renal_warnings.append(f"Moderate renal impairment (eGFR={egfr_v} mL/min): renal dose adjustment advised.")
        except (TypeError, ValueError):
            pass

    hepatic_warnings = []
    for lab in ("alt", "ast"):
        val = patient.get(lab)
        if val is not None:
            try:
                v = float(val)
                if v > 120:
                    hepatic_warnings.append(f"Markedly elevated {lab.upper()} ({v} U/L): hepatic safety review required.")
            except (TypeError, ValueError):
                pass

    prior_adr_warnings = []
    for pa in prev_adrs:
        if drug_l in pa or any(k in pa for k in ("severe", "anaphylaxis", "rash", "nephro", "lactic")):
            prior_adr_warnings.append(f"Prior ADR history noted: '{pa}'.")

    all_warnings = allergy_alerts + interaction_alerts + renal_warnings + hepatic_warnings + prior_adr_warnings
    escalate = bool(allergy_alerts or adr_prob >= 0.70 or (egfr is not None and float(egfr) < 30))

    return {
        "allergy_alerts": allergy_alerts,
        "interaction_alerts": interaction_alerts,
        "renal_warnings": renal_warnings,
        "hepatic_warnings": hepatic_warnings,
        "prior_adr_warnings": prior_adr_warnings,
        "all_warnings": all_warnings,
        "escalate": escalate,
    }
